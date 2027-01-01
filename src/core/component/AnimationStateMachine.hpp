#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "Constant.hpp"
#include "WorldRenderBridge.hpp"
#include "component/Transform.hpp"
#include "component/Static.hpp"
#include "component/Skeleton.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

// ============================================================================
//  AnimationStateMachine (1:1 LuEngine Parity)
//
//  USAGE:
//    app.loadSkeletonModel("Hero", "asset/adventurer/Adventurer.gltf");
//
//    Lynn::Core::GetAnimationLibrary().createMaskFromNode("Hero::UpperBody", "Hero", "Torso");
//    Lynn::AnimationGraphBuilder("HeroGraph", "Hero")
//        .clip("Idle", "Idle")
//        .clip("Walk", "Walk")
//        .clip("Run",  "Run")
//        .blend1D("Locomotion", "speed", {{"Idle", 0.0f}, {"Walk", 0.5f}, {"Run", 1.0f}})
//        .clip("Slash", "Sword_Slash", /*looping*/ false)
//        .layer("Attack", /*top*/ "Slash", /*base*/ "Locomotion", "Hero::UpperBody",
//               /*blendIn*/ 0.1f, /*blendOut*/ 0.15f, /*onFinish*/ "Locomotion")
//        .start("Locomotion")
//        .build();
//
//    world.entity().is_a(world.lookup("Skeleton::Hero"))
//         .set<Lynn::Component::Transform>({...})
//         .set<Lynn::Component::AnimationStateMachine>(
//              Lynn::Component::AnimationStateMachine::create("HeroGraph"));
// ============================================================================

namespace Lynn {
    namespace Component {

        namespace AnimationDetail {
            template<class... Ts> struct Overloaded : Ts... { using Ts::operator()...; };
            template<class... Ts> Overloaded(Ts...) -> Overloaded<Ts...>;

            // LIFO pose scratch memory, one per worker thread (zero heap allocations during eval!)
            struct PoseScratch {
                static constexpr uint32_t kPoses = 24u * Core::MAX_BONES_PER_SKELETON;
                std::unique_ptr<Core::NodePose[]> data{new Core::NodePose[kPoses]};
                uint32_t top{0u};

                Core::NodePose* alloc(uint32_t n) {
                    LYNN_ASSERT(top + n <= kPoses, "AnimationStateMachine", "PoseScratch",
                        "Animation graph is nested too deeply.");
                    Core::NodePose* p = data.get() + top;
                    top += n;
                    return p;
                }
                void release(uint32_t n) { top -= n; }
            };

            inline PoseScratch& scratch() {
                thread_local PoseScratch s;
                return s;
            }
        } // namespace AnimationDetail

        struct AnimationStateMachine {
            struct Runtime {
                float   time{0.0f};      // clip: seconds | blend1D: normalized phase [0,1) | layer: seconds
                float   duration{0.0f};  // seconds of one cycle
                uint8_t finished{0u};
                uint8_t oneShot{0u};
                uint8_t _pad[2]{};
            };

            Core::GraphId graph{UINT32_MAX};
            Core::StateId current{0u};
            Core::StateId target{Core::kNoState};
            float         fadeTime{0.0f};
            float         fadeDuration{0.0f};
            float         speed{1.0f};
            float         params[Core::MAX_ANIMATION_PARAMS]{};
            Runtime       runtime[Core::MAX_ANIMATION_STATES]{};

            // ---- Construction ----
            static AnimationStateMachine create(const std::string& graphName) {
                const Core::GraphId id = Core::GetAnimationLibrary().findGraph(graphName);
                LYNN_ASSERT(id != UINT32_MAX, "AnimationStateMachine", "create",
                    "Unknown animation graph: " + graphName);
                AnimationStateMachine m{};
                m.graph   = id;
                m.current = Core::GetAnimationLibrary().graph(id).start;
                return m;
            }

            static AnimationStateMachine create(const flecs::world& world, const std::string& graphName) {
                const auto& lib = Core::GetAnimationLibrary(world);
                const Core::GraphId id = lib.findGraph(graphName);
                LYNN_ASSERT(id != UINT32_MAX, "AnimationStateMachine", "create",
                    "Unknown animation graph: " + graphName);
                AnimationStateMachine m{};
                m.graph   = id;
                m.current = lib.graph(id).start;
                return m;
            }

            // ---- Lookups (cache IDs outside hot loops) ----
            Core::StateId findState(const std::string& name) const {
                const Core::StateId id = library().graph(graph).findState(name);
                LYNN_ASSERT(id != Core::kNoState, "AnimationStateMachine", "findState",
                    "Unknown state: " + name);
                return id;
            }

            Core::ParamId findParam(const std::string& name) const {
                bool found = false;
                const Core::ParamId id = library().graph(graph).findParam(name, &found);
                LYNN_ASSERT(found, "AnimationStateMachine", "findParam",
                    "Unknown parameter: " + name);
                return id;
            }

            // ---- Control ----
            void setParam(Core::ParamId id, float value) { params[id] = value; }
            void setParam(const std::string& name, float value) { params[findParam(name)] = value; }
            float getParam(Core::ParamId id) const { return params[id]; }

            void setState(Core::StateId state, bool restart = true) {
                LYNN_ASSERT(state < library().graph(graph).nodes.size(),
                    "AnimationStateMachine", "setState", "Invalid state id.");
                if (restart) resetNode(state);
                current      = state;
                target       = Core::kNoState;
                fadeTime     = 0.0f;
                fadeDuration = 0.0f;
            }
            void setState(const std::string& name) { setState(findState(name)); }

            void crossFade(Core::StateId state, float duration = 0.25f, bool resetTarget = true) {
                LYNN_ASSERT(state < library().graph(graph).nodes.size(),
                    "AnimationStateMachine", "crossFade", "Invalid state id.");
                if (state == current && target == Core::kNoState) return;
                if (state == target) return;
                // Avoid hard-snapping when interrupted early in an active crossFade: keep the dominant pose!
                if (target != Core::kNoState) {
                    const float progress = (fadeDuration > 1e-6f) ? (fadeTime / fadeDuration) : 1.0f;
                    if (progress >= 0.5f) {
                        current = target;
                    }
                }
                if (resetTarget) resetNode(state);
                target       = state;
                fadeTime     = 0.0f;
                fadeDuration = std::max(duration, 0.0f);
            }
            void crossFade(const std::string& name, float duration = 0.25f, bool resetTarget = true) {
                crossFade(findState(name), duration, resetTarget);
            }

            // ---- Queries ----
            Core::StateId activeState() const { return (target != Core::kNoState) ? target : current; }
            bool          isFading() const { return target != Core::kNoState; }
            bool          isFinished(Core::StateId state) const { return runtime[state].finished != 0u; }
            float         stateTime(Core::StateId state) const { return runtime[state].time; }

            // ---- Evaluation ----
            void update(float dt, Core::NodePose* out) {
                update(dt, out, library());
            }

            void update(float dt, Core::NodePose* out, const Core::AnimationLibrary& lib) {
                const Core::AnimationGraph& g = lib.graph(graph);
                const uint32_t n = lib.skeleton(g.skeleton).nodeCount();
                auto& s = AnimationDetail::scratch();
                const uint32_t mark = s.top;

                Evaluator ev{lib, g, *this, n, dt, s};
                if (target == Core::kNoState) {
                    ev.eval(current, out);
                } else {
                    Core::NodePose* a = s.alloc(n);
                    Core::NodePose* b = s.alloc(n);
                    ev.eval(current, a);
                    ev.eval(target, b);
                    const float rawT = (fadeDuration > 1e-6f) ? std::min(1.0f, fadeTime / fadeDuration) : 1.0f;
                    const float t = rawT * rawT * (3.0f - 2.0f * rawT);
                    Core::blendPose(out, a, b, t, n);
                    fadeTime += dt;
                    if (fadeTime >= fadeDuration) {
                        current = target;
                        target  = Core::kNoState;
                    }
                }
                s.top = mark;

                if (target == Core::kNoState) {
                    if (const auto* layer = std::get_if<Core::LayerNode>(&g.nodes[current])) {
                        if (runtime[current].finished && layer->onFinish != Core::kNoState) {
                            if (layer->onFinish == layer->base) {
                                // Exact 0-delta handoff: evalLayer already ramped factor smoothly to 0.0 (100% base)!
                                setState(layer->onFinish, false);
                            } else {
                                // Smooth crossFade instead of hard-snapping when onFinish differs from base!
                                crossFade(layer->onFinish, std::max(layer->blendOut, 0.28f), false);
                            }
                        }
                    }
                }
            }

        private:
            static const Core::AnimationLibrary& library() { return Core::GetAnimationLibrary(); }

            void resetNode(Core::StateId id) {
                runtime[id] = Runtime{};
                if (const auto* layer = std::get_if<Core::LayerNode>(&library().graph(graph).nodes[id])) {
                    if (layer->top != Core::kNoState) resetNode(layer->top);
                }
            }

            struct Evaluator {
                const Core::AnimationLibrary& lib;
                const Core::AnimationGraph&   g;
                AnimationStateMachine&        m;
                uint32_t                      n;
                float                         dt;
                AnimationDetail::PoseScratch& s;

                void eval(Core::StateId id, Core::NodePose* out) {
                    std::visit(AnimationDetail::Overloaded{
                        [&](const Core::ClipNode& node)         { evalClip(id, node, out); },
                        [&](const Core::BlendSpace1DNode& node) { evalBlend(id, node, out); },
                        [&](const Core::LayerNode& node)        { evalLayer(id, node, out); }
                    }, g.nodes[id]);
                }

                void evalClip(Core::StateId id, const Core::ClipNode& node, Core::NodePose* out) {
                    const Core::AnimationClip& clip = lib.clip(node.clip);
                    Runtime& rt = m.runtime[id];
                    clip.sample(rt.time, out);

                    const float spd = std::max(std::abs(node.speed * m.speed), 1e-4f);
                    rt.duration = clip.duration / spd;
                    rt.oneShot  = node.looping ? 0u : 1u;

                    rt.time += dt * node.speed * m.speed;
                    if (node.looping) {
                        if (clip.duration > 1e-6f) {
                            rt.time = std::fmod(rt.time, clip.duration);
                            if (rt.time < 0.0f) rt.time += clip.duration;
                        }
                    } else if (rt.time >= clip.duration) {
                        rt.time     = clip.duration;
                        rt.finished = 1u;
                    }
                }

                void evalBlend(Core::StateId id, const Core::BlendSpace1DNode& node, Core::NodePose* out) {
                    Runtime& rt = m.runtime[id];
                    const uint32_t count = node.count;
                    const float p = m.params[node.param];

                    uint32_t i0 = 0u, i1 = 0u;
                    float f = 0.0f;
                    if (count > 1u) {
                        if (p <= node.points[0]) {
                            i0 = i1 = 0u;
                        } else if (p >= node.points[count - 1u]) {
                            i0 = i1 = count - 1u;
                        } else {
                            while (i0 + 2u < count && p >= node.points[i0 + 1u]) ++i0;
                            i1 = i0 + 1u;
                            const float range = node.points[i1] - node.points[i0];
                            f = (range > 1e-6f) ? ((p - node.points[i0]) / range) : 0.0f;
                        }
                    }

                    const Core::AnimationClip& c0 = lib.clip(node.clips[i0]);
                    const Core::AnimationClip& c1 = lib.clip(node.clips[i1]);
                    c0.sample(rt.time * c0.duration, out);
                    if (i1 != i0 && f > 1e-4f) {
                        Core::NodePose* tmp = s.alloc(n);
                        c1.sample(rt.time * c1.duration, tmp);
                        Core::blendPose(out, out, tmp, f, n);
                        s.release(n);
                    }

                    const float d0 = c0.duration / std::max(std::abs(node.speeds[i0] * m.speed), 1e-4f);
                    const float d1 = c1.duration / std::max(std::abs(node.speeds[i1] * m.speed), 1e-4f);
                    rt.duration = d0 + (d1 - d0) * f;
                    rt.oneShot  = 0u;
                    if (rt.duration > 1e-6f) {
                        rt.time = std::fmod(rt.time + dt / rt.duration, 1.0f);
                    }
                }

                void evalLayer(Core::StateId id, const Core::LayerNode& node, Core::NodePose* out) {
                    Runtime& rt = m.runtime[id];
                    Core::NodePose* top = s.alloc(n);
                    eval(node.top, top);
                    const Runtime& topRt = m.runtime[node.top];

                    // Proportionally clamp blendIn + blendOut so short clips always peak smoothly without snapping!
                    float bIn  = std::max(node.blendIn,  0.0f);
                    float bOut = std::max(node.blendOut, 0.0f);
                    if (topRt.oneShot && topRt.duration > 1e-4f && (bIn + bOut) > topRt.duration * 0.92f) {
                        const float sc = (topRt.duration * 0.92f) / (bIn + bOut);
                        bIn  *= sc;
                        bOut *= sc;
                    }

                    // Avoid double-blending blendIn when this layer is currently the target of an active crossFade
                    float factor = 1.0f;
                    if (m.target != id && bIn > 1e-6f && rt.time < bIn) {
                        factor = rt.time / bIn;
                    }
                    if (topRt.oneShot && bOut > 1e-6f) {
                        const float remaining = oneShotRemaining(node.top);
                        if (remaining < bOut) factor = std::min(factor, remaining / bOut);
                    }
                    if (topRt.oneShot && topRt.finished) {
                        factor = 0.0f; // Guarantee exact 100% base match on the terminal frame!
                    }
                    factor = std::clamp(factor, 0.0f, 1.0f);
                    factor = factor * factor * (3.0f - 2.0f * factor);

                    if (node.base != Core::kNoState) {
                        Core::NodePose* base = s.alloc(n);
                        eval(node.base, base);
                        const float* weights = (node.mask != UINT32_MAX) ? lib.mask(node.mask).weights.data() : nullptr;
                        Core::blendPoseMasked(out, base, top, weights, factor, n);
                        s.release(n);
                    } else {
                        std::memcpy(out, top, sizeof(Core::NodePose) * n);
                    }
                    s.release(n);

                    rt.time     += dt;
                    rt.duration  = topRt.duration;
                    rt.oneShot   = topRt.oneShot;
                    rt.finished  = topRt.finished;
                }

                float oneShotRemaining(Core::StateId id) const {
                    if (const auto* clip = std::get_if<Core::ClipNode>(&g.nodes[id])) {
                        const float dur = lib.clip(clip->clip).duration;
                        const float spd = std::max(std::abs(clip->speed * m.speed), 1e-4f);
                        return std::max(0.0f, (dur - m.runtime[id].time) / spd);
                    }
                    if (const auto* layer = std::get_if<Core::LayerNode>(&g.nodes[id])) {
                        if (layer->top != Core::kNoState) return oneShotRemaining(layer->top);
                    }
                    return std::numeric_limits<float>::max();
                }
            };
        };

        // Fluent builder for shared AnimationGraph assets (1:1 LuEngine Parity)
        class AnimationGraphBuilder {
        public:
            struct Point {
                std::string clip;
                float       value{0.0f};
                float       speed{1.0f};
            };

            AnimationGraphBuilder(const std::string& graphName, const std::string& skeletonName)
                : lib_(&Core::GetAnimationLibrary()) {
                init(graphName, skeletonName);
            }

            AnimationGraphBuilder(flecs::world& world, const std::string& graphName, const std::string& skeletonName)
                : lib_(&Core::GetAnimationLibrary(world)) {
                init(graphName, skeletonName);
            }

            AnimationGraphBuilder& clip(
                const std::string& state, const std::string& clipName,
                bool looping = true, float speed = 1.0f) {
                Core::ClipNode node{};
                node.clip    = resolveClip(clipName);
                node.looping = looping;
                node.speed   = speed;
                return add(state, node);
            }

            AnimationGraphBuilder& blend1D(
                const std::string& state, const std::string& param,
                std::vector<Point> points) {
                LYNN_ASSERT(!points.empty() && points.size() <= Core::BlendSpace1DNode::MAX_POINTS,
                    "AnimationGraphBuilder", "blend1D",
                    "A blend space needs 1.." + std::to_string(Core::BlendSpace1DNode::MAX_POINTS) + " points: " + state);
                std::sort(points.begin(), points.end(),
                    [](const Point& a, const Point& b) { return a.value < b.value; });
                Core::BlendSpace1DNode node{};
                node.count = static_cast<uint32_t>(points.size());
                node.param = paramId(param);
                for (uint32_t i = 0u; i < node.count; ++i) {
                    node.clips[i]  = resolveClip(points[i].clip);
                    node.points[i] = points[i].value;
                    node.speeds[i] = points[i].speed;
                }
                return add(state, node);
            }

            AnimationGraphBuilder& layer(
                const std::string& state, const std::string& top, const std::string& base,
                const std::string& maskName = "", float blendIn = 0.15f,
                float blendOut = 0.15f, const std::string& onFinish = "") {
                Core::LayerNode node{};
                node.blendIn  = blendIn;
                node.blendOut = blendOut;
                if (!maskName.empty()) {
                    node.mask = lib_->findMask(maskName);
                    LYNN_ASSERT(node.mask != UINT32_MAX, "AnimationGraphBuilder", "layer",
                        "Unknown mask: " + maskName);
                }
                pendingLayers_.push_back({static_cast<uint32_t>(graph_.nodes.size()), top, base, onFinish});
                return add(state, node);
            }

            AnimationGraphBuilder& start(const std::string& state) {
                startName_ = state;
                return *this;
            }

            Core::GraphId build() {
                LYNN_ASSERT(!graph_.nodes.empty(), "AnimationGraphBuilder", "build",
                    "Graph has no states: " + graph_.name);
                for (const PendingLayer& pl : pendingLayers_) {
                    auto& node = std::get<Core::LayerNode>(graph_.nodes[pl.index]);
                    node.top      = stateId(pl.top);
                    node.base     = pl.base.empty() ? Core::kNoState : stateId(pl.base);
                    node.onFinish = pl.onFinish.empty() ? Core::kNoState : stateId(pl.onFinish);
                }
                graph_.start = startName_.empty() ? 0u : stateId(startName_);
                return lib_->addGraph(std::move(graph_));
            }

        private:
            struct PendingLayer { uint32_t index; std::string top, base, onFinish; };

            void init(const std::string& graphName, const std::string& skeletonName) {
                const Core::SkeletonAsset* sk = lib_->findSkeleton(skeletonName);
                LYNN_ASSERT(sk != nullptr, "AnimationGraphBuilder", "AnimationGraphBuilder",
                    "Unknown skeleton: " + skeletonName);
                skeletonPrefix_ = skeletonName + "::";
                graph_.name     = graphName;
                graph_.skeleton = sk->id;
            }

            template<typename Node>
            AnimationGraphBuilder& add(const std::string& state, const Node& node) {
                LYNN_ASSERT(graph_.nodes.size() < Core::MAX_ANIMATION_STATES,
                    "AnimationGraphBuilder", "add", "Too many states (MAX_ANIMATION_STATES) in graph " + graph_.name);
                LYNN_ASSERT(graph_.findState(state) == Core::kNoState,
                    "AnimationGraphBuilder", "add", "Duplicate state: " + state);
                graph_.nodes.emplace_back(node);
                graph_.nodeNames.push_back(state);
                return *this;
            }

            Core::StateId stateId(const std::string& name) const {
                const Core::StateId id = graph_.findState(name);
                LYNN_ASSERT(id != Core::kNoState, "AnimationGraphBuilder", "build",
                    "Unknown state: " + name);
                return id;
            }

            Core::ParamId paramId(const std::string& name) {
                bool found = false;
                const Core::ParamId id = graph_.findParam(name, &found);
                if (found) return id;
                LYNN_ASSERT(graph_.paramNames.size() < Core::MAX_ANIMATION_PARAMS,
                    "AnimationGraphBuilder", "param", "Too many parameters (MAX_ANIMATION_PARAMS) in graph " + graph_.name);
                graph_.paramNames.push_back(name);
                return static_cast<Core::ParamId>(graph_.paramNames.size() - 1u);
            }

            Core::ClipId resolveClip(const std::string& clipName) const {
                Core::ClipId id = lib_->findClip(clipName);
                if (id == UINT32_MAX) id = lib_->findClip(skeletonPrefix_ + clipName);
                LYNN_ASSERT(id != UINT32_MAX, "AnimationGraphBuilder", "clip",
                    "Unknown clip: " + clipName);
                LYNN_ASSERT(lib_->clip(id).skeleton == graph_.skeleton, "AnimationGraphBuilder", "clip",
                    "Clip belongs to another skeleton: " + clipName);
                return id;
            }

            Core::AnimationLibrary*   lib_{nullptr};
            Core::AnimationGraph      graph_{};
            std::string               skeletonPrefix_;
            std::string               startName_;
            std::vector<PendingLayer> pendingLayers_;
        };
    } // namespace Component

    using Component::AnimationGraphBuilder;

    namespace Module {
        struct AnimationStateMachine {
            explicit AnimationStateMachine(flecs::world& world) {
                world.component<Component::AnimationStateMachine>();

                // Multi-threaded lock-free pose evaluation pipeline:
                //   OnValidate  : reset cursors on write slot
                //   PostUpdate  : evaluate all animated skeletons in parallel across worker threads!
                //   PreStore    : publish complete pose snapshot into TripleBuffer
                world.system("SkeletonPoseBegin")
                    .kind(flecs::OnValidate)
                    .run([](flecs::iter& it) {
                        auto& snap = Core::GetBridge(it.world()).skeletonPoseTripleBuffer.write_slot();
                        snap.headerCursor.store(0u, std::memory_order_relaxed);
                        snap.poseCursor.store(0u, std::memory_order_relaxed);
                    });

                world.system<Component::AnimationStateMachine, const Component::Skeleton>("AnimationStateMachineUpdate")
                    .without<Component::Static>()
                    .kind(flecs::PostUpdate)
                    .multi_threaded()
                    .each([](flecs::iter& it, size_t i,
                             Component::AnimationStateMachine& machine, const Component::Skeleton&) {
                        if (machine.graph == UINT32_MAX) return;

                        auto& bridge = Core::GetBridge(it.world());
                        const Core::AnimationLibrary& lib = bridge.animationLibrary;
                        const uint32_t nodeCount = lib.skeleton(lib.graph(machine.graph).skeleton).nodeCount();

                        auto& snap = bridge.skeletonPoseTripleBuffer.write_slot();
                        const uint32_t firstPose = snap.poseCursor.fetch_add(nodeCount, std::memory_order_relaxed);
                        if (firstPose + nodeCount > snap.poses.size()) return;
                        const uint32_t header = snap.headerCursor.fetch_add(1u, std::memory_order_relaxed);
                        if (header >= snap.headers.size()) return;

                        machine.update(it.delta_time(), snap.poses.data() + firstPose, lib);
                        snap.headers[header] = EcsRequest::UpdateSkeletonPose{
                            it.entity(i).id(), firstPose, nodeCount
                        };
                    });

                world.system("SkeletonPosePublish")
                    .kind(flecs::PreStore)
                    .run([](flecs::iter& it) {
                        auto& buffer = Core::GetBridge(it.world()).skeletonPoseTripleBuffer;
                        auto& snap   = buffer.write_slot();
                        snap.headerCount = std::min<uint32_t>(
                            snap.headerCursor.load(std::memory_order_relaxed),
                            static_cast<uint32_t>(snap.headers.size()));
                        snap.poseCount = std::min<uint32_t>(
                            snap.poseCursor.load(std::memory_order_relaxed),
                            static_cast<uint32_t>(snap.poses.size()));
                        buffer.publish();
                    });
            }
        };
    } // namespace Module
} // namespace Lynn
