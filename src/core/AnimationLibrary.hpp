#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "instance/SkeletonInstance.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

// ============================================================================
//  AnimationLibrary (1:1 LuEngine Parity)
//
//  Immutable read-mostly animation assets baked at load time:
//    * SkeletonAsset  : compacted parent-before-child node hierarchy + rest poses
//    * AnimationClip  : fixed-rate baked NodePose frames (O(1) sampling, zero search)
//    * AnimationMask  : per-node blend weights (0 = base, 1 = top)
//    * AnimationGraph : shared state-machine graph of Clip / BlendSpace1D / Layer nodes
// ============================================================================

namespace Lynn::Core {

    inline glm::quat nlerp(const glm::quat& a, const glm::quat& b, float t) {
        const float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        const float s = (d < 0.0f) ? -1.0f : 1.0f;
        glm::quat r;
        r.x = a.x + (s * b.x - a.x) * t;
        r.y = a.y + (s * b.y - a.y) * t;
        r.z = a.z + (s * b.z - a.z) * t;
        r.w = a.w + (s * b.w - a.w) * t;
        const float len2 = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        const float inv = (len2 > 1e-12f) ? (1.0f / std::sqrt(len2)) : 1.0f;
        r.x *= inv; r.y *= inv; r.z *= inv; r.w *= inv;
        return r;
    }

    inline void blendPose(NodePose* out, const NodePose* a, const NodePose* b, float t, uint32_t n) {
        for (uint32_t i = 0u; i < n; ++i) {
            out[i].rotation = nlerp(a[i].rotation, b[i].rotation, t);
            out[i].position = a[i].position + (b[i].position - a[i].position) * t;
            out[i].scale    = a[i].scale    + (b[i].scale    - a[i].scale)    * t;
        }
    }

    inline void blendPoseMasked(
        NodePose* out,
        const NodePose* base,
        const NodePose* top,
        const float* weights,
        float factor,
        uint32_t n) {
        for (uint32_t i = 0u; i < n; ++i) {
            const float w = (weights ? weights[i] : 1.0f) * factor;
            if (w <= 0.0f) { out[i] = base[i]; continue; }
            if (w >= 1.0f) { out[i] = top[i];  continue; }
            out[i].rotation = nlerp(base[i].rotation, top[i].rotation, w);
            out[i].position = base[i].position + (top[i].position - base[i].position) * w;
            out[i].scale    = base[i].scale    + (top[i].scale    - base[i].scale)    * w;
        }
    }

    struct SkeletonNode {
        std::string name;
        int32_t     parent{-1};        // always < own index (parents precede children)
        bool        isBone{false};     // has an inverse bind matrix (deforms vertices)
        glm::mat4   inverseBind{1.0f};
        NodePose    rest{};            // local rest pose
    };

    struct SkeletonAsset {
        std::string                               name;
        SkeletonAssetId                           id{UINT32_MAX};
        std::vector<SkeletonNode>                 nodes;
        std::unordered_map<std::string, uint32_t> nodeByName;

        uint32_t nodeCount() const { return static_cast<uint32_t>(nodes.size()); }

        uint32_t findNode(const std::string& nodeName) const {
            const auto it = nodeByName.find(nodeName);
            return (it == nodeByName.end()) ? UINT32_MAX : it->second;
        }
    };

    using ClipId = uint32_t;

    struct AnimationClip {
        std::string           name;
        SkeletonAssetId       skeleton{UINT32_MAX};
        float                 duration{0.0f};
        float                 frameRate{30.0f};
        uint32_t              frameCount{0u};
        uint32_t              nodeCount{0u};
        std::vector<NodePose> frames; // frameCount * nodeCount

        void sample(float time, NodePose* out) const {
            if (frameCount == 0u || nodeCount == 0u) return;
            const float f = std::clamp(time, 0.0f, duration) * frameRate;
            const uint32_t last = frameCount - 1u;
            const uint32_t i0 = std::min(static_cast<uint32_t>(f), last);
            const uint32_t i1 = std::min(i0 + 1u, last);
            const float a = f - static_cast<float>(i0);
            const NodePose* p0 = frames.data() + static_cast<size_t>(i0) * nodeCount;
            if (i0 == i1 || a <= 1e-4f) {
                std::memcpy(out, p0, sizeof(NodePose) * nodeCount);
                return;
            }
            blendPose(out, p0, frames.data() + static_cast<size_t>(i1) * nodeCount, a, nodeCount);
        }
    };

    using MaskId = uint32_t;

    struct AnimationMask {
        std::string        name;
        SkeletonAssetId    skeleton{UINT32_MAX};
        std::vector<float> weights; // nodeCount
    };

    using StateId = uint16_t;
    using ParamId = uint8_t;
    inline constexpr StateId  kNoState             = 0xFFFFu;
    inline constexpr uint32_t MAX_ANIMATION_STATES = 16u;
    inline constexpr uint32_t MAX_ANIMATION_PARAMS = 8u;

    struct ClipNode {
        ClipId clip{UINT32_MAX};
        float  speed{1.0f};
        bool   looping{true};
    };

    struct BlendSpace1DNode {
        static constexpr uint32_t MAX_POINTS = 5u;
        uint32_t count{0u};
        ClipId   clips[MAX_POINTS]{};
        float    points[MAX_POINTS]{};
        float    speeds[MAX_POINTS]{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        ParamId  param{0u};
    };

    struct LayerNode {
        StateId top{kNoState};
        StateId base{kNoState};
        MaskId  mask{UINT32_MAX}; // UINT32_MAX = whole skeleton
        float   blendIn{0.15f};
        float   blendOut{0.15f};
        StateId onFinish{kNoState};
    };

    using AnimationNode = std::variant<ClipNode, BlendSpace1DNode, LayerNode>;

    struct AnimationGraph {
        std::string                name;
        SkeletonAssetId            skeleton{UINT32_MAX};
        std::vector<AnimationNode> nodes;
        std::vector<std::string>   nodeNames;
        std::vector<std::string>   paramNames;
        StateId                    start{0u};

        StateId findState(const std::string& stateName) const {
            for (size_t i = 0; i < nodeNames.size(); ++i) {
                if (nodeNames[i] == stateName) return static_cast<StateId>(i);
            }
            return kNoState;
        }

        ParamId findParam(const std::string& paramName, bool* found = nullptr) const {
            for (size_t i = 0; i < paramNames.size(); ++i) {
                if (paramNames[i] == paramName) {
                    if (found) *found = true;
                    return static_cast<ParamId>(i);
                }
            }
            if (found) *found = false;
            return 0u;
        }
    };
    using GraphId = uint32_t;

    class AnimationLibrary {
    public:
        // Skeletons (upsert so repeated load/unload cycles reuse the same SkeletonAssetId cleanly)
        SkeletonAsset& addSkeleton(SkeletonAsset&& skeleton) {
            if (const auto it = skeletonByName_.find(skeleton.name); it != skeletonByName_.end()) {
                skeleton.id = it->second;
                skeletons_[it->second] = std::move(skeleton);
                return skeletons_[it->second];
            }
            skeleton.id = static_cast<SkeletonAssetId>(skeletons_.size());
            skeletonByName_[skeleton.name] = skeleton.id;
            skeletons_.push_back(std::move(skeleton));
            return skeletons_.back();
        }

        const SkeletonAsset& skeleton(SkeletonAssetId id) const { return skeletons_[id]; }

        const SkeletonAsset* findSkeleton(const std::string& name) const {
            const auto it = skeletonByName_.find(name);
            return (it == skeletonByName_.end()) ? nullptr : &skeletons_[it->second];
        }

        // Clips (upsert for clean reload/soak parity)
        ClipId addClip(AnimationClip&& clip) {
            if (const auto it = clipByName_.find(clip.name); it != clipByName_.end()) {
                clips_[it->second] = std::move(clip);
                return it->second;
            }
            const ClipId id = static_cast<ClipId>(clips_.size());
            clipByName_[clip.name] = id;
            clips_.push_back(std::move(clip));
            return id;
        }

        const AnimationClip& clip(ClipId id) const { return clips_[id]; }

        ClipId findClip(const std::string& name) const {
            const auto it = clipByName_.find(name);
            return (it == clipByName_.end()) ? UINT32_MAX : it->second;
        }

        std::vector<std::string> listClipsForSkeleton(const std::string& skeletonName) const {
            std::vector<std::string> out;
            const SkeletonAsset* sk = findSkeleton(skeletonName);
            if (!sk) return out;
            for (const auto& c : clips_) {
                if (c.skeleton == sk->id) out.push_back(c.name);
            }
            return out;
        }

        // Masks (upsert for clean reload/soak parity)
        MaskId createMaskFromNode(
            const std::string& maskName,
            const std::string& skeletonName,
            const std::string& rootNode,
            bool includeChildren = true,
            float weight = 1.0f) {
            const SkeletonAsset* sk = findSkeleton(skeletonName);
            LYNN_ASSERT(sk != nullptr, "AnimationLibrary", "createMaskFromNode",
                "Unknown skeleton: " + skeletonName);
            const uint32_t root = sk->findNode(rootNode);
            LYNN_ASSERT(root != UINT32_MAX, "AnimationLibrary", "createMaskFromNode",
                "Unknown node '" + rootNode + "' in skeleton " + skeletonName);

            AnimationMask mask{};
            mask.name     = maskName;
            mask.skeleton = sk->id;
            mask.weights.assign(sk->nodeCount(), 0.0f);
            for (uint32_t i = root; i < sk->nodeCount(); ++i) {
                if (i == root) {
                    mask.weights[i] = weight;
                    continue;
                }
                if (!includeChildren) continue;
                const int32_t p = sk->nodes[i].parent;
                if (p >= 0 && mask.weights[static_cast<uint32_t>(p)] > 0.0f) {
                    mask.weights[i] = weight;
                }
            }
            return addMask(std::move(mask));
        }

        MaskId addMask(AnimationMask&& mask) {
            if (const auto it = maskByName_.find(mask.name); it != maskByName_.end()) {
                masks_[it->second] = std::move(mask);
                return it->second;
            }
            const MaskId id = static_cast<MaskId>(masks_.size());
            maskByName_[mask.name] = id;
            masks_.push_back(std::move(mask));
            return id;
        }

        const AnimationMask& mask(MaskId id) const { return masks_[id]; }

        MaskId findMask(const std::string& name) const {
            const auto it = maskByName_.find(name);
            return (it == maskByName_.end()) ? UINT32_MAX : it->second;
        }

        // Graphs (upsert for clean reload/soak parity)
        GraphId addGraph(AnimationGraph&& graph) {
            if (const auto it = graphByName_.find(graph.name); it != graphByName_.end()) {
                graphs_[it->second] = std::move(graph);
                return it->second;
            }
            const GraphId id = static_cast<GraphId>(graphs_.size());
            graphByName_[graph.name] = id;
            graphs_.push_back(std::move(graph));
            return id;
        }

        const AnimationGraph& graph(GraphId id) const { return graphs_[id]; }

        GraphId findGraph(const std::string& name) const {
            const auto it = graphByName_.find(name);
            return (it == graphByName_.end()) ? UINT32_MAX : it->second;
        }

    private:
        std::vector<SkeletonAsset>  skeletons_;
        std::vector<AnimationClip>  clips_;
        std::vector<AnimationMask>  masks_;
        std::vector<AnimationGraph> graphs_;
        std::unordered_map<std::string, SkeletonAssetId> skeletonByName_;
        std::unordered_map<std::string, ClipId>          clipByName_;
        std::unordered_map<std::string, MaskId>          maskByName_;
        std::unordered_map<std::string, GraphId>         graphByName_;
    };

    inline thread_local AnimationLibrary* gThreadAnimationLibrary{nullptr};
    inline std::atomic<AnimationLibrary*> gDefaultAnimationLibrary{nullptr};

    inline AnimationLibrary& GetAnimationLibrary() {
        if (gThreadAnimationLibrary) return *gThreadAnimationLibrary;
        if (AnimationLibrary* def = gDefaultAnimationLibrary.load(std::memory_order_acquire)) return *def;
        static AnimationLibrary fallback;
        return fallback;
    }

} // namespace Lynn::Core
