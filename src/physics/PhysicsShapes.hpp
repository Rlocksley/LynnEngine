#pragma once

#include "Global.hpp"
#include "StreamingJobPool.hpp"
#include "PhysicsCore.hpp"
#include "PhysicsComponents.hpp"
#include "component/CpuMeshGeometry.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>

namespace Lynn::Physics {

    // Deduplicates immutable JPH::ShapeRefC instances per world (e.g., 1,000 crates share 1 Jolt BoxShape!)
    class PhysicsShapeCache {
    public:
        struct Key {
            Component::ShapeKind kind{Component::ShapeKind::Box};
            int32_t              hx{0}, hy{0}, hz{0};
            int32_t              ox{0}, oy{0}, oz{0};
            int32_t              rx{0}, ry{0}, rz{0}, rw{10000};
            int32_t              cx{0}, cy{0}, cz{0};
            flecs::entity_t      meshAsset{0u};
            int32_t              sx{10000}, sy{10000}, sz{10000};
            bool operator==(const Key&) const = default;
        };

        struct KeyHash {
            size_t operator()(const Key& k) const noexcept {
                uint64_t h = 14695981039346656037ull;
                auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
                mix(static_cast<uint64_t>(k.kind));
                mix(static_cast<uint32_t>(k.hx)); mix(static_cast<uint32_t>(k.hy)); mix(static_cast<uint32_t>(k.hz));
                mix(static_cast<uint32_t>(k.ox)); mix(static_cast<uint32_t>(k.oy)); mix(static_cast<uint32_t>(k.oz));
                mix(static_cast<uint32_t>(k.rx)); mix(static_cast<uint32_t>(k.ry)); mix(static_cast<uint32_t>(k.rz)); mix(static_cast<uint32_t>(k.rw));
                mix(static_cast<uint32_t>(k.cx)); mix(static_cast<uint32_t>(k.cy)); mix(static_cast<uint32_t>(k.cz));
                mix(static_cast<uint64_t>(k.meshAsset));
                mix(static_cast<uint32_t>(k.sx)); mix(static_cast<uint32_t>(k.sy)); mix(static_cast<uint32_t>(k.sz));
                return static_cast<size_t>(h);
            }
        };

        static int32_t quantize(float v) noexcept { return static_cast<int32_t>(std::lround(v * 10000.0f)); }

        static Key makeKey(Component::ShapeKind kind,
                           const glm::vec3& halfExtents,
                           const glm::vec3& localOffset,
                           const glm::quat& localRotation,
                           const glm::vec3& comOffset,
                           flecs::entity_t meshAsset = 0u,
                           const glm::vec3& meshScale = glm::vec3(1.0f)) {
            glm::quat q = glm::normalize(localRotation);
            if (q.w < 0.0f) q = -q;
            return Key{
                kind,
                quantize(halfExtents.x), quantize(halfExtents.y), quantize(halfExtents.z),
                quantize(localOffset.x), quantize(localOffset.y), quantize(localOffset.z),
                quantize(q.x), quantize(q.y), quantize(q.z), quantize(q.w),
                quantize(comOffset.x), quantize(comOffset.y), quantize(comOffset.z),
                meshAsset,
                quantize(meshScale.x), quantize(meshScale.y), quantize(meshScale.z)
            };
        }

        ::JPH::ShapeRefC find(const Key& k) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = cache_.find(k);
            if (it != cache_.end()) {
                ++hits_;
                return it->second;
            }
            ++misses_;
            return nullptr;
        }

        void insert(const Key& k, ::JPH::ShapeRefC shape) {
            if (!shape) return;
            std::lock_guard<std::mutex> lock(mutex_);
            cache_[k] = std::move(shape);
        }

        void clear() {
            std::lock_guard<std::mutex> lock(mutex_);
            cache_.clear();
            hits_ = 0u;
            misses_ = 0u;
        }

        size_t   entryCount() const { std::lock_guard<std::mutex> l(mutex_); return cache_.size(); }
        uint64_t hits() const       { std::lock_guard<std::mutex> l(mutex_); return hits_; }
        uint64_t misses() const     { std::lock_guard<std::mutex> l(mutex_); return misses_; }

    private:
        mutable std::mutex                             mutex_;
        std::unordered_map<Key, ::JPH::ShapeRefC, KeyHash> cache_;
        uint64_t                                       hits_{0u};
        uint64_t                                       misses_{0u};
    };

    // ---- Shape Builders (Thread-Safe: callable on ECS thread OR Async StreamingJobPool!) ----
    namespace ShapeDetail {

        inline ::JPH::ShapeRefC wrapDecorators(::JPH::ShapeRefC base,
                                               const glm::vec3& localOffset,
                                               const glm::quat& localRotation,
                                               const glm::vec3& comOffset) {
            if (!base) return nullptr;
            ::JPH::ShapeRefC result = std::move(base);
            const bool hasOffset = glm::dot(localOffset, localOffset) > 1e-8f;
            const glm::quat q = glm::normalize(localRotation);
            const bool hasRot = (1.0f - std::abs(q.w)) > 1e-6f;
            if (hasOffset || hasRot) {
                auto r = ::JPH::RotatedTranslatedShapeSettings(
                    toJoltVec3(localOffset), toJoltQuat(q), result.GetPtr()).Create();
                if (!r.HasError()) result = r.Get();
            }
            if (glm::dot(comOffset, comOffset) > 1e-8f) {
                auto r = ::JPH::OffsetCenterOfMassShapeSettings(
                    toJoltVec3(comOffset), result.GetPtr()).Create();
                if (!r.HasError()) result = r.Get();
            }
            return result;
        }

        inline ::JPH::ShapeRefC buildPrimitiveOrHull(
            Component::ShapeKind kind,
            const glm::vec3& halfExtents,
            const Component::CpuMeshGeometry* cpuGeo,
            const glm::vec3& meshScale,
            const std::vector<glm::vec3>& convexPoints) {
            switch (kind) {
                case Component::ShapeKind::Box: {
                    const glm::vec3 he = glm::max(halfExtents, glm::vec3(0.01f));
                    const float cr = std::min({0.05f, he.x * 0.25f, he.y * 0.25f, he.z * 0.25f});
                    auto r = ::JPH::BoxShapeSettings(toJoltVec3(he), cr).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::Sphere: {
                    auto r = ::JPH::SphereShapeSettings(std::max(halfExtents.x, 0.01f)).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::Capsule: {
                    auto r = ::JPH::CapsuleShapeSettings(
                        std::max(halfExtents.y, 0.01f),
                        std::max(halfExtents.x, 0.01f)).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::Cylinder: {
                    const float rad = std::max(halfExtents.x, 0.01f);
                    const float hh  = std::max(halfExtents.y, 0.01f);
                    const float cr  = std::min({0.05f, rad * 0.25f, hh * 0.25f});
                    auto r = ::JPH::CylinderShapeSettings(hh, rad, cr).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::ConvexHull: {
                    ::JPH::Array<::JPH::Vec3> pts;
                    if (!convexPoints.empty()) {
                        pts.reserve(convexPoints.size());
                        for (const auto& p : convexPoints) pts.push_back(toJoltVec3(p * meshScale));
                    } else if (cpuGeo && !cpuGeo->positions.empty()) {
                        pts.reserve(cpuGeo->positions.size());
                        for (const auto& p : cpuGeo->positions) pts.push_back(toJoltVec3(p * meshScale));
                    }
                    if (pts.size() < 4u) return nullptr;
                    auto r = ::JPH::ConvexHullShapeSettings(pts).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::TriangleMesh: {
                    if (!cpuGeo || cpuGeo->positions.empty() || cpuGeo->indices.size() < 3u) return nullptr;
                    ::JPH::VertexList verts;
                    verts.reserve(cpuGeo->positions.size());
                    for (const auto& p : cpuGeo->positions) {
                        const glm::vec3 sp = p * meshScale;
                        verts.push_back(::JPH::Float3(sp.x, sp.y, sp.z));
                    }
                    ::JPH::IndexedTriangleList tris;
                    tris.reserve(cpuGeo->indices.size() / 3u);
                    // LynnEngine is native Right-Handed Y-Up CCW (matches Jolt CCW natively!)
                    for (size_t i = 0; i + 2u < cpuGeo->indices.size(); i += 3u) {
                        tris.push_back(::JPH::IndexedTriangle(
                            cpuGeo->indices[i + 0u],
                            cpuGeo->indices[i + 1u],
                            cpuGeo->indices[i + 2u]));
                    }
                    auto r = ::JPH::MeshShapeSettings(verts, tris).Create();
                    return r.HasError() ? nullptr : r.Get();
                }
                case Component::ShapeKind::Compound:
                default:
                    return nullptr;
            }
        }

        inline ::JPH::ShapeRefC buildHeightFieldShape(const Component::TerrainChunk& chunk) {
            if (!chunk.isValidForJolt()) return nullptr;
            ::JPH::PhysicsMaterialList matList;
            const bool hasMats = !chunk.materials.empty() &&
                chunk.materialIndices.size() == static_cast<size_t>(chunk.sampleCount - 1u) * (chunk.sampleCount - 1u);
            if (hasMats) {
                matList.reserve(chunk.materials.size());
                for (const auto& m : chunk.materials) {
                    matList.push_back(new TerrainPhysicsMaterial(m.name, m.surfaceId, m.friction, m.restitution));
                }
            }

            ::JPH::HeightFieldShapeSettings settings(
                chunk.heights.data(),
                toJoltVec3(chunk.origin),
                ::JPH::Vec3(chunk.cellSize, chunk.heightScale, chunk.cellSize),
                chunk.sampleCount,
                hasMats ? chunk.materialIndices.data() : nullptr,
                matList);
            settings.mBlockSize                   = chunk.blockSize;
            settings.mBitsPerSample               = chunk.bitsPerSample;
            settings.mActiveEdgeCosThresholdAngle = chunk.activeEdgeCosThresholdAngle;
            auto res = settings.Create();
            return res.HasError() ? nullptr : res.Get();
        }

    } // namespace ShapeDetail

    inline ::JPH::ShapeRefC buildShapeCached(
        const flecs::world& world,
        PhysicsShapeCache& cache,
        Component::ShapeKind kind,
        const glm::vec3& halfExtents,
        const glm::vec3& localOffset,
        const glm::quat& localRotation,
        const glm::vec3& comOffset,
        flecs::entity_t meshAsset,
        const glm::vec3& meshScale,
        const std::vector<glm::vec3>& convexPoints,
        const std::vector<Component::PhysicsSubShape>& subShapes) {
        const bool cacheable = (kind != Component::ShapeKind::Compound) &&
                               (kind != Component::ShapeKind::ConvexHull || convexPoints.empty());
        PhysicsShapeCache::Key key{};
        if (cacheable) {
            key = PhysicsShapeCache::makeKey(kind, halfExtents, localOffset, localRotation, comOffset, meshAsset, meshScale);
            if (auto found = cache.find(key)) return found;
        }

        ::JPH::ShapeRefC base;
        if (kind == Component::ShapeKind::Compound) {
            if (subShapes.empty()) return nullptr;
            ::JPH::StaticCompoundShapeSettings compound;
            for (const auto& sub : subShapes) {
                const Component::CpuMeshGeometry* subGeo = nullptr;
                if (sub.meshAsset != 0u && world.is_alive(sub.meshAsset)) {
                    subGeo = flecs::entity(world, sub.meshAsset).try_get<Component::CpuMeshGeometry>();
                }
                ::JPH::ShapeRefC child = ShapeDetail::buildPrimitiveOrHull(
                    sub.shape, sub.halfExtents, subGeo, sub.meshScale, sub.convexPoints);
                if (child) {
                    compound.AddShape(toJoltVec3(sub.localOffset), toJoltQuat(sub.localRotation), child.GetPtr());
                }
            }
            auto r = compound.Create();
            base = r.HasError() ? nullptr : r.Get();
        } else {
            const Component::CpuMeshGeometry* cpuGeo = nullptr;
            if (meshAsset != 0u && world.is_alive(meshAsset)) {
                cpuGeo = flecs::entity(world, meshAsset).try_get<Component::CpuMeshGeometry>();
            }
            base = ShapeDetail::buildPrimitiveOrHull(kind, halfExtents, cpuGeo, meshScale, convexPoints);
        }

        ::JPH::ShapeRefC wrapped = ShapeDetail::wrapDecorators(std::move(base), localOffset, localRotation, comOffset);
        if (cacheable && wrapped) {
            cache.insert(key, wrapped);
        }
        return wrapped;
    }

    // ---- AAA Async Off-Thread Shape Baker (Runs Heavy MeshShape/HeightField/ConvexHull on StreamingJobPool!) ----
    class AsyncShapeBaker {
    public:
        struct ReadyShape {
            flecs::entity_t  entity{0u};
            ::JPH::ShapeRefC shape{};
            bool             isTerrain{false};
        };

        void submitMeshShapeAsync(
            flecs::entity_t entity,
            Component::ShapeKind kind,
            Component::CpuMeshGeometry cpuGeoCopy,
            glm::vec3 meshScale,
            glm::vec3 localOffset,
            glm::quat localRotation,
            glm::vec3 comOffset,
            Core::JobPriority priority = Core::JobPriority::Normal) {
            Core::GetStreamingJobPool().enqueue(priority,
                [this, entity, kind, geo = std::move(cpuGeoCopy), meshScale, localOffset, localRotation, comOffset]() {
                    ::JPH::ShapeRefC base = ShapeDetail::buildPrimitiveOrHull(
                        kind, glm::vec3(0.5f), &geo, meshScale, {});
                    ::JPH::ShapeRefC wrapped = ShapeDetail::wrapDecorators(
                        std::move(base), localOffset, localRotation, comOffset);
                    std::lock_guard<std::mutex> lock(mutex_);
                    completed_.push_back({entity, std::move(wrapped), false});
                    totalBaked_.fetch_add(1u, std::memory_order_relaxed);
                });
        }

        void submitHeightFieldAsync(
            flecs::entity_t entity,
            Component::TerrainChunk chunkCopy,
            Core::JobPriority priority = Core::JobPriority::High) {
            Core::GetStreamingJobPool().enqueue(priority,
                [this, entity, chunk = std::move(chunkCopy)]() {
                    ::JPH::ShapeRefC shape = ShapeDetail::buildHeightFieldShape(chunk);
                    std::lock_guard<std::mutex> lock(mutex_);
                    completed_.push_back({entity, std::move(shape), true});
                    totalBaked_.fetch_add(1u, std::memory_order_relaxed);
                });
        }

        void drainCompleted(std::vector<ReadyShape>& out) {
            out.clear();
            std::lock_guard<std::mutex> lock(mutex_);
            out.swap(completed_);
        }

        uint64_t totalBaked() const { return totalBaked_.load(std::memory_order_acquire); }

    private:
        std::mutex              mutex_;
        std::vector<ReadyShape> completed_;
        std::atomic<uint64_t>   totalBaked_{0u};
    };

    // World-scoped shape cache & async baker singleton
    struct PhysicsShapeSystemRef {
        std::shared_ptr<PhysicsShapeCache> cache{std::make_shared<PhysicsShapeCache>()};
        std::shared_ptr<AsyncShapeBaker>   baker{std::make_shared<AsyncShapeBaker>()};
    };

} // namespace Lynn::Physics
