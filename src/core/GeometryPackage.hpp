#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Vertex.hpp"
#include "DirtyTracker.hpp"
#include "DeferredDeletionQueue.hpp"
#include "flecs.h"

namespace Lynn::Core {

    using GeometryInfoId = uint32_t;

    // 96-byte naturally aligned GPU geometry descriptor matching shader/lynn_rt_common.glsl
    // Carries asset-level LOD0..LOD3 chain links & screen-space projected diameter thresholds!
    struct GeometryInfo {
        glm::vec4 boundingSphere{0.0f};                    // offset  0 (16 B): xyz=local center, w=local radius
        uint64_t  vertexAddress{0u};                       // offset 16 ( 8 B)
        uint64_t  indexAddress{0u};                        // offset 24 ( 8 B)
        uint64_t  blasAddress{0u};                         // offset 32 ( 8 B)
        uint32_t  vertexCount{0u};                         // offset 40 ( 4 B)
        uint32_t  indexCount{0u};                          // offset 44 ( 4 B)
        uint32_t  flags{0u};                               // offset 48 ( 4 B)
        uint32_t  lodCount{1u};                            // offset 52 ( 4 B): 1..4
        uint32_t  lodGeometryIds[MAX_GEOMETRY_LODS]{       // offset 56 (16 B): [0]=self, [1..3]=child LOD infoIds
            INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX
        };
        glm::vec4 lodThresholds{0.18f, 0.08f, 0.03f, 0.0f}; // offset 72 (16 B): x=0->1, y=1->2, z=2->3, w=cull
        uint32_t  lodLevel{0u};                            // offset 88 ( 4 B): 0..3 (tier index for heatmap)
        uint32_t  _pad0{0u};                               // offset 92 ( 4 B)
    };

    static_assert(offsetof(GeometryInfo, boundingSphere) == 0);
    static_assert(offsetof(GeometryInfo, vertexAddress)  == 16);
    static_assert(offsetof(GeometryInfo, indexAddress)   == 24);
    static_assert(offsetof(GeometryInfo, blasAddress)    == 32);
    static_assert(offsetof(GeometryInfo, lodCount)       == 52);
    static_assert(offsetof(GeometryInfo, lodGeometryIds) == 56);
    static_assert(offsetof(GeometryInfo, lodThresholds)  == 72);
    static_assert(offsetof(GeometryInfo, lodLevel)       == 88);
    static_assert(sizeof(GeometryInfo) == 96);

    class GeometryPackage {
    public:
        using GeometryEntity = flecs::entity_t;
        using VertexRange = BufferRanges<Vertex::Mesh>::Range;
        using IndexRange  = BufferRanges<uint32_t>::Range;

        GeometryPackage(uint32_t maxVertices, uint32_t maxIndices, uint32_t maxInfos)
            : vertexBuffer_(maxVertices,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR),
              indexBuffer_(maxIndices,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR),
              infoBuffer_(maxInfos,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT) {}

        GeometryInfoId addGeometry(
            GeometryEntity entity,
            std::vector<Vertex::Mesh> vertices,
            std::vector<uint32_t> indices) {
            LYNN_ASSERT(entityToInfoId_.find(entity) == entityToInfoId_.end(),
                "GeometryPackage", "addGeometry", "Geometry entity already registered.");
            const GeometryInfoId id = allocateSingleGeometry(std::move(vertices), std::move(indices), 0u);
            infos_[id].lodCount = 1u;
            infos_[id].lodGeometryIds[0] = id;
            infos_[id].lodThresholds = {0.18f, 0.08f, 0.03f, 0.0f}; // single-LOD: never auto-culled unless entity overrides
            markInfoDirty(id);
            entityToInfoId_.emplace(entity, id);
            return id;
        }

        // Registers 1..4 LOD tiers atomically under one GeometryEntity!
        // Returns all allocated GeometryInfoIds (index 0 = canonical LOD0 entity ID).
        std::vector<GeometryInfoId> addGeometryLodChain(
            GeometryEntity entity,
            std::vector<std::pair<std::vector<Vertex::Mesh>, std::vector<uint32_t>>> lodLevels,
            const glm::vec4& screenThresholds) {
            LYNN_ASSERT(entityToInfoId_.find(entity) == entityToInfoId_.end(),
                "GeometryPackage", "addGeometryLodChain", "Geometry entity already registered.");
            LYNN_ASSERT(!lodLevels.empty(),
                "GeometryPackage", "addGeometryLodChain", "At least 1 LOD level is required.");

            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(lodLevels.size()), MAX_GEOMETRY_LODS);
            std::vector<GeometryInfoId> ids;
            ids.reserve(count);

            for (uint32_t lvl = 0u; lvl < count; ++lvl) {
                ids.push_back(allocateSingleGeometry(
                    std::move(lodLevels[lvl].first),
                    std::move(lodLevels[lvl].second),
                    lvl));
            }

            const GeometryInfoId baseId = ids[0];
            infos_[baseId].lodCount = count;
            infos_[baseId].lodThresholds = screenThresholds;
            for (uint32_t lvl = 0u; lvl < MAX_GEOMETRY_LODS; ++lvl) {
                infos_[baseId].lodGeometryIds[lvl] = (lvl < count) ? ids[lvl] : INVALID_INDEX;
            }
            markInfoDirty(baseId);

            // Track child LODs on LOD0 alloc record for atomic zero-leak cleanup!
            for (uint32_t lvl = 1u; lvl < count; ++lvl) {
                allocs_[baseId].childLodIds.push_back(ids[lvl]);
            }
            if (count > 1u || screenThresholds.w > 0.0f) {
                ++activeLodChainCount_;
            }

            entityToInfoId_.emplace(entity, baseId);
            return ids;
        }

        void setBlasAddress(GeometryInfoId infoId, uint64_t blasAddress) {
            LYNN_ASSERT(infoId < infos_.size(), "GeometryPackage", "setBlasAddress", "infoId out of range.");
            infos_[infoId].blasAddress = blasAddress;
            markInfoDirty(infoId);
        }

        bool isAlive(GeometryInfoId infoId) const {
            return infoId < allocs_.size() && allocs_[infoId].alive;
        }

        bool hasAnyLodChains() const { return activeLodChainCount_ > 0u; }

        // Frees LOD0 and ALL child LOD1..LOD3 ranges atomically via DeferredDeletionQueue.
        // Returns every GeometryInfoId removed so AccelerationStructurePackage destroys every BLAS!
        std::vector<GeometryInfoId> removeGeometryAllLods(
            GeometryEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            std::vector<GeometryInfoId> removed;
            const auto it = entityToInfoId_.find(entity);
            if (it == entityToInfoId_.end()) return removed;
            const GeometryInfoId baseId = it->second;
            entityToInfoId_.erase(it);

            if (baseId < allocs_.size() && allocs_[baseId].alive) {
                if ((infos_[baseId].lodCount > 1u || infos_[baseId].lodThresholds.w > 0.0f) &&
                    activeLodChainCount_ > 0u) {
                    --activeLodChainCount_;
                }
                std::vector<GeometryInfoId> allIds;
                allIds.push_back(baseId);
                for (GeometryInfoId cid : allocs_[baseId].childLodIds) {
                    allIds.push_back(cid);
                }
                allocs_[baseId].childLodIds.clear();

                for (GeometryInfoId id : allIds) {
                    if (id >= allocs_.size() || !allocs_[id].alive) continue;
                    std::erase_if(pendingCopies_, [id](const GeometryCopy& c) { return c.infoId == id; });
                    const VertexRange vr = allocs_[id].vRange;
                    const IndexRange  ir = allocs_[id].iRange;
                    allocs_[id].alive = false;
                    infos_[id].blasAddress = 0u;
                    infos_[id].lodCount = 0u;
                    markInfoDirty(id);
                    deletionQueue.enqueue(frameIndex, [this, vr, ir, id]() {
                        vertexBuffer_.free(vr);
                        indexBuffer_.free(ir);
                        infoBuffer_.free(id);
                    });
                    removed.push_back(id);
                }
            }
            return removed;
        }

        // Backward-compatible wrapper returning base GeometryInfoId
        GeometryInfoId removeGeometry(GeometryEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            const auto removed = removeGeometryAllLods(entity, frameIndex, deletionQueue);
            return removed.empty() ? INVALID_INDEX : removed.front();
        }

        void copy(uint32_t frameIndex, const Command& cmd) {
            frameStaging_[frameIndex].reset();

            std::vector<GeometryInfoId> frameDirtyIds;
            dirtyInfos_.collect([&](GeometryInfoId id) {
                frameDirtyIds.push_back(id);
            });

            if (pendingCopies_.empty() && frameDirtyIds.empty()) return;

            uint32_t totalVerts = 0u, totalIdxs = 0u;
            for (const auto& c : pendingCopies_) {
                totalVerts += c.vRange.size;
                totalIdxs  += c.iRange.size;
            }

            frameStaging_[frameIndex].emplace(
                totalVerts, totalIdxs, static_cast<uint32_t>(frameDirtyIds.size()));
            StagingBatch& st = *frameStaging_[frameIndex];

            uint32_t vOff = 0u, iOff = 0u;
            for (const auto& c : pendingCopies_) {
                std::memcpy(st.vertexStaging.pMemory + vOff, c.vertices.data(), sizeof(Vertex::Mesh) * c.vertices.size());
                std::memcpy(st.indexStaging.pMemory + iOff,  c.indices.data(),  sizeof(uint32_t) * c.indices.size());
                st.vertexStaging.recordCopyTo(vertexBuffer_, c.vRange.size, cmd, vOff, c.vRange.offset);
                st.indexStaging.recordCopyTo(indexBuffer_,   c.iRange.size, cmd, iOff, c.iRange.offset);
                vOff += c.vRange.size;
                iOff += c.iRange.size;
            }

            for (uint32_t i = 0; i < static_cast<uint32_t>(frameDirtyIds.size()); ++i) {
                const GeometryInfoId id = frameDirtyIds[i];
                st.infoStaging.pMemory[i] = infos_[id];
                infoBuffer_.recordCopyFrom(frameIndex, st.infoStaging, i, id, 1u, cmd);
            }

            pendingCopies_.clear();
        }

        // Allocates a lightweight GeometryInfo slot pointing to an external vertex BDA (e.g., per-frame deformed output slice)
        // while reusing the base geometry's immutable index buffer and bounding sphere (zero vertex/index allocation!).
        GeometryInfoId addExternalGeometryView(
            const GeometryInfo& templateInfo,
            uint64_t vertexAddress,
            uint32_t extraFlags = GEO_FLAG_DEFORMABLE) {
            const GeometryInfoId infoId = infoBuffer_.allocate();
            GeometryInfo info = templateInfo;
            info.vertexAddress = vertexAddress;
            info.blasAddress   = 0u;
            info.flags        |= extraFlags;
            info.lodCount      = 1u;
            info.lodGeometryIds[0] = infoId;
            for (uint32_t lvl = 1u; lvl < MAX_GEOMETRY_LODS; ++lvl) {
                info.lodGeometryIds[lvl] = INVALID_INDEX;
            }
            if (infoId >= infos_.size()) {
                infos_.resize(static_cast<size_t>(infoId) + 1);
                allocs_.resize(static_cast<size_t>(infoId) + 1);
            }
            infos_[infoId] = info;
            allocs_[infoId] = GeometryAlloc{{0u, 0u}, {0u, 0u}, true, {}};
            markInfoDirty(infoId);
            return infoId;
        }

        // Creates a lightweight forked LOD chain of GeometryInfo views for a unique per-instance deformer.
        // Shares immutable rest vertices, indices, and thresholds; caller binds per-frame deformed BLAS redirects!
        std::vector<GeometryInfoId> addForkedLodChainView(const std::vector<GeometryInfoId>& sourceLodIds) {
            LYNN_ASSERT(!sourceLodIds.empty(), "GeometryPackage", "addForkedLodChainView", "Empty source LOD list.");
            const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(sourceLodIds.size()), MAX_GEOMETRY_LODS);
            std::vector<GeometryInfoId> forked;
            forked.reserve(count);

            for (uint32_t lvl = 0u; lvl < count; ++lvl) {
                const GeometryInfo& src = getGeometryInfo(sourceLodIds[lvl]);
                const GeometryInfoId id = infoBuffer_.allocate();
                GeometryInfo info = src;
                info.flags |= GEO_FLAG_DEFORMABLE;
                info.lodLevel = lvl;
                if (id >= infos_.size()) {
                    infos_.resize(static_cast<size_t>(id) + 1);
                    allocs_.resize(static_cast<size_t>(id) + 1);
                }
                infos_[id] = info;
                allocs_[id] = GeometryAlloc{allocs_[sourceLodIds[lvl]].vRange, allocs_[sourceLodIds[lvl]].iRange, true, {}};
                markInfoDirty(id);
                forked.push_back(id);
            }

            const GeometryInfoId baseId = forked[0];
            infos_[baseId].lodCount = count;
            for (uint32_t lvl = 0u; lvl < MAX_GEOMETRY_LODS; ++lvl) {
                infos_[baseId].lodGeometryIds[lvl] = (lvl < count) ? forked[lvl] : INVALID_INDEX;
            }
            markInfoDirty(baseId);
            if (count > 1u || infos_[baseId].lodThresholds.w > 0.0f) {
                ++activeLodChainCount_;
            }
            return forked;
        }

        // Frees an external/forked GeometryInfo slot ONLY (never frees shared rest vertex/index buffers!).
        void removeExternalGeometryView(
            GeometryInfoId infoId,
            uint32_t frameIndex,
            DeferredDeletionQueue& deletionQueue,
            bool decrementLodChainCount = false) {
            if (infoId == INVALID_INDEX || infoId >= allocs_.size() || !allocs_[infoId].alive) return;
            if (decrementLodChainCount && activeLodChainCount_ > 0u &&
                (infos_[infoId].lodCount > 1u || infos_[infoId].lodThresholds.w > 0.0f)) {
                --activeLodChainCount_;
            }
            allocs_[infoId].alive = false;
            infos_[infoId].blasAddress = 0u;
            infos_[infoId].lodCount = 0u;
            markInfoDirty(infoId);
            deletionQueue.enqueue(frameIndex, [this, infoId]() {
                infoBuffer_.free(infoId);
            });
        }

        bool hasGeometry(GeometryEntity entity) const {
            return entityToInfoId_.find(entity) != entityToInfoId_.end();
        }

        std::vector<GeometryInfoId> getAllLodGeometryIds(GeometryInfoId baseId) const {
            std::vector<GeometryInfoId> out;
            if (baseId == INVALID_INDEX || baseId >= infos_.size() || !allocs_[baseId].alive) return out;
            const GeometryInfo& base = infos_[baseId];
            const uint32_t count = std::clamp(base.lodCount, 1u, MAX_GEOMETRY_LODS);
            out.reserve(count);
            for (uint32_t i = 0u; i < count; ++i) {
                const GeometryInfoId id = base.lodGeometryIds[i];
                if (id != INVALID_INDEX && id < allocs_.size() && allocs_[id].alive) {
                    out.push_back(id);
                }
            }
            if (out.empty()) out.push_back(baseId);
            return out;
        }

        VertexRange getVertexRange(GeometryInfoId infoId) const {
            LYNN_ASSERT(infoId < allocs_.size(), "GeometryPackage", "getVertexRange", "infoId out of range.");
            return allocs_[infoId].vRange;
        }

        const BufferRanges<Vertex::Mesh>& getVertexBuffer() const { return vertexBuffer_; }
        uint32_t getMaxInfos() const { return infoBuffer_.capacity(); }

        GeometryInfoId getGeometryInfoId(GeometryEntity entity) const {
            const auto it = entityToInfoId_.find(entity);
            LYNN_ASSERT(it != entityToInfoId_.end(), "GeometryPackage", "getGeometryInfoId",
                "Unknown GeometryEntity: " + std::to_string(entity));
            return it->second;
        }

        const GeometryInfo& getGeometryInfo(GeometryInfoId id) const {
            LYNN_ASSERT(id < infos_.size(), "GeometryPackage", "getGeometryInfo", "infoId out of range.");
            return infos_[id];
        }

        const BufferGpuIndexed<GeometryInfo>& getGeometryInfoBuffer() const { return infoBuffer_; }

    private:
        GeometryInfoId allocateSingleGeometry(
            std::vector<Vertex::Mesh> vertices,
            std::vector<uint32_t> indices,
            uint32_t lodLevel) {
            LYNN_ASSERT(!vertices.empty() && !indices.empty() && (indices.size() % 3 == 0),
                "GeometryPackage", "allocateSingleGeometry", "Invalid vertex/index counts.");

            const VertexRange vRange = vertexBuffer_.allocate(static_cast<uint32_t>(vertices.size()));
            const IndexRange  iRange = indexBuffer_.allocate(static_cast<uint32_t>(indices.size()));
            const GeometryInfoId infoId = infoBuffer_.allocate();

            GeometryInfo info{};
            info.vertexAddress = vertexBuffer_.address + static_cast<uint64_t>(vRange.offset) * sizeof(Vertex::Mesh);
            info.indexAddress  = indexBuffer_.address  + static_cast<uint64_t>(iRange.offset) * sizeof(uint32_t);
            info.blasAddress   = 0u;
            info.vertexCount   = vRange.size;
            info.indexCount    = iRange.size;
            info.lodCount      = 1u;
            info.lodGeometryIds[0] = infoId;
            info.lodLevel      = lodLevel;

            glm::vec3 minP = vertices.front().position;
            glm::vec3 maxP = minP;
            for (const auto& v : vertices) {
                minP = glm::min(minP, v.position);
                maxP = glm::max(maxP, v.position);
            }
            const glm::vec3 center = 0.5f * (minP + maxP);
            float radius = 0.0f;
            for (const auto& v : vertices) {
                radius = std::max(radius, glm::distance(v.position, center));
            }
            info.boundingSphere = glm::vec4(center, radius);

            if (infoId >= infos_.size()) {
                infos_.resize(static_cast<size_t>(infoId) + 1);
                allocs_.resize(static_cast<size_t>(infoId) + 1);
            }
            infos_[infoId] = info;
            allocs_[infoId] = {vRange, iRange, true, {}};

            pendingCopies_.push_back({infoId, vRange, iRange, std::move(vertices), std::move(indices)});
            markInfoDirty(infoId);
            return infoId;
        }

        struct GeometryAlloc {
            VertexRange vRange{};
            IndexRange  iRange{};
            bool alive{false};
            std::vector<GeometryInfoId> childLodIds;
        };

        struct GeometryCopy {
            GeometryInfoId infoId{0u};
            VertexRange vRange{};
            IndexRange  iRange{};
            std::vector<Vertex::Mesh> vertices;
            std::vector<uint32_t> indices;
        };

        struct StagingBatch {
            BufferInterface<Vertex::Mesh> vertexStaging;
            BufferInterface<uint32_t> indexStaging;
            BufferInterface<GeometryInfo> infoStaging;

            StagingBatch(uint32_t vCount, uint32_t iCount, uint32_t infoCount)
                : vertexStaging(std::max(1u, vCount), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  indexStaging(std::max(1u, iCount), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  infoStaging(std::max(1u, infoCount), VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {}
        };

        void markInfoDirty(GeometryInfoId id) {
            dirtyInfos_.mark(id);
        }

        BufferRanges<Vertex::Mesh> vertexBuffer_;
        BufferRanges<uint32_t> indexBuffer_;
        BufferGpuIndexed<GeometryInfo> infoBuffer_;

        std::unordered_map<GeometryEntity, GeometryInfoId> entityToInfoId_;
        std::vector<GeometryInfo> infos_;
        std::vector<GeometryAlloc> allocs_;
        std::vector<GeometryCopy> pendingCopies_;
        DirtyTracker<GeometryInfoId> dirtyInfos_{MAX_FRAMES_IN_FLIGHT};
        std::array<std::optional<StagingBatch>, MAX_FRAMES_IN_FLIGHT> frameStaging_;
        uint32_t activeLodChainCount_{0u};
    };

} // namespace Lynn::Core
