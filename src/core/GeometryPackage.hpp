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

    // 64-byte naturally aligned GPU geometry descriptor matching shader/lynn_rt_common.glsl
    struct GeometryInfo {
        glm::vec4 boundingSphere{0.0f}; // offset 0
        uint64_t  vertexAddress{0u};    // offset 16
        uint64_t  indexAddress{0u};     // offset 24
        uint64_t  blasAddress{0u};      // offset 32
        uint32_t  vertexCount{0u};      // offset 40
        uint32_t  indexCount{0u};       // offset 44
        uint32_t  flags{0u};            // offset 48
        uint32_t  _pad0{0u};            // offset 52
        uint32_t  _pad1{0u};            // offset 56
        uint32_t  _pad2{0u};            // offset 60
    };

    static_assert(offsetof(GeometryInfo, boundingSphere) == 0);
    static_assert(offsetof(GeometryInfo, vertexAddress)  == 16);
    static_assert(offsetof(GeometryInfo, indexAddress)   == 24);
    static_assert(offsetof(GeometryInfo, blasAddress)    == 32);
    static_assert(sizeof(GeometryInfo) == 64);

    class GeometryPackage {
    public:
        using GeometryEntity = flecs::entity_t;
        using VertexRange = BufferRanges<Vertex::Mesh>::Range;
        using IndexRange  = BufferRanges<uint32_t>::Range;

        GeometryPackage(uint32_t maxVertices, uint32_t maxIndices, uint32_t maxInfos)
            : vertexBuffer_(maxVertices,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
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
            LYNN_ASSERT(!vertices.empty() && !indices.empty() && (indices.size() % 3 == 0),
                "GeometryPackage", "addGeometry", "Invalid vertex/index counts.");

            const VertexRange vRange = vertexBuffer_.allocate(static_cast<uint32_t>(vertices.size()));
            const IndexRange  iRange = indexBuffer_.allocate(static_cast<uint32_t>(indices.size()));
            const GeometryInfoId infoId = infoBuffer_.allocate();

            GeometryInfo info{};
            info.vertexAddress = vertexBuffer_.address + static_cast<uint64_t>(vRange.offset) * sizeof(Vertex::Mesh);
            info.indexAddress  = indexBuffer_.address  + static_cast<uint64_t>(iRange.offset) * sizeof(uint32_t);
            info.blasAddress   = 0u;
            info.vertexCount   = vRange.size;
            info.indexCount    = iRange.size;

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
            allocs_[infoId] = {vRange, iRange, true};

            pendingCopies_.push_back({infoId, vRange, iRange, std::move(vertices), std::move(indices)});
            markInfoDirty(infoId);
            entityToInfoId_.emplace(entity, infoId);
            return infoId;
        }

        void setBlasAddress(GeometryInfoId infoId, uint64_t blasAddress) {
            LYNN_ASSERT(infoId < infos_.size(), "GeometryPackage", "setBlasAddress", "infoId out of range.");
            infos_[infoId].blasAddress = blasAddress;
            markInfoDirty(infoId);
        }

        bool isAlive(GeometryInfoId infoId) const {
            return infoId < allocs_.size() && allocs_[infoId].alive;
        }

        // Returns GeometryInfoId removed (or INVALID_INDEX if absent).
        // Ranges are freed via DeferredDeletionQueue so in-flight RT/BLAS commands never alias freed memory.
        GeometryInfoId removeGeometry(GeometryEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            const auto it = entityToInfoId_.find(entity);
            if (it == entityToInfoId_.end()) return INVALID_INDEX;
            const GeometryInfoId infoId = it->second;
            entityToInfoId_.erase(it);

            std::erase_if(pendingCopies_, [infoId](const GeometryCopy& c) { return c.infoId == infoId; });

            if (infoId < allocs_.size() && allocs_[infoId].alive) {
                const VertexRange vr = allocs_[infoId].vRange;
                const IndexRange  ir = allocs_[infoId].iRange;
                allocs_[infoId].alive = false;
                infos_[infoId].blasAddress = 0u;
                markInfoDirty(infoId);
                deletionQueue.enqueue(frameIndex, [this, vr, ir, infoId]() {
                    vertexBuffer_.free(vr);
                    indexBuffer_.free(ir);
                    infoBuffer_.free(infoId);
                });
            }
            return infoId;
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
        struct GeometryAlloc {
            VertexRange vRange{};
            IndexRange  iRange{};
            bool alive{false};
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
    };

} // namespace Lynn::Core
