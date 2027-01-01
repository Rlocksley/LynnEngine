#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Vertex.hpp"
#include "ClusterDagBuilder.hpp"
#include "DirtyTracker.hpp"
#include "DeferredDeletionQueue.hpp"
#include "flecs.h"

namespace Lynn::Core {

    using GeometryInfoId = uint32_t;
    using ClusterNodeId  = uint32_t;

    // 80-byte naturally aligned GPU Cluster-DAG node matching shader/lynn_rt_common.glsl & compute cut shaders
    struct ClusterDagNodeGpu {
        glm::vec4 ownGroupSphere{0.0f};       // offset  0 (16 B): xyz=center, w=radius
        glm::vec4 parentGroupSphere{0.0f};    // offset 16 (16 B): xyz=center, w=radius
        float     ownGroupError{0.0f};        // offset 32 ( 4 B): 0.0 for leaf clusters
        float     parentGroupError{1e30f};    // offset 36 ( 4 B): 1e30f for root clusters
        uint64_t  vertexAddress{0u};          // offset 40 ( 8 B): BDA -> local Vertex::Mesh[] or Vertex::Skeleton[]
        uint64_t  indexAddress{0u};           // offset 48 ( 8 B): BDA -> local uint8_t[] micro-indices
        uint64_t  sourceVertMapAddress{0u};   // offset 56 ( 8 B): BDA -> uint32_t[] source vertex map (DeformPackage)
        uint32_t  vertexCount{0u};            // offset 64 ( 4 B): 1..64
        uint32_t  triangleCount{0u};          // offset 68 ( 4 B): 1..64
        uint32_t  lodLevel{0u};               // offset 72 ( 4 B): 0..7
        uint32_t  flags{0u};                  // offset 76 ( 4 B): GEO_FLAG_*
    };
    static_assert(offsetof(ClusterDagNodeGpu, ownGroupSphere)       == 0);
    static_assert(offsetof(ClusterDagNodeGpu, parentGroupSphere)    == 16);
    static_assert(offsetof(ClusterDagNodeGpu, ownGroupError)        == 32);
    static_assert(offsetof(ClusterDagNodeGpu, parentGroupError)     == 36);
    static_assert(offsetof(ClusterDagNodeGpu, vertexAddress)        == 40);
    static_assert(offsetof(ClusterDagNodeGpu, indexAddress)         == 48);
    static_assert(offsetof(ClusterDagNodeGpu, sourceVertMapAddress) == 56);
    static_assert(offsetof(ClusterDagNodeGpu, vertexCount)          == 64);
    static_assert(offsetof(ClusterDagNodeGpu, triangleCount)        == 68);
    static_assert(offsetof(ClusterDagNodeGpu, lodLevel)             == 72);
    static_assert(offsetof(ClusterDagNodeGpu, flags)                == 76);
    static_assert(sizeof(ClusterDagNodeGpu) == 80);

    // 64-byte naturally aligned GPU geometry descriptor matching shader/lynn_rt_common.glsl
    struct GeometryInfo {
        glm::vec4 boundingSphere{0.0f};      // offset  0 (16 B): xyz=local center, w=local radius
        uint32_t  clusterOffset{0u};         // offset 16 ( 4 B): first ClusterDagNodeGpu in uClusterNodes[]
        uint32_t  clusterCount{0u};          // offset 20 ( 4 B): total clusters across all DAG levels
        uint32_t  leafClusterCount{0u};      // offset 24 ( 4 B): level-0 leaf cluster count
        uint32_t  maxDagLevel{0u};           // offset 28 ( 4 B): 0 = single-level/tiny mesh
        uint64_t  sourceVertexAddress{0u};   // offset 32 ( 8 B): BDA -> un-split source Vertex::Mesh[] (DeformPackage)
        uint64_t  sourceIndexAddress{0u};    // offset 40 ( 8 B): BDA -> un-split source uint32_t[] (DeformPackage)
        uint32_t  sourceVertexCount{0u};     // offset 48 ( 4 B)
        uint32_t  sourceIndexCount{0u};      // offset 52 ( 4 B)
        uint32_t  flags{0u};                 // offset 56 ( 4 B): GEO_FLAG_*
        float     cullScreenRadius{0.0f};    // offset 60 ( 4 B): asset-level cull fraction (0 = never auto-cull)
    };
    static_assert(offsetof(GeometryInfo, boundingSphere)      == 0);
    static_assert(offsetof(GeometryInfo, clusterOffset)       == 16);
    static_assert(offsetof(GeometryInfo, clusterCount)        == 20);
    static_assert(offsetof(GeometryInfo, leafClusterCount)    == 24);
    static_assert(offsetof(GeometryInfo, maxDagLevel)         == 28);
    static_assert(offsetof(GeometryInfo, sourceVertexAddress) == 32);
    static_assert(offsetof(GeometryInfo, sourceIndexAddress)  == 40);
    static_assert(offsetof(GeometryInfo, sourceVertexCount)   == 48);
    static_assert(offsetof(GeometryInfo, sourceIndexCount)    == 52);
    static_assert(offsetof(GeometryInfo, flags)               == 56);
    static_assert(offsetof(GeometryInfo, cullScreenRadius)    == 60);
    static_assert(sizeof(GeometryInfo) == 64);

    // 24-byte live dynamic cluster header (for skinned SkeletonMesh & deformed DeformPackage clusters)
    // Indexed in RT shaders when (gl_ClusterIDNV & 0x80000000u) != 0u!
    struct DynamicClusterHeaderGpu {
        uint64_t vertexAddress{0u}; // offset  0 (8 B): BDA -> Vertex::Mesh[0..63]
        uint64_t indexAddress{0u};  // offset  8 (8 B): BDA -> uint8_t[] micro-indices
        uint32_t lodLevel{0u};      // offset 16 (4 B): DAG LOD level (0..7)
        uint32_t packedMeta{0u};    // offset 20 (4 B): bits[0..3]=updateStride (0=deform, 1/2/4=skel), bits[4..31]=dagClusterId
    };
    static_assert(sizeof(DynamicClusterHeaderGpu) == 24);

    class GeometryPackage {
    public:
        using GeometryEntity   = flecs::entity_t;
        using MeshVertexRange  = BufferRanges<Vertex::Mesh>::Range;
        using SkelVertexRange  = BufferRanges<Vertex::Skeleton>::Range;
        using MicroIndexRange  = BufferRanges<uint8_t>::Range;
        using SourceIndexRange = BufferRanges<uint32_t>::Range;
        using ClusterRange     = BufferRanges<ClusterDagNodeGpu>::Range;

        GeometryPackage(
            uint32_t maxMeshVertices,
            uint32_t maxMeshIndices,
            uint32_t maxGeometryInfos,
            uint32_t maxClusterNodes = MAX_CLUSTER_NODES,
            uint32_t maxSkeletonVertices = MAX_SKELETON_VERTICES)
            : clusterVertexBuffer_(std::max(65536u, maxMeshVertices),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR),
              skeletonVertexBuffer_(std::max(65536u, maxSkeletonVertices),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR),
              microIndexBuffer_(std::max(262144u, maxMeshIndices),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR),
              sourceVertexBuffer_(std::max(65536u, maxMeshVertices / 2u),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT),
              sourceIndexBuffer_(std::max(131072u, maxMeshIndices / 2u),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT),
              sourceVertMapBuffer_(std::max(65536u, maxMeshVertices / 2u),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT),
              clusterRangeAlloc_(std::max(4096u, maxClusterNodes)),
              clusterNodeBuffer_(std::max(4096u, maxClusterNodes),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT),
              infoBuffer_(std::max(256u, maxGeometryInfos),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT) {}

        // Registers a standard static or deformable Vertex::Mesh by building a watertight Cluster-DAG!
        GeometryInfoId addGeometry(
            GeometryEntity entity,
            const std::vector<Vertex::Mesh>& vertices,
            const std::vector<uint32_t>& indices,
            bool allowDeform = false,
            float cullScreenRadius = 0.0f) {
            Shape::MeshClusterDagCpu dag = Shape::buildMeshClusterDag(vertices, indices, allowDeform);
            return addMeshClusterDag(entity, std::move(dag), allowDeform, cullScreenRadius);
        }

        // Backward-compatible wrapper for RegisterMeshGeometryLod: builds a continuous Cluster-DAG from LOD0
        // (finer & smoother than discrete 4-tier BLAS LOD!) while honoring screenThresholds.w culling!
        GeometryInfoId addGeometryLodChain(
            GeometryEntity entity,
            std::vector<std::pair<std::vector<Vertex::Mesh>, std::vector<uint32_t>>> lodLevels,
            const glm::vec4& screenThresholds,
            bool allowDeform = false) {
            LYNN_ASSERT(!lodLevels.empty(), "GeometryPackage", "addGeometryLodChain", "At least 1 LOD level is required.");
            return addGeometry(entity, lodLevels[0].first, lodLevels[0].second, allowDeform, screenThresholds.w);
        }

        // Registers a pre-built MeshClusterDagCpu (built off-thread on ECS/loader thread!).
        GeometryInfoId addMeshClusterDag(
            GeometryEntity entity,
            Shape::MeshClusterDagCpu&& dag,
            bool allowDeform = false,
            float cullScreenRadius = 0.0f) {
            LYNN_ASSERT(entityToInfoId_.find(entity) == entityToInfoId_.end(),
                "GeometryPackage", "addMeshClusterDag", "Geometry entity already registered.");
            LYNN_ASSERT(!dag.clusters.empty() && !dag.clusterVertices.empty() && !dag.microIndices.empty(),
                "GeometryPackage", "addMeshClusterDag", "Cluster-DAG is empty.");

            const uint32_t clusterCount = static_cast<uint32_t>(dag.clusters.size());
            const ClusterRange cRange   = clusterRangeAlloc_.allocate(clusterCount);
            const MeshVertexRange vRange = clusterVertexBuffer_.allocate(static_cast<uint32_t>(dag.clusterVertices.size()));
            const MicroIndexRange iRange = microIndexBuffer_.allocate(static_cast<uint32_t>(dag.microIndices.size()));
            const GeometryInfoId infoId  = infoBuffer_.allocate();

            const bool hasSource = allowDeform && !dag.sourceVertices.empty() && !dag.sourceIndices.empty();
            MeshVertexRange  srcVRange{};
            SourceIndexRange srcIRange{};
            SourceIndexRange srcMapRange{};
            if (hasSource) {
                srcVRange   = sourceVertexBuffer_.allocate(static_cast<uint32_t>(dag.sourceVertices.size()));
                srcIRange   = sourceIndexBuffer_.allocate(static_cast<uint32_t>(dag.sourceIndices.size()));
                srcMapRange = sourceVertMapBuffer_.allocate(static_cast<uint32_t>(dag.sourceVertexMap.size()));
            }

            const uint32_t geoFlags = (allowDeform ? (GEO_FLAG_DEFORMABLE | GEO_FLAG_HAS_TEMPLATE) : 0u);

            if (cRange.offset + cRange.size > clusterNodes_.size()) {
                clusterNodes_.resize(static_cast<size_t>(cRange.offset) + cRange.size);
            }
            for (uint32_t i = 0u; i < clusterCount; ++i) {
                const Shape::ClusterCpu& src = dag.clusters[i];
                ClusterDagNodeGpu node{};
                node.ownGroupSphere       = src.ownGroupSphere;
                node.parentGroupSphere    = src.parentGroupSphere;
                node.ownGroupError        = src.ownGroupError;
                node.parentGroupError     = src.parentGroupError;
                node.vertexAddress        = clusterVertexBuffer_.address +
                                            static_cast<uint64_t>(vRange.offset + src.vertexOffset) * sizeof(Vertex::Mesh);
                node.indexAddress         = microIndexBuffer_.address +
                                            static_cast<uint64_t>(iRange.offset + src.indexByteOffset);
                node.sourceVertMapAddress = hasSource
                    ? (sourceVertMapBuffer_.address + static_cast<uint64_t>(srcMapRange.offset + src.vertexOffset) * sizeof(uint32_t))
                    : 0u;
                node.vertexCount          = src.vertexCount;
                node.triangleCount        = src.triangleCount;
                node.lodLevel             = src.lodLevel;
                node.flags                = geoFlags;

                const ClusterNodeId cid = cRange.offset + i;
                clusterNodes_[cid] = node;
                dirtyClusters_.mark(cid);
            }

            GeometryInfo info{};
            info.boundingSphere      = dag.boundingSphere;
            info.clusterOffset       = cRange.offset;
            info.clusterCount        = clusterCount;
            info.leafClusterCount    = dag.leafClusterCount;
            info.maxDagLevel         = dag.maxDagLevel;
            info.sourceVertexAddress = hasSource
                ? (sourceVertexBuffer_.address + static_cast<uint64_t>(srcVRange.offset) * sizeof(Vertex::Mesh))
                : 0u;
            info.sourceIndexAddress  = hasSource
                ? (sourceIndexBuffer_.address + static_cast<uint64_t>(srcIRange.offset) * sizeof(uint32_t))
                : 0u;
            info.sourceVertexCount   = dag.sourceVertexCount;
            info.sourceIndexCount    = dag.sourceIndexCount;
            info.flags               = geoFlags;
            info.cullScreenRadius    = cullScreenRadius;

            if (infoId >= infos_.size()) {
                infos_.resize(static_cast<size_t>(infoId) + 1);
                allocs_.resize(static_cast<size_t>(infoId) + 1);
            }
            infos_[infoId] = info;
            allocs_[infoId] = GeometryAlloc{
                .cRange      = cRange,
                .vRange      = vRange,
                .skelVRange  = {},
                .iRange      = iRange,
                .srcVRange   = srcVRange,
                .srcIRange   = srcIRange,
                .srcMapRange = srcMapRange,
                .isSkeleton  = false,
                .hasSource   = hasSource,
                .alive       = true
            };

            pendingMeshCopies_.push_back(PendingMeshCopy{
                .infoId          = infoId,
                .vRange          = vRange,
                .iRange          = iRange,
                .srcVRange       = srcVRange,
                .srcIRange       = srcIRange,
                .srcMapRange     = srcMapRange,
                .hasSource       = hasSource,
                .clusterVertices = std::move(dag.clusterVertices),
                .microIndices    = std::move(dag.microIndices),
                .sourceVertices  = std::move(dag.sourceVertices),
                .sourceIndices   = std::move(dag.sourceIndices),
                .sourceVertexMap = std::move(dag.sourceVertexMap)
            });

            if (dag.maxDagLevel > 0u || cullScreenRadius > 0.0f) {
                ++activeMultiLevelCount_;
            }
            dirtyInfos_.mark(infoId);
            entityToInfoId_.emplace(entity, infoId);
            return infoId;
        }

        // Registers a pre-built SkeletonClusterDagCpu (always built with Cluster Templates for GPU skinning!).
        GeometryInfoId addSkeletonClusterDag(
            GeometryEntity entity,
            Shape::SkeletonClusterDagCpu&& dag,
            float cullScreenRadius = 0.0f) {
            LYNN_ASSERT(entityToInfoId_.find(entity) == entityToInfoId_.end(),
                "GeometryPackage", "addSkeletonClusterDag", "Skeleton geometry entity already registered.");
            LYNN_ASSERT(!dag.clusters.empty() && !dag.clusterVertices.empty() && !dag.microIndices.empty(),
                "GeometryPackage", "addSkeletonClusterDag", "Skeleton Cluster-DAG is empty.");

            const uint32_t clusterCount  = static_cast<uint32_t>(dag.clusters.size());
            const ClusterRange cRange    = clusterRangeAlloc_.allocate(clusterCount);
            const SkelVertexRange sRange = skeletonVertexBuffer_.allocate(static_cast<uint32_t>(dag.clusterVertices.size()));
            const MicroIndexRange iRange = microIndexBuffer_.allocate(static_cast<uint32_t>(dag.microIndices.size()));
            const GeometryInfoId infoId  = infoBuffer_.allocate();

            constexpr uint32_t kSkelFlags = GEO_FLAG_HAS_TEMPLATE | GEO_FLAG_SKELETON_SKINNED;

            if (cRange.offset + cRange.size > clusterNodes_.size()) {
                clusterNodes_.resize(static_cast<size_t>(cRange.offset) + cRange.size);
            }
            for (uint32_t i = 0u; i < clusterCount; ++i) {
                const Shape::ClusterCpu& src = dag.clusters[i];
                ClusterDagNodeGpu node{};
                node.ownGroupSphere       = src.ownGroupSphere;
                node.parentGroupSphere    = src.parentGroupSphere;
                node.ownGroupError        = src.ownGroupError;
                node.parentGroupError     = src.parentGroupError;
                node.vertexAddress        = skeletonVertexBuffer_.address +
                                            static_cast<uint64_t>(sRange.offset + src.vertexOffset) * sizeof(Vertex::Skeleton);
                node.indexAddress         = microIndexBuffer_.address +
                                            static_cast<uint64_t>(iRange.offset + src.indexByteOffset);
                node.sourceVertMapAddress = 0u;
                node.vertexCount          = src.vertexCount;
                node.triangleCount        = src.triangleCount;
                node.lodLevel             = src.lodLevel;
                node.flags                = kSkelFlags;

                const ClusterNodeId cid = cRange.offset + i;
                clusterNodes_[cid] = node;
                dirtyClusters_.mark(cid);
            }

            GeometryInfo info{};
            info.boundingSphere      = dag.boundingSphere;
            info.clusterOffset       = cRange.offset;
            info.clusterCount        = clusterCount;
            info.leafClusterCount    = dag.leafClusterCount;
            info.maxDagLevel         = dag.maxDagLevel;
            info.sourceVertexAddress = 0u;
            info.sourceIndexAddress  = 0u;
            info.sourceVertexCount   = dag.sourceVertexCount;
            info.sourceIndexCount    = dag.sourceIndexCount;
            info.flags               = kSkelFlags;
            info.cullScreenRadius    = cullScreenRadius;

            if (infoId >= infos_.size()) {
                infos_.resize(static_cast<size_t>(infoId) + 1);
                allocs_.resize(static_cast<size_t>(infoId) + 1);
            }
            infos_[infoId] = info;
            allocs_[infoId] = GeometryAlloc{
                .cRange      = cRange,
                .vRange      = {},
                .skelVRange  = sRange,
                .iRange      = iRange,
                .srcVRange   = {},
                .srcIRange   = {},
                .srcMapRange = {},
                .isSkeleton  = true,
                .hasSource   = false,
                .alive       = true
            };

            pendingSkelCopies_.push_back(PendingSkelCopy{
                .infoId          = infoId,
                .skelVRange      = sRange,
                .iRange          = iRange,
                .clusterVertices = std::move(dag.clusterVertices),
                .microIndices    = std::move(dag.microIndices)
            });

            ++activeMultiLevelCount_;
            dirtyInfos_.mark(infoId);
            entityToInfoId_.emplace(entity, infoId);
            return infoId;
        }

        // Frees all ranges for a GeometryEntity cleanly via DeferredDeletionQueue (0 VMA leaks).
        GeometryInfoId removeGeometry(
            GeometryEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            const auto it = entityToInfoId_.find(entity);
            if (it == entityToInfoId_.end()) return INVALID_INDEX;
            const GeometryInfoId id = it->second;
            entityToInfoId_.erase(it);

            if (id < allocs_.size() && allocs_[id].alive) {
                const GeometryAlloc a = allocs_[id];
                if ((infos_[id].maxDagLevel > 0u || infos_[id].cullScreenRadius > 0.0f || a.isSkeleton) &&
                    activeMultiLevelCount_ > 0u) {
                    --activeMultiLevelCount_;
                }
                std::erase_if(pendingMeshCopies_, [id](const PendingMeshCopy& c) { return c.infoId == id; });
                std::erase_if(pendingSkelCopies_, [id](const PendingSkelCopy& c) { return c.infoId == id; });

                allocs_[id].alive = false;
                infos_[id].clusterCount = 0u;
                dirtyInfos_.mark(id);

                deletionQueue.enqueue(frameIndex, [this, a, id]() {
                    clusterRangeAlloc_.free(a.cRange);
                    if (a.isSkeleton) {
                        skeletonVertexBuffer_.free(a.skelVRange);
                    } else {
                        clusterVertexBuffer_.free(a.vRange);
                    }
                    microIndexBuffer_.free(a.iRange);
                    if (a.hasSource) {
                        sourceVertexBuffer_.free(a.srcVRange);
                        sourceIndexBuffer_.free(a.srcIRange);
                        sourceVertMapBuffer_.free(a.srcMapRange);
                    }
                    infoBuffer_.free(id);
                });
            }
            return id;
        }

        void copy(uint32_t frameIndex, const Command& cmd) {
            frameStaging_[frameIndex].reset();

            std::vector<GeometryInfoId> frameDirtyInfos;
            dirtyInfos_.collect([&](GeometryInfoId id) { frameDirtyInfos.push_back(id); });

            std::vector<ClusterNodeId> frameDirtyClusters;
            dirtyClusters_.collect([&](ClusterNodeId id) { frameDirtyClusters.push_back(id); });

            if (pendingMeshCopies_.empty() && pendingSkelCopies_.empty() &&
                frameDirtyInfos.empty() && frameDirtyClusters.empty()) {
                return;
            }

            uint32_t totalMeshVerts = 0u, totalSkelVerts = 0u, totalMicroBytes = 0u;
            uint32_t totalSrcVerts  = 0u, totalSrcIdxs   = 0u, totalSrcMap     = 0u;

            for (const auto& c : pendingMeshCopies_) {
                totalMeshVerts  += c.vRange.size;
                totalMicroBytes += c.iRange.size;
                if (c.hasSource) {
                    totalSrcVerts += c.srcVRange.size;
                    totalSrcIdxs  += c.srcIRange.size;
                    totalSrcMap   += c.srcMapRange.size;
                }
            }
            for (const auto& c : pendingSkelCopies_) {
                totalSkelVerts  += c.skelVRange.size;
                totalMicroBytes += c.iRange.size;
            }

            frameStaging_[frameIndex].emplace(
                totalMeshVerts, totalSkelVerts, totalMicroBytes,
                totalSrcVerts, totalSrcIdxs, totalSrcMap,
                static_cast<uint32_t>(frameDirtyClusters.size()),
                static_cast<uint32_t>(frameDirtyInfos.size()));
            StagingBatch& st = *frameStaging_[frameIndex];

            uint32_t mvOff = 0u, svOff = 0u, miOff = 0u, srcVOff = 0u, srcIOff = 0u, srcMOff = 0u;
            for (const auto& c : pendingMeshCopies_) {
                std::memcpy(st.meshVertexStaging.pMemory + mvOff, c.clusterVertices.data(), sizeof(Vertex::Mesh) * c.clusterVertices.size());
                st.meshVertexStaging.recordCopyTo(clusterVertexBuffer_, c.vRange.size, cmd, mvOff, c.vRange.offset);
                mvOff += c.vRange.size;

                std::memcpy(st.microIndexStaging.pMemory + miOff, c.microIndices.data(), c.microIndices.size());
                st.microIndexStaging.recordCopyTo(microIndexBuffer_, c.iRange.size, cmd, miOff, c.iRange.offset);
                miOff += c.iRange.size;

                if (c.hasSource) {
                    std::memcpy(st.srcVertexStaging.pMemory + srcVOff, c.sourceVertices.data(), sizeof(Vertex::Mesh) * c.sourceVertices.size());
                    st.srcVertexStaging.recordCopyTo(sourceVertexBuffer_, c.srcVRange.size, cmd, srcVOff, c.srcVRange.offset);
                    srcVOff += c.srcVRange.size;

                    std::memcpy(st.srcIndexStaging.pMemory + srcIOff, c.sourceIndices.data(), sizeof(uint32_t) * c.sourceIndices.size());
                    st.srcIndexStaging.recordCopyTo(sourceIndexBuffer_, c.srcIRange.size, cmd, srcIOff, c.srcIRange.offset);
                    srcIOff += c.srcIRange.size;

                    std::memcpy(st.srcMapStaging.pMemory + srcMOff, c.sourceVertexMap.data(), sizeof(uint32_t) * c.sourceVertexMap.size());
                    st.srcMapStaging.recordCopyTo(sourceVertMapBuffer_, c.srcMapRange.size, cmd, srcMOff, c.srcMapRange.offset);
                    srcMOff += c.srcMapRange.size;
                }
            }
            for (const auto& c : pendingSkelCopies_) {
                std::memcpy(st.skelVertexStaging.pMemory + svOff, c.clusterVertices.data(), sizeof(Vertex::Skeleton) * c.clusterVertices.size());
                st.skelVertexStaging.recordCopyTo(skeletonVertexBuffer_, c.skelVRange.size, cmd, svOff, c.skelVRange.offset);
                svOff += c.skelVRange.size;

                std::memcpy(st.microIndexStaging.pMemory + miOff, c.microIndices.data(), c.microIndices.size());
                st.microIndexStaging.recordCopyTo(microIndexBuffer_, c.iRange.size, cmd, miOff, c.iRange.offset);
                miOff += c.iRange.size;
            }

            // Copy contiguous dirty cluster runs in batched vkCmdCopyBuffer calls (fast!)
            if (!frameDirtyClusters.empty()) {
                std::sort(frameDirtyClusters.begin(), frameDirtyClusters.end());
                uint32_t i = 0u;
                const uint32_t n = static_cast<uint32_t>(frameDirtyClusters.size());
                while (i < n) {
                    const uint32_t runStart = i;
                    const ClusterNodeId dstStart = frameDirtyClusters[i];
                    st.clusterStaging.pMemory[i] = clusterNodes_[dstStart];
                    ++i;
                    while (i < n && frameDirtyClusters[i] == frameDirtyClusters[i - 1u] + 1u) {
                        st.clusterStaging.pMemory[i] = clusterNodes_[frameDirtyClusters[i]];
                        ++i;
                    }
                    clusterNodeBuffer_.recordCopyFrom(frameIndex, st.clusterStaging, runStart, dstStart, i - runStart, cmd);
                }
            }

            for (uint32_t i = 0u; i < static_cast<uint32_t>(frameDirtyInfos.size()); ++i) {
                const GeometryInfoId id = frameDirtyInfos[i];
                st.infoStaging.pMemory[i] = infos_[id];
                infoBuffer_.recordCopyFrom(frameIndex, st.infoStaging, i, id, 1u, cmd);
            }

            pendingMeshCopies_.clear();
            pendingSkelCopies_.clear();
        }

        bool hasGeometry(GeometryEntity entity) const {
            return entityToInfoId_.find(entity) != entityToInfoId_.end();
        }

        bool isAlive(GeometryInfoId infoId) const {
            return infoId < allocs_.size() && allocs_[infoId].alive;
        }

        bool hasAnyLodChains() const { return activeMultiLevelCount_ > 0u; }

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

        const ClusterDagNodeGpu& getClusterNode(ClusterNodeId id) const {
            LYNN_ASSERT(id < clusterNodes_.size(), "GeometryPackage", "getClusterNode", "clusterId out of range.");
            return clusterNodes_[id];
        }

        bool hasSourceMesh(GeometryInfoId id) const {
            return id < allocs_.size() && allocs_[id].alive && allocs_[id].hasSource;
        }

        MeshVertexRange getSourceVertexRange(GeometryInfoId id) const {
            LYNN_ASSERT(id < allocs_.size() && allocs_[id].hasSource,
                "GeometryPackage", "getSourceVertexRange", "Geometry was not registered with allowDeform=true.");
            return allocs_[id].srcVRange;
        }

        const BufferRanges<Vertex::Mesh>& getSourceVertexBuffer() const { return sourceVertexBuffer_; }
        const BufferGpuIndexed<GeometryInfo>& getGeometryInfoBuffer() const { return infoBuffer_; }
        const BufferGpuIndexed<ClusterDagNodeGpu>& getClusterNodeBuffer() const { return clusterNodeBuffer_; }
        uint32_t getMaxInfos() const { return infoBuffer_.capacity(); }
        uint32_t getMaxClusters() const { return clusterNodeBuffer_.capacity(); }

    private:
        // Lightweight CPU-side range allocator (matching BufferRanges logic without owning GPU memory)
        struct RangeAllocator {
            uint32_t capacity{0u};
            uint32_t currentTop{0u};
            std::vector<ClusterRange> freeRanges;

            explicit RangeAllocator(uint32_t cap) : capacity(cap) {}

            ClusterRange allocate(uint32_t count) {
                LYNN_ASSERT(count > 0u, "RangeAllocator", "allocate", "count must be > 0.");
                for (size_t i = 0; i < freeRanges.size(); ++i) {
                    if (freeRanges[i].size < count) continue;
                    const ClusterRange res{freeRanges[i].offset, count};
                    if (freeRanges[i].size == count) {
                        freeRanges.erase(freeRanges.begin() + static_cast<ptrdiff_t>(i));
                    } else {
                        freeRanges[i].offset += count;
                        freeRanges[i].size   -= count;
                    }
                    return res;
                }
                LYNN_ASSERT(currentTop <= capacity && count <= capacity - currentTop,
                    "RangeAllocator", "allocate", "MAX_CLUSTER_NODES capacity exceeded.");
                const ClusterRange res{currentTop, count};
                currentTop += count;
                return res;
            }

            void free(ClusterRange range) {
                if (range.size == 0u) return;
                freeRanges.push_back(range);
                std::sort(freeRanges.begin(), freeRanges.end(),
                    [](const ClusterRange& a, const ClusterRange& b) { return a.offset < b.offset; });
                std::vector<ClusterRange> merged;
                merged.reserve(freeRanges.size());
                for (const ClusterRange r : freeRanges) {
                    if (!merged.empty() && merged.back().offset + merged.back().size == r.offset) {
                        merged.back().size += r.size;
                    } else {
                        merged.push_back(r);
                    }
                }
                if (!merged.empty() && merged.back().offset + merged.back().size == currentTop) {
                    currentTop = merged.back().offset;
                    merged.pop_back();
                }
                freeRanges = std::move(merged);
            }
        };

        struct GeometryAlloc {
            ClusterRange     cRange{};
            MeshVertexRange  vRange{};
            SkelVertexRange  skelVRange{};
            MicroIndexRange  iRange{};
            MeshVertexRange  srcVRange{};
            SourceIndexRange srcIRange{};
            SourceIndexRange srcMapRange{};
            bool isSkeleton{false};
            bool hasSource{false};
            bool alive{false};
        };

        struct PendingMeshCopy {
            GeometryInfoId   infoId{0u};
            MeshVertexRange  vRange{};
            MicroIndexRange  iRange{};
            MeshVertexRange  srcVRange{};
            SourceIndexRange srcIRange{};
            SourceIndexRange srcMapRange{};
            bool             hasSource{false};
            std::vector<Vertex::Mesh> clusterVertices;
            std::vector<uint8_t>      microIndices;
            std::vector<Vertex::Mesh> sourceVertices;
            std::vector<uint32_t>     sourceIndices;
            std::vector<uint32_t>     sourceVertexMap;
        };

        struct PendingSkelCopy {
            GeometryInfoId  infoId{0u};
            SkelVertexRange skelVRange{};
            MicroIndexRange iRange{};
            std::vector<Vertex::Skeleton> clusterVertices;
            std::vector<uint8_t>          microIndices;
        };

        struct StagingBatch {
            BufferInterface<Vertex::Mesh>      meshVertexStaging;
            BufferInterface<Vertex::Skeleton>  skelVertexStaging;
            BufferInterface<uint8_t>           microIndexStaging;
            BufferInterface<Vertex::Mesh>      srcVertexStaging;
            BufferInterface<uint32_t>          srcIndexStaging;
            BufferInterface<uint32_t>          srcMapStaging;
            BufferInterface<ClusterDagNodeGpu> clusterStaging;
            BufferInterface<GeometryInfo>      infoStaging;

            StagingBatch(uint32_t mv, uint32_t sv, uint32_t mi,
                         uint32_t srcV, uint32_t srcI, uint32_t srcM,
                         uint32_t cCnt, uint32_t infoCnt)
                : meshVertexStaging(std::max(1u, mv), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  skelVertexStaging(std::max(1u, sv), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  microIndexStaging(std::max(1u, mi), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  srcVertexStaging(std::max(1u, srcV), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  srcIndexStaging(std::max(1u, srcI), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  srcMapStaging(std::max(1u, srcM), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  clusterStaging(std::max(1u, cCnt), VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                  infoStaging(std::max(1u, infoCnt), VK_BUFFER_USAGE_TRANSFER_SRC_BIT) {}
        };

        BufferRanges<Vertex::Mesh>          clusterVertexBuffer_;
        BufferRanges<Vertex::Skeleton>      skeletonVertexBuffer_;
        BufferRanges<uint8_t>               microIndexBuffer_;
        BufferRanges<Vertex::Mesh>          sourceVertexBuffer_;
        BufferRanges<uint32_t>              sourceIndexBuffer_;
        BufferRanges<uint32_t>              sourceVertMapBuffer_;

        RangeAllocator                      clusterRangeAlloc_;
        BufferGpuIndexed<ClusterDagNodeGpu> clusterNodeBuffer_;
        BufferGpuIndexed<GeometryInfo>      infoBuffer_;

        std::unordered_map<GeometryEntity, GeometryInfoId> entityToInfoId_;
        std::vector<GeometryInfo>      infos_;
        std::vector<GeometryAlloc>     allocs_;
        std::vector<ClusterDagNodeGpu> clusterNodes_;

        std::vector<PendingMeshCopy> pendingMeshCopies_;
        std::vector<PendingSkelCopy> pendingSkelCopies_;
        DirtyTracker<GeometryInfoId> dirtyInfos_{MAX_FRAMES_IN_FLIGHT};
        DirtyTracker<ClusterNodeId>  dirtyClusters_{MAX_FRAMES_IN_FLIGHT};
        std::array<std::optional<StagingBatch>, MAX_FRAMES_IN_FLIGHT> frameStaging_;
        uint32_t activeMultiLevelCount_{0u};
    };

} // namespace Lynn::Core
