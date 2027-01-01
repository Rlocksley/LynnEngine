#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "ComputePipeline.hpp"
#include "DeferredDeletionQueue.hpp"
#include "GeometryPackage.hpp"
#include "TransformPackage.hpp"
#include "MeshPackage.hpp"
#include "PipelineConfig.hpp"

namespace Lynn::Core {

    // Zero-stall GPU telemetry counters (matches shader/ptlas_build_instances.comp)
    struct LodStats {
        uint32_t totalActive{0u};
        uint32_t staticInstances{0u};
        uint32_t deformInstances{0u};
        uint32_t skeletonInstances{0u};
        uint32_t shadowOnlyCount{0u};
        uint32_t culledCount{0u};
        uint32_t staticMultiLevelBlas{0u};
        uint32_t activeDynClusters{0u};
        uint32_t activeDynBlas{0u};
        uint32_t lastDirtyStaticPartitions{0u};
        // Backward-compatible legacy array fields populated for existing soak/showcase checks
        uint32_t lodCounts[MAX_GEOMETRY_LODS]{0u, 0u, 0u, 0u};
    };

    // 64-byte UBO bound to RT Set 0 Binding 0 carrying the 5 ring-slot BDA addresses + per-frame PTLAS BDA!
    struct ClasRingGlobalsUbo {
        uint64_t dynHeaderAddrs[MAX_SKINNED_RING_FRAMES]{0u, 0u, 0u, 0u, 0u};
        uint64_t ptlasAddress{0u};
        uint64_t _pad1{0u};
        uint64_t _pad2{0u};
    };
    static_assert(sizeof(ClasRingGlobalsUbo) == 64);

    // 24-byte task passed to deform_gather_clusters.comp
    struct DeformClusterTaskGpu {
        uint64_t deformedSourceVertAddr{0u};
        uint32_t dagClusterId{0u};
        uint32_t dynVertBase{0u};
        uint32_t dynClusterSlot{0u};
        uint32_t instantiateIdx{0u};
    };
    static_assert(sizeof(DeformClusterTaskGpu) == 24);

    // 8-byte entry for clas_scatter_blas_addrs.comp
    struct BlasScatterEntryGpu {
        uint32_t dstIndex{0u}; // meshId (kind==0) or geoInfoId (kind==1)
        uint32_t kind{0u};     // 0=meshDynamicBlas, 1=geoDynamicBlas
    };
    static_assert(sizeof(BlasScatterEntryGpu) == 8);

    // CPU-side submission for one active deformed mesh/geometry per frame (DeformPackage -> ClasPtlasPackage)
    struct DeformClasBuildRequest {
        uint32_t       dstIndex{0u};            // meshId (isMeshInstance==true) or geoInfoId (shared)
        bool           isMeshInstance{false};
        GeometryInfoId geometryInfoId{INVALID_INDEX};
        uint64_t       deformedSourceVertAddr{0u};
    };

    // Complete 100% RTX Mega Geometry (VK_NV_cluster_acceleration_structure) +
    // Partitioned TLAS (VK_NV_partitioned_acceleration_structure) engine backend!
    // Zero legacy VK_KHR BLAS/TLAS handles anywhere.
    class ClasPtlasPackage {
    public:
        static constexpr uint32_t kMaxDynClustersPerFrame = 16384u;
        static constexpr uint32_t kMaxDynVertsPerFrame    = 524288u;
        static constexpr uint32_t kMaxDynBlasPerFrame     = 8192u;
        static constexpr uint32_t kMaxStaticCutBlas       = 4096u;
        static constexpr uint32_t kMaxStaticCutRefs       = 65536u;

        ClasPtlasPackage(
            uint32_t maxMeshes,
            uint32_t maxGeometryInfos,
            uint32_t maxClusterNodes,
            VkDeviceSize clasScratchBudgetBytes,
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const IBufferResource& pipeInfoBuffer,
            const IBufferResource& skeletonMatrixBuffer);
        ~ClasPtlasPackage();

        ClasPtlasPackage(const ClasPtlasPackage&) = delete;
        ClasPtlasPackage& operator=(const ClasPtlasPackage&) = delete;

        // ---- Asset Lifecycle (Static Triangle-CLAS / Templates / Single-Level Cluster-BLAS) ----
        void onGeometryAdded(GeometryInfoId infoId, const GeometryPackage& geometries, bool buildTemplate);
        void onGeometryRemoved(GeometryInfoId infoId, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        // ---- Dirty / Telemetry Controls ----
        void markPtlasDirty(bool includeStatic = true) {
            ptlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
            if (includeStatic) {
                staticCutDirtyFrames_   = MAX_FRAMES_IN_FLIGHT;
                staticPtlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
                hlodDirtyFrames_        = MAX_FRAMES_IN_FLIGHT;
                for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                    dirtyStaticMask_[f].fill(0xFFFFFFFFu);
                }
            }
        }
        void markPtlasPartitionDirty(uint32_t partIdx) {
            ptlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
            if (partIdx < PTLAS_STATIC_PARTITIONS) {
                const uint32_t word = partIdx >> 5u;
                const uint32_t bit  = 1u << (partIdx & 31u);
                for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                    dirtyStaticMask_[f][word] |= bit;
                }
                staticCutDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
            } else if (partIdx == PTLAS_HLOD_PARTITION) {
                hlodDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
            }
        }
        void markDynamicPtlasDirty() { ptlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT; }

        void checkCameraLodDirty(
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            bool hasMultiLevelAssets);

        void processTelemetryReadbacks(uint32_t frameIndex);
        bool isDeformGeoActive(GeometryInfoId geoId) const;
        bool hasDeformActiveBitmaskReady() const { return hasDeformActiveBitsSnapshot_; }

        // ---- Stage 3A: Static Asset CLAS & Template Builds + Cross-Frame Address Patching ----
        bool recordStaticClasBuilds(uint32_t frameIndex, const Command& cmd);

        // ---- Stage 2B/3B: Dynamic Ring (DeformPackage + SkeletonPackage) ----
        // Begins the frame's dynamic ring slot (ringIdx = frameCounter % 5) and resets per-frame GPU counters.
        uint32_t beginDynamicRingFrame(uint32_t frameIndex, const Command& cmd);

        // Records deform_gather_clusters.comp for all active DeformPackage targets into the dynamic ring!
        void recordDeformClusterGather(
            uint32_t frameIndex,
            const std::vector<DeformClasBuildRequest>& deformRequests,
            const GeometryPackage& geometries,
            const Command& cmd);

        // Executes batched indirect INSTANTIATE_TRIANGLE_CLUSTER_NV + BUILD_CLUSTERS_BOTTOM_LEVEL_NV
        // for ALL deformed + skinned clusters submitted into this frame's dynamic ring, and scatters
        // their Cluster-BLAS addresses into meshDynamicBlas / geoDynamicBlas (plus cross-frame sync!).
        void recordDynamicClasAndBlasBuilds(uint32_t frameIndex, bool hasSkeletonDynamicWork, const Command& cmd);

        // ---- Stage 3C: Static Multi-Level Cluster-DAG Cut + Cluster-BLAS Build ----
        void recordStaticMultiLevelCutAndBlas(
            uint32_t frameIndex,
            uint32_t meshHighWater,
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            const Command& cmd);

        // ---- Stage 4: 66-Partition PTLAS Instance Build + vkCmdBuildPartitionedAccelerationStructuresNV ----
        void recordPtlasBuild(
            uint32_t frameIndex,
            uint32_t meshHighWater,
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            const Command& cmd);

        // ---- Accessors for RayTracingPipelinePackage & SkeletonPackage ----
        const std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>& getPtlasAddresses() const { return ptlasAddresses_; }
        const BufferGpu<ClasRingGlobalsUbo>& getClasRingGlobalsBuffer() const { return clasGlobalsUbo_; }
        const BufferGpu<uint64_t>& getClasAddressBuffer() const { return clasAddrBuffer_; }

        // Dynamic ring accessors used by SkeletonPackage (Phase 6) to append skinned clusters into the SAME batch!
        uint32_t getCurrentRingIndex() const { return currentRingIdx_; }
        uint64_t getFrameCounter() const { return frameCounter_; }
        VkDeviceAddress getRingDynVertAddress(uint32_t ringIdx) const { return ringDynVertices_[ringIdx].address; }
        VkDeviceAddress getRingDynHeaderAddress(uint32_t ringIdx) const { return ringDynHeaders_[ringIdx].address; }
        VkDeviceAddress getDynClasOutAddrsAddress(uint32_t frameIndex) const { return dynClasOutAddrs_[frameIndex].address; }
        const BufferGpu<uint32_t>& getDynCountersBuffer() const { return dynCountersBuffer_; }
        const BufferGpu<uint64_t>& getMeshDynamicBlasBuffer() const { return meshDynamicBlasBuffer_; }
        const BufferGpu<VkClusterAccelerationStructureInstantiateClusterInfoNV>& getDynInstantiateInfosBuffer() const { return dynInstInfosBuffer_; }
        const BufferGpu<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>& getDynBlasInfosBuffer() const { return dynBlasInfosBuffer_; }
        const BufferGpu<BlasScatterEntryGpu>& getDynBlasScatterBuffer() const { return dynBlasScatterBuffer_; }
        void notifyExternalDynamicBlasSubmitted(uint32_t maxPossibleBlas) {
            frameDynamicMaxBlas_ = std::max(frameDynamicMaxBlas_, maxPossibleBlas);
            frameHasDynamicWork_ = true;
        }
        void clearMeshDynamicBlasSlot(uint32_t meshId);
        void clearGeoDynamicBlasSlot(GeometryInfoId geoId);

        const LodStats& getLodStats() const { return latestLodStats_; }
        std::string formatLodSummary() const;
        bool hasPendingStaticBuilds() const { return !pendingAssetBuilds_.empty(); }

    private:
        struct AssetClasEntry {
            std::shared_ptr<Buffer<uint8_t>> clasStorage{};
            std::shared_ptr<Buffer<uint8_t>> singleBlasStorage{};
            uint32_t clusterOffset{0u};
            uint32_t clusterCount{0u};
            uint32_t maxDagLevel{0u};
            bool     isTemplate{false};
            bool     isSkeleton{false};
            bool     built{false};
            bool     alive{false};
        };

        struct PendingAssetClasBuild {
            GeometryInfoId infoId{0u};
            uint32_t       clusterOffset{0u};
            uint32_t       clusterCount{0u};
            uint32_t       totalVerts{0u};
            uint32_t       totalTris{0u};
            uint32_t       maxDagLevel{0u};
            VkDeviceSize   clasScratchSize{0u};
            VkDeviceSize   singleBlasScratchSize{0u};
            bool           isTemplate{false};
            bool           isSkeleton{false};
            std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV>         triInfos;
            std::vector<VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV> tmplInfos;
        };

        struct AddrPatchGpu {
            uint32_t dstIndex{0u};
            uint32_t srcIndex{0u};
        };

        void initClasAndPtlasResources();
        void createComputePipelines(
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const IBufferResource& pipeInfoBuffer,
            const IBufferResource& skeletonMatrixBuffer);

        void dispatchAddrPatch(
            uint32_t frameIndex,
            const std::vector<AddrPatchGpu>& patches,
            const Buffer<uint64_t>& srcBuf,
            const BufferGpu<uint64_t>& dstBuf,
            const Command& cmd,
            std::vector<BufferInterface<AddrPatchGpu>>& stagingKeepAlive);

        uint32_t     maxMeshes_{0u};
        uint32_t     maxGeometryInfos_{0u};
        uint32_t     maxClusterNodes_{0u};
        uint32_t     deformBitWords_{0u};
        VkDeviceSize scratchAlign_{256u};
        VkDeviceSize clasScratchBudget_{DEFAULT_BLAS_SCRATCH_BUDGET_BYTES};

        // Asset CLAS / Template ownership table indexed by GeometryInfoId
        std::vector<AssetClasEntry> assetEntries_;
        std::deque<PendingAssetClasBuild> pendingAssetBuilds_;

        // Per-frame double-buffered CLAS & Single-BLAS device address tables (Zero SyncVal hazards!)
        BufferGpu<uint64_t> clasAddrBuffer_;        // [maxClusterNodes] -> Triangle-CLAS or Template BDA
        BufferGpu<uint64_t> singleBlasAddrBuffer_;  // [maxGeometryInfos] -> permanent 1-level Cluster-BLAS BDA

        // Stage 3A staging & cross-frame address sync
        std::array<Buffer<uint64_t>, MAX_FRAMES_IN_FLIGHT> assetNewClasAddrsOut_;
        std::array<Buffer<uint64_t>, MAX_FRAMES_IN_FLIGHT> assetNewSingleBlasOut_;
        std::array<std::vector<BufferInterface<uint8_t>>, MAX_FRAMES_IN_FLIGHT> assetBuildStaging_;
        std::array<std::vector<BufferInterface<AddrPatchGpu>>, MAX_FRAMES_IN_FLIGHT> patchStaging_;
        std::vector<AddrPatchGpu> prevFrameClusterPatches_;
        std::vector<AddrPatchGpu> prevFrameSingleBlasPatches_;

        // Shared per-frame CLAS scratch buffer (aligned to clasProps.clusterScratchByteAlignment = 256)
        std::array<std::shared_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> clasScratch_;

        // ---- 5-Slot Dynamic Ring Arena (DeformPackage + Skinned SkeletonMesh, maxStride=4 + FIF=2 -> 5 slots) ----
        uint64_t frameCounter_{0u};
        uint32_t currentRingIdx_{0u};
        std::array<Buffer<Vertex::Mesh>, MAX_SKINNED_RING_FRAMES>            ringDynVertices_;
        std::array<Buffer<DynamicClusterHeaderGpu>, MAX_SKINNED_RING_FRAMES> ringDynHeaders_;
        std::array<Buffer<uint8_t>, MAX_SKINNED_RING_FRAMES>                 ringDynClasStorage_;
        std::array<Buffer<uint8_t>, MAX_SKINNED_RING_FRAMES>                 ringDynBlasStorage_;
        BufferGpu<ClasRingGlobalsUbo>                                        clasGlobalsUbo_;

        // Per-frame dynamic indirect build inputs/outputs
        // dynCountersBuffer_: [0]=instCount, [1]=blasCount, [2]=vertCursor, [3]=clusterCursor
        BufferGpu<uint32_t>                                                            dynCountersBuffer_;
        BufferGpu<VkClusterAccelerationStructureInstantiateClusterInfoNV>              dynInstInfosBuffer_;
        BufferGpu<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>        dynBlasInfosBuffer_;
        BufferGpu<BlasScatterEntryGpu>                                                 dynBlasScatterBuffer_;
        std::array<Buffer<uint64_t>, MAX_FRAMES_IN_FLIGHT>                             dynClasOutAddrs_;
        std::array<Buffer<uint64_t>, MAX_FRAMES_IN_FLIGHT>                             dynBlasOutAddrs_;
        std::array<std::optional<BufferInterface<DeformClusterTaskGpu>>, MAX_FRAMES_IN_FLIGHT> deformTaskStaging_;
        std::array<std::optional<BufferInterface<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV>>, MAX_FRAMES_IN_FLIGHT> deformBlasInfoStaging_;
        std::array<std::optional<BufferInterface<BlasScatterEntryGpu>>, MAX_FRAMES_IN_FLIGHT> deformScatterStaging_;

        // Persistent per-mesh & shared-geo dynamic Cluster-BLAS address tables (double-buffered + cross-frame synced!)
        BufferGpu<uint64_t> meshDynamicBlasBuffer_;
        BufferGpu<uint64_t> geoDynamicBlasBuffer_;
        uint32_t            cpuDynClusterCursor_{0u};
        uint32_t            cpuDynVertCursor_{0u};
        uint32_t            cpuDynBlasCount_{0u};
        uint32_t            frameDynamicMaxBlas_{0u};
        bool                frameHasDynamicWork_{false};
        bool                prevFrameHadDynamicWork_{false};
        uint32_t            prevFrameDynamicMaxBlas_{0u};
        std::vector<uint32_t> pendingClearMeshDynBlas_[MAX_FRAMES_IN_FLIGHT];
        std::vector<uint32_t> pendingClearGeoDynBlas_[MAX_FRAMES_IN_FLIGHT];

        // ---- Static Multi-Level Cluster-DAG Cut Pool (double-buffered, 0.00ms when camera stationary!) ----
        std::array<Buffer<uint8_t>, MAX_FRAMES_IN_FLIGHT> staticCutBlasStorage_;
        BufferGpu<uint32_t>                               staticCutCountersBuffer_;
        BufferGpu<uint64_t>                               staticCutRefPoolBuffer_;
        BufferGpu<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV> staticCutBlasInfosBuffer_;
        BufferGpu<uint32_t>                               staticCutBlasMeshIdsBuffer_;
        BufferGpu<uint32_t>                               meshStaticCutSlotBuffer_;
        BufferGpu<uint64_t>                               staticCutBlasAddrsBuffer_;
        uint32_t                                          staticCutDirtyFrames_{MAX_FRAMES_IN_FLIGHT};

        // ---- 66-Partition Double-Buffered PTLAS ----
        VkPartitionedAccelerationStructureInstancesInputNV ptlasInputTemplate_{};
        std::array<Buffer<uint8_t>, MAX_FRAMES_IN_FLIGHT>  ptlasBuffers_;
        std::array<Buffer<uint8_t>, MAX_FRAMES_IN_FLIGHT>  ptlasScratch_;
        std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>  ptlasAddresses_{0u, 0u};
        std::array<bool, MAX_FRAMES_IN_FLIGHT>             ptlasInitialized_{false, false};
        BufferGpu<VkPartitionedAccelerationStructureWriteInstanceDataNV> ptlasWriteInstBuffer_;
        BufferGpu<uint8_t>                                 ptlasIndirectCmdBuffer_; // 32 B: VkPtlasIndirectCmd (24 B) + cmdCount (4 B) + pad (4 B)
        uint32_t                                           ptlasDirtyFrames_{MAX_FRAMES_IN_FLIGHT};
        uint32_t                                           staticPtlasDirtyFrames_{MAX_FRAMES_IN_FLIGHT};
        uint32_t                                           hlodDirtyFrames_{MAX_FRAMES_IN_FLIGHT};
        std::array<std::array<uint32_t, 8u>, MAX_FRAMES_IN_FLIGHT> dirtyStaticMask_{};

        // ---- Zero-Stall Telemetry & Active Deform Bitmask ----
        BufferHostGpu<uint32_t> clasCountersBuffer_;
        BufferHostGpu<uint32_t> activeDeformBitsBuffer_;
        std::array<bool, MAX_FRAMES_IN_FLIGHT> countersSubmitted_{false, false};
        std::array<bool, MAX_FRAMES_IN_FLIGHT> deformBitsSubmitted_{false, false};
        std::vector<uint32_t> latestActiveDeformBits_;
        bool                  hasDeformActiveBitsSnapshot_{false};
        LodStats              latestLodStats_{};

        // Camera LOD dirty tracking
        glm::vec3 lastLodCamPos_{std::numeric_limits<float>::max()};
        float     lastLodFovRad_{-1.0f};
        bool      lastEnableLod_{true};
        bool      lastEnableCull_{true};
        float     lastLodBias_{0.0f};
        float     lastLodErrorPx_{1.5f};

        // Compute Pipelines & Descriptor Sets
        VkPipelineLayout patchPipelineLayout_{VK_NULL_HANDLE};
        ComputePipeline  patchPipe_;

        VkPipelineLayout scatterDynBlasLayout_{VK_NULL_HANDLE};
        ComputePipeline  scatterDynBlasPipe_;

        DescriptorSet    staticCutDescrSet_;
        ComputePipeline  staticCutPipe_;

        DescriptorSet    deformGatherDescrSet_;
        ComputePipeline  deformGatherPipe_;

        DescriptorSet    ptlasBuildDescrSet_;
        ComputePipeline  ptlasBuildPipe_;
    };

} // namespace Lynn::Core
