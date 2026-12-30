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

    // Per-frame GPU runtime LOD state matching shader/tlas_build_instances.comp & lynn_rt_common.glsl
    struct MeshLodRuntime {
        uint32_t activeGeometryInfoId{INVALID_INDEX}; // Selected LOD GeometryInfoId for this frame's TLAS
        uint32_t packedState{0u};                     // bits[0..1]=prevLod, bits[2..3]=prevCullTier, bit4=initialized
    };
    static_assert(sizeof(MeshLodRuntime) == 8);

    struct LodStats {
        uint32_t lodCounts[MAX_GEOMETRY_LODS]{0u, 0u, 0u, 0u};
        uint32_t shadowOnlyCount{0u};
        uint32_t culledCount{0u};
        uint32_t totalActive{0u};
    };

    struct TlasBuildPushConstants {
        glm::vec4 camPosAndFovTan{0.0f, 0.0f, 5.0f, 1.4f}; // xyz=camera pos, w=2*tan(fovY*0.5)
        uint32_t  meshHighWater{0u};
        float     globalLodScale{1.0f};                    // exp2(RayTracingConfig::lodBias)
        float     hysteresis{0.12f};
        uint32_t  flags{3u};                               // bit0=enableLod, bit1=enableDistanceCulling
    };
    static_assert(sizeof(TlasBuildPushConstants) == 32);

    struct BlasEntry {
        VkAccelerationStructureKHR handle{VK_NULL_HANDLE};
        std::shared_ptr<Buffer<uint8_t>> storage{};
        VkDeviceAddress address{0u};
        VkDeviceAddress vertexAddress{0u};
        VkDeviceAddress indexAddress{0u};
        uint32_t vertexCount{0u};
        uint32_t primitiveCount{0u};
        VkDeviceSize buildScratchSize{0u};
        VkDeviceSize updateScratchSize{0u};
        bool alive{false};
        bool allowUpdate{false};
        bool builtOnce{false};
    };

    struct BlasRefitRequest {
        GeometryInfoId infoId{INVALID_INDEX};
        bool           forceFullRebuild{false};
    };

    class AccelerationStructurePackage {
    public:
        AccelerationStructurePackage(
            uint32_t maxMeshes,
            uint32_t maxGeometryInfos,
            VkDeviceSize blasScratchBudgetBytes,
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const IBufferResource& pipeInfoBuffer);
        ~AccelerationStructurePackage();

        AccelerationStructurePackage(const AccelerationStructurePackage&) = delete;
        AccelerationStructurePackage& operator=(const AccelerationStructurePackage&) = delete;

        // Called in processEcsRequests() right after GeometryPackage::addGeometry().
        // Creates the VkAccelerationStructureKHR on CPU, immediately resolves its VkDeviceAddress
        // into GeometryPackage::setBlasAddress(), and queues its GPU build for Stage 3.
        void onGeometryAdded(GeometryInfoId infoId, GeometryPackage& geometries, bool allowUpdate = false);

        // Called in processEcsRequests() when a geometry is unregistered.
        void onGeometryRemoved(GeometryInfoId infoId, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        // Per-frame deformable BLAS redirect table (maps static/forked baseGeoId -> frameIndex's deformed GeometryInfoId).
        void setDeformGeoRedirect(uint32_t frameIndex, GeometryInfoId baseId, GeometryInfoId deformedFrameId);
        void clearDeformGeoRedirect(GeometryInfoId baseId);

        // Zero-stall readback of GPU active deformable geometry bitmask from frameIndex (fence already signaled).
        void processDeformActiveBitsReadback(uint32_t frameIndex);
        bool isDeformGeoActive(GeometryInfoId baseId) const;
        bool hasDeformActiveBitmaskReady() const { return hasDeformActiveBitsSnapshot_; }

        // Reads back completed compaction size queries for frameIndex (fence already signaled)
        // and schedules zero-stall compact BLAS copies.
        bool processCompactionReadbacks(
            uint32_t frameIndex,
            GeometryPackage& geometries,
            DeferredDeletionQueue& deletionQueue);

        // Zero-stall readback of GPU atomic LOD counters from frameIndex (fence already signaled).
        void processLodTelemetryReadback(uint32_t frameIndex);

        // Marks TLAS dirty when camera translation/FOV or LOD settings change (for GPU-driven LOD selection).
        void checkCameraLodDirty(
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            bool hasLodAssets);

        void markTlasDirty() { tlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT; }

        // Stage 3A: Batched budgeted static/initial BLAS builds + compaction size queries.
        bool recordBlasBuildsAndCompactions(
            uint32_t frameIndex,
            const Command& cmd,
            DeferredDeletionQueue& deletionQueue);

        // Stage 3B: Per-frame dynamic BLAS refits (MODE_UPDATE_KHR) + optional periodic full rebuilds (MODE_BUILD_KHR).
        void recordDynamicBlasRefits(
            uint32_t frameIndex,
            const std::vector<BlasRefitRequest>& requests,
            bool insertPreBarrier,
            const Command& cmd,
            DeferredDeletionQueue& deletionQueue);

        // Stage 4 & 5: GPU compute TLAS instance + LOD builder -> double-buffered TLAS build.
        void recordTlasBuild(
            uint32_t frameIndex,
            uint32_t meshHighWater,
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            const Command& cmd);

        const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>& getTlasArray() const { return tlas_; }
        const BufferGpu<MeshLodRuntime>& getMeshLodRuntimeBuffer() const { return meshLodRuntimeBuffer_; }
        const LodStats& getLodStats() const { return latestLodStats_; }
        std::string formatLodSummary() const;
        bool hasPendingBlasWork() const { return !pendingBuilds_.empty() || !pendingCompactions_.empty(); }

    private:
        struct PendingBlasBuild {
            GeometryInfoId infoId{0u};
            VkDeviceAddress vertexAddress{0u};
            VkDeviceAddress indexAddress{0u};
            uint32_t vertexCount{0u};
            uint32_t primitiveCount{0u};
            VkDeviceSize buildScratchSize{0u};
            bool allowUpdate{false};
            VkAccelerationStructureKHR dstHandle{VK_NULL_HANDLE};
        };

        struct InFlightCompactionQuery {
            GeometryInfoId infoId{0u};
            uint32_t queryIndex{0u};
            VkAccelerationStructureKHR srcHandle{VK_NULL_HANDLE};
        };

        struct PendingCompactionCopy {
            GeometryInfoId infoId{0u};
            VkAccelerationStructureKHR srcHandle{VK_NULL_HANDLE};
            VkAccelerationStructureKHR dstHandle{VK_NULL_HANDLE};
            std::shared_ptr<Buffer<uint8_t>> dstStorage{};
            VkDeviceAddress dstAddress{0u};
        };

        void initTlasResources();
        void createTlasBuildComputePipe(
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const IBufferResource& pipeInfoBuffer);

        uint32_t maxMeshes_{0u};
        uint32_t maxGeometryInfos_{0u};
        uint32_t deformBitWords_{0u};
        VkDeviceSize scratchAlign_{256u};
        VkDeviceSize blasScratchBudget_{DEFAULT_BLAS_SCRATCH_BUDGET_BYTES};

        std::vector<BlasEntry> blasEntries_;
        std::deque<PendingBlasBuild> pendingBuilds_;
        std::array<std::shared_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> blasScratchBuffers_;

        static constexpr uint32_t kMaxCompactionQueriesPerFrame = 512u;
        std::array<VkQueryPool, MAX_FRAMES_IN_FLIGHT> compactionQueryPools_{};
        std::array<std::vector<InFlightCompactionQuery>, MAX_FRAMES_IN_FLIGHT> inFlightQueries_;
        std::vector<PendingCompactionCopy> pendingCompactions_;
        std::array<std::vector<PendingCompactionCopy>, MAX_FRAMES_IN_FLIGHT> inFlightCompactions_;

        // Double-buffered GPU-driven TLAS + Per-Frame MeshLodRuntime + Zero-Stall Atomic Telemetry + Deform Redirects
        BufferGpu<VkAccelerationStructureInstanceKHR> tlasInstanceBuffer_;
        BufferGpu<MeshLodRuntime> meshLodRuntimeBuffer_;
        BufferHostGpu<uint32_t> lodCountersBuffer_;
        BufferHostGpu<uint32_t> deformGeoMapBuffer_;
        BufferHostGpu<uint32_t> activeDeformBitsBuffer_;
        std::array<bool, MAX_FRAMES_IN_FLIGHT> lodCountersSubmitted_{};
        std::array<bool, MAX_FRAMES_IN_FLIGHT> deformBitsSubmitted_{};
        std::vector<uint32_t> latestActiveDeformBits_;
        bool hasDeformActiveBitsSnapshot_{false};
        LodStats latestLodStats_{};

        glm::vec3 lastLodCamPos_{std::numeric_limits<float>::max()};
        float     lastLodFovRad_{-1.0f};
        bool      lastEnableLod_{true};
        bool      lastEnableCull_{true};
        float     lastLodBias_{0.0f};
        float     lastLodHyst_{0.12f};

        std::array<std::unique_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> tlasStorage_;
        std::array<std::unique_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> tlasScratch_;
        std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT> tlas_{};
        std::array<bool, MAX_FRAMES_IN_FLIGHT> tlasInitialized_{};
        uint32_t tlasDirtyFrames_{MAX_FRAMES_IN_FLIGHT};

        DescriptorSet tlasBuildDescrSet_;
        ComputePipeline tlasBuildPipe_;
    };

} // namespace Lynn::Core
