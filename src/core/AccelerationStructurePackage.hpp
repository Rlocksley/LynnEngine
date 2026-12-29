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

namespace Lynn::Core {

    struct BlasEntry {
        VkAccelerationStructureKHR handle{VK_NULL_HANDLE};
        std::shared_ptr<Buffer<uint8_t>> storage{};
        VkDeviceAddress address{0u};
        bool alive{false};
        bool allowUpdate{false};
    };

    class AccelerationStructurePackage {
    public:
        AccelerationStructurePackage(
            uint32_t maxMeshes,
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

        // Reads back completed compaction size queries for frameIndex (fence already signaled)
        // and schedules zero-stall compact BLAS copies.
        bool processCompactionReadbacks(
            uint32_t frameIndex,
            GeometryPackage& geometries,
            DeferredDeletionQueue& deletionQueue);

        void markTlasDirty() { tlasDirtyFrames_ = MAX_FRAMES_IN_FLIGHT; }

        // Stage 3: Batched budgeted BLAS builds + compaction size queries + ready compaction copies.
        void recordBlasBuildsAndCompactions(
            uint32_t frameIndex,
            const Command& cmd,
            DeferredDeletionQueue& deletionQueue);

        // Stage 4 & 5: GPU compute TLAS instance builder + double-buffered TLAS build.
        void recordTlasBuild(
            uint32_t frameIndex,
            uint32_t meshHighWater,
            const Command& cmd);

        const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>& getTlasArray() const { return tlas_; }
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

        // Double-buffered GPU-driven TLAS
        BufferGpu<VkAccelerationStructureInstanceKHR> tlasInstanceBuffer_;
        std::array<std::unique_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> tlasStorage_;
        std::array<std::unique_ptr<Buffer<uint8_t>>, MAX_FRAMES_IN_FLIGHT> tlasScratch_;
        std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT> tlas_{};
        std::array<bool, MAX_FRAMES_IN_FLIGHT> tlasInitialized_{};
        uint32_t tlasDirtyFrames_{MAX_FRAMES_IN_FLIGHT};

        DescriptorSet tlasBuildDescrSet_;
        ComputePipeline tlasBuildPipe_;
    };

} // namespace Lynn::Core
