#include "ClasPtlasPackage.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Lynn::Core {

    namespace {

        constexpr uint32_t kMaxAssetNewClasPerFrame = 65536u;
        constexpr uint32_t kMaxAssetNewBlasPerFrame = 4096u;

        struct PatchPushConstants {
            uint64_t patchListAddr{0u};
            uint64_t srcAddrsAddr{0u};
            uint64_t dstAddrsAddr{0u};
            uint32_t count{0u};
            uint32_t _pad0{0u};
        };
        static_assert(sizeof(PatchPushConstants) == 32);

        struct ScatterDynBlasPush {
            uint64_t srcBlasAddr{0u};
            uint64_t scatterAddr{0u};
            uint64_t countAddr{0u};
            uint64_t meshDynBlasAddr{0u};
            uint64_t geoDynBlasAddr{0u};
            uint32_t maxEntries{0u};
            uint32_t countWordIndex{1u};
        };
        static_assert(sizeof(ScatterDynBlasPush) == 48);

        struct StaticCutPush {
            glm::vec4 camPosAndFovTan{0.0f, 0.0f, 5.0f, 1.4f};
            uint64_t  clusterRefPoolAddr{0u};
            uint32_t  meshHighWater{0u};
            uint32_t  maxBlasBuilds{0u};
            uint32_t  maxClusterRefs{0u};
            float     screenHeight{800.0f};
            float     baseErrorPx{1.5f};
            float     globalLodScale{1.0f};
            uint32_t  flags{3u};
            uint32_t  _pad0{0u};
        };
        static_assert(sizeof(StaticCutPush) == 56);

        struct DeformGatherPush {
            uint64_t taskBufAddr{0u};
            uint64_t ringDynVertBaseAddr{0u};
            uint64_t ringDynHeaderBaseAddr{0u};
            uint32_t taskCount{0u};
            uint32_t ringIndex{0u};
        };
        static_assert(sizeof(DeformGatherPush) == 32);

        struct PtlasBuildPush {
            glm::vec4  camPosAndFovTan{0.0f, 0.0f, 5.0f, 1.4f};
            uint64_t   writeInstBaseAddr{0u};
            uint32_t   meshHighWater{0u};
            uint32_t   maxWriteInstances{0u};
            float      globalLodScale{1.0f};
            uint32_t   flags{15u};
            uint32_t   _pad0{0u};
            uint32_t   _pad1{0u};
            glm::uvec4 dirtyStaticMask0{0xFFFFFFFFu};
            glm::uvec4 dirtyStaticMask1{0xFFFFFFFFu};
        };
        static_assert(sizeof(PtlasBuildPush) == 80);

        void recordBarrier2(
            VkCommandBuffer cmd,
            VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
            VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkMemoryBarrier2 mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask  = srcStage;
            mb.srcAccessMask = srcAccess;
            mb.dstStageMask  = dstStage;
            mb.dstAccessMask = dstAccess;

            VkDependencyInfo dep{};
            dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers    = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        VkPipelineLayout createPushOnlyPipelineLayout(uint32_t pushBytes) {
            VkPushConstantRange pcr{};
            pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pcr.offset     = 0u;
            pcr.size       = pushBytes;

            VkPipelineLayoutCreateInfo ci{};
            ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            ci.setLayoutCount         = 0u;
            ci.pSetLayouts            = nullptr;
            ci.pushConstantRangeCount = 1u;
            ci.pPushConstantRanges    = &pcr;

            VkPipelineLayout layout = VK_NULL_HANDLE;
            LYNN_CHECK_VULKAN(
                vkCreatePipelineLayout(vkDevice, &ci, nullptr, &layout),
                "ClasPtlasPackage", "vkCreatePipelineLayout");
            return layout;
        }

        template<typename T, size_t N, size_t... I>
        std::array<Buffer<T>, N> makeBufferArrayImpl(
            uint32_t count, VkBufferUsageFlags usage, VkDeviceSize align, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), Buffer<T>(count, usage, align))...}};
        }

        template<typename T, size_t N>
        std::array<Buffer<T>, N> makeBufferArray(uint32_t count, VkBufferUsageFlags usage, VkDeviceSize align = 0u) {
            return makeBufferArrayImpl<T, N>(count, usage, align, std::make_index_sequence<N>{});
        }

        constexpr VkBufferUsageFlags kClasDataUsage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        constexpr VkBufferUsageFlags kAsStorageUsage =
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    } // anonymous namespace

    ClasPtlasPackage::ClasPtlasPackage(
        uint32_t maxMeshes,
        uint32_t maxGeometryInfos,
        uint32_t maxClusterNodes,
        VkDeviceSize clasScratchBudgetBytes,
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const IBufferResource& pipeInfoBuffer,
        const IBufferResource& skeletonMatrixBuffer)
        : maxMeshes_(std::max(1u, maxMeshes)),
          maxGeometryInfos_(std::max(1u, maxGeometryInfos)),
          maxClusterNodes_(std::max(1024u, maxClusterNodes)),
          deformBitWords_((std::max(1u, maxGeometryInfos) + 31u) / 32u),
          scratchAlign_(std::max<VkDeviceSize>(256u, clasProps.clusterScratchByteAlignment)),
          clasScratchBudget_(std::max<VkDeviceSize>(16ull * 1024ull * 1024ull, clasScratchBudgetBytes)),
          clasAddrBuffer_(std::max(1024u, maxClusterNodes), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          singleBlasAddrBuffer_(std::max(1u, maxGeometryInfos), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          assetNewClasAddrsOut_(makeBufferArray<uint64_t, MAX_FRAMES_IN_FLIGHT>(kMaxAssetNewClasPerFrame, kClasDataUsage, 16u)),
          assetNewSingleBlasOut_(makeBufferArray<uint64_t, MAX_FRAMES_IN_FLIGHT>(kMaxAssetNewBlasPerFrame, kClasDataUsage, 16u)),
          ringDynVertices_(makeBufferArray<Vertex::Mesh, MAX_SKINNED_RING_FRAMES>(
              kMaxDynVertsPerFrame,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, 16u)),
          ringDynHeaders_(makeBufferArray<DynamicClusterHeaderGpu, MAX_SKINNED_RING_FRAMES>(
              kMaxDynClustersPerFrame,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, 16u)),
          clasGlobalsUbo_(1u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 16u, MAX_FRAMES_IN_FLIGHT),
          dynCountersBuffer_(8u, kClasDataUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 16u, MAX_FRAMES_IN_FLIGHT),
          dynInstInfosBuffer_(kMaxDynClustersPerFrame, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          dynBlasInfosBuffer_(kMaxDynBlasPerFrame, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          dynBlasScatterBuffer_(kMaxDynBlasPerFrame, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          dynClasOutAddrs_(makeBufferArray<uint64_t, MAX_FRAMES_IN_FLIGHT>(kMaxDynClustersPerFrame, kClasDataUsage, 16u)),
          dynBlasOutAddrs_(makeBufferArray<uint64_t, MAX_FRAMES_IN_FLIGHT>(kMaxDynBlasPerFrame, kClasDataUsage, 16u)),
          meshDynamicBlasBuffer_(std::max(1u, maxMeshes), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          geoDynamicBlasBuffer_(std::max(1u, maxGeometryInfos), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          staticCutCountersBuffer_(4u, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          staticCutRefPoolBuffer_(kMaxStaticCutRefs, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          staticCutBlasInfosBuffer_(kMaxStaticCutBlas, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          staticCutBlasMeshIdsBuffer_(kMaxStaticCutBlas, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          meshStaticCutSlotBuffer_(std::max(1u, maxMeshes), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          staticCutBlasAddrsBuffer_(kMaxStaticCutBlas, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          ptlasWriteInstBuffer_(std::max(1u, maxMeshes), kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          ptlasIndirectCmdBuffer_(32u, kClasDataUsage, 16u, MAX_FRAMES_IN_FLIGHT),
          clasCountersBuffer_(8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
          activeDeformBitsBuffer_(std::max(1u, (std::max(1u, maxGeometryInfos) + 31u) / 32u),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
          latestActiveDeformBits_(std::max(1u, (std::max(1u, maxGeometryInfos) + 31u) / 32u), 0u) {

        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            dirtyStaticMask_[f].fill(0xFFFFFFFFu);
        }
        initClasAndPtlasResources();
        createComputePipelines(transforms, meshes, geometries, pipeInfoBuffer, skeletonMatrixBuffer);
    }

    ClasPtlasPackage::~ClasPtlasPackage() {
        if (patchPipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vkDevice, patchPipelineLayout_, nullptr);
            patchPipelineLayout_ = VK_NULL_HANDLE;
        }
        if (scatterDynBlasLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vkDevice, scatterDynBlasLayout_, nullptr);
            scatterDynBlasLayout_ = VK_NULL_HANDLE;
        }
        pendingAssetBuilds_.clear();
        assetEntries_.clear();
        for (auto& s : clasScratch_) s.reset();
        for (auto& st : assetBuildStaging_) st.clear();
        for (auto& ps : patchStaging_) ps.clear();
    }

    void ClasPtlasPackage::initClasAndPtlasResources() {
        // 1. Query exact driver-reported storage & scratch sizes for dynamic CLAS ring & static cut BLASes!
        VkClusterAccelerationStructureTriangleClusterInputNV dynTriIn{};
        dynTriIn.sType                        = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV;
        dynTriIn.vertexFormat                 = VK_FORMAT_R32G32B32_SFLOAT;
        dynTriIn.maxGeometryIndexValue        = 0u;
        dynTriIn.maxClusterUniqueGeometryCount = 1u;
        dynTriIn.maxClusterTriangleCount      = CLUSTER_MAX_TRIANGLES;
        dynTriIn.maxClusterVertexCount        = CLUSTER_MAX_VERTICES;
        dynTriIn.maxTotalTriangleCount        = kMaxDynClustersPerFrame * CLUSTER_MAX_TRIANGLES;
        dynTriIn.maxTotalVertexCount          = kMaxDynVertsPerFrame;
        dynTriIn.minPositionTruncateBitCount  = 0u;

        VkClusterAccelerationStructureInputInfoNV dynInstIn{};
        dynInstIn.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        dynInstIn.maxAccelerationStructureCount = kMaxDynClustersPerFrame;
        dynInstIn.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        dynInstIn.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
        dynInstIn.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        dynInstIn.opInput.pTriangleClusters     = &dynTriIn;

        VkAccelerationStructureBuildSizesInfoKHR dynInstSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        rtProcs.vkGetClusterAccelerationStructureBuildSizesNV(vkDevice, &dynInstIn, &dynInstSizes);

        VkClusterAccelerationStructureClustersBottomLevelInputNV dynBlasIn{};
        dynBlasIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
        dynBlasIn.maxTotalClusterCount                   = kMaxDynClustersPerFrame;
        dynBlasIn.maxClusterCountPerAccelerationStructure = 4096u;

        VkClusterAccelerationStructureInputInfoNV dynBlasInfo{};
        dynBlasInfo.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        dynBlasInfo.maxAccelerationStructureCount = kMaxDynBlasPerFrame;
        dynBlasInfo.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        dynBlasInfo.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
        dynBlasInfo.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        dynBlasInfo.opInput.pClustersBottomLevel  = &dynBlasIn;

        VkAccelerationStructureBuildSizesInfoKHR dynBlasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        rtProcs.vkGetClusterAccelerationStructureBuildSizesNV(vkDevice, &dynBlasInfo, &dynBlasSizes);

        VkClusterAccelerationStructureClustersBottomLevelInputNV staticCutIn{};
        staticCutIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
        staticCutIn.maxTotalClusterCount                   = kMaxStaticCutRefs;
        staticCutIn.maxClusterCountPerAccelerationStructure = 4096u;

        VkClusterAccelerationStructureInputInfoNV staticCutInfo{};
        staticCutInfo.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        staticCutInfo.maxAccelerationStructureCount = kMaxStaticCutBlas;
        staticCutInfo.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        staticCutInfo.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
        staticCutInfo.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        staticCutInfo.opInput.pClustersBottomLevel  = &staticCutIn;

        VkAccelerationStructureBuildSizesInfoKHR staticCutSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        rtProcs.vkGetClusterAccelerationStructureBuildSizesNV(vkDevice, &staticCutInfo, &staticCutSizes);

        // Cap ring storage sensibly to stay well within 8 GB RTX 2060 SUPER VRAM while honoring driver queries
        const VkDeviceSize clasAlign = std::max<VkDeviceSize>(128u, clasProps.clusterByteAlignment);
        const VkDeviceSize blasAlign = std::max<VkDeviceSize>(256u, clasProps.clusterBottomLevelByteAlignment);
        const VkDeviceSize dynClasBytes = alignUp(std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, dynInstSizes.accelerationStructureSize), clasAlign);
        const VkDeviceSize dynBlasBytes = alignUp(std::max<VkDeviceSize>(2ull * 1024ull * 1024ull, dynBlasSizes.accelerationStructureSize), blasAlign);
        const VkDeviceSize staticBlasBytes = alignUp(std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, staticCutSizes.accelerationStructureSize), blasAlign);

        for (uint32_t r = 0u; r < MAX_SKINNED_RING_FRAMES; ++r) {
            ringDynClasStorage_[r] = Buffer<uint8_t>(static_cast<uint32_t>(dynClasBytes), kAsStorageUsage, clasAlign);
            ringDynBlasStorage_[r] = Buffer<uint8_t>(static_cast<uint32_t>(dynBlasBytes), kAsStorageUsage, blasAlign);
        }
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            staticCutBlasStorage_[f] = Buffer<uint8_t>(static_cast<uint32_t>(staticBlasBytes), kAsStorageUsage, blasAlign);
        }

        const VkDeviceSize maxRequiredScratch = std::max({
            clasScratchBudget_,
            dynInstSizes.buildScratchSize,
            dynBlasSizes.buildScratchSize,
            staticCutSizes.buildScratchSize
        });
        clasScratchBudget_ = alignUp(maxRequiredScratch, scratchAlign_);

        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            clasScratch_[f] = std::make_shared<Buffer<uint8_t>>(
                static_cast<uint32_t>(clasScratchBudget_),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                scratchAlign_);
        }

        // 2. Query & allocate double-buffered 66-partition PTLAS storage & scratch
        ptlasInputTemplate_ = {};
        ptlasInputTemplate_.sType                             = VK_STRUCTURE_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_INSTANCES_INPUT_NV;
        ptlasInputTemplate_.flags                             = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        ptlasInputTemplate_.instanceCount                     = maxMeshes_;
        ptlasInputTemplate_.maxInstancePerPartitionCount      = maxMeshes_;
        ptlasInputTemplate_.partitionCount                    = PTLAS_TOTAL_PARTITIONS;
        ptlasInputTemplate_.maxInstanceInGlobalPartitionCount = 0u;

        VkAccelerationStructureBuildSizesInfoKHR ptlasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        rtProcs.vkGetPartitionedAccelerationStructuresBuildSizesNV(vkDevice, &ptlasInputTemplate_, &ptlasSizes);

        const VkDeviceSize ptlasBytes   = alignUp(std::max<VkDeviceSize>(4096u, ptlasSizes.accelerationStructureSize), 256u);
        const VkDeviceSize ptlasScrBytes = alignUp(std::max<VkDeviceSize>(4096u, std::max(ptlasSizes.buildScratchSize, ptlasSizes.updateScratchSize)), scratchAlign_);

        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            ptlasBuffers_[f] = Buffer<uint8_t>(static_cast<uint32_t>(ptlasBytes), kAsStorageUsage, 256u);
            ptlasScratch_[f] = Buffer<uint8_t>(static_cast<uint32_t>(ptlasScrBytes),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, scratchAlign_);
            ptlasAddresses_[f] = ptlasBuffers_[f].address;
        }

        // 3. One-time zero-init of address tables + upload per-frame ClasRingGlobalsUbo (with per-frame PTLAS BDA!)
        BufferInterface<ClasRingGlobalsUbo> uboStaging(MAX_FRAMES_IN_FLIGHT, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            ClasRingGlobalsUbo ubo{};
            for (uint32_t r = 0u; r < MAX_SKINNED_RING_FRAMES; ++r) {
                ubo.dynHeaderAddrs[r] = ringDynHeaders_[r].address;
            }
            ubo.ptlasAddress = ptlasAddresses_[f];
            uboStaging.pMemory[f] = ubo;
        }

        Command initCmd;
        initCmd.begin();
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            vkCmdFillBuffer(initCmd.vkCommandBuffer, clasAddrBuffer_.getVkBuffer(f),        0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, singleBlasAddrBuffer_.getVkBuffer(f),  0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, meshDynamicBlasBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, geoDynamicBlasBuffer_.getVkBuffer(f),  0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, meshStaticCutSlotBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, INVALID_INDEX);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, staticCutBlasAddrsBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, clasCountersBuffer_.getVkBuffer(f),    0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(initCmd.vkCommandBuffer, activeDeformBitsBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            VkBufferCopy copyRegion{};
            copyRegion.srcOffset = static_cast<VkDeviceSize>(f) * sizeof(ClasRingGlobalsUbo);
            copyRegion.dstOffset = 0u;
            copyRegion.size      = sizeof(ClasRingGlobalsUbo);
            vkCmdCopyBuffer(initCmd.vkCommandBuffer, uboStaging.vkBuffer, clasGlobalsUbo_.getVkBuffer(f), 1u, &copyRegion);
        }
        recordBarrier2(initCmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT);
        initCmd.end();
        initCmd.submit();
        initCmd.waitForFence();

        #ifdef LYNN_DEBUG
        LYNN_LOGI("ClasPtlasPackage", "initialized",
            "DynRing=" + std::to_string((dynClasBytes + dynBlasBytes) * MAX_SKINNED_RING_FRAMES / (1024ull * 1024ull)) + "MB" +
            " StaticCut=" + std::to_string(staticBlasBytes * MAX_FRAMES_IN_FLIGHT / (1024ull * 1024ull)) + "MB" +
            " Scratch=" + std::to_string(clasScratchBudget_ / (1024ull * 1024ull)) + "MB" +
            " PTLAS=" + std::to_string(ptlasBytes / (1024ull * 1024ull)) + "MBx2 (" +
            std::to_string(PTLAS_TOTAL_PARTITIONS) + " partitions)");
        #endif
    }

    void ClasPtlasPackage::createComputePipelines(
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const IBufferResource& pipeInfoBuffer,
        const IBufferResource& skeletonMatrixBuffer) {

        patchPipelineLayout_ = createPushOnlyPipelineLayout(sizeof(PatchPushConstants));
        patchPipe_.create(patchPipelineLayout_, ComputePipelineConfig{
            .name          = "clas_patch_addrs",
            .computeShader = "shader/clas_patch_addrs.comp.spv"
        });

        scatterDynBlasLayout_ = createPushOnlyPipelineLayout(sizeof(ScatterDynBlasPush));
        scatterDynBlasPipe_.create(scatterDynBlasLayout_, ComputePipelineConfig{
            .name          = "clas_scatter_blas_addrs",
            .computeShader = "shader/clas_scatter_blas_addrs.comp.spv"
        });

        staticCutDescrSet_
            .addStorageBuffer(0u, transforms.getTransformBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, meshes.getMeshBuffer(),          VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, geometries.getGeometryInfoBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, geometries.getClusterNodeBuffer(),  VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(4u, clasAddrBuffer_,                 VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(5u, staticCutCountersBuffer_,        VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(6u, staticCutRefPoolBuffer_,         VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(7u, staticCutBlasInfosBuffer_,       VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(8u, staticCutBlasMeshIdsBuffer_,     VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(9u, meshStaticCutSlotBuffer_,        VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(10u, skeletonMatrixBuffer,           VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(StaticCutPush))
            .build();

        staticCutPipe_.create(staticCutDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "clas_cut_static",
            .computeShader = "shader/clas_cut_static.comp.spv"
        });

        deformGatherDescrSet_
            .addStorageBuffer(0u, geometries.getClusterNodeBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, clasAddrBuffer_,                   VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, dynInstInfosBuffer_,               VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformGatherPush))
            .build();

        deformGatherPipe_.create(deformGatherDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "deform_gather_clusters",
            .computeShader = "shader/deform_gather_clusters.comp.spv"
        });

        ptlasBuildDescrSet_
            .addStorageBuffer(0u, transforms.getTransformBuffer(),   VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, meshes.getMeshBuffer(),            VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, geometries.getGeometryInfoBuffer(),VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, pipeInfoBuffer,                    VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(4u, singleBlasAddrBuffer_,             VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(5u, meshStaticCutSlotBuffer_,          VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(6u, staticCutBlasAddrsBuffer_,         VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(7u, meshDynamicBlasBuffer_,            VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(8u, geoDynamicBlasBuffer_,             VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(9u, skeletonMatrixBuffer,              VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(10u, ptlasWriteInstBuffer_,            VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(11u, ptlasIndirectCmdBuffer_,          VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(12u, clasCountersBuffer_,              VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(13u, activeDeformBitsBuffer_,          VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PtlasBuildPush))
            .build();

        ptlasBuildPipe_.create(ptlasBuildDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "ptlas_build_instances",
            .computeShader = "shader/ptlas_build_instances.comp.spv"
        });
    }

    void ClasPtlasPackage::onGeometryAdded(
        GeometryInfoId infoId, const GeometryPackage& geometries, bool buildTemplate) {
        const GeometryInfo& info = geometries.getGeometryInfo(infoId);
        LYNN_ASSERT(info.clusterCount > 0u, "ClasPtlasPackage", "onGeometryAdded", "Geometry has 0 clusters.");

        const bool isSkeleton = (info.flags & GEO_FLAG_SKELETON_SKINNED) != 0u;
        const bool useTemplate = buildTemplate || isSkeleton || ((info.flags & GEO_FLAG_HAS_TEMPLATE) != 0u);
        const uint16_t vertStride = isSkeleton
            ? static_cast<uint16_t>(sizeof(Vertex::Skeleton))
            : static_cast<uint16_t>(sizeof(Vertex::Mesh));

        PendingAssetClasBuild job{};
        job.infoId        = infoId;
        job.clusterOffset = info.clusterOffset;
        job.clusterCount  = info.clusterCount;
        job.maxDagLevel   = info.maxDagLevel;
        job.isTemplate    = useTemplate;
        job.isSkeleton    = isSkeleton;

        if (useTemplate) {
            job.tmplInfos.resize(info.clusterCount);
        } else {
            job.triInfos.resize(info.clusterCount);
        }

        uint32_t maxClusterTris  = 1u;
        uint32_t maxClusterVerts = 1u;
        for (uint32_t i = 0u; i < info.clusterCount; ++i) {
            const ClusterNodeId cid = info.clusterOffset + i;
            const ClusterDagNodeGpu& cn = geometries.getClusterNode(cid);
            job.totalVerts += cn.vertexCount;
            job.totalTris  += cn.triangleCount;
            maxClusterTris  = std::max(maxClusterTris, cn.triangleCount);
            maxClusterVerts = std::max(maxClusterVerts, cn.vertexCount);

            if (useTemplate) {
                VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV t{};
                t.clusterID                          = 0u; // clusterIdOffset supplies (0x80000000 | ring | slot) at instantiate!
                t.clusterFlags                       = 0u;
                t.triangleCount                      = cn.triangleCount;
                t.vertexCount                        = cn.vertexCount;
                t.positionTruncateBitCount           = 0u;
                t.indexType                          = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
                t.opacityMicromapIndexType           = 0u;
                t.baseGeometryIndexAndGeometryFlags  = {0u, 0u, 0u};
                t.indexBufferStride                  = 1u;
                t.vertexBufferStride                 = vertStride;
                t.indexBuffer                        = cn.indexAddress;
                t.vertexBuffer                       = cn.vertexAddress;
                t.instantiationBoundingBoxLimit      = 0u;
                job.tmplInfos[i] = t;
            } else {
                VkClusterAccelerationStructureBuildTriangleClusterInfoNV t{};
                t.clusterID                          = cid; // read directly as gl_ClusterIDNV!
                t.clusterFlags                       = 0u;
                t.triangleCount                      = cn.triangleCount;
                t.vertexCount                        = cn.vertexCount;
                t.positionTruncateBitCount           = 0u;
                t.indexType                          = VK_CLUSTER_ACCELERATION_STRUCTURE_INDEX_FORMAT_8BIT_NV;
                t.opacityMicromapIndexType           = 0u;
                t.baseGeometryIndexAndGeometryFlags  = {0u, 0u, 0u};
                t.indexBufferStride                  = 1u;
                t.vertexBufferStride                 = vertStride;
                t.indexBuffer                        = cn.indexAddress;
                t.vertexBuffer                       = cn.vertexAddress;
                job.triInfos[i] = t;
            }
        }

        // Query exact driver storage & scratch sizes for this asset's CLAS / Templates
        VkClusterAccelerationStructureTriangleClusterInputNV triIn{};
        triIn.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV;
        triIn.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
        triIn.maxGeometryIndexValue         = 0u;
        triIn.maxClusterUniqueGeometryCount = 1u;
        triIn.maxClusterTriangleCount       = maxClusterTris;
        triIn.maxClusterVertexCount         = maxClusterVerts;
        triIn.maxTotalTriangleCount         = job.totalTris;
        triIn.maxTotalVertexCount           = job.totalVerts;
        triIn.minPositionTruncateBitCount   = 0u;

        VkClusterAccelerationStructureInputInfoNV clasIn{};
        clasIn.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        clasIn.maxAccelerationStructureCount = info.clusterCount;
        clasIn.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        clasIn.opType                        = useTemplate
            ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV
            : VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
        clasIn.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        clasIn.opInput.pTriangleClusters     = &triIn;

        VkAccelerationStructureBuildSizesInfoKHR clasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        rtProcs.vkGetClusterAccelerationStructureBuildSizesNV(vkDevice, &clasIn, &clasSizes);
        job.clasScratchSize = alignUp(std::max<VkDeviceSize>(256u, clasSizes.buildScratchSize), scratchAlign_);

        const VkDeviceSize clasAlign = useTemplate
            ? std::max<VkDeviceSize>(32u, clasProps.clusterTemplateByteAlignment)
            : std::max<VkDeviceSize>(128u, clasProps.clusterByteAlignment);
        const VkDeviceSize clasBytes = alignUp(std::max<VkDeviceSize>(256u, clasSizes.accelerationStructureSize), clasAlign);

        if (infoId >= assetEntries_.size()) {
            assetEntries_.resize(static_cast<size_t>(infoId) + 1);
        }
        AssetClasEntry& entry = assetEntries_[infoId];
        entry.clasStorage   = std::make_shared<Buffer<uint8_t>>(static_cast<uint32_t>(clasBytes), kAsStorageUsage, clasAlign);
        entry.singleBlasStorage.reset();
        entry.clusterOffset = info.clusterOffset;
        entry.clusterCount  = info.clusterCount;
        entry.maxDagLevel   = info.maxDagLevel;
        entry.isTemplate    = useTemplate;
        entry.isSkeleton    = isSkeleton;
        entry.built         = false;
        entry.alive         = true;

        // For 1-level static meshes (e.g., cubes, quads, low-poly props), pre-build ONE permanent Cluster-BLAS!
        if (!useTemplate && info.maxDagLevel == 0u) {
            VkClusterAccelerationStructureClustersBottomLevelInputNV blasIn{};
            blasIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
            blasIn.maxTotalClusterCount                   = info.clusterCount;
            blasIn.maxClusterCountPerAccelerationStructure = info.clusterCount;

            VkClusterAccelerationStructureInputInfoNV blasInfo{};
            blasInfo.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
            blasInfo.maxAccelerationStructureCount = 1u;
            blasInfo.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            blasInfo.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
            blasInfo.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
            blasInfo.opInput.pClustersBottomLevel  = &blasIn;

            VkAccelerationStructureBuildSizesInfoKHR blasSizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            rtProcs.vkGetClusterAccelerationStructureBuildSizesNV(vkDevice, &blasInfo, &blasSizes);

            const VkDeviceSize blasAlign = std::max<VkDeviceSize>(256u, clasProps.clusterBottomLevelByteAlignment);
            const VkDeviceSize blasBytes = alignUp(std::max<VkDeviceSize>(256u, blasSizes.accelerationStructureSize), blasAlign);
            entry.singleBlasStorage = std::make_shared<Buffer<uint8_t>>(static_cast<uint32_t>(blasBytes), kAsStorageUsage, blasAlign);
            job.singleBlasScratchSize = alignUp(std::max<VkDeviceSize>(256u, blasSizes.buildScratchSize), scratchAlign_);
        }

        pendingAssetBuilds_.push_back(std::move(job));
        markPtlasDirty(true);
    }

    void ClasPtlasPackage::onGeometryRemoved(
        GeometryInfoId infoId, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        if (infoId >= assetEntries_.size() || !assetEntries_[infoId].alive) return;

        std::erase_if(pendingAssetBuilds_, [infoId](const PendingAssetClasBuild& b) { return b.infoId == infoId; });

        AssetClasEntry& entry = assetEntries_[infoId];
        entry.alive = false;
        auto oldClas = std::move(entry.clasStorage);
        auto oldBlas = std::move(entry.singleBlasStorage);
        deletionQueue.enqueue(frameIndex, [c = std::move(oldClas), b = std::move(oldBlas)]() mutable {
            b.reset();
            c.reset();
        });
        clearGeoDynamicBlasSlot(infoId);
        markPtlasDirty(true);
    }

    void ClasPtlasPackage::clearMeshDynamicBlasSlot(uint32_t meshId) {
        if (meshId >= maxMeshes_) return;
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            pendingClearMeshDynBlas_[f].push_back(meshId);
        }
    }

    void ClasPtlasPackage::clearGeoDynamicBlasSlot(GeometryInfoId geoId) {
        if (geoId >= maxGeometryInfos_) return;
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            pendingClearGeoDynBlas_[f].push_back(geoId);
        }
    }

    void ClasPtlasPackage::dispatchAddrPatch(
        uint32_t frameIndex,
        const std::vector<AddrPatchGpu>& patches,
        const Buffer<uint64_t>& srcBuf,
        const BufferGpu<uint64_t>& dstBuf,
        const Command& cmd,
        std::vector<BufferInterface<AddrPatchGpu>>& stagingKeepAlive) {
        if (patches.empty()) return;

        BufferInterface<AddrPatchGpu> st(
            static_cast<uint32_t>(patches.size()),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        std::memcpy(st.pMemory, patches.data(), sizeof(AddrPatchGpu) * patches.size());

        PatchPushConstants pc{};
        pc.patchListAddr = st.address;
        pc.srcAddrsAddr  = srcBuf.address;
        pc.dstAddrsAddr  = dstBuf.getVkDeviceAddress(frameIndex);
        pc.count         = static_cast<uint32_t>(patches.size());

        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, patchPipe_.getVkPipeline());
        vkCmdPushConstants(cmd.vkCommandBuffer, patchPipelineLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PatchPushConstants), &pc);
        vkCmdDispatch(cmd.vkCommandBuffer, (pc.count + 63u) / 64u, 1u, 1u);

        stagingKeepAlive.push_back(std::move(st));
    }

    bool ClasPtlasPackage::recordStaticClasBuilds(uint32_t frameIndex, const Command& cmd) {
        // Free staging buffers from MAX_FRAMES_IN_FLIGHT ago (fence just signaled!)
        assetBuildStaging_[frameIndex].clear();
        patchStaging_[frameIndex].clear();

        const uint32_t prevFrame = (frameIndex + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        bool patchedAny = false;

        // 1. Sync previous frame's newly built CLAS & single-BLAS addresses into THIS frame's tables!
        if (!prevFrameClusterPatches_.empty()) {
            dispatchAddrPatch(frameIndex, prevFrameClusterPatches_,
                assetNewClasAddrsOut_[prevFrame], clasAddrBuffer_, cmd, patchStaging_[frameIndex]);
            prevFrameClusterPatches_.clear();
            patchedAny = true;
        }
        if (!prevFrameSingleBlasPatches_.empty()) {
            dispatchAddrPatch(frameIndex, prevFrameSingleBlasPatches_,
                assetNewSingleBlasOut_[prevFrame], singleBlasAddrBuffer_, cmd, patchStaging_[frameIndex]);
            prevFrameSingleBlasPatches_.clear();
            patchedAny = true;
        }

        if (pendingAssetBuilds_.empty()) {
            if (patchedAny) {
                recordBarrier2(cmd.vkCommandBuffer,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                    VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            }
            return patchedAny;
        }

        // 2. Build pending static asset Triangle-CLASes / Cluster Templates + 1-level Cluster-BLASes
        std::vector<AddrPatchGpu> curClusterPatches;
        std::vector<AddrPatchGpu> curSingleBlasPatches;

        uint32_t newClasCursor = 0u;
        uint32_t newBlasCursor = 0u;
        VkDeviceSize scratchOffset = 0u;
        bool builtAny = false;

        while (!pendingAssetBuilds_.empty()) {
            PendingAssetClasBuild& job = pendingAssetBuilds_.front();
            if (job.infoId >= assetEntries_.size() || !assetEntries_[job.infoId].alive) {
                pendingAssetBuilds_.pop_front();
                continue;
            }
            if (newClasCursor + job.clusterCount > kMaxAssetNewClasPerFrame) break;
            if (!job.isTemplate && job.maxDagLevel == 0u && newBlasCursor + 1u > kMaxAssetNewBlasPerFrame) break;

            const VkDeviceSize neededScratch = std::max(job.clasScratchSize, job.singleBlasScratchSize);
            if (neededScratch > clasScratchBudget_) {
                // Grow scratch cleanly if an exceptionally huge single asset needs more scratch
                clasScratchBudget_ = alignUp(neededScratch, scratchAlign_);
                clasScratch_[frameIndex] = std::make_shared<Buffer<uint8_t>>(
                    static_cast<uint32_t>(clasScratchBudget_),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    scratchAlign_);
                scratchOffset = 0u;
            } else if (scratchOffset + job.clasScratchSize > clasScratchBudget_) {
                // Barrier and wrap scratch arena inside this frame
                recordBarrier2(cmd.vkCommandBuffer,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
                scratchOffset = 0u;
            }

            const AssetClasEntry& entry = assetEntries_[job.infoId];

            uint32_t maxCTris = 1u, maxCVerts = 1u;
            if (job.isTemplate) {
                for (const auto& t : job.tmplInfos) {
                    maxCTris  = std::max<uint32_t>(maxCTris, t.triangleCount);
                    maxCVerts = std::max<uint32_t>(maxCVerts, t.vertexCount);
                }
            } else {
                for (const auto& t : job.triInfos) {
                    maxCTris  = std::max<uint32_t>(maxCTris, t.triangleCount);
                    maxCVerts = std::max<uint32_t>(maxCVerts, t.vertexCount);
                }
            }

            const VkDeviceSize infoStride = job.isTemplate
                ? sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV)
                : sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
            const VkDeviceSize infoBytes = infoStride * job.clusterCount;

            BufferInterface<uint8_t> infoSt(
                static_cast<uint32_t>(infoBytes),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                16u);
            if (job.isTemplate) {
                std::memcpy(infoSt.pMemory, job.tmplInfos.data(), infoBytes);
            } else {
                std::memcpy(infoSt.pMemory, job.triInfos.data(), infoBytes);
            }

            VkClusterAccelerationStructureTriangleClusterInputNV triIn{};
            triIn.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV;
            triIn.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
            triIn.maxGeometryIndexValue         = 0u;
            triIn.maxClusterUniqueGeometryCount = 1u;
            triIn.maxClusterTriangleCount       = maxCTris;
            triIn.maxClusterVertexCount         = maxCVerts;
            triIn.maxTotalTriangleCount         = job.totalTris;
            triIn.maxTotalVertexCount           = job.totalVerts;
            triIn.minPositionTruncateBitCount   = 0u;

            VkClusterAccelerationStructureCommandsInfoNV cmdInfo{};
            cmdInfo.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
            cmdInfo.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
            cmdInfo.input.maxAccelerationStructureCount = job.clusterCount;
            cmdInfo.input.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            cmdInfo.input.opType                        = job.isTemplate
                ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV
                : VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV;
            cmdInfo.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
            cmdInfo.input.opInput.pTriangleClusters     = &triIn;
            cmdInfo.dstImplicitData                     = entry.clasStorage->address;
            cmdInfo.scratchData                         = clasScratch_[frameIndex]->address + scratchOffset;
            cmdInfo.dstAddressesArray.deviceAddress     = assetNewClasAddrsOut_[frameIndex].address +
                                                          static_cast<VkDeviceSize>(newClasCursor) * sizeof(uint64_t);
            cmdInfo.dstAddressesArray.stride            = sizeof(uint64_t);
            cmdInfo.dstAddressesArray.size              = static_cast<VkDeviceSize>(job.clusterCount) * sizeof(uint64_t);
            cmdInfo.srcInfosArray.deviceAddress         = infoSt.address;
            cmdInfo.srcInfosArray.stride                = infoStride;
            cmdInfo.srcInfosArray.size                  = infoBytes;
            cmdInfo.srcInfosCount                       = 0u; // CPU-known exact count
            cmdInfo.addressResolutionFlags              = 0u;

            rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &cmdInfo);
            assetBuildStaging_[frameIndex].push_back(std::move(infoSt));
            scratchOffset += job.clasScratchSize;

            for (uint32_t i = 0u; i < job.clusterCount; ++i) {
                curClusterPatches.push_back(AddrPatchGpu{job.clusterOffset + i, newClasCursor + i});
            }

            // If 1-level static asset, immediately build its 1 permanent Cluster-BLAS!
            if (!job.isTemplate && job.maxDagLevel == 0u && entry.singleBlasStorage) {
                recordBarrier2(cmd.vkCommandBuffer,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                    VK_ACCESS_2_MEMORY_READ_BIT);

                if (scratchOffset + job.singleBlasScratchSize > clasScratchBudget_) {
                    scratchOffset = 0u;
                }

                BufferInterface<uint8_t> blasInfoSt(
                    static_cast<uint32_t>(sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                    16u);
                VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV bInfo{};
                bInfo.clusterReferencesCount  = job.clusterCount;
                bInfo.clusterReferencesStride = sizeof(uint64_t);
                bInfo.clusterReferences       = assetNewClasAddrsOut_[frameIndex].address +
                                                static_cast<VkDeviceSize>(newClasCursor) * sizeof(uint64_t);
                std::memcpy(blasInfoSt.pMemory, &bInfo, sizeof(bInfo));

                VkClusterAccelerationStructureClustersBottomLevelInputNV blasIn{};
                blasIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
                blasIn.maxTotalClusterCount                   = job.clusterCount;
                blasIn.maxClusterCountPerAccelerationStructure = job.clusterCount;

                VkClusterAccelerationStructureCommandsInfoNV bCmd{};
                bCmd.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
                bCmd.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
                bCmd.input.maxAccelerationStructureCount = 1u;
                bCmd.input.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
                bCmd.input.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
                bCmd.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
                bCmd.input.opInput.pClustersBottomLevel  = &blasIn;
                bCmd.dstImplicitData                     = entry.singleBlasStorage->address;
                bCmd.scratchData                         = clasScratch_[frameIndex]->address + scratchOffset;
                bCmd.dstAddressesArray.deviceAddress     = assetNewSingleBlasOut_[frameIndex].address +
                                                           static_cast<VkDeviceSize>(newBlasCursor) * sizeof(uint64_t);
                bCmd.dstAddressesArray.stride            = sizeof(uint64_t);
                bCmd.dstAddressesArray.size              = sizeof(uint64_t);
                bCmd.srcInfosArray.deviceAddress         = blasInfoSt.address;
                bCmd.srcInfosArray.stride                = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
                bCmd.srcInfosArray.size                  = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
                bCmd.srcInfosCount                       = 0u;
                bCmd.addressResolutionFlags              = 0u;

                rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &bCmd);
                assetBuildStaging_[frameIndex].push_back(std::move(blasInfoSt));
                scratchOffset += job.singleBlasScratchSize;

                curSingleBlasPatches.push_back(AddrPatchGpu{job.infoId, newBlasCursor});
                ++newBlasCursor;
            }

            assetEntries_[job.infoId].built = true;
            newClasCursor += job.clusterCount;
            builtAny = true;
            pendingAssetBuilds_.pop_front();
        }

        if (builtAny) {
            recordBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

            dispatchAddrPatch(frameIndex, curClusterPatches,
                assetNewClasAddrsOut_[frameIndex], clasAddrBuffer_, cmd, patchStaging_[frameIndex]);
            dispatchAddrPatch(frameIndex, curSingleBlasPatches,
                assetNewSingleBlasOut_[frameIndex], singleBlasAddrBuffer_, cmd, patchStaging_[frameIndex]);

            // Save patch lists so the OTHER frame-in-flight copies the exact same addresses next frame!
            prevFrameClusterPatches_.insert(prevFrameClusterPatches_.end(), curClusterPatches.begin(), curClusterPatches.end());
            prevFrameSingleBlasPatches_.insert(prevFrameSingleBlasPatches_.end(), curSingleBlasPatches.begin(), curSingleBlasPatches.end());

            recordBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

            markPtlasDirty(true);
        }

        return builtAny || patchedAny;
    }

    uint32_t ClasPtlasPackage::beginDynamicRingFrame(uint32_t frameIndex, const Command& cmd) {
        currentRingIdx_      = static_cast<uint32_t>(frameCounter_ % MAX_SKINNED_RING_FRAMES);
        ++frameCounter_;

        cpuDynClusterCursor_ = 0u;
        cpuDynVertCursor_    = 0u;
        cpuDynBlasCount_     = 0u;
        frameDynamicMaxBlas_ = 0u;
        frameHasDynamicWork_ = false;

        deformTaskStaging_[frameIndex].reset();
        deformBlasInfoStaging_[frameIndex].reset();
        deformScatterStaging_[frameIndex].reset();

        vkCmdFillBuffer(cmd.vkCommandBuffer, dynCountersBuffer_.getVkBuffer(frameIndex), 0u, VK_WHOLE_SIZE, 0u);
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

        // 1. Cross-frame sync: copy previous frame's scattered dynamic Cluster-BLAS addresses into THIS frame's
        //    meshDynamicBlasBuffer_[frameIndex] & geoDynamicBlasBuffer_[frameIndex] BEFORE skeleton_lod_cut runs!
        const uint32_t prevFrame = (frameIndex + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        if (prevFrameHadDynamicWork_ && prevFrameDynamicMaxBlas_ > 0u) {
            ScatterDynBlasPush prevPc{};
            prevPc.srcBlasAddr     = dynBlasOutAddrs_[prevFrame].address;
            prevPc.scatterAddr     = dynBlasScatterBuffer_.getVkDeviceAddress(prevFrame);
            prevPc.countAddr       = dynCountersBuffer_.getVkDeviceAddress(prevFrame);
            prevPc.meshDynBlasAddr = meshDynamicBlasBuffer_.getVkDeviceAddress(frameIndex);
            prevPc.geoDynBlasAddr  = geoDynamicBlasBuffer_.getVkDeviceAddress(frameIndex);
            prevPc.maxEntries      = prevFrameDynamicMaxBlas_;
            prevPc.countWordIndex  = 1u;

            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, scatterDynBlasPipe_.getVkPipeline());
            vkCmdPushConstants(cmd.vkCommandBuffer, scatterDynBlasLayout_,
                VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ScatterDynBlasPush), &prevPc);
            vkCmdDispatch(cmd.vkCommandBuffer, (prevFrameDynamicMaxBlas_ + 63u) / 64u, 1u, 1u);

            recordBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }

        // 2. Apply deduplicated dynamic BLAS clears AFTER prevFrame sync so destroyed meshes/geos ALWAYS stay 0!
        bool clearedAny = false;
        if (!pendingClearMeshDynBlas_[frameIndex].empty()) {
            auto& list = pendingClearMeshDynBlas_[frameIndex];
            std::sort(list.begin(), list.end());
            list.erase(std::unique(list.begin(), list.end()), list.end());
            for (uint32_t mid : list) {
                vkCmdFillBuffer(cmd.vkCommandBuffer, meshDynamicBlasBuffer_.getVkBuffer(frameIndex),
                    static_cast<VkDeviceSize>(mid) * sizeof(uint64_t), sizeof(uint64_t), 0u);
            }
            list.clear();
            clearedAny = true;
        }
        if (!pendingClearGeoDynBlas_[frameIndex].empty()) {
            auto& list = pendingClearGeoDynBlas_[frameIndex];
            std::sort(list.begin(), list.end());
            list.erase(std::unique(list.begin(), list.end()), list.end());
            for (uint32_t gid : list) {
                vkCmdFillBuffer(cmd.vkCommandBuffer, geoDynamicBlasBuffer_.getVkBuffer(frameIndex),
                    static_cast<VkDeviceSize>(gid) * sizeof(uint64_t), sizeof(uint64_t), 0u);
            }
            list.clear();
            clearedAny = true;
        }
        if (clearedAny) {
            recordBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }

        return currentRingIdx_;
    }

    void ClasPtlasPackage::recordDeformClusterGather(
        uint32_t frameIndex,
        const std::vector<DeformClasBuildRequest>& deformRequests,
        const GeometryPackage& geometries,
        const Command& cmd) {
        if (deformRequests.empty()) return;

        std::vector<DeformClusterTaskGpu> tasks;
        std::vector<VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV> blasInfos;
        std::vector<BlasScatterEntryGpu> scatterEntries;

        for (const auto& req : deformRequests) {
            if (!geometries.isAlive(req.geometryInfoId)) continue;
            if (req.geometryInfoId >= assetEntries_.size() ||
                !assetEntries_[req.geometryInfoId].alive ||
                !assetEntries_[req.geometryInfoId].built ||
                !assetEntries_[req.geometryInfoId].isTemplate) continue;
            const GeometryInfo& gInfo = geometries.getGeometryInfo(req.geometryInfoId);

            // Use level-0 leaf clusters for deformable surfaces (water/cloth preserve full silhouette detail!)
            const uint32_t clusterCount = std::max(1u, gInfo.leafClusterCount);
            if (cpuDynBlasCount_ + 1u > kMaxDynBlasPerFrame) break;
            if (cpuDynClusterCursor_ + clusterCount > kMaxDynClustersPerFrame) break;

            uint32_t vertsNeeded = 0u;
            for (uint32_t c = 0u; c < clusterCount; ++c) {
                vertsNeeded += geometries.getClusterNode(gInfo.clusterOffset + c).vertexCount;
            }
            if (cpuDynVertCursor_ + vertsNeeded > kMaxDynVertsPerFrame) break;

            const uint32_t firstInstIdx = cpuDynClusterCursor_;
            for (uint32_t c = 0u; c < clusterCount; ++c) {
                const ClusterNodeId cid = gInfo.clusterOffset + c;
                const ClusterDagNodeGpu& cn = geometries.getClusterNode(cid);

                DeformClusterTaskGpu task{};
                task.deformedSourceVertAddr = req.deformedSourceVertAddr;
                task.dagClusterId           = cid;
                task.dynVertBase            = cpuDynVertCursor_;
                task.dynClusterSlot         = cpuDynClusterCursor_;
                task.instantiateIdx         = cpuDynClusterCursor_;
                tasks.push_back(task);

                cpuDynVertCursor_    += cn.vertexCount;
                cpuDynClusterCursor_ += 1u;
            }

            VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV bInfo{};
            bInfo.clusterReferencesCount  = clusterCount;
            bInfo.clusterReferencesStride = sizeof(uint64_t);
            bInfo.clusterReferences       = dynClasOutAddrs_[frameIndex].address +
                                            static_cast<VkDeviceSize>(firstInstIdx) * sizeof(uint64_t);
            blasInfos.push_back(bInfo);

            scatterEntries.push_back(BlasScatterEntryGpu{
                .dstIndex = req.dstIndex,
                .kind     = req.isMeshInstance ? 0u : 1u
            });
            ++cpuDynBlasCount_;
        }

        if (tasks.empty()) return;

        // Upload DeformClusterTaskGpu, VkClasBuildBlasInfo, BlasScatterEntryGpu, and seed dynCountersBuffer_!
        deformTaskStaging_[frameIndex].emplace(
            static_cast<uint32_t>(tasks.size()),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        std::memcpy(deformTaskStaging_[frameIndex]->pMemory, tasks.data(), sizeof(DeformClusterTaskGpu) * tasks.size());

        deformBlasInfoStaging_[frameIndex].emplace(
            static_cast<uint32_t>(blasInfos.size()), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        std::memcpy(deformBlasInfoStaging_[frameIndex]->pMemory, blasInfos.data(),
            sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV) * blasInfos.size());
        deformBlasInfoStaging_[frameIndex]->recordCopyTo(
            dynBlasInfosBuffer_.getBuffer(frameIndex), static_cast<uint32_t>(blasInfos.size()), cmd);

        deformScatterStaging_[frameIndex].emplace(
            static_cast<uint32_t>(scatterEntries.size()), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        std::memcpy(deformScatterStaging_[frameIndex]->pMemory, scatterEntries.data(),
            sizeof(BlasScatterEntryGpu) * scatterEntries.size());
        deformScatterStaging_[frameIndex]->recordCopyTo(
            dynBlasScatterBuffer_.getBuffer(frameIndex), static_cast<uint32_t>(scatterEntries.size()), cmd);

        // Seed GPU counters [0]=instCount, [1]=blasCount, [2]=vertCursor, [3]=clusterCursor so SkeletonPackage
        // (running immediately after in Stage 2B) atomically appends after DeformPackage with ZERO collision!
        const uint32_t seedCounters[4] = {
            cpuDynClusterCursor_, cpuDynBlasCount_, cpuDynVertCursor_, cpuDynClusterCursor_
        };
        vkCmdUpdateBuffer(cmd.vkCommandBuffer, dynCountersBuffer_.getVkBuffer(frameIndex), 0u, sizeof(seedCounters), seedCounters);

        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

        DeformGatherPush pc{};
        pc.taskBufAddr           = deformTaskStaging_[frameIndex]->address;
        pc.ringDynVertBaseAddr   = ringDynVertices_[currentRingIdx_].address;
        pc.ringDynHeaderBaseAddr = ringDynHeaders_[currentRingIdx_].address;
        pc.taskCount             = static_cast<uint32_t>(tasks.size());
        pc.ringIndex             = currentRingIdx_;

        const VkDescriptorSet ds = deformGatherDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, deformGatherPipe_.getVkPipeline());
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            deformGatherDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
        vkCmdPushConstants(cmd.vkCommandBuffer, deformGatherDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformGatherPush), &pc);
        vkCmdDispatch(cmd.vkCommandBuffer, pc.taskCount, 1u, 1u);

        frameDynamicMaxBlas_ = std::max(frameDynamicMaxBlas_, cpuDynBlasCount_);
        frameHasDynamicWork_ = true;
    }

    void ClasPtlasPackage::recordDynamicClasAndBlasBuilds(
        uint32_t frameIndex, bool hasSkeletonDynamicWork, const Command& cmd) {
        const bool anyThisFrame = frameHasDynamicWork_ || hasSkeletonDynamicWork;
        if (!anyThisFrame) {
            prevFrameHadDynamicWork_ = false;
            prevFrameDynamicMaxBlas_ = 0u;
            return;
        }

        // 2. Barrier: deform_gather_clusters / skeleton_skin_clusters writes -> Indirect CLAS Instantiate
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

        const uint32_t maxBlasThisFrame = std::min(kMaxDynBlasPerFrame, std::max(1u, frameDynamicMaxBlas_));

        // 3. Indirect INSTANTIATE_TRIANGLE_CLUSTER_NV (instantiates ALL deformed + skinned clusters in 1 GPU call!)
        VkClusterAccelerationStructureTriangleClusterInputNV instTriIn{};
        instTriIn.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV;
        instTriIn.vertexFormat                  = VK_FORMAT_R32G32B32_SFLOAT;
        instTriIn.maxGeometryIndexValue         = 0u;
        instTriIn.maxClusterUniqueGeometryCount = 1u;
        instTriIn.maxClusterTriangleCount       = CLUSTER_MAX_TRIANGLES;
        instTriIn.maxClusterVertexCount         = CLUSTER_MAX_VERTICES;
        instTriIn.maxTotalTriangleCount         = kMaxDynClustersPerFrame * CLUSTER_MAX_TRIANGLES;
        instTriIn.maxTotalVertexCount           = kMaxDynVertsPerFrame;
        instTriIn.minPositionTruncateBitCount   = 0u;

        VkClusterAccelerationStructureCommandsInfoNV instCmd{};
        instCmd.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
        instCmd.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        instCmd.input.maxAccelerationStructureCount = kMaxDynClustersPerFrame;
        instCmd.input.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        instCmd.input.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV;
        instCmd.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        instCmd.input.opInput.pTriangleClusters     = &instTriIn;
        instCmd.dstImplicitData                     = ringDynClasStorage_[currentRingIdx_].address;
        instCmd.scratchData                         = clasScratch_[frameIndex]->address;
        instCmd.dstAddressesArray.deviceAddress     = dynClasOutAddrs_[frameIndex].address;
        instCmd.dstAddressesArray.stride            = sizeof(uint64_t);
        instCmd.dstAddressesArray.size              = static_cast<VkDeviceSize>(kMaxDynClustersPerFrame) * sizeof(uint64_t);
        instCmd.srcInfosArray.deviceAddress         = dynInstInfosBuffer_.getVkDeviceAddress(frameIndex);
        instCmd.srcInfosArray.stride                = sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV);
        instCmd.srcInfosArray.size                  = static_cast<VkDeviceSize>(kMaxDynClustersPerFrame) *
                                                      sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV);
        instCmd.srcInfosCount                       = dynCountersBuffer_.getVkDeviceAddress(frameIndex); // word 0 = instCount
        instCmd.addressResolutionFlags              = 0u; // srcInfosCount is direct VkDeviceAddress of uint32_t count

        rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &instCmd);

        // 4. Barrier: Triangle-CLAS Instantiation -> Cluster-BLAS Build (reuses scratch safely!)
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        // 5. Indirect BUILD_CLUSTERS_BOTTOM_LEVEL_NV for ALL deformed + skinned Cluster-BLASes!
        VkClusterAccelerationStructureClustersBottomLevelInputNV blasIn{};
        blasIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
        blasIn.maxTotalClusterCount                   = kMaxDynClustersPerFrame;
        blasIn.maxClusterCountPerAccelerationStructure = 4096u;

        VkClusterAccelerationStructureCommandsInfoNV blasCmd{};
        blasCmd.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
        blasCmd.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        blasCmd.input.maxAccelerationStructureCount = maxBlasThisFrame;
        blasCmd.input.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        blasCmd.input.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
        blasCmd.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        blasCmd.input.opInput.pClustersBottomLevel  = &blasIn;
        blasCmd.dstImplicitData                     = ringDynBlasStorage_[currentRingIdx_].address;
        blasCmd.scratchData                         = clasScratch_[frameIndex]->address;
        blasCmd.dstAddressesArray.deviceAddress     = dynBlasOutAddrs_[frameIndex].address;
        blasCmd.dstAddressesArray.stride            = sizeof(uint64_t);
        blasCmd.dstAddressesArray.size              = static_cast<VkDeviceSize>(kMaxDynBlasPerFrame) * sizeof(uint64_t);
        blasCmd.srcInfosArray.deviceAddress         = dynBlasInfosBuffer_.getVkDeviceAddress(frameIndex);
        blasCmd.srcInfosArray.stride                = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
        blasCmd.srcInfosArray.size                  = static_cast<VkDeviceSize>(kMaxDynBlasPerFrame) *
                                                      sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
        blasCmd.srcInfosCount                       = dynCountersBuffer_.getVkDeviceAddress(frameIndex) + sizeof(uint32_t); // word 1 = blasCount
        blasCmd.addressResolutionFlags              = 0u; // srcInfosCount is direct VkDeviceAddress of uint32_t count

        rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &blasCmd);

        // 6. Scatter newly built dynamic Cluster-BLAS addresses into meshDynamicBlasBuffer_[frameIndex] / geoDynamicBlasBuffer_[frameIndex]
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

        ScatterDynBlasPush curPc{};
        curPc.srcBlasAddr     = dynBlasOutAddrs_[frameIndex].address;
        curPc.scatterAddr     = dynBlasScatterBuffer_.getVkDeviceAddress(frameIndex);
        curPc.countAddr       = dynCountersBuffer_.getVkDeviceAddress(frameIndex);
        curPc.meshDynBlasAddr = meshDynamicBlasBuffer_.getVkDeviceAddress(frameIndex);
        curPc.geoDynBlasAddr  = geoDynamicBlasBuffer_.getVkDeviceAddress(frameIndex);
        curPc.maxEntries      = maxBlasThisFrame;
        curPc.countWordIndex  = 1u;

        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, scatterDynBlasPipe_.getVkPipeline());
        vkCmdPushConstants(cmd.vkCommandBuffer, scatterDynBlasLayout_,
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ScatterDynBlasPush), &curPc);
        vkCmdDispatch(cmd.vkCommandBuffer, (maxBlasThisFrame + 63u) / 64u, 1u, 1u);

        prevFrameHadDynamicWork_ = true;
        prevFrameDynamicMaxBlas_ = maxBlasThisFrame;
        markDynamicPtlasDirty();
    }

    void ClasPtlasPackage::recordStaticMultiLevelCutAndBlas(
        uint32_t frameIndex,
        uint32_t meshHighWater,
        const glm::vec3& camPos,
        float fovRadians,
        const RayTracingConfig& rtCfg,
        const Command& cmd) {
        if (staticCutDirtyFrames_ == 0u || meshHighWater == 0u) return;

        // 1. Reset static-cut counters
        vkCmdFillBuffer(cmd.vkCommandBuffer, staticCutCountersBuffer_.getVkBuffer(frameIndex), 0u, VK_WHOLE_SIZE, 0u);
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

        // 2. Run watertight Cluster-DAG cut for all multi-level static & rigid-attached instances
        const float fovTan = 2.0f * std::tan(std::clamp(fovRadians, 0.05f, 3.0f) * 0.5f);
        StaticCutPush pc{};
        pc.camPosAndFovTan    = glm::vec4(camPos, fovTan);
        pc.clusterRefPoolAddr = staticCutRefPoolBuffer_.getVkDeviceAddress(frameIndex);
        pc.meshHighWater      = meshHighWater;
        pc.maxBlasBuilds      = kMaxStaticCutBlas;
        pc.maxClusterRefs     = kMaxStaticCutRefs;
        pc.screenHeight       = static_cast<float>(std::max(1u, vkExtent2D.height));
        pc.baseErrorPx        = std::max(0.15f, rtCfg.lodErrorPixels);
        pc.globalLodScale     = std::exp2(std::clamp(rtCfg.lodBias, -3.0f, 3.0f));
        pc.flags              = (rtCfg.enableLod ? 1u : 0u) | (rtCfg.enableDistanceCulling ? 2u : 0u);

        const VkDescriptorSet ds = staticCutDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, staticCutPipe_.getVkPipeline());
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            staticCutDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
        vkCmdPushConstants(cmd.vkCommandBuffer, staticCutDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(StaticCutPush), &pc);
        vkCmdDispatch(cmd.vkCommandBuffer, (meshHighWater + 63u) / 64u, 1u, 1u);

        // 3. Barrier -> Indirect BUILD_CLUSTERS_BOTTOM_LEVEL_NV for all multi-level static cuts!
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

        VkClusterAccelerationStructureClustersBottomLevelInputNV blasIn{};
        blasIn.sType                                  = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_CLUSTERS_BOTTOM_LEVEL_INPUT_NV;
        blasIn.maxTotalClusterCount                   = kMaxStaticCutRefs;
        blasIn.maxClusterCountPerAccelerationStructure = 4096u;

        VkClusterAccelerationStructureCommandsInfoNV bCmd{};
        bCmd.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
        bCmd.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
        bCmd.input.maxAccelerationStructureCount = kMaxStaticCutBlas;
        bCmd.input.flags                         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        bCmd.input.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV;
        bCmd.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
        bCmd.input.opInput.pClustersBottomLevel  = &blasIn;
        bCmd.dstImplicitData                     = staticCutBlasStorage_[frameIndex].address;
        bCmd.scratchData                         = clasScratch_[frameIndex]->address;
        bCmd.dstAddressesArray.deviceAddress     = staticCutBlasAddrsBuffer_.getVkDeviceAddress(frameIndex);
        bCmd.dstAddressesArray.stride            = sizeof(uint64_t);
        bCmd.dstAddressesArray.size              = static_cast<VkDeviceSize>(kMaxStaticCutBlas) * sizeof(uint64_t);
        bCmd.srcInfosArray.deviceAddress         = staticCutBlasInfosBuffer_.getVkDeviceAddress(frameIndex);
        bCmd.srcInfosArray.stride                = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
        bCmd.srcInfosArray.size                  = static_cast<VkDeviceSize>(kMaxStaticCutBlas) *
                                                   sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
        bCmd.srcInfosCount                       = staticCutCountersBuffer_.getVkDeviceAddress(frameIndex); // word 0 = blasBuildCount
        bCmd.addressResolutionFlags              = 0u; // srcInfosCount is direct VkDeviceAddress of uint32_t count

        rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &bCmd);
        --staticCutDirtyFrames_;
        staticPtlasDirtyFrames_ = std::max(staticPtlasDirtyFrames_, 1u);
    }

    void ClasPtlasPackage::checkCameraLodDirty(
        const glm::vec3& camPos, float fovRadians, const RayTracingConfig& rtCfg, bool hasMultiLevelAssets) {
        if (!hasMultiLevelAssets) return;
        const bool moved       = (lastLodFovRad_ < 0.0f) || (glm::distance(camPos, lastLodCamPos_) > 0.12f);
        const bool fovChanged  = (std::abs(fovRadians - lastLodFovRad_) > 0.008f);
        const bool cfgChanged  = (rtCfg.enableLod != lastEnableLod_) ||
                                 (rtCfg.enableDistanceCulling != lastEnableCull_) ||
                                 (std::abs(rtCfg.lodBias - lastLodBias_) > 1e-4f) ||
                                 (std::abs(rtCfg.lodErrorPixels - lastLodErrorPx_) > 1e-4f);
        if (moved || fovChanged || cfgChanged) {
            lastLodCamPos_  = camPos;
            lastLodFovRad_  = fovRadians;
            lastEnableLod_  = rtCfg.enableLod;
            lastEnableCull_ = rtCfg.enableDistanceCulling;
            lastLodBias_    = rtCfg.lodBias;
            lastLodErrorPx_ = rtCfg.lodErrorPixels;
            markPtlasDirty(true);
        }
    }

    void ClasPtlasPackage::processTelemetryReadbacks(uint32_t frameIndex) {
        if (countersSubmitted_[frameIndex]) {
            const uint32_t* c = clasCountersBuffer_.data(frameIndex);
            latestLodStats_.totalActive          = c[0];
            latestLodStats_.staticInstances      = c[1];
            latestLodStats_.deformInstances      = c[2];
            latestLodStats_.skeletonInstances    = c[3];
            latestLodStats_.shadowOnlyCount      = c[4];
            latestLodStats_.culledCount          = c[5];
            latestLodStats_.staticMultiLevelBlas = c[6];
            // Populate legacy lodCounts[0] so existing soak/metrics checks see active visible geometry
            latestLodStats_.lodCounts[0]         = c[1] + c[2] + c[3];
            latestLodStats_.lodCounts[1]         = c[6];
            latestLodStats_.lodCounts[2]         = c[2];
            latestLodStats_.lodCounts[3]         = c[3];
            countersSubmitted_[frameIndex] = false;
        }
        if (deformBitsSubmitted_[frameIndex]) {
            const uint32_t* bits = activeDeformBitsBuffer_.data(frameIndex);
            std::memcpy(latestActiveDeformBits_.data(), bits, sizeof(uint32_t) * deformBitWords_);
            hasDeformActiveBitsSnapshot_ = true;
            deformBitsSubmitted_[frameIndex] = false;
        }
    }

    bool ClasPtlasPackage::isDeformGeoActive(GeometryInfoId geoId) const {
        if (!hasDeformActiveBitsSnapshot_) return true;
        const uint32_t word = geoId >> 5u;
        if (word >= latestActiveDeformBits_.size()) return false;
        return (latestActiveDeformBits_[word] & (1u << (geoId & 31u))) != 0u;
    }

    void ClasPtlasPackage::recordPtlasBuild(
        uint32_t frameIndex,
        uint32_t meshHighWater,
        const glm::vec3& camPos,
        float fovRadians,
        const RayTracingConfig& rtCfg,
        const Command& cmd) {
        const bool needBuild = (ptlasDirtyFrames_ > 0u) || !ptlasInitialized_[frameIndex];
        if (!needBuild) return;

        const uint32_t prevFrame   = (frameIndex + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        const bool hasPrevPtlas    = ptlasInitialized_[prevFrame];
        const bool fullStatic      = (!ptlasInitialized_[frameIndex]) || (!hasPrevPtlas) || (staticPtlasDirtyFrames_ > 0u);
        const bool includeHlod     = fullStatic || (hlodDirtyFrames_ > 0u);

        std::array<uint32_t, 8u> mask = dirtyStaticMask_[frameIndex];
        if (fullStatic) {
            mask.fill(0xFFFFFFFFu);
        }
        uint32_t dirtyPartCount = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t v = mask[w];
            while (v) { v &= (v - 1u); ++dirtyPartCount; }
        }
        latestLodStats_.lastDirtyStaticPartitions = dirtyPartCount;

        // 1. Zero PTLAS indirect command buffer + telemetry + active deform bitmask
        vkCmdFillBuffer(cmd.vkCommandBuffer, ptlasIndirectCmdBuffer_.getVkBuffer(frameIndex), 0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd.vkCommandBuffer, clasCountersBuffer_.getVkBuffer(frameIndex),     0u, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(cmd.vkCommandBuffer, activeDeformBitsBuffer_.getVkBuffer(frameIndex), 0u, VK_WHOLE_SIZE, 0u);

        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT);

        // 2. Dispatch ptlas_build_instances.comp (skips every clean spatial static & HLOD partition!)
        if (meshHighWater > 0u) {
            const float fovTan = 2.0f * std::tan(std::clamp(fovRadians, 0.05f, 3.0f) * 0.5f);
            PtlasBuildPush pc{};
            pc.camPosAndFovTan   = glm::vec4(camPos, fovTan);
            pc.writeInstBaseAddr = ptlasWriteInstBuffer_.getVkDeviceAddress(frameIndex);
            pc.meshHighWater     = meshHighWater;
            pc.maxWriteInstances = maxMeshes_;
            pc.globalLodScale    = std::exp2(std::clamp(rtCfg.lodBias, -3.0f, 3.0f));
            pc.flags             = (rtCfg.enableLod ? 1u : 0u) |
                                   (rtCfg.enableDistanceCulling ? 2u : 0u) |
                                   (fullStatic ? 4u : 0u) |
                                   (includeHlod ? 8u : 0u);
            pc.dirtyStaticMask0  = glm::uvec4(mask[0], mask[1], mask[2], mask[3]);
            pc.dirtyStaticMask1  = glm::uvec4(mask[4], mask[5], mask[6], mask[7]);

            const VkDescriptorSet ds = ptlasBuildDescrSet_.getVkDescriptorSet(frameIndex);
            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, ptlasBuildPipe_.getVkPipeline());
            vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                ptlasBuildDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
            vkCmdPushConstants(cmd.vkCommandBuffer, ptlasBuildDescrSet_.getVkPipelineLayout(),
                VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(PtlasBuildPush), &pc);
            vkCmdDispatch(cmd.vkCommandBuffer, (meshHighWater + 63u) / 64u, 1u, 1u);

            countersSubmitted_[frameIndex]   = true;
            deformBitsSubmitted_[frameIndex] = true;
        }

        // 3. Barrier: Compute PTLAS instance & indirect command writes -> PTLAS Build + Host Read
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_HOST_BIT,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);

        // 4. Execute vkCmdBuildPartitionedAccelerationStructuresNV!
        //    When hasPrevPtlas && !fullStatic, ALL clean spatial partitions are preserved verbatim in hardware!
        VkBuildPartitionedAccelerationStructureInfoNV buildInfo{};
        buildInfo.sType                        = VK_STRUCTURE_TYPE_BUILD_PARTITIONED_ACCELERATION_STRUCTURE_INFO_NV;
        buildInfo.input                        = ptlasInputTemplate_;
        buildInfo.srcAccelerationStructureData = (hasPrevPtlas && !fullStatic) ? ptlasBuffers_[prevFrame].address : 0u;
        buildInfo.dstAccelerationStructureData = ptlasBuffers_[frameIndex].address;
        buildInfo.scratchData                  = ptlasScratch_[frameIndex].address;
        buildInfo.srcInfos                     = ptlasIndirectCmdBuffer_.getVkDeviceAddress(frameIndex);
        buildInfo.srcInfosCount                = ptlasIndirectCmdBuffer_.getVkDeviceAddress(frameIndex) + 24u; // offsetof(cmdCount)

        rtProcs.vkCmdBuildPartitionedAccelerationStructuresNV(cmd.vkCommandBuffer, &buildInfo);

        ptlasInitialized_[frameIndex] = true;
        dirtyStaticMask_[frameIndex].fill(0u);
        if (ptlasDirtyFrames_ > 0u)       --ptlasDirtyFrames_;
        if (staticPtlasDirtyFrames_ > 0u) --staticPtlasDirtyFrames_;
        if (hlodDirtyFrames_ > 0u)        --hlodDirtyFrames_;
    }

    std::string ClasPtlasPackage::formatLodSummary() const {
        if (latestLodStats_.totalActive == 0u) return "";
        char buf[192];
        std::snprintf(buf, sizeof(buf),
            "CLAS:[St:%u(DAG:%u) Def:%u Skel:%u S:%u C:%u]",
            latestLodStats_.staticInstances,
            latestLodStats_.staticMultiLevelBlas,
            latestLodStats_.deformInstances,
            latestLodStats_.skeletonInstances,
            latestLodStats_.shadowOnlyCount,
            latestLodStats_.culledCount);
        return std::string(buf);
    }

} // namespace Lynn::Core
