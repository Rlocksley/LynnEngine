#include "AccelerationStructurePackage.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {

    namespace {
        void recordMemoryBarrier2(VkCommandBuffer cmd,
                                  VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                  VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            VkMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            b.srcStageMask = srcStage;
            b.srcAccessMask = srcAccess;
            b.dstStageMask = dstStage;
            b.dstAccessMask = dstAccess;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    }

    AccelerationStructurePackage::AccelerationStructurePackage(
        uint32_t maxMeshes,
        uint32_t maxGeometryInfos,
        VkDeviceSize blasScratchBudgetBytes,
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const IBufferResource& pipeInfoBuffer)
        : maxMeshes_(std::max(1u, maxMeshes)),
          maxGeometryInfos_(std::max(1u, maxGeometryInfos)),
          deformBitWords_((std::max(1u, maxGeometryInfos) + 31u) / 32u),
          scratchAlign_(std::max<VkDeviceSize>(256u, accelStructProps.minAccelerationStructureScratchOffsetAlignment)),
          blasScratchBudget_(std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, blasScratchBudgetBytes)),
          tlasInstanceBuffer_(
              std::max(1u, maxMeshes),
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
              16u,
              MAX_FRAMES_IN_FLIGHT),
          meshLodRuntimeBuffer_(
              std::max(1u, maxMeshes),
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              16u,
              MAX_FRAMES_IN_FLIGHT),
          lodCountersBuffer_(8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          deformGeoMapBuffer_(std::max(1u, maxGeometryInfos), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          activeDeformBitsBuffer_((std::max(1u, maxGeometryInfos) + 31u) / 32u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          latestActiveDeformBits_((std::max(1u, maxGeometryInfos) + 31u) / 32u, 0u) {

        for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            std::memset(lodCountersBuffer_.data(f), 0, sizeof(uint32_t) * 8u);
            std::fill_n(deformGeoMapBuffer_.data(f), maxGeometryInfos_, INVALID_INDEX);
            std::memset(activeDeformBitsBuffer_.data(f), 0, sizeof(uint32_t) * deformBitWords_);
            lodCountersSubmitted_[f] = false;
            deformBitsSubmitted_[f] = false;

            blasScratchBuffers_[f] = std::make_shared<Buffer<uint8_t>>(
                static_cast<uint32_t>(blasScratchBudget_),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                scratchAlign_);

            VkQueryPoolCreateInfo qp{};
            qp.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qp.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
            qp.queryCount = kMaxCompactionQueriesPerFrame;
            LYNN_CHECK_VULKAN(
                vkCreateQueryPool(vkDevice, &qp, nullptr, &compactionQueryPools_[f]),
                "AccelerationStructurePackage", "vkCreateQueryPool(compaction)");
        }

        // Zero-initialize per-frame MeshLodRuntime buffers so hysteresis bit4 starts at 0 (uninitialized)
        {
            Command initCmd;
            initCmd.begin();
            for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                vkCmdFillBuffer(initCmd.vkCommandBuffer, meshLodRuntimeBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            }
            recordMemoryBarrier2(initCmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            initCmd.end();
            initCmd.submit();
            initCmd.waitForFence();
        }

        initTlasResources();
        createTlasBuildComputePipe(transforms, meshes, geometries, pipeInfoBuffer);
    }

    AccelerationStructurePackage::~AccelerationStructurePackage() {
        for (auto& entry : blasEntries_) {
            if (entry.handle != VK_NULL_HANDLE) {
                rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, entry.handle, nullptr);
                entry.handle = VK_NULL_HANDLE;
            }
            entry.storage.reset();
        }
        for (auto& c : pendingCompactions_) {
            if (c.dstHandle != VK_NULL_HANDLE) {
                rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, c.dstHandle, nullptr);
            }
            c.dstStorage.reset();
        }
        for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            for (auto& c : inFlightCompactions_[f]) {
                if (c.dstHandle != VK_NULL_HANDLE) {
                    rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, c.dstHandle, nullptr);
                }
                c.dstStorage.reset();
            }
            inFlightCompactions_[f].clear();
            if (tlas_[f] != VK_NULL_HANDLE) {
                rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, tlas_[f], nullptr);
                tlas_[f] = VK_NULL_HANDLE;
            }
            tlasStorage_[f].reset();
            tlasScratch_[f].reset();
            if (compactionQueryPools_[f] != VK_NULL_HANDLE) {
                vkDestroyQueryPool(vkDevice, compactionQueryPools_[f], nullptr);
                compactionQueryPools_[f] = VK_NULL_HANDLE;
            }
            blasScratchBuffers_[f].reset();
        }
    }

    void AccelerationStructurePackage::initTlasResources() {
        VkAccelerationStructureGeometryInstancesDataKHR instData{};
        instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instData.arrayOfPointers = VK_FALSE;

        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geom.geometry.instances = instData;

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
        buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        buildInfo.geometryCount = 1u;
        buildInfo.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        rtProcs.vkGetAccelerationStructureBuildSizesKHR(
            vkDevice, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &buildInfo, &maxMeshes_, &sizes);

        const VkDeviceSize asSize = alignUp(std::max<VkDeviceSize>(256u, sizes.accelerationStructureSize), 256u);
        const VkDeviceSize scratchSize = alignUp(std::max<VkDeviceSize>(256u, sizes.buildScratchSize), scratchAlign_);

        for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            tlasStorage_[f] = std::make_unique<Buffer<uint8_t>>(
                static_cast<uint32_t>(asSize),
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                256u);

            tlasScratch_[f] = std::make_unique<Buffer<uint8_t>>(
                static_cast<uint32_t>(scratchSize),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                scratchAlign_);

            VkAccelerationStructureCreateInfoKHR ci{};
            ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            ci.buffer = tlasStorage_[f]->vkBuffer;
            ci.offset = 0u;
            ci.size = asSize;
            ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

            LYNN_CHECK_VULKAN(
                rtProcs.vkCreateAccelerationStructureKHR(vkDevice, &ci, nullptr, &tlas_[f]),
                "AccelerationStructurePackage::initTlasResources", "vkCreateAccelerationStructureKHR");
            tlasInitialized_[f] = false;
        }
    }

    void AccelerationStructurePackage::createTlasBuildComputePipe(
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const IBufferResource& pipeInfoBuffer) {
        tlasBuildDescrSet_
            .addStorageBuffer(0u, transforms.getTransformBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, meshes.getMeshBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, geometries.getGeometryInfoBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, pipeInfoBuffer, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(4u, tlasInstanceBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(5u, meshLodRuntimeBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(6u, lodCountersBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(7u, deformGeoMapBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(8u, activeDeformBitsBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(TlasBuildPushConstants))
            .build();

        tlasBuildPipe_.create(tlasBuildDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name = "tlas_build_instances",
            .computeShader = "shader/tlas_build_instances.comp.spv"
        });
    }

    void AccelerationStructurePackage::onGeometryAdded(
        GeometryInfoId infoId, GeometryPackage& geometries, bool allowUpdate) {
        const GeometryInfo& info = geometries.getGeometryInfo(infoId);
        const uint32_t primitiveCount = info.indexCount / 3u;
        LYNN_ASSERT(primitiveCount > 0u && info.vertexCount > 0u,
            "AccelerationStructurePackage", "onGeometryAdded", "Empty triangle geometry.");

        VkAccelerationStructureGeometryTrianglesDataKHR tri{};
        tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        tri.vertexData.deviceAddress = info.vertexAddress;
        tri.vertexStride = sizeof(Vertex::Mesh);
        tri.maxVertex = info.vertexCount - 1u; // Exact Vulkan spec: highest vertex index!
        tri.indexType = VK_INDEX_TYPE_UINT32;
        tri.indexData.deviceAddress = info.indexAddress;

        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.geometry.triangles = tri;

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
        buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        buildInfo.flags = allowUpdate
            ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
            : (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);
        buildInfo.geometryCount = 1u;
        buildInfo.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        rtProcs.vkGetAccelerationStructureBuildSizesKHR(
            vkDevice, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &buildInfo, &primitiveCount, &sizes);

        const VkDeviceSize asSize = alignUp(std::max<VkDeviceSize>(256u, sizes.accelerationStructureSize), 256u);
        auto storage = std::make_shared<Buffer<uint8_t>>(
            static_cast<uint32_t>(asSize),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            256u);

        VkAccelerationStructureCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        ci.buffer = storage->vkBuffer;
        ci.offset = 0u;
        ci.size = asSize;
        ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            rtProcs.vkCreateAccelerationStructureKHR(vkDevice, &ci, nullptr, &handle),
            "AccelerationStructurePackage::onGeometryAdded", "vkCreateAccelerationStructureKHR");

        VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
        addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addrInfo.accelerationStructure = handle;
        const VkDeviceAddress blasAddr = rtProcs.vkGetAccelerationStructureDeviceAddressKHR(vkDevice, &addrInfo);
        LYNN_ASSERT(blasAddr != 0u, "AccelerationStructurePackage", "onGeometryAdded", "BLAS device address is 0.");

        if (infoId >= blasEntries_.size()) {
            blasEntries_.resize(static_cast<size_t>(infoId) + 1);
        }
        const VkDeviceSize alignedBuildScratch  = alignUp(std::max<VkDeviceSize>(256u, sizes.buildScratchSize), scratchAlign_);
        const VkDeviceSize alignedUpdateScratch = alignUp(std::max<VkDeviceSize>(256u, sizes.updateScratchSize), scratchAlign_);
        blasEntries_[infoId] = BlasEntry{
            .handle            = handle,
            .storage           = std::move(storage),
            .address           = blasAddr,
            .vertexAddress     = info.vertexAddress,
            .indexAddress      = info.indexAddress,
            .vertexCount       = info.vertexCount,
            .primitiveCount    = primitiveCount,
            .buildScratchSize  = alignedBuildScratch,
            .updateScratchSize = alignedUpdateScratch,
            .alive             = true,
            .allowUpdate       = allowUpdate,
            .builtOnce         = false
        };

        // Immediately publish BLAS address into GeometryInfo BEFORE Stage 1 copies it!
        geometries.setBlasAddress(infoId, blasAddr);

        pendingBuilds_.push_back(PendingBlasBuild{
            .infoId           = infoId,
            .vertexAddress    = info.vertexAddress,
            .indexAddress     = info.indexAddress,
            .vertexCount      = info.vertexCount,
            .primitiveCount   = primitiveCount,
            .buildScratchSize = alignedBuildScratch,
            .allowUpdate      = allowUpdate,
            .dstHandle        = handle
        });
        markTlasDirty();
    }

    void AccelerationStructurePackage::setDeformGeoRedirect(
        uint32_t frameIndex, GeometryInfoId baseId, GeometryInfoId deformedFrameId) {
        if (baseId >= maxGeometryInfos_) return;
        deformGeoMapBuffer_.data(frameIndex % MAX_FRAMES_IN_FLIGHT)[baseId] = deformedFrameId;
    }

    void AccelerationStructurePackage::clearDeformGeoRedirect(GeometryInfoId baseId) {
        if (baseId >= maxGeometryInfos_) return;
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            deformGeoMapBuffer_.data(f)[baseId] = INVALID_INDEX;
        }
    }

    void AccelerationStructurePackage::processDeformActiveBitsReadback(uint32_t frameIndex) {
        if (!deformBitsSubmitted_[frameIndex]) return;
        const uint32_t* src = activeDeformBitsBuffer_.data(frameIndex);
        std::memcpy(latestActiveDeformBits_.data(), src, sizeof(uint32_t) * deformBitWords_);
        hasDeformActiveBitsSnapshot_ = true;
        deformBitsSubmitted_[frameIndex] = false;
    }

    bool AccelerationStructurePackage::isDeformGeoActive(GeometryInfoId baseId) const {
        if (!hasDeformActiveBitsSnapshot_) return true;
        if (baseId >= maxGeometryInfos_) return false;
        const uint32_t word = baseId >> 5u;
        const uint32_t bit  = 1u << (baseId & 31u);
        return (latestActiveDeformBits_[word] & bit) != 0u;
    }

    void AccelerationStructurePackage::onGeometryRemoved(
        GeometryInfoId infoId, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        if (infoId == INVALID_INDEX || infoId >= blasEntries_.size()) return;
        BlasEntry& entry = blasEntries_[infoId];
        if (!entry.alive) return;

        std::erase_if(pendingBuilds_, [infoId](const PendingBlasBuild& b) { return b.infoId == infoId; });

        VkAccelerationStructureKHR oldHandle = entry.handle;
        std::shared_ptr<Buffer<uint8_t>> oldStorage = std::move(entry.storage);
        entry = BlasEntry{};

        if (oldHandle != VK_NULL_HANDLE || oldStorage) {
            deletionQueue.enqueue(frameIndex, [oldHandle, buf = std::move(oldStorage)]() mutable {
                if (oldHandle != VK_NULL_HANDLE) {
                    rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, oldHandle, nullptr);
                }
                buf.reset();
            });
        }
        markTlasDirty();
    }

    bool AccelerationStructurePackage::processCompactionReadbacks(
        uint32_t frameIndex, GeometryPackage& geometries, DeferredDeletionQueue& deletionQueue) {
        auto& queries = inFlightQueries_[frameIndex];
        if (queries.empty()) return false;

        std::vector<VkDeviceSize> compactSizes(queries.size(), 0u);
        const VkResult res = vkGetQueryPoolResults(
            vkDevice, compactionQueryPools_[frameIndex],
            0u, static_cast<uint32_t>(queries.size()),
            compactSizes.size() * sizeof(VkDeviceSize), compactSizes.data(),
            sizeof(VkDeviceSize),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

        bool anyCompacted = false;
        if (res == VK_SUCCESS) {
            std::vector<PendingCompactionCopy> readyCopies;
            for (size_t i = 0; i < queries.size(); ++i) {
                const auto& q = queries[i];
                if (q.infoId >= blasEntries_.size()) continue;
                BlasEntry& entry = blasEntries_[q.infoId];
                if (!entry.alive || entry.handle != q.srcHandle || !geometries.isAlive(q.infoId)) continue;

                const VkDeviceSize compactBytes = alignUp(std::max<VkDeviceSize>(256u, compactSizes[i]), 256u);
                // Only compact if it actually saves memory (> 4 KB)
                if (entry.storage && compactBytes + 4096u >= entry.storage->byteSize) continue;

                auto compactStorage = std::make_shared<Buffer<uint8_t>>(
                    static_cast<uint32_t>(compactBytes),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    256u);

                VkAccelerationStructureCreateInfoKHR ci{};
                ci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                ci.buffer = compactStorage->vkBuffer;
                ci.offset = 0u;
                ci.size = compactBytes;
                ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

                VkAccelerationStructureKHR compactHandle = VK_NULL_HANDLE;
                LYNN_CHECK_VULKAN(
                    rtProcs.vkCreateAccelerationStructureKHR(vkDevice, &ci, nullptr, &compactHandle),
                    "AccelerationStructurePackage::processCompactionReadbacks", "vkCreateAccelerationStructureKHR");

                VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
                addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
                addrInfo.accelerationStructure = compactHandle;
                const VkDeviceAddress compactAddr = rtProcs.vkGetAccelerationStructureDeviceAddressKHR(vkDevice, &addrInfo);

                PendingCompactionCopy copyOp{};
                copyOp.infoId     = q.infoId;
                copyOp.srcHandle  = entry.handle;
                copyOp.dstHandle  = compactHandle;
                copyOp.dstStorage = std::move(compactStorage);
                copyOp.dstAddress = compactAddr;
                readyCopies.push_back(std::move(copyOp));
            }

            if (!readyCopies.empty()) {
                // Execute compaction copies on an isolated command buffer before Stage 1 uploads,
                // then immediately publish the completed compact BLAS addresses into GeometryInfo
                // and retire the uncompacted source BLASes via DeferredDeletionQueue.
                Command compactCmd;
                compactCmd.begin();
                for (const auto& c : readyCopies) {
                    VkCopyAccelerationStructureInfoKHR copyInfo{};
                    copyInfo.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                    copyInfo.src = c.srcHandle;
                    copyInfo.dst = c.dstHandle;
                    copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                    rtProcs.vkCmdCopyAccelerationStructureKHR(compactCmd.vkCommandBuffer, &copyInfo);
                }
                compactCmd.end();
                compactCmd.submit();
                compactCmd.waitForFence();

                for (auto& c : readyCopies) {
                    BlasEntry& entry = blasEntries_[c.infoId];
                    VkAccelerationStructureKHR oldHandle = entry.handle;
                    std::shared_ptr<Buffer<uint8_t>> oldStorage = std::move(entry.storage);

                    entry.handle  = c.dstHandle;
                    entry.storage = std::move(c.dstStorage);
                    entry.address = c.dstAddress;
                    geometries.setBlasAddress(c.infoId, c.dstAddress);

                    deletionQueue.enqueue(frameIndex, [oldHandle, buf = std::move(oldStorage)]() mutable {
                        if (oldHandle != VK_NULL_HANDLE) {
                            rtProcs.vkDestroyAccelerationStructureKHR(vkDevice, oldHandle, nullptr);
                        }
                        buf.reset();
                    });
                    anyCompacted = true;
                }
            }
        }

        queries.clear();
        if (anyCompacted) {
            markTlasDirty();
        }
        return anyCompacted;
    }

    bool AccelerationStructurePackage::recordBlasBuildsAndCompactions(
        uint32_t frameIndex, const Command& cmd, DeferredDeletionQueue& deletionQueue) {
        auto& scratchBuf = blasScratchBuffers_[frameIndex];
        bool builtAny = false;

        // 1. Batched budgeted BLAS builds (per-frame scratch arena eliminates cross-frame scratch races!)
        if (!pendingBuilds_.empty()) {
            builtAny = true;
            const VkDeviceSize neededMin = alignUp(pendingBuilds_.front().buildScratchSize, scratchAlign_);
            if (neededMin > scratchBuf->byteSize) {
                auto oldScratch = std::move(scratchBuf);
                deletionQueue.enqueue(frameIndex, [b = std::move(oldScratch)]() mutable { b.reset(); });
                blasScratchBudget_ = std::max(blasScratchBudget_ * 2u, neededMin);
                scratchBuf = std::make_shared<Buffer<uint8_t>>(
                    static_cast<uint32_t>(blasScratchBudget_),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    scratchAlign_);
            }

            std::vector<PendingBlasBuild> batch;
            VkDeviceSize scratchCursor = 0u;
            uint32_t compactCount = 0u;
            while (!pendingBuilds_.empty()) {
                const auto& front = pendingBuilds_.front();
                const VkDeviceSize alignedSize = alignUp(front.buildScratchSize, scratchAlign_);
                if (!batch.empty() && scratchCursor + alignedSize > scratchBuf->byteSize) break;
                if (!front.allowUpdate && compactCount >= kMaxCompactionQueriesPerFrame) break;
                batch.push_back(front);
                pendingBuilds_.pop_front();
                scratchCursor += alignedSize;
                if (!front.allowUpdate) ++compactCount;
            }

            std::vector<VkAccelerationStructureGeometryKHR> geoms(batch.size());
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos(batch.size());
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> rangeInfos(batch.size());
            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(batch.size());
            std::vector<VkAccelerationStructureKHR> compactHandles;
            compactHandles.reserve(compactCount);

            VkDeviceSize offset = 0u;
            for (size_t i = 0; i < batch.size(); ++i) {
                const auto& b = batch[i];
                VkAccelerationStructureGeometryTrianglesDataKHR tri{};
                tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                tri.vertexData.deviceAddress = b.vertexAddress;
                tri.vertexStride = sizeof(Vertex::Mesh);
                tri.maxVertex = b.vertexCount - 1u;
                tri.indexType = VK_INDEX_TYPE_UINT32;
                tri.indexData.deviceAddress = b.indexAddress;

                geoms[i] = {};
                geoms[i].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                geoms[i].geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                geoms[i].geometry.triangles = tri;

                buildInfos[i] = {};
                buildInfos[i].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
                buildInfos[i].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                buildInfos[i].flags = b.allowUpdate
                    ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
                    : (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);
                buildInfos[i].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
                buildInfos[i].dstAccelerationStructure = b.dstHandle;
                buildInfos[i].geometryCount = 1u;
                buildInfos[i].pGeometries = &geoms[i];
                buildInfos[i].scratchData.deviceAddress = scratchBuf->address + offset;

                offset += alignUp(b.buildScratchSize, scratchAlign_);

                rangeInfos[i] = {};
                rangeInfos[i].primitiveCount = b.primitiveCount;
                rangePtrs[i] = &rangeInfos[i];

                if (b.infoId < blasEntries_.size() && blasEntries_[b.infoId].alive) {
                    blasEntries_[b.infoId].builtOnce = true;
                }
                if (!b.allowUpdate) {
                    inFlightQueries_[frameIndex].push_back({b.infoId, static_cast<uint32_t>(compactHandles.size()), b.dstHandle});
                    compactHandles.push_back(b.dstHandle);
                }
            }

            rtProcs.vkCmdBuildAccelerationStructuresKHR(
                cmd.vkCommandBuffer,
                static_cast<uint32_t>(buildInfos.size()),
                buildInfos.data(),
                rangePtrs.data());

            if (!compactHandles.empty()) {
                recordMemoryBarrier2(cmd.vkCommandBuffer,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

                vkCmdResetQueryPool(
                    cmd.vkCommandBuffer, compactionQueryPools_[frameIndex],
                    0u, static_cast<uint32_t>(compactHandles.size()));

                rtProcs.vkCmdWriteAccelerationStructuresPropertiesKHR(
                    cmd.vkCommandBuffer,
                    static_cast<uint32_t>(compactHandles.size()),
                    compactHandles.data(),
                    VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    compactionQueryPools_[frameIndex],
                    0u);
            }
        }

        // Compaction copies are already executed and committed in processCompactionReadbacks()
        return builtAny;
    }

    void AccelerationStructurePackage::recordDynamicBlasRefits(
        uint32_t frameIndex,
        const std::vector<BlasRefitRequest>& requests,
        bool insertPreBarrier,
        const Command& cmd,
        DeferredDeletionQueue& deletionQueue) {
        if (requests.empty()) return;

        // Filter to alive updatable BLASes that already completed their initial build
        std::vector<BlasRefitRequest> valid;
        valid.reserve(requests.size());
        VkDeviceSize maxSingleScratch = 0u;
        for (const auto& r : requests) {
            if (r.infoId == INVALID_INDEX || r.infoId >= blasEntries_.size()) continue;
            const BlasEntry& e = blasEntries_[r.infoId];
            if (!e.alive || !e.allowUpdate || !e.builtOnce) continue;
            const VkDeviceSize need = r.forceFullRebuild ? e.buildScratchSize : e.updateScratchSize;
            maxSingleScratch = std::max(maxSingleScratch, need);
            valid.push_back(r);
        }
        if (valid.empty()) return;

        auto& scratchBuf = blasScratchBuffers_[frameIndex];
        if (maxSingleScratch > scratchBuf->byteSize) {
            auto oldScratch = std::move(scratchBuf);
            deletionQueue.enqueue(frameIndex, [b = std::move(oldScratch)]() mutable { b.reset(); });
            blasScratchBudget_ = std::max(blasScratchBudget_ * 2u, maxSingleScratch);
            scratchBuf = std::make_shared<Buffer<uint8_t>>(
                static_cast<uint32_t>(blasScratchBudget_),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                scratchAlign_);
        }

        if (insertPreBarrier) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }

        size_t cursor = 0u;
        while (cursor < valid.size()) {
            if (cursor > 0u) {
                // Scratch reuse barrier between sub-batches
                recordMemoryBarrier2(cmd.vkCommandBuffer,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            }

            std::vector<VkAccelerationStructureGeometryKHR> geoms;
            std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> rangeInfos;
            VkDeviceSize scratchOff = 0u;

            while (cursor < valid.size()) {
                const auto& r = valid[cursor];
                const BlasEntry& e = blasEntries_[r.infoId];
                const VkDeviceSize need = alignUp(r.forceFullRebuild ? e.buildScratchSize : e.updateScratchSize, scratchAlign_);
                if (!buildInfos.empty() && scratchOff + need > scratchBuf->byteSize) break;

                VkAccelerationStructureGeometryTrianglesDataKHR tri{};
                tri.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                tri.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
                tri.vertexData.deviceAddress = e.vertexAddress;
                tri.vertexStride = sizeof(Vertex::Mesh);
                tri.maxVertex = e.vertexCount - 1u;
                tri.indexType = VK_INDEX_TYPE_UINT32;
                tri.indexData.deviceAddress = e.indexAddress;

                VkAccelerationStructureGeometryKHR g{};
                g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
                g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                g.geometry.triangles = tri;
                geoms.push_back(g);

                VkAccelerationStructureBuildGeometryInfoKHR bi{};
                bi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
                bi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                bi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                           VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
                bi.mode = r.forceFullRebuild
                    ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                    : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                bi.srcAccelerationStructure = r.forceFullRebuild ? VK_NULL_HANDLE : e.handle;
                bi.dstAccelerationStructure = e.handle;
                bi.geometryCount = 1u;
                bi.scratchData.deviceAddress = scratchBuf->address + scratchOff;
                buildInfos.push_back(bi);

                VkAccelerationStructureBuildRangeInfoKHR ri{};
                ri.primitiveCount = e.primitiveCount;
                rangeInfos.push_back(ri);

                scratchOff += need;
                ++cursor;
            }

            std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs(buildInfos.size());
            for (size_t i = 0; i < buildInfos.size(); ++i) {
                buildInfos[i].pGeometries = &geoms[i];
                rangePtrs[i] = &rangeInfos[i];
            }

            rtProcs.vkCmdBuildAccelerationStructuresKHR(
                cmd.vkCommandBuffer,
                static_cast<uint32_t>(buildInfos.size()),
                buildInfos.data(),
                rangePtrs.data());
        }
    }

    void AccelerationStructurePackage::processLodTelemetryReadback(uint32_t frameIndex) {
        if (!lodCountersSubmitted_[frameIndex]) return;
        const uint32_t* c = lodCountersBuffer_.data(frameIndex);
        latestLodStats_.lodCounts[0]   = c[0];
        latestLodStats_.lodCounts[1]   = c[1];
        latestLodStats_.lodCounts[2]   = c[2];
        latestLodStats_.lodCounts[3]   = c[3];
        latestLodStats_.shadowOnlyCount = c[4];
        latestLodStats_.culledCount     = c[5];
        latestLodStats_.totalActive     = c[6];
        lodCountersSubmitted_[frameIndex] = false;
    }

    void AccelerationStructurePackage::checkCameraLodDirty(
        const glm::vec3& camPos,
        float fovRadians,
        const RayTracingConfig& rtCfg,
        bool hasLodAssets) {
        const bool cfgChanged =
            (rtCfg.enableLod != lastEnableLod_) ||
            (rtCfg.enableDistanceCulling != lastEnableCull_) ||
            (std::abs(rtCfg.lodBias - lastLodBias_) > 1e-4f) ||
            (std::abs(rtCfg.lodHysteresis - lastLodHyst_) > 1e-4f);

        const bool camMoved =
            hasLodAssets && (
                (lastLodFovRad_ < 0.0f) ||
                (glm::distance(camPos, lastLodCamPos_) > 0.12f) ||
                (std::abs(fovRadians - lastLodFovRad_) > 0.008f));

        if (cfgChanged || camMoved) {
            lastLodCamPos_  = camPos;
            lastLodFovRad_  = fovRadians;
            lastEnableLod_  = rtCfg.enableLod;
            lastEnableCull_ = rtCfg.enableDistanceCulling;
            lastLodBias_    = rtCfg.lodBias;
            lastLodHyst_    = rtCfg.lodHysteresis;
            markTlasDirty();
        }
    }

    std::string AccelerationStructurePackage::formatLodSummary() const {
        const auto& s = latestLodStats_;
        if (s.totalActive == 0u) return {};
        return "LOD:[" + std::to_string(s.lodCounts[0]) + "/"
                       + std::to_string(s.lodCounts[1]) + "/"
                       + std::to_string(s.lodCounts[2]) + "/"
                       + std::to_string(s.lodCounts[3])
                       + " S:" + std::to_string(s.shadowOnlyCount)
                       + " C:" + std::to_string(s.culledCount) + "]";
    }

    void AccelerationStructurePackage::recordTlasBuild(
        uint32_t frameIndex, uint32_t meshHighWater,
        const glm::vec3& camPos, float fovRadians,
        const RayTracingConfig& rtCfg, const Command& cmd) {
        const bool mustBuild = (!tlasInitialized_[frameIndex]) || (tlasDirtyFrames_ > 0u);
        if (!mustBuild) return;

        const uint32_t clampedCount = std::min(meshHighWater, maxMeshes_);

        // Reset this frame's retired counter & active-deform bitmask slots on CPU BEFORE vkQueueSubmit (zero GPU stall)
        std::memset(lodCountersBuffer_.data(frameIndex), 0, sizeof(uint32_t) * 8u);
        std::memset(activeDeformBitsBuffer_.data(frameIndex), 0, sizeof(uint32_t) * deformBitWords_);

        if (clampedCount > 0u) {
            const float fovTan = 2.0f * std::tan(std::clamp(fovRadians, 0.05f, 3.0f) * 0.5f);
            TlasBuildPushConstants pc{};
            pc.camPosAndFovTan = glm::vec4(camPos, fovTan);
            pc.meshHighWater   = clampedCount;
            pc.globalLodScale  = std::exp2(std::clamp(rtCfg.lodBias, -4.0f, 4.0f));
            pc.hysteresis      = std::clamp(rtCfg.lodHysteresis, 0.0f, 0.35f);
            pc.flags           = (rtCfg.enableLod ? 1u : 0u) | (rtCfg.enableDistanceCulling ? 2u : 0u);

            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, tlasBuildPipe_.getVkPipeline());
            vkCmdPushConstants(cmd.vkCommandBuffer, tlasBuildDescrSet_.getVkPipelineLayout(),
                VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(TlasBuildPushConstants), &pc);
            const VkDescriptorSet ds = tlasBuildDescrSet_.getVkDescriptorSet(frameIndex);
            vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                tlasBuildDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
            vkCmdDispatch(cmd.vkCommandBuffer, (clampedCount + 63u) / 64u, 1u, 1u);

            // Synchronize tlasInstanceBuffer -> AS Build, meshLodRuntimeBuffer -> RT Shaders, lodCounters/deformBits -> Host readback
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                VK_PIPELINE_STAGE_2_HOST_BIT,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                VK_ACCESS_2_SHADER_READ_BIT |
                VK_ACCESS_2_HOST_READ_BIT);

            lodCountersSubmitted_[frameIndex] = true;
            deformBitsSubmitted_[frameIndex]  = true;
        }

        VkAccelerationStructureGeometryInstancesDataKHR instData{};
        instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instData.arrayOfPointers = VK_FALSE;
        instData.data.deviceAddress = tlasInstanceBuffer_.getVkDeviceAddress(frameIndex);

        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        geom.geometry.instances = instData;

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
        buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        buildInfo.dstAccelerationStructure = tlas_[frameIndex];
        buildInfo.geometryCount = 1u;
        buildInfo.pGeometries = &geom;
        buildInfo.scratchData.deviceAddress = tlasScratch_[frameIndex]->address;

        VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
        rangeInfo.primitiveCount = clampedCount;
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = &rangeInfo;

        rtProcs.vkCmdBuildAccelerationStructuresKHR(cmd.vkCommandBuffer, 1u, &buildInfo, &pRange);

        tlasInitialized_[frameIndex] = true;
        if (tlasDirtyFrames_ > 0u) {
            --tlasDirtyFrames_;
        }
    }

} // namespace Lynn::Core
