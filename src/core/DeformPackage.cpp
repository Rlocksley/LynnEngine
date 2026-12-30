#include "DeformPackage.hpp"

#include <algorithm>
#include <cstring>

namespace Lynn::Core {

    namespace {
        void recordMemoryBarrier2(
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

        std::array<BufferRanges<Vertex::Mesh>, MAX_FRAMES_IN_FLIGHT> makeOutVertexArenas(uint32_t maxVerts) {
            constexpr VkBufferUsageFlags kUsage =
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
            const uint32_t cap = std::max(1024u, maxVerts);
            return {{
                BufferRanges<Vertex::Mesh>(cap, kUsage),
                BufferRanges<Vertex::Mesh>(cap, kUsage)
            }};
        }
    } // anonymous namespace

    DeformPackage::DeformPackage(
        uint32_t maxDeformTargets,
        uint32_t maxDeformVertices,
        const CameraPackage& camera,
        const TexturePackage& textures)
        : maxDeformTargets_(std::max(16u, maxDeformTargets)),
          outVertexBuffers_(makeOutVertexArenas(maxDeformVertices)),
          targetGpuBuffer_(std::max(16u, maxDeformTargets) * MAX_DEFORM_PASSES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          normalAccumBuffer_(
              normalAccumVertexCap_ * 3u,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
              16u,
              MAX_FRAMES_IN_FLIGHT),
          dummyAuxBuffer_(std::make_shared<Buffer<uint8_t>>(
              16u,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
              16u)) {

        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            std::memset(targetGpuBuffer_.data(f), 0, sizeof(DeformTargetGpu) * maxDeformTargets_ * MAX_DEFORM_PASSES);
        }

        // Zero-initialize dummy aux buffer & normal accum buffers once
        {
            Command initCmd;
            initCmd.begin();
            vkCmdFillBuffer(initCmd.vkCommandBuffer, dummyAuxBuffer_->vkBuffer, 0u, VK_WHOLE_SIZE, 0u);
            for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                vkCmdFillBuffer(initCmd.vkCommandBuffer, normalAccumBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            }
            recordMemoryBarrier2(initCmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
            initCmd.end();
            initCmd.submit();
            initCmd.waitForFence();
        }

        // Build unified global DescriptorSet shared by ALL DeformPipes & built-in Normal Recompute passes
        deformDescrSet_
            .addStorageBuffer(0u, targetGpuBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addUniformBuffer(1u, camera.getCameraBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addTextureVector(2u, textures.getTextures(), textures.getMaxTextures(), VK_SHADER_STAGE_COMPUTE_BIT, true)
            .addStorageBuffer(3u, normalAccumBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformPushConstants))
            .build();

        normalsAccumPipe_.create(deformDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "deform_normals_accum",
            .computeShader = "shader/deform_normals_accum.comp.spv"
        });
        normalsFinishPipe_.create(deformDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "deform_normals_finish",
            .computeShader = "shader/deform_normals_finish.comp.spv"
        });
    }

    DeformPackage::~DeformPackage() {
        pipes_.clear();
        groups_.clear();
        pendingInstanceDeformers_.clear();
        pendingAuxUploads_.clear();
        for (auto& st : frameAuxStaging_) st.clear();
        dummyAuxBuffer_.reset();
    }

    uint32_t DeformPackage::allocateGpuTargetSlot() {
        if (!freeGpuTargetSlots_.empty()) {
            const uint32_t id = freeGpuTargetSlots_.back();
            freeGpuTargetSlots_.pop_back();
            return id;
        }
        LYNN_ASSERT(nextGpuTargetSlot_ < maxDeformTargets_,
            "DeformPackage", "allocateGpuTargetSlot", "Deform target capacity exceeded.");
        return nextGpuTargetSlot_++;
    }

    void DeformPackage::freeGpuTargetSlot(uint32_t slot) {
        if (slot != INVALID_INDEX) {
            freeGpuTargetSlots_.push_back(slot);
        }
    }

    void DeformPackage::registerDeformPipe(PipeEntity entity, const DeformPipeConfig& config) {
        auto pipe = std::make_shared<ComputePipeline>();
        pipe->create(deformDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = config.name.empty() ? "DeformPipe" : config.name,
            .computeShader = config.computeShader
        });
        pipes_[entity] = DeformPipeEntry{
            .pipeline         = std::move(pipe),
            .recomputeNormals = config.recomputeNormals,
            .alive            = true
        };
    }

    void DeformPackage::unregisterDeformPipe(
        PipeEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        const auto it = pipes_.find(entity);
        if (it == pipes_.end()) return;
        auto oldPipe = std::move(it->second.pipeline);
        pipes_.erase(it);
        if (oldPipe) {
            deletionQueue.enqueue(frameIndex, [p = std::move(oldPipe)]() mutable { p.reset(); });
        }
    }

    void DeformPackage::initTierFrameSlot(
        DeformGroup& group,
        uint32_t tierIdx,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        AccelerationStructurePackage& accelStruct) {
        TierSlot& tier = group.tiers[tierIdx];
        if (tier.slotAllocated[frameIndex]) return;

        const uint32_t vCount = tier.templateInfo.vertexCount;
        const VertexRange outRange = outVertexBuffers_[frameIndex].allocate(vCount);
        const uint64_t outAddr = outVertexBuffers_[frameIndex].address +
                                 static_cast<uint64_t>(outRange.offset) * sizeof(Vertex::Mesh);

        const GeometryInfoId frameGeoId = geometries.addExternalGeometryView(
            tier.templateInfo, outAddr, GEO_FLAG_DEFORMABLE);
        accelStruct.onGeometryAdded(frameGeoId, geometries, /*allowUpdate=*/true);
        accelStruct.setDeformGeoRedirect(frameIndex, tier.baseGeoId, frameGeoId);

        tier.outRanges[frameIndex]     = outRange;
        tier.frameGeoIds[frameIndex]   = frameGeoId;
        tier.slotAllocated[frameIndex] = true;
        tier.slotCopied[frameIndex]    = false;
        tier.blasQueued[frameIndex]    = true;

        pendingRestCopies_[frameIndex].push_back(PendingRestCopy{
            .srcRestRange = tier.restRange,
            .dstOutRange  = outRange,
            .groupEntity  = group.targetEntity,
            .tierIndex    = tierIdx
        });
    }

    void DeformPackage::createGroupInternal(
        TargetEntity targetEntity,
        bool isMeshInstance,
        GeometryInfoId assetBaseGeoId,
        const DeformerDesc& desc,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {

        const auto assetLodIds = geometries.getAllLodGeometryIds(assetBaseGeoId);
        if (assetLodIds.empty()) return;

        std::vector<GeometryInfoId> workingLodIds = assetLodIds;
        if (isMeshInstance) {
            workingLodIds = geometries.addForkedLodChainView(assetLodIds);
            meshes.setMeshGeometryInfoId(targetEntity, workingLodIds[0]);
        }

        DeformGroup group{};
        group.targetEntity       = targetEntity;
        group.isMeshInstance     = isMeshInstance;
        group.originalAssetGeoId = assetBaseGeoId;
        group.desc               = desc;
        group.alive              = true;

        if (desc.auxSizeBytes > 0u) {
            const uint32_t alignedBytes = static_cast<uint32_t>(alignUp(std::max(16u, desc.auxSizeBytes), 16u));
            group.auxBuffer = std::make_shared<Buffer<uint8_t>>(
                alignedBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                16u);
            group.auxSizeBytes     = alignedBytes;
            group.auxNeedsZeroInit = true;
        }

        group.tiers.resize(workingLodIds.size());
        for (size_t t = 0; t < workingLodIds.size(); ++t) {
            TierSlot& tier = group.tiers[t];
            tier.baseGeoId     = workingLodIds[t];
            tier.restRange     = geometries.getVertexRange(assetLodIds[t]);
            tier.templateInfo  = geometries.getGeometryInfo(assetLodIds[t]);
            tier.gpuTargetSlot = allocateGpuTargetSlot();
            tier.simStepIndex  = 0u;
            tier.graceFrames   = MAX_FRAMES_IN_FLIGHT + 2u;
        }

        auto [it, inserted] = groups_.emplace(targetEntity, std::move(group));
        ++activeDeformerCount_;

        // Initialize ONLY current frameIndex's output slice & BLAS now (100% SyncVal-safe!);
        // the other frame slot initializes automatically in processPendingFrameInits() on the next frame!
        for (uint32_t t = 0; t < static_cast<uint32_t>(it->second.tiers.size()); ++t) {
            initTierFrameSlot(it->second, t, frameIndex, geometries, accelStruct);
        }
        accelStruct.markTlasDirty();
        (void)deletionQueue;
    }

    void DeformPackage::destroyGroupInternal(
        DeformGroup& group,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue,
        bool restoreMeshGeo) {
        if (!group.alive) return;
        group.alive = false;
        if (activeDeformerCount_ > 0u) --activeDeformerCount_;

        const TargetEntity ent = group.targetEntity;
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            std::erase_if(pendingRestCopies_[f], [ent](const PendingRestCopy& c) { return c.groupEntity == ent; });
        }

        if (group.isMeshInstance && restoreMeshGeo && meshes.hasMesh(ent)) {
            meshes.setMeshGeometryInfoId(ent, group.originalAssetGeoId);
        }

        for (size_t t = 0; t < group.tiers.size(); ++t) {
            TierSlot& tier = group.tiers[t];
            accelStruct.clearDeformGeoRedirect(tier.baseGeoId);

            for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                if (tier.slotAllocated[f]) {
                    const GeometryInfoId fGeo = tier.frameGeoIds[f];
                    const VertexRange    vRng = tier.outRanges[f];
                    accelStruct.onGeometryRemoved(fGeo, frameIndex, deletionQueue);
                    geometries.removeExternalGeometryView(fGeo, frameIndex, deletionQueue, false);
                    deletionQueue.enqueue(frameIndex, [this, f, vRng]() {
                        outVertexBuffers_[f].free(vRng);
                    });
                    tier.slotAllocated[f] = false;
                    tier.frameGeoIds[f]   = INVALID_INDEX;
                }
            }

            if (group.isMeshInstance) {
                geometries.removeExternalGeometryView(
                    tier.baseGeoId, frameIndex, deletionQueue, /*decrementLodChainCount=*/(t == 0u));
            }

            const uint32_t gpuSlot = tier.gpuTargetSlot;
            deletionQueue.enqueue(frameIndex, [this, gpuSlot]() {
                freeGpuTargetSlot(gpuSlot);
            });
            tier.gpuTargetSlot = INVALID_INDEX;
        }

        if (group.auxBuffer) {
            auto oldAux = std::move(group.auxBuffer);
            std::erase_if(pendingAuxUploads_, [&](const PendingAuxUpload& u) { return u.dstBuffer == oldAux; });
            deletionQueue.enqueue(frameIndex, [b = std::move(oldAux)]() mutable { b.reset(); });
        }
        accelStruct.markTlasDirty();
    }

    void DeformPackage::attachOrUpdateDeformer(
        TargetEntity targetEntity,
        bool isMeshInstance,
        const DeformerDesc& desc,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {

        auto existing = groups_.find(targetEntity);
        if (existing != groups_.end() && existing->second.alive) {
            DeformGroup& g = existing->second;
            const bool auxChanged = (desc.auxSizeBytes != g.desc.auxSizeBytes);
            if (!auxChanged && g.isMeshInstance == isMeshInstance) {
                // Fast zero-allocation live update (params, pause, subrange, rebuildInterval!)
                bool subrangeChanged = (desc.passes.size() != g.desc.passes.size());
                if (!subrangeChanged) {
                    for (size_t i = 0; i < desc.passes.size(); ++i) {
                        if (desc.passes[i].subrangeOffset != g.desc.passes[i].subrangeOffset ||
                            desc.passes[i].subrangeCount  != g.desc.passes[i].subrangeCount) {
                            subrangeChanged = true;
                            break;
                        }
                    }
                }
                g.desc = desc;
                if (subrangeChanged) {
                    // Re-sync rest pose into allocated output slots so newly excluded vertices return to rest cleanly
                    for (uint32_t t = 0; t < static_cast<uint32_t>(g.tiers.size()); ++t) {
                        for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                            if (g.tiers[t].slotAllocated[f]) {
                                pendingRestCopies_[f].push_back(PendingRestCopy{
                                    .srcRestRange = g.tiers[t].restRange,
                                    .dstOutRange  = g.tiers[t].outRanges[f],
                                    .groupEntity  = targetEntity,
                                    .tierIndex    = t
                                });
                            }
                        }
                    }
                }
                if (desc.enabled && !desc.paused) {
                    for (auto& tier : g.tiers) {
                        tier.graceFrames = std::max(tier.graceFrames, 2u);
                    }
                    accelStruct.markTlasDirty();
                }
                return;
            }
            // Aux size or ownership mode changed -> rebuild cleanly via DeferredDeletionQueue
            const GeometryInfoId origGeo = g.isMeshInstance ? g.originalAssetGeoId : geometries.getGeometryInfoId(targetEntity);
            destroyGroupInternal(g, frameIndex, geometries, meshes, accelStruct, deletionQueue, true);
            groups_.erase(existing);
            createGroupInternal(targetEntity, isMeshInstance, origGeo, desc, frameIndex, geometries, meshes, accelStruct, deletionQueue);
            return;
        }

        if (isMeshInstance) {
            if (!meshes.hasMesh(targetEntity)) {
                // CreateMesh hasn't been processed yet -> park until onMeshCreated() fires!
                pendingInstanceDeformers_[targetEntity] = desc;
                return;
            }
            const GeometryInfoId assetGeoId = meshes.getMeshGeometryInfoId(targetEntity);
            if (assetGeoId == INVALID_INDEX) return;
            createGroupInternal(targetEntity, true, assetGeoId, desc, frameIndex, geometries, meshes, accelStruct, deletionQueue);
        } else {
            if (!geometries.hasGeometry(targetEntity)) return;
            const GeometryInfoId assetGeoId = geometries.getGeometryInfoId(targetEntity);
            createGroupInternal(targetEntity, false, assetGeoId, desc, frameIndex, geometries, meshes, accelStruct, deletionQueue);
        }
    }

    void DeformPackage::updateAuxData(
        TargetEntity targetEntity, uint32_t byteOffset, std::vector<uint8_t> bytes) {
        if (bytes.empty()) return;
        const auto it = groups_.find(targetEntity);
        if (it == groups_.end() || !it->second.alive || !it->second.auxBuffer) return;
        const DeformGroup& g = it->second;
        if (byteOffset >= g.auxSizeBytes) return;
        const uint32_t copyBytes = std::min<uint32_t>(static_cast<uint32_t>(bytes.size()), g.auxSizeBytes - byteOffset);
        bytes.resize(copyBytes);
        pendingAuxUploads_.push_back(PendingAuxUpload{
            .dstBuffer = g.auxBuffer,
            .dstOffset = byteOffset,
            .bytes     = std::move(bytes)
        });
    }

    void DeformPackage::detachDeformer(
        TargetEntity targetEntity,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {
        pendingInstanceDeformers_.erase(targetEntity);
        const auto it = groups_.find(targetEntity);
        if (it == groups_.end()) return;
        destroyGroupInternal(it->second, frameIndex, geometries, meshes, accelStruct, deletionQueue, true);
        groups_.erase(it);
    }

    void DeformPackage::onMeshCreated(
        flecs::entity_t meshEntity,
        GeometryInfoId assetGeoId,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {
        // Case 1: Pending per-instance deformer arrived before CreateMesh
        const auto pend = pendingInstanceDeformers_.find(meshEntity);
        if (pend != pendingInstanceDeformers_.end()) {
            DeformerDesc desc = std::move(pend->second);
            pendingInstanceDeformers_.erase(pend);
            createGroupInternal(meshEntity, true, assetGeoId, desc, frameIndex, geometries, meshes, accelStruct, deletionQueue);
            return;
        }

        // Case 2: Mesh entity already has an active instance deformer (e.g. material/transform changed -> CreateMesh re-sent)
        const auto it = groups_.find(meshEntity);
        if (it != groups_.end() && it->second.alive && it->second.isMeshInstance) {
            if (it->second.originalAssetGeoId == assetGeoId) {
                // Re-apply the forked GeometryInfoId so MeshPackage keeps pointing at our unique deformable chain!
                meshes.setMeshGeometryInfoId(meshEntity, it->second.tiers[0].baseGeoId);
            } else {
                // Underlying geometry asset changed -> fork new geometry cleanly
                DeformerDesc desc = it->second.desc;
                destroyGroupInternal(it->second, frameIndex, geometries, meshes, accelStruct, deletionQueue, false);
                groups_.erase(it);
                createGroupInternal(meshEntity, true, assetGeoId, desc, frameIndex, geometries, meshes, accelStruct, deletionQueue);
            }
        }
    }

    void DeformPackage::onMeshDestroyed(
        flecs::entity_t meshEntity,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {
        pendingInstanceDeformers_.erase(meshEntity);
        const auto it = groups_.find(meshEntity);
        if (it == groups_.end()) return;
        destroyGroupInternal(it->second, frameIndex, geometries, meshes, accelStruct, deletionQueue, false);
        groups_.erase(it);
    }

    void DeformPackage::onGeometryUnregistered(
        flecs::entity_t geoEntity,
        uint32_t frameIndex,
        GeometryPackage& geometries,
        MeshPackage& meshes,
        AccelerationStructurePackage& accelStruct,
        DeferredDeletionQueue& deletionQueue) {
        const auto it = groups_.find(geoEntity);
        if (it == groups_.end()) return;
        destroyGroupInternal(it->second, frameIndex, geometries, meshes, accelStruct, deletionQueue, false);
        groups_.erase(it);
    }

    void DeformPackage::processPendingFrameInits(
        uint32_t frameIndex,
        GeometryPackage& geometries,
        AccelerationStructurePackage& accelStruct) {
        for (auto& [ent, group] : groups_) {
            if (!group.alive) continue;
            for (uint32_t t = 0; t < static_cast<uint32_t>(group.tiers.size()); ++t) {
                if (!group.tiers[t].slotAllocated[frameIndex]) {
                    initTierFrameSlot(group, t, frameIndex, geometries, accelStruct);
                }
            }
        }
    }

    void DeformPackage::updateTextureDescriptors(uint32_t frameIndex) {
        deformDescrSet_.updateDescriptorSetWrites(frameIndex);
    }

    void DeformPackage::recordStagingUploads(
        uint32_t frameIndex,
        const GeometryPackage& geometries,
        const Command& cmd) {
        frameAuxStaging_[frameIndex].clear();

        // 1. One-time RestPose -> OutVertex[frameIndex] buffer copies (guarantees subrange vertices outside range are exact rest pose!)
        auto& copies = pendingRestCopies_[frameIndex];
        if (!copies.empty()) {
            const VkBuffer srcBuf = geometries.getVertexBuffer().vkBuffer;
            const VkBuffer dstBuf = outVertexBuffers_[frameIndex].vkBuffer;
            for (const auto& c : copies) {
                VkBufferCopy region{};
                region.srcOffset = static_cast<VkDeviceSize>(c.srcRestRange.offset) * sizeof(Vertex::Mesh);
                region.dstOffset = static_cast<VkDeviceSize>(c.dstOutRange.offset)  * sizeof(Vertex::Mesh);
                region.size      = static_cast<VkDeviceSize>(c.srcRestRange.size)   * sizeof(Vertex::Mesh);
                vkCmdCopyBuffer(cmd.vkCommandBuffer, srcBuf, dstBuf, 1u, &region);

                const auto it = groups_.find(c.groupEntity);
                if (it != groups_.end() && c.tierIndex < it->second.tiers.size()) {
                    it->second.tiers[c.tierIndex].slotCopied[frameIndex] = true;
                }
            }
            copies.clear();
        }

        // 2. Zero-initialize newly created Aux SSBOs before any CPU uploads or compute passes
        bool anyAuxZeroed = false;
        for (auto& [ent, group] : groups_) {
            if (group.alive && group.auxBuffer && group.auxNeedsZeroInit) {
                vkCmdFillBuffer(cmd.vkCommandBuffer, group.auxBuffer->vkBuffer, 0u, VK_WHOLE_SIZE, 0u);
                group.auxNeedsZeroInit = false;
                anyAuxZeroed = true;
            }
        }
        if (anyAuxZeroed && !pendingAuxUploads_.empty()) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT,  VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }

        // 3. Live Aux SSBO uploads (e.g. splash impulses, morph weights, skeletal matrices)
        for (const auto& u : pendingAuxUploads_) {
            if (!u.dstBuffer || u.bytes.empty()) continue;
            BufferInterface<uint8_t> staging(static_cast<uint32_t>(u.bytes.size()), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            std::memcpy(staging.pMemory, u.bytes.data(), u.bytes.size());
            VkBufferCopy region{};
            region.srcOffset = 0u;
            region.dstOffset = u.dstOffset;
            region.size      = u.bytes.size();
            vkCmdCopyBuffer(cmd.vkCommandBuffer, staging.vkBuffer, u.dstBuffer->vkBuffer, 1u, &region);
            frameAuxStaging_[frameIndex].push_back(std::move(staging));
        }
        pendingAuxUploads_.clear();
    }

    const std::vector<BlasRefitRequest>& DeformPackage::recordDeformations(
        uint32_t frameIndex,
        float elapsedTime,
        float deltaTime,
        const TexturePackage& textures,
        const AccelerationStructurePackage& accelStruct,
        const Command& cmd) {

        frameRefitRequests_.clear();
        ranDeformationThisFrame_ = false;
        if (groups_.empty()) return frameRefitRequests_;

        const uint32_t prevFrame = (frameIndex + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        const VkDescriptorSet ds = deformDescrSet_.getVkDescriptorSet(frameIndex);
        const VkPipelineLayout layout = deformDescrSet_.getVkPipelineLayout();
        DeformTargetGpu* gpuTargets = targetGpuBuffer_.data(frameIndex);

        bool boundDescriptor = false;

        for (auto& [ent, group] : groups_) {
            if (!group.alive || !group.desc.enabled || group.desc.paused || group.desc.passes.empty()) continue;

            const uint32_t passCount = std::min<uint32_t>(
                static_cast<uint32_t>(group.desc.passes.size()), MAX_DEFORM_PASSES);

            for (auto& tier : group.tiers) {
                if (!tier.slotAllocated[frameIndex] || !tier.slotCopied[frameIndex]) continue;

                // LOD & Cull-Aware Skipping: skip compute & BLAS refit for culled or inactive LOD tiers!
                const bool inGrace = (tier.graceFrames > 0u);
                if (!inGrace && !accelStruct.isDeformGeoActive(tier.baseGeoId)) {
                    continue;
                }

                const uint32_t vCount = tier.templateInfo.vertexCount;
                const uint32_t iCount = tier.templateInfo.indexCount;
                const uint64_t restAddr = tier.templateInfo.vertexAddress;
                const uint64_t outAddr  = outVertexBuffers_[frameIndex].address +
                                          static_cast<uint64_t>(tier.outRanges[frameIndex].offset) * sizeof(Vertex::Mesh);
                const bool hasPrev = (tier.simStepIndex > 0u) && tier.slotAllocated[prevFrame] && tier.slotCopied[prevFrame];
                const uint64_t prevAddr = hasPrev
                    ? (outVertexBuffers_[prevFrame].address +
                       static_cast<uint64_t>(tier.outRanges[prevFrame].offset) * sizeof(Vertex::Mesh))
                    : restAddr;

                const uint64_t auxAddr = group.auxBuffer ? group.auxBuffer->address : dummyAuxBuffer_->address;
                const uint32_t auxElems = group.auxBuffer ? (group.auxSizeBytes / 16u) : 0u;

                if (!boundDescriptor) {
                    vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                        layout, 0u, 1u, &ds, 0u, nullptr);
                    boundDescriptor = true;
                }

                bool tierRanAnyPass = false;
                bool needAutoNormals = false;
                uint32_t lastValidGpuIdx = 0u;
                uint32_t normSubOffset = 0u;
                uint32_t normSubCount  = vCount;

                for (uint32_t pIdx = 0u; pIdx < passCount; ++pIdx) {
                    const DeformPassDesc& pass = group.desc.passes[pIdx];
                    const auto pipeIt = pipes_.find(pass.pipe);
                    if (pipeIt == pipes_.end() || !pipeIt->second.alive || !pipeIt->second.pipeline) continue;

                    const uint32_t subOff = std::min(pass.subrangeOffset, vCount);
                    const uint32_t rem    = vCount - subOff;
                    const uint32_t subCnt = (pass.subrangeCount == 0u) ? rem : std::min(pass.subrangeCount, rem);
                    if (subCnt == 0u) continue;

                    if (tierRanAnyPass) {
                        // Barrier between stacked deformer passes writing/reading the same output slice or Aux SSBO
                        recordMemoryBarrier2(cmd.vkCommandBuffer,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
                    }

                    uint32_t maskTexId = INVALID_INDEX;
                    if (pass.maskTexture != 0u) {
                        maskTexId = textures.getTextureId(pass.maskTexture);
                    }

                    uint32_t flags = DEFORM_FLAG_ACTIVE;
                    if (pass.recomputeNormals || pipeIt->second.recomputeNormals) flags |= DEFORM_FLAG_RECOMPUTE_N;
                    if (group.auxBuffer)          flags |= DEFORM_FLAG_HAS_AUX;
                    if (maskTexId != INVALID_INDEX) flags |= DEFORM_FLAG_HAS_MASK_TEX;
                    if (!hasPrev)                 flags |= DEFORM_FLAG_INIT_FRAME;

                    DeformTargetGpu td{};
                    td.restVertexAddress = restAddr;
                    td.prevVertexAddress = prevAddr;
                    td.outVertexAddress  = outAddr;
                    td.indexAddress      = tier.templateInfo.indexAddress;
                    td.auxAddress        = auxAddr;
                    td.vertexCount       = vCount;
                    td.indexCount        = iCount;
                    td.subrangeOffset    = subOff;
                    td.subrangeCount     = subCnt;
                    td.maskTextureId     = maskTexId;
                    td.auxElementCount   = auxElems;
                    td.flags             = flags;
                    td.simStepIndex      = tier.simStepIndex;
                    td.gridDims          = glm::vec2(static_cast<float>(group.desc.gridDims.x),
                                                     static_cast<float>(group.desc.gridDims.y));
                    for (uint32_t k = 0u; k < MAX_DEFORM_PARAMS; ++k) {
                        td.params[k] = pass.params[k];
                    }

                    const uint32_t gpuIdx = tier.gpuTargetSlot * MAX_DEFORM_PASSES + pIdx;
                    gpuTargets[gpuIdx] = td;

                    DeformPushConstants pc{};
                    pc.targetId       = gpuIdx;
                    pc.passIndex      = pIdx;
                    pc.dispatchOffset = subOff;
                    pc.dispatchCount  = subCnt;
                    pc.time           = elapsedTime;
                    pc.deltaTime      = std::clamp(deltaTime, 0.0001f, 0.05f);
                    pc.frameIndex     = frameIndex;
                    pc.flags          = flags;

                    vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipeIt->second.pipeline->getVkPipeline());
                    vkCmdPushConstants(cmd.vkCommandBuffer, layout,
                        VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformPushConstants), &pc);
                    vkCmdDispatch(cmd.vkCommandBuffer, (subCnt + 63u) / 64u, 1u, 1u);

                    tierRanAnyPass = true;
                    lastValidGpuIdx = gpuIdx;
                    if (pass.recomputeNormals || pipeIt->second.recomputeNormals) {
                        needAutoNormals = true;
                        normSubOffset   = (passCount == 1u) ? subOff : 0u;
                        normSubCount    = (passCount == 1u) ? subCnt : vCount;
                    }
                }

                if (tierRanAnyPass) {
                    if (needAutoNormals && vCount <= normalAccumVertexCap_) {
                        const uint32_t triCount = iCount / 3u;

                        // 1. Barrier after deformer writes AND any prior target's normalFinish read before clearing accum buffer
                        recordMemoryBarrier2(cmd.vkCommandBuffer,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);

                        vkCmdFillBuffer(cmd.vkCommandBuffer,
                            normalAccumBuffer_.getVkBuffer(frameIndex),
                            0u,
                            static_cast<VkDeviceSize>(vCount) * 3u * sizeof(int32_t),
                            0u);

                        recordMemoryBarrier2(cmd.vkCommandBuffer,
                            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

                        // 2. Triangle face-normal scatter pass
                        DeformPushConstants pcAccum{};
                        pcAccum.targetId       = lastValidGpuIdx;
                        pcAccum.passIndex      = 0u;
                        pcAccum.dispatchOffset = 0u;
                        pcAccum.dispatchCount  = triCount;
                        pcAccum.time           = elapsedTime;
                        pcAccum.deltaTime      = deltaTime;
                        pcAccum.frameIndex     = frameIndex;
                        pcAccum.flags          = 0u;

                        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            normalsAccumPipe_.getVkPipeline());
                        vkCmdPushConstants(cmd.vkCommandBuffer, layout,
                            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformPushConstants), &pcAccum);
                        vkCmdDispatch(cmd.vkCommandBuffer, (triCount + 63u) / 64u, 1u, 1u);

                        recordMemoryBarrier2(cmd.vkCommandBuffer,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

                        // 3. Per-vertex normalize & tangent Gram-Schmidt orthogonalization pass
                        DeformPushConstants pcFin = pcAccum;
                        pcFin.dispatchOffset = normSubOffset;
                        pcFin.dispatchCount  = normSubCount;

                        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            normalsFinishPipe_.getVkPipeline());
                        vkCmdPushConstants(cmd.vkCommandBuffer, layout,
                            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(DeformPushConstants), &pcFin);
                        vkCmdDispatch(cmd.vkCommandBuffer, (normSubCount + 63u) / 64u, 1u, 1u);
                    }

                    const bool forceRebuild =
                        (group.desc.rebuildInterval > 0u) &&
                        (tier.simStepIndex > 0u) &&
                        ((tier.simStepIndex % group.desc.rebuildInterval) == 0u);

                    frameRefitRequests_.push_back(BlasRefitRequest{
                        .infoId           = tier.frameGeoIds[frameIndex],
                        .forceFullRebuild = forceRebuild
                    });

                    ++tier.simStepIndex;
                    if (tier.graceFrames > 0u) --tier.graceFrames;
                    ranDeformationThisFrame_ = true;
                }
            }
        }

        return frameRefitRequests_;
    }

} // namespace Lynn::Core
