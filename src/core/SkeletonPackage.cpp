#include "SkeletonPackage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace Lynn::Core {

    namespace {
        struct SkeletonLodCutPush {
            glm::vec4 camPosAndFovTan;
            uint64_t  dynClasOutBaseAddr;
            uint32_t  meshHighWater;
            uint32_t  frameCounter;
            uint32_t  maxDynClusters;
            uint32_t  maxDynVerts;
            uint32_t  maxDynBlas;
            float     screenHeight;
            float     baseErrorPx;
            float     globalLodScale;
            uint32_t  flags;
            uint32_t  _pad0;
        };
        static_assert(sizeof(SkeletonLodCutPush) == 64);

        struct SkeletonSkinPush {
            uint64_t ringDynVertBaseAddr;
            uint64_t ringDynHeaderBaseAddr;
            uint32_t ringIndex;
            uint32_t _pad0;
        };
        static_assert(sizeof(SkeletonSkinPush) == 24);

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
    } // anonymous namespace

    SkeletonPackage::SkeletonPackage(uint32_t maxMeshes)
        : maxMeshes_(std::max(1u, maxMeshes)),
          skeletonBuffer_(MAX_SKELETONS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
          nodeAssetBuffer_(MAX_SKELETON_ASSETS * MAX_BONES_PER_SKELETON,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
          uploadBuffer_(MAX_SKELETONS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          poseBuffer_(MAX_SKELETON_POSES_PER_FRAME, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          lastSkinnedFrameBuffer_(std::max(1u, maxMeshes),
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 16u, 1u),
          skinTasksBuffer_(ClasPtlasPackage::kMaxDynClustersPerFrame,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 16u, MAX_FRAMES_IN_FLIGHT),
          skinIndirectCmdBuffer_(1u,
              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT, 16u, MAX_FRAMES_IN_FLIGHT) {

        slotOwner_.assign(MAX_SKELETONS, 0u);
        slotAsset_.assign(MAX_SKELETONS, 0u);
        slotStamp_.assign(MAX_SKELETONS, 0u);

        // One-time init: fill lastSkinnedFrame with INVALID_INDEX and identity-zero skeleton buffer safely
        Command initCmd;
        initCmd.begin();
        vkCmdFillBuffer(initCmd.vkCommandBuffer, lastSkinnedFrameBuffer_.getVkBuffer(0u), 0u, VK_WHOLE_SIZE, INVALID_INDEX);
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            vkCmdFillBuffer(initCmd.vkCommandBuffer, skeletonBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
        }
        recordBarrier2(initCmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        initCmd.end();
        initCmd.submit();
        initCmd.waitForFence();

        createPosePipeline();
    }

    void SkeletonPackage::createPosePipeline() {
        poseDescrSet_
            .addStorageBuffer(0u, uploadBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, poseBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, nodeAssetBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, skeletonBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t))
            .build();

        posePipe_.create(poseDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "skeleton_pose",
            .computeShader = "shader/skeleton_pose.comp.spv"
        });
    }

    void SkeletonPackage::buildClasDescriptorSets(
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const ClasPtlasPackage& clasPtlas) {

        lodCutDescrSet_
            .addStorageBuffer(0u, transforms.getTransformBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, meshes.getMeshBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, geometries.getGeometryInfoBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, geometries.getClusterNodeBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(4u, clasPtlas.getClasAddressBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(5u, clasPtlas.getMeshDynamicBlasBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(6u, lastSkinnedFrameBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(7u, clasPtlas.getDynCountersBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(8u, skinIndirectCmdBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(9u, skinTasksBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(10u, clasPtlas.getDynBlasInfosBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(11u, clasPtlas.getDynBlasScatterBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SkeletonLodCutPush))
            .build();

        lodCutPipe_.create(lodCutDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "skeleton_lod_cut",
            .computeShader = "shader/skeleton_lod_cut.comp.spv"
        });

        skinClustersDescrSet_
            .addStorageBuffer(0u, skinTasksBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(1u, geometries.getClusterNodeBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(2u, clasPtlas.getClasAddressBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(3u, skeletonBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
            .addStorageBuffer(4u, clasPtlas.getDynInstantiateInfosBuffer(), VK_SHADER_STAGE_COMPUTE_BIT)
            .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SkeletonSkinPush))
            .build();

        skinClustersPipe_.create(skinClustersDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
            .name          = "skeleton_skin_clusters",
            .computeShader = "shader/skeleton_skin_clusters.comp.spv"
        });
    }

    void SkeletonPackage::registerSkeletonAsset(AssetEntity entity, const SkeletonAsset& asset) {
        LYNN_ASSERT(asset.nodeCount() > 0u && asset.nodeCount() <= MAX_BONES_PER_SKELETON,
            "SkeletonPackage", "registerSkeletonAsset", "Invalid skeleton node count.");

        SkeletonAssetId id = 0u;
        if (const auto it = entityToAsset_.find(entity); it != entityToAsset_.end()) {
            id = it->second;
        } else if (!freeAssetIds_.empty()) {
            id = freeAssetIds_.back();
            freeAssetIds_.pop_back();
            entityToAsset_.emplace(entity, id);
        } else {
            LYNN_ASSERT(nextAssetId_ < MAX_SKELETON_ASSETS,
                "SkeletonPackage", "registerSkeletonAsset", "MAX_SKELETON_ASSETS exceeded.");
            id = nextAssetId_++;
            entityToAsset_.emplace(entity, id);
        }

        if (id >= assetNodeCount_.size()) {
            assetNodeCount_.resize(static_cast<size_t>(id) + 1u, 0u);
            assetRest_.resize(static_cast<size_t>(id) + 1u);
        }
        assetNodeCount_[id] = asset.nodeCount();
        assetRest_[id].resize(asset.nodeCount());

        std::vector<SkeletonNodeGpu> gpuNodes(MAX_BONES_PER_SKELETON);
        for (uint32_t i = 0u; i < asset.nodeCount(); ++i) {
            assetRest_[id][i]        = asset.nodes[i].rest;
            gpuNodes[i].inverseBind  = asset.nodes[i].inverseBind;
            gpuNodes[i].parent       = asset.nodes[i].parent;
            gpuNodes[i].isBone       = asset.nodes[i].isBone ? 1u : 0u;
        }
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            pendingAssetUploads_[f].push_back(PendingAssetUpload{id, gpuNodes});
        }
    }

    void SkeletonPackage::unregisterSkeletonAsset(
        AssetEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        const auto it = entityToAsset_.find(entity);
        if (it == entityToAsset_.end()) return;
        const SkeletonAssetId id = it->second;
        entityToAsset_.erase(it);
        for (uint32_t f = 0u; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            std::erase_if(pendingAssetUploads_[f], [id](const PendingAssetUpload& u) { return u.id == id; });
        }
        deletionQueue.enqueue(frameIndex, [this, id]() {
            if (id < assetNodeCount_.size()) {
                assetNodeCount_[id] = 0u;
                assetRest_[id].clear();
            }
            freeAssetIds_.push_back(id);
        });
    }

    void SkeletonPackage::createSkeleton(
        SkeletonEntity entity,
        AssetEntity assetEntity,
        MeshPackage& meshes,
        ClasPtlasPackage& clasPtlas) {
        const auto assetIt = entityToAsset_.find(assetEntity);
        if (assetIt == entityToAsset_.end()) {
            LYNN_LOGW("SkeletonPackage", "createSkeleton", "Unknown SkeletonAsset entity; skipping.");
            return;
        }
        const SkeletonAssetId assetId = assetIt->second;

        SkeletonId slot = 0u;
        if (const auto it = entityToSlot_.find(entity); it != entityToSlot_.end()) {
            slot = it->second;
        } else {
            slot = skeletonBuffer_.allocate();
            entityToSlot_.emplace(entity, slot);
            slotOwner_[slot] = entity;
            ++activeSkeletonCount_;
        }
        slotAsset_[slot] = assetId;
        slotStamp_[slot] = 0u;

        // Seed rest pose across all MAX_FRAMES_IN_FLIGHT so static/unanimated skeletons have valid matrices on frame 0!
        restPending_.push_back(RestPending{slot, MAX_FRAMES_IN_FLIGHT});

        // Flush any SkeletonMeshes that arrived before this parent Skeleton
        for (size_t i = 0; i < pendingMeshes_.size(); ) {
            if (pendingMeshes_[i].parent == entity) {
                PendingSkeletonMesh pm = std::move(pendingMeshes_[i]);
                pendingMeshes_.erase(pendingMeshes_.begin() + static_cast<ptrdiff_t>(i));
                emitSkeletonMeshInternal(pm, slot, meshes, clasPtlas);
            } else {
                ++i;
            }
        }
    }

    void SkeletonPackage::destroySkeleton(
        SkeletonEntity entity,
        uint32_t frameIndex,
        DeferredDeletionQueue& deletionQueue,
        ClasPtlasPackage& clasPtlas) {
        std::erase_if(pendingMeshes_, [entity](const PendingSkeletonMesh& pm) { return pm.parent == entity; });

        const auto it = entityToSlot_.find(entity);
        if (it == entityToSlot_.end()) return;
        const SkeletonId slot = it->second;
        entityToSlot_.erase(it);
        slotOwner_[slot] = 0u;
        if (activeSkeletonCount_ > 0u) --activeSkeletonCount_;

        std::erase_if(restPending_, [slot](const RestPending& rp) { return rp.slot == slot; });

        deletionQueue.enqueue(frameIndex, [this, slot]() {
            skeletonBuffer_.free(slot);
        });
        clasPtlas.markDynamicPtlasDirty();
    }

    void SkeletonPackage::emitSkeletonMeshInternal(
        const PendingSkeletonMesh& pm,
        SkeletonId skelSlot,
        MeshPackage& meshes,
        ClasPtlasPackage& clasPtlas) {
        const bool isSkinned = (pm.boneNodeIndex == UINT32_MAX);
        const uint32_t meshFlags = pm.flags | MESH_FLAG_IS_SKELETON;

        const MeshId meshId = meshes.createMesh(
            pm.entity,
            pm.pipeId,
            pm.transformId,
            pm.localTransformId,
            pm.geoInfoId,
            pm.material,
            meshFlags,
            pm.visibilityMask,
            pm.lodClampAndFlags,
            pm.lodBias,
            pm.cullScreenRadius,
            pm.shadowCullScale,
            skelSlot,
            pm.boneNodeIndex,
            PTLAS_SKELETON_PARTITION);

        if (isSkinned) {
            clasPtlas.clearMeshDynamicBlasSlot(meshId);
        }

        const auto it = trackedSkinnedMeshes_.find(pm.entity);
        if (it == trackedSkinnedMeshes_.end()) {
            trackedSkinnedMeshes_.emplace(pm.entity, isSkinned);
            if (isSkinned) ++activeSkinnedMeshCount_;
        } else {
            if (it->second && !isSkinned && activeSkinnedMeshCount_ > 0u) --activeSkinnedMeshCount_;
            if (!it->second && isSkinned) ++activeSkinnedMeshCount_;
            it->second = isSkinned;
        }
        clasPtlas.markDynamicPtlasDirty();
    }

    void SkeletonPackage::createSkeletonMesh(
        SkeletonEntity parentSkeleton,
        SkeletonMeshEntity entity,
        uint32_t pipeId,
        TransformId transformId,
        TransformId localTransformId,
        GeometryInfoId geoInfoId,
        const Material& material,
        uint32_t boneNodeIndex,
        uint32_t flags,
        uint8_t visibilityMask,
        uint32_t lodClampAndFlags,
        float lodBias,
        float cullScreenRadius,
        float shadowCullScale,
        MeshPackage& meshes,
        ClasPtlasPackage& clasPtlas) {

        PendingSkeletonMesh pm{};
        pm.parent           = parentSkeleton;
        pm.entity           = entity;
        pm.pipeId           = pipeId;
        pm.transformId      = transformId;
        pm.localTransformId = localTransformId;
        pm.geoInfoId        = geoInfoId;
        pm.material         = material;
        pm.boneNodeIndex    = boneNodeIndex;
        pm.flags            = flags;
        pm.visibilityMask   = visibilityMask;
        pm.lodClampAndFlags = lodClampAndFlags;
        pm.lodBias          = lodBias;
        pm.cullScreenRadius = cullScreenRadius;
        pm.shadowCullScale  = shadowCullScale;

        const auto skIt = entityToSlot_.find(parentSkeleton);
        if (skIt == entityToSlot_.end()) {
            // Parent skeleton hasn't arrived yet: replace existing pending entry or queue it
            for (auto& existing : pendingMeshes_) {
                if (existing.entity == entity) {
                    existing = std::move(pm);
                    return;
                }
            }
            pendingMeshes_.push_back(std::move(pm));
            return;
        }

        emitSkeletonMeshInternal(pm, skIt->second, meshes, clasPtlas);
    }

    void SkeletonPackage::destroySkeletonMesh(
        SkeletonMeshEntity entity,
        MeshPackage& meshes,
        ClasPtlasPackage& clasPtlas) {
        std::erase_if(pendingMeshes_, [entity](const PendingSkeletonMesh& pm) { return pm.entity == entity; });

        const MeshId mid = meshes.getMeshId(entity);
        if (mid != INVALID_INDEX) {
            clasPtlas.clearMeshDynamicBlasSlot(mid);
        }
        meshes.destroyMesh(entity);

        const auto it = trackedSkinnedMeshes_.find(entity);
        if (it != trackedSkinnedMeshes_.end()) {
            if (it->second && activeSkinnedMeshCount_ > 0u) --activeSkinnedMeshCount_;
            trackedSkinnedMeshes_.erase(it);
        }
        clasPtlas.markDynamicPtlasDirty();
    }

    bool SkeletonPackage::updatePoses(uint32_t frameIndex, TripleBuffer<SkeletonPoseSnapshot>& tripleBuffer) {
        const bool hasNewSnapshot = tripleBuffer.update();
        if (hasNewSnapshot) {
            resendRemaining_ = MAX_FRAMES_IN_FLIGHT - 1u;
        }
        const bool uploadSnapshot = hasNewSnapshot || (resendRemaining_ > 0u);
        if (!hasNewSnapshot && resendRemaining_ > 0u) {
            --resendRemaining_;
        }

        if (!uploadSnapshot && restPending_.empty()) {
            frameUploadCount_ = 0u;
            framePoseCount_   = 0u;
            return false;
        }

        ++frameStamp_;
        uint32_t uploads = 0u;
        uint32_t poses   = 0u;

        // 1. Copy latest animated poses from lock-free TripleBuffer read slot
        if (uploadSnapshot) {
            const SkeletonPoseSnapshot& snap = tripleBuffer.read_slot();
            for (uint32_t i = 0u; i < snap.headerCount; ++i) {
                const auto& hdr = snap.headers[i];
                const auto it = entityToSlot_.find(hdr.entity);
                if (it == entityToSlot_.end()) continue;
                const SkeletonId slot = it->second;
                const SkeletonAssetId assetId = slotAsset_[slot];
                if (assetId >= assetNodeCount_.size() || assetNodeCount_[assetId] == 0u) continue;
                const uint32_t nodeCount = std::min(hdr.nodeCount, assetNodeCount_[assetId]);
                if (hdr.firstPose + nodeCount > snap.poseCount) continue;
                if (uploads >= MAX_SKELETONS || poses + nodeCount > MAX_SKELETON_POSES_PER_FRAME) break;

                uploadBuffer_.push_back(frameIndex, SkeletonUpload{slot, assetId, nodeCount, poses});
                for (uint32_t n = 0u; n < nodeCount; ++n) {
                    poseBuffer_.push_back(frameIndex, snap.poses[hdr.firstPose + n]);
                }
                slotStamp_[slot] = frameStamp_;
                ++uploads;
                poses += nodeCount;
            }
        }

        // 2. Seed rest poses for newly spawned skeletons (skipped if already overwritten by animated pose above)
        for (size_t i = 0; i < restPending_.size(); ) {
            RestPending& rp = restPending_[i];
            if (slotOwner_[rp.slot] == 0u || rp.framesRemaining == 0u) {
                restPending_.erase(restPending_.begin() + static_cast<ptrdiff_t>(i));
                continue;
            }
            const SkeletonAssetId assetId = slotAsset_[rp.slot];
            if (assetId < assetNodeCount_.size() && assetNodeCount_[assetId] > 0u &&
                slotStamp_[rp.slot] != frameStamp_) {
                const uint32_t nodeCount = assetNodeCount_[assetId];
                if (uploads < MAX_SKELETONS && poses + nodeCount <= MAX_SKELETON_POSES_PER_FRAME) {
                    uploadBuffer_.push_back(frameIndex, SkeletonUpload{rp.slot, assetId, nodeCount, poses});
                    for (uint32_t n = 0u; n < nodeCount; ++n) {
                        poseBuffer_.push_back(frameIndex, assetRest_[assetId][n]);
                    }
                    slotStamp_[rp.slot] = frameStamp_;
                    ++uploads;
                    poses += nodeCount;
                }
            }
            --rp.framesRemaining;
            if (rp.framesRemaining == 0u) {
                restPending_.erase(restPending_.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }

        frameUploadCount_ = uploads;
        framePoseCount_   = poses;
        return (uploads > 0u);
    }

    void SkeletonPackage::copy(uint32_t frameIndex, const Command& cmd) {
        assetStaging_[frameIndex].reset();

        auto& uploads = pendingAssetUploads_[frameIndex];
        if (!uploads.empty()) {
            const uint32_t totalNodes = static_cast<uint32_t>(uploads.size()) * MAX_BONES_PER_SKELETON;
            assetStaging_[frameIndex].emplace(totalNodes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
            auto& st = *assetStaging_[frameIndex];

            uint32_t srcCursor = 0u;
            for (const auto& u : uploads) {
                std::memcpy(st.pMemory + srcCursor, u.nodes.data(), sizeof(SkeletonNodeGpu) * MAX_BONES_PER_SKELETON);
                const uint32_t dstOffset = u.id * MAX_BONES_PER_SKELETON;
                nodeAssetBuffer_.recordCopyFrom(frameIndex, st, srcCursor, dstOffset, MAX_BONES_PER_SKELETON, cmd);
                srcCursor += MAX_BONES_PER_SKELETON;
            }
            uploads.clear();
        }

        if (frameUploadCount_ > 0u) {
            uploadBuffer_.copyToGpu(frameIndex, cmd);
            poseBuffer_.copyToGpu(frameIndex, cmd);
        }
    }

    bool SkeletonPackage::recordPoseCompute(uint32_t frameIndex, const Command& cmd) {
        if (frameUploadCount_ == 0u) return false;

        const VkDescriptorSet ds = poseDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, posePipe_.getVkPipeline());
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            poseDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
        vkCmdPushConstants(cmd.vkCommandBuffer, poseDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t), &frameUploadCount_);
        vkCmdDispatch(cmd.vkCommandBuffer, frameUploadCount_, 1u, 1u);
        return true;
    }

    bool SkeletonPackage::recordLodCutAndSkin(
        uint32_t frameIndex,
        uint32_t meshHighWater,
        const glm::vec3& camPos,
        float fovRadians,
        const RayTracingConfig& rtCfg,
        ClasPtlasPackage& clasPtlas,
        const Command& cmd) {
        if (activeSkinnedMeshCount_ == 0u || meshHighWater == 0u) return false;

        // 1. Reset indirect dispatch command to {0, 1, 1}
        const VkDispatchIndirectCommand initCmd{0u, 1u, 1u};
        vkCmdUpdateBuffer(cmd.vkCommandBuffer, skinIndirectCmdBuffer_.getVkBuffer(frameIndex), 0u, sizeof(initCmd), &initCmd);

        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        // 2. Pre-skinning Cluster-DAG cut + omnidirectional 3-tier cull + staggered update rate scheduler!
        const float fovTan = 2.0f * std::tan(std::clamp(fovRadians, 0.05f, 3.0f) * 0.5f);
        SkeletonLodCutPush cutPc{};
        cutPc.camPosAndFovTan    = glm::vec4(camPos, fovTan);
        cutPc.dynClasOutBaseAddr = clasPtlas.getDynClasOutAddrsAddress(frameIndex);
        cutPc.meshHighWater      = meshHighWater;
        cutPc.frameCounter       = static_cast<uint32_t>(clasPtlas.getFrameCounter());
        cutPc.maxDynClusters     = ClasPtlasPackage::kMaxDynClustersPerFrame;
        cutPc.maxDynVerts        = ClasPtlasPackage::kMaxDynVertsPerFrame;
        cutPc.maxDynBlas         = ClasPtlasPackage::kMaxDynBlasPerFrame;
        cutPc.screenHeight       = static_cast<float>(std::max(1u, vkExtent2D.height));
        cutPc.baseErrorPx        = std::max(0.15f, rtCfg.lodErrorPixels);
        cutPc.globalLodScale     = std::exp2(std::clamp(rtCfg.lodBias, -3.0f, 3.0f));
        cutPc.flags              = (rtCfg.enableLod ? 1u : 0u) |
                                   (rtCfg.enableDistanceCulling ? 2u : 0u) |
                                   (rtCfg.enableStaggeredSkeletonUpdates ? 4u : 0u);

        const VkDescriptorSet cutDs = lodCutDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, lodCutPipe_.getVkPipeline());
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            lodCutDescrSet_.getVkPipelineLayout(), 0u, 1u, &cutDs, 0u, nullptr);
        vkCmdPushConstants(cmd.vkCommandBuffer, lodCutDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SkeletonLodCutPush), &cutPc);
        vkCmdDispatch(cmd.vkCommandBuffer, (meshHighWater + 63u) / 64u, 1u, 1u);

        // 3. Barrier: skinTasks + skinIndirectCmd writes -> Indirect Skinning Dispatch
        recordBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        // 4. Indirect GPU Skinning: ONE 64-thread workgroup per ACTIVE cluster ONLY!
        const uint32_t ringIdx = clasPtlas.getCurrentRingIndex();
        SkeletonSkinPush skinPc{};
        skinPc.ringDynVertBaseAddr   = clasPtlas.getRingDynVertAddress(ringIdx);
        skinPc.ringDynHeaderBaseAddr = clasPtlas.getRingDynHeaderAddress(ringIdx);
        skinPc.ringIndex             = ringIdx;

        const VkDescriptorSet skinDs = skinClustersDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, skinClustersPipe_.getVkPipeline());
        vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
            skinClustersDescrSet_.getVkPipelineLayout(), 0u, 1u, &skinDs, 0u, nullptr);
        vkCmdPushConstants(cmd.vkCommandBuffer, skinClustersDescrSet_.getVkPipelineLayout(),
            VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(SkeletonSkinPush), &skinPc);
        vkCmdDispatchIndirect(cmd.vkCommandBuffer, skinIndirectCmdBuffer_.getVkBuffer(frameIndex), 0u);

        clasPtlas.notifyExternalDynamicBlasSubmitted(
            std::min(ClasPtlasPackage::kMaxDynBlasPerFrame, activeSkinnedMeshCount_ + 64u));
        return true;
    }

} // namespace Lynn::Core
