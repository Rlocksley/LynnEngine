#include "RenderScene.hpp"

namespace Lynn::Core {

    namespace {
        template<class... Ts> struct Overloaded : Ts... { using Ts::operator()...; };
        template<class... Ts> Overloaded(Ts...) -> Overloaded<Ts...>;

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

        Material buildGpuMaterial(const EcsRequest::MaterialData& m, const TexturePackage& textures) {
            uint32_t texIds[8]{
                INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX,
                INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX
            };
            for (uint32_t i = 0u; i < Component::Material::MAX_TEXTURES; ++i) {
                if (m.textures[i] != 0u) {
                    texIds[i] = textures.getTextureId(m.textures[i]);
                }
            }
            return Material(
                texIds,
                m.albedo,
                m.ambient,
                m.emission,
                m.specularColor,
                glm::vec4(m.roughness, m.metallic, m.ior, m.reflectivity),
                glm::vec4(m.clearcoat, m.clearcoatRoughness, m.anisotropy, m.subsurface),
                glm::vec4(m.uvScale.x, m.uvScale.y, m.detailUvScale, m.normalStrength));
        }
    }

    RenderScene::RenderScene(const RenderSceneConfig& config, WorldRenderBridge& bridge)
        : config_(config),
          bridge_(&bridge),
          descriptorPool_(
              config.maxDescriptorSets,
              config.maxUniformBuffers,
              config.maxStorageBuffers,
              config.maxCombinedImageSamplers,
              config.maxStorageImages,
              config.maxAccelStructs) {
        ScopedDescriptorPool scope(descriptorPool_.get());
        packages_ = std::make_unique<Packages>(config_);
    }

    RenderScene::~RenderScene() {
        vkDeviceWaitIdle(vkDevice);
        deletionQueue_.flushAll();
        packages_.reset();
    }

    void RenderScene::flushDeletions(uint32_t frameIndex) {
        deletionQueue_.flush(frameIndex);
    }

    void RenderScene::flushAllDeletions() {
        deletionQueue_.flushAll();
    }

    void RenderScene::setOverlayPass(IPostToneMapOverlayPass* overlay) {
        if (packages_) {
            packages_->postProcess.setOverlayPass(overlay);
        }
    }

    bool RenderScene::processEcsRequests(uint32_t frameIndex, uint32_t maxRequests, uint64_t* outBarrierToken) {
        ScopedDescriptorPool scope(descriptorPool_.get());
        auto& p = *packages_;

        // 1. Read back completed zero-stall CLAS/PTLAS telemetry & active deformer bitmask from MAX_FRAMES_IN_FLIGHT ago
        p.clasPtlas.processTelemetryReadbacks(frameIndex);
        p.deform.processPendingFrameInits(frameIndex);

        // 2. Drain atomically transferred ECS commands (transferred at end of each ECS tick)
        auto reqs = bridge_->channel.drain(maxRequests);
        const bool hadReqs = !reqs.empty();

        bool descriptorsNeedUpdate = false;
        uint64_t maxBarrierToken = 0u;

        for (auto& req : reqs) {
            std::visit(Overloaded{
                [&](const EcsRequest::CreateTransform& r) {
                    p.transforms.createTransform(r.entity, r.transform);
                },
                [&](const EcsRequest::DestroyTransform& r) {
                    p.transforms.destroyTransform(r.entity);
                },
                [&](const EcsRequest::CreateMeshTransform& r) {
                    p.transforms.createLocalTransform(r.entity, r.transform);
                },
                [&](const EcsRequest::DestroyMeshTransform& r) {
                    p.transforms.destroyLocalTransform(r.entity);
                },
                [&](const EcsRequest::CreateMesh& r) {
                    if (r.mesh == 0u || r.pipe == 0u) return;
                    const TransformId tId = (r.parent != 0u && p.transforms.hasTransform(r.parent))
                        ? p.transforms.getTransformId(r.parent)
                        : IDENTITY_TRANSFORM_ID;
                    const TransformId localTId = (r.parent != 0u)
                        ? p.transforms.getLocalTransformId(r.parent)
                        : IDENTITY_TRANSFORM_ID;
                    const uint32_t pipeId = p.rtPipeline.getMeshPipeId(r.pipe);
                    const uint32_t geoId  = p.geometries.getGeometryInfoId(r.mesh);
                    const Material gpuMat = buildGpuMaterial(r.material, p.textures);

                    const bool geoDeformable = p.geometries.isAlive(geoId) &&
                        ((p.geometries.getGeometryInfo(geoId).flags & GEO_FLAG_DEFORMABLE) != 0u);
                    uint32_t meshFlags = geoDeformable ? (r.flags | MESH_FLAG_DEFORMABLE) : r.flags;
                    if (r.visible == 0u) meshFlags |= MESH_FLAG_HIDDEN;
                    const bool isHlod            = (meshFlags & MESH_FLAG_HLOD) != 0u;
                    const bool isStaticPartition = ((meshFlags & MESH_FLAG_IS_STATIC) != 0u) && !geoDeformable && !isHlod;
                    const uint32_t ptlasPart = isHlod
                        ? PTLAS_HLOD_PARTITION
                        : ((r.spatialPartition != UINT32_MAX && isStaticPartition)
                            ? (r.spatialPartition % PTLAS_STATIC_PARTITIONS)
                            : (isStaticPartition
                                ? static_cast<uint32_t>(r.entity % PTLAS_STATIC_PARTITIONS)
                                : PTLAS_DYNAMIC_PARTITION));

                    const uint32_t oldPart = p.meshes.getMeshPtlasPartition(r.entity);
                    p.meshes.createMesh(r.entity, pipeId, tId, localTId, geoId, gpuMat, meshFlags, r.visibilityMask,
                                        r.lodClampAndFlags, r.lodBias, r.cullScreenRadius, r.shadowCullScale,
                                        INVALID_INDEX, INVALID_INDEX, ptlasPart);
                    p.deform.onMeshCreated(r.entity, geoId, frameIndex, p.geometries, p.meshes, p.clasPtlas, deletionQueue_);
                    if (oldPart != INVALID_INDEX && oldPart != ptlasPart) {
                        p.clasPtlas.markPtlasPartitionDirty(oldPart);
                    }
                    p.clasPtlas.markPtlasPartitionDirty(ptlasPart);
                },
                [&](const EcsRequest::DestroyMesh& r) {
                    p.deform.onMeshDestroyed(r.entity, frameIndex, p.geometries, p.meshes, p.clasPtlas, deletionQueue_);
                    const uint32_t oldPart = p.meshes.destroyMesh(r.entity);
                    if (oldPart != INVALID_INDEX) {
                        p.clasPtlas.markPtlasPartitionDirty(oldPart);
                    }
                },
                [&](const EcsRequest::SetMeshVisibility& r) {
                    const uint32_t part = p.meshes.setMeshVisibility(r.entity, r.visible != 0u, r.visibilityMaskOverride);
                    if (part != INVALID_INDEX) {
                        p.clasPtlas.markPtlasPartitionDirty(part);
                    }
                },
                [&](const EcsRequest::RegisterSkeletonAsset& r) {
                    p.skeletons.registerSkeletonAsset(r.entity, r.asset);
                },
                [&](const EcsRequest::UnregisterSkeletonAsset& r) {
                    p.skeletons.unregisterSkeletonAsset(r.entity, frameIndex, deletionQueue_);
                },
                [&](EcsRequest::RegisterSkeletonGeometry& r) {
                    const GeometryInfoId infoId = p.geometries.addSkeletonClusterDag(
                        r.entity, std::move(r.dag), r.cullScreenRadius);
                    p.clasPtlas.onGeometryAdded(infoId, p.geometries, /*buildTemplate=*/true);
                },
                [&](const EcsRequest::UnregisterSkeletonGeometry& r) {
                    const GeometryInfoId infoId = p.geometries.removeGeometry(r.entity, frameIndex, deletionQueue_);
                    if (infoId != INVALID_INDEX) {
                        p.clasPtlas.onGeometryRemoved(infoId, frameIndex, deletionQueue_);
                    }
                },
                [&](const EcsRequest::CreateSkeleton& r) {
                    p.skeletons.createSkeleton(r.entity, r.asset, p.meshes, p.clasPtlas);
                },
                [&](const EcsRequest::DestroySkeleton& r) {
                    p.skeletons.destroySkeleton(r.entity, frameIndex, deletionQueue_, p.clasPtlas);
                },
                [&](const EcsRequest::CreateSkeletonMesh& r) {
                    if (r.mesh == 0u || r.pipe == 0u || r.parent == 0u) return;
                    const TransformId tId = p.transforms.hasTransform(r.parent)
                        ? p.transforms.getTransformId(r.parent)
                        : IDENTITY_TRANSFORM_ID;
                    const TransformId localTId = p.transforms.getLocalTransformId(r.parent);
                    const uint32_t pipeId = p.rtPipeline.getMeshPipeId(r.pipe);
                    const uint32_t geoId  = p.geometries.getGeometryInfoId(r.mesh);
                    const Material gpuMat = buildGpuMaterial(r.material, p.textures);

                    uint32_t skelFlags = r.flags;
                    if (r.visible == 0u) skelFlags |= MESH_FLAG_HIDDEN;
                    p.skeletons.createSkeletonMesh(
                        r.parent, r.entity, pipeId, tId, localTId, geoId, gpuMat,
                        r.nodeIndex, skelFlags, r.visibilityMask,
                        r.lodClampAndFlags, r.lodBias, r.cullScreenRadius, r.shadowCullScale,
                        p.meshes, p.clasPtlas);
                },
                [&](const EcsRequest::DestroySkeletonMesh& r) {
                    p.skeletons.destroySkeletonMesh(r.entity, p.meshes, p.clasPtlas);
                },
                [&](const EcsRequest::CreateLight& r) {
                    const TransformId tId = (r.parent != 0u && p.transforms.hasTransform(r.parent))
                        ? p.transforms.getTransformId(r.parent)
                        : IDENTITY_TRANSFORM_ID;
                    p.lights.createLight(r.entity, r.light, tId);
                },
                [&](const EcsRequest::DestroyLight& r) {
                    p.lights.destroyLight(r.entity);
                },
                [&](const EcsRequest::UpdateCamera& r) {
                    p.camera.update(r);
                },
                [&](EcsRequest::RegisterMeshGeometry& r) {
                    const GeometryInfoId infoId = p.geometries.addGeometry(
                        r.entity, r.vertices, r.indices, r.allowBlasUpdate);
                    p.clasPtlas.onGeometryAdded(infoId, p.geometries, r.allowBlasUpdate);
                },
                [&](EcsRequest::RegisterMeshGeometryLod& r) {
                    const GeometryInfoId infoId = p.geometries.addGeometryLodChain(
                        r.entity, std::move(r.lodLevels), r.screenThresholds, r.allowBlasUpdate);
                    p.clasPtlas.onGeometryAdded(infoId, p.geometries, r.allowBlasUpdate);
                },
                [&](EcsRequest::RegisterMeshClusterDag& r) {
                    const GeometryInfoId infoId = p.geometries.addMeshClusterDag(
                        r.entity, std::move(r.dag), r.allowBlasUpdate, r.cullScreenRadius);
                    p.clasPtlas.onGeometryAdded(infoId, p.geometries, r.allowBlasUpdate);
                },
                [&](const EcsRequest::UnregisterMeshGeometry& r) {
                    p.deform.onGeometryUnregistered(r.entity, frameIndex, p.geometries, p.meshes, p.clasPtlas, deletionQueue_);
                    const GeometryInfoId infoId = p.geometries.removeGeometry(r.entity, frameIndex, deletionQueue_);
                    if (infoId != INVALID_INDEX) {
                        p.clasPtlas.onGeometryRemoved(infoId, frameIndex, deletionQueue_);
                    }
                },
                [&](EcsRequest::RegisterTexture& r) {
                    p.textures.createTexture(r.entity, std::move(r.texture));
                    descriptorsNeedUpdate = true;
                },
                [&](EcsRequest::RegisterStreamedTexture& r) {
                    p.textures.createStreamedTexture(r.entity, std::move(r.texture), r.lowMipMaxDim);
                    descriptorsNeedUpdate = true;
                },
                [&](const EcsRequest::TouchStreamedTexture& r) {
                    p.textures.touchStreamedTexture(r.entity, p.clasPtlas.getFrameCounter(), r.wantHighRes != 0u);
                },
                [&](const EcsRequest::SetStreamingVramBudgets& r) {
                    if (r.textureBudgetBytes > 0u) p.textures.setStreamingBudgetBytes(r.textureBudgetBytes);
                    if (r.clasBudgetBytes > 0u)    p.clasStreamingPool.setBudgetBytes(r.clasBudgetBytes);
                },
                [&](const EcsRequest::UnregisterTexture& r) {
                    if (p.textures.destroyTexture(r.entity, frameIndex, deletionQueue_)) {
                        descriptorsNeedUpdate = true;
                    }
                },
                [&](const EcsRequest::RegisterMeshPipe& r) {
                    p.rtPipeline.registerMeshPipe(r.entity, r.config);
                    p.clasPtlas.markPtlasDirty(true);
                },
                [&](const EcsRequest::UnregisterMeshPipe& r) {
                    if (p.rtPipeline.unregisterMeshPipe(r.entity, frameIndex, deletionQueue_)) {
                        p.clasPtlas.markPtlasDirty(true);
                    }
                },
                [&](const EcsRequest::RegisterDeformPipe& r) {
                    p.deform.registerDeformPipe(r.entity, r.config);
                },
                [&](const EcsRequest::UnregisterDeformPipe& r) {
                    p.deform.unregisterDeformPipe(r.entity, frameIndex, deletionQueue_);
                },
                [&](const EcsRequest::AttachDeformer& r) {
                    p.deform.attachOrUpdateDeformer(
                        r.targetEntity, r.isMeshInstance, r.desc,
                        frameIndex, p.geometries, p.meshes, p.clasPtlas, deletionQueue_);
                },
                [&](EcsRequest::UpdateDeformAuxData& r) {
                    p.deform.updateAuxData(r.targetEntity, r.byteOffset, std::move(r.bytes));
                },
                [&](const EcsRequest::DetachDeformer& r) {
                    p.deform.detachDeformer(
                        r.targetEntity, frameIndex, p.geometries, p.meshes, p.clasPtlas, deletionQueue_);
                },
                [&](const EcsRequest::SetRayGenShader& r) {
                    p.rtPipeline.setRayGenShader(r.shaderPath);
                },
                [&](const EcsRequest::SetMissShader& r) {
                    p.rtPipeline.setMissShader(r.rayType, r.shaderPath);
                },
                [&](const EcsRequest::SetSkyTexture& r) {
                    const uint32_t skyId = (r.entity != 0u) ? p.textures.getTextureId(r.entity) : INVALID_INDEX;
                    p.rtPipeline.setSkyTexture(skyId, r.rotationRad, r.intensity);
                },
                [&](const EcsRequest::UpdateRayTracingConfig& r) {
                    p.rtPipeline.setRayTracingConfig(r.config);
                },
                [&](const EcsRequest::LoadingBarrier& r) {
                    maxBarrierToken = std::max(maxBarrierToken, r.token);
                }
            }, req);
        }

        // 3. Consume lock-free transform & skeleton pose triple buffers
        const bool transformsMoved = p.transforms.updateTransforms(
            bridge_->transformTripleBuffer,
            bridge_->meshTransformTripleBuffer);
        const bool posesUpdated = p.skeletons.updatePoses(
            frameIndex, bridge_->skeletonPoseTripleBuffer);

        // 4. Collect dirty transform & mesh updates for this frame
        p.transforms.collectDirty(frameIndex);
        p.meshes.collectDirty(frameIndex);

        const bool staticMeshChanged = p.meshes.consumeStaticChangedFlag();
        const bool anyMeshChanged    = p.meshes.consumeChangedFlag();
        const bool anyTransChanged   = p.transforms.consumeChangedFlag();

        // Note: staticMeshChanged already dirtied exact spatial partition(s) via markPtlasPartitionDirty()!
        // Only trigger full 256-partition static rebuild when transforms, pipes, or pending CLAS builds changed.
        if (anyTransChanged ||
            p.rtPipeline.isPipeInfoChanged() ||
            p.clasPtlas.hasPendingStaticBuilds()) {
            p.clasPtlas.markPtlasDirty(true);
        } else if (transformsMoved || posesUpdated || anyMeshChanged || staticMeshChanged || p.skeletons.hasActiveSkinnedMeshes()) {
            p.clasPtlas.markDynamicPtlasDirty();
        }

        // Camera-motion & Cluster-DAG LOD config check
        const Camera& latestCam = p.camera.getLatestCamera();
        p.clasPtlas.checkCameraLodDirty(
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            p.geometries.hasAnyLodChains());

        // 5. Batched unified RT pipeline + SBT rebuild (at most once per frame)
        p.rtPipeline.rebuildIfDirty(frameIndex, deletionQueue_);

        // 5B. Tier 5 Texture Mip Streaming tick (budgeted LRU promotion/demotion + UPDATE_AFTER_BIND)
        p.clasStreamingPool.flushFrameStaging(frameIndex);
        if (p.textures.tickStreaming(frameIndex, p.clasPtlas.getFrameCounter(), deletionQueue_)) {
            descriptorsNeedUpdate = true;
        }

        // 6. Per-frame safe descriptor updates (only touches frameIndex whose fence just signaled!)
        if (descriptorsNeedUpdate) {
            descriptorDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
        }
        if (descriptorDirtyFrames_ > 0u) {
            p.rtPipeline.updateDescriptorSetWrites(frameIndex);
            p.deform.updateTextureDescriptors(frameIndex);
            --descriptorDirtyFrames_;
        }

        // 7. Signal LoadingBarrier once this frame's GPU work retires
        if (outBarrierToken != nullptr) {
            *outBarrierToken = maxBarrierToken;
        } else if (maxBarrierToken > 0u) {
            deletionQueue_.enqueue(frameIndex, [this, maxBarrierToken]() {
                publishCompletedBarrierToken(maxBarrierToken);
            });
        }

        const bool hasPendingWork = hadReqs || transformsMoved || posesUpdated || anyMeshChanged ||
            anyTransChanged || p.clasPtlas.hasPendingStaticBuilds() || (maxBarrierToken > 0u) ||
            (descriptorDirtyFrames_ > 0u);
        return hasPendingWork;
    }

    void RenderScene::recordUploadsOnly(uint32_t frameIndex, const Command& cmd, bool recordProfilerMarks) {
        auto& p = *packages_;

        // Stage 0: All staging -> device-local transfers (Camera, Transforms, Meshes, Lights, Textures, Geometries, Skeletons, SBT)
        p.camera.copy(frameIndex, cmd);
        p.transforms.copy(frameIndex, cmd);
        p.meshes.copy(frameIndex, cmd);
        p.lights.copy(frameIndex, cmd);
        p.textures.copy(frameIndex, cmd);
        p.geometries.copy(frameIndex, cmd);
        p.skeletons.copy(frameIndex, cmd);
        p.rtPipeline.copy(frameIndex, cmd);

        // Order rest-pose geometry uploads before 1-time Rest -> OutVertex[frameIndex] copies in DeformPackage!
        if (p.deform.hasActiveDeformers() || p.deform.hasPendingStaging(frameIndex)) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            p.deform.recordStagingUploads(frameIndex, p.geometries, cmd);
        }

        // Barrier 1: Transfers/Blits/Clears -> Compute Scatter/Pose/Deform + CLAS/PTLAS Build + RT Shader
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT |
            VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_UNIFORM_READ_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_MEMORY_READ_BIT);

        // Stage 1: GPU Compute Scatter (Transforms + Meshes) & Skeleton Hierarchy Pose Compute
        p.transforms.transfer(frameIndex, cmd);
        p.meshes.transfer(frameIndex, cmd);
        p.skeletons.recordPoseCompute(frameIndex, cmd);

        // Barrier 2: Compute Scatter/Pose -> Compute Deform/Skin + Static CLAS/Template Build + PTLAS Builder + RT Shaders
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

        if (recordProfilerMarks) {
            profiler_.mark(frameIndex, cmd.vkCommandBuffer, 1u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }

        // Stage 2A: Static Asset CLAS, Cluster Templates & 1-Level Single-BLAS Builds (runs before deform/skin instantiate!)
        const bool builtStaticClas = p.clasPtlas.recordStaticClasBuilds(frameIndex, cmd);
        if (builtStaticClas) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_MEMORY_READ_BIT);
        }

        // Stage 2B: GPU Compute Mesh Deformation + Optional Built-in Automatic Normal/Tangent Recompute
        const Camera& latestCam = p.camera.getLatestCamera();
        const auto& deformRequests = p.deform.recordDeformations(
            frameIndex,
            latestCam.time,
            (latestCam.deltaTime > 0.0f) ? latestCam.deltaTime : 0.016f,
            p.textures,
            p.clasPtlas,
            cmd);

        if (!deformRequests.empty()) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }

        // Stage 3A: Dynamic 5-Slot Ring Arena (Deform Gather + Pre-Skinning Skeleton Cluster-DAG Cut & Indirect Skinning!)
        p.clasPtlas.beginDynamicRingFrame(frameIndex, cmd);
        if (!deformRequests.empty()) {
            p.clasPtlas.recordDeformClusterGather(frameIndex, deformRequests, p.geometries, cmd);
        }
        const bool hasSkelWork = p.skeletons.recordLodCutAndSkin(
            frameIndex,
            p.meshes.getMeshHighWater(),
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            p.clasPtlas,
            cmd);

        if (recordProfilerMarks) {
            profiler_.mark(frameIndex, cmd.vkCommandBuffer, 2u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }

        // Stage 3B: Batched Indirect INSTANTIATE_TRIANGLE_CLUSTER_NV + BUILD_CLUSTERS_BOTTOM_LEVEL_NV
        // for ALL deformed + skinned clusters in 1 GPU batch!
        p.clasPtlas.recordDynamicClasAndBlasBuilds(frameIndex, hasSkelWork, cmd);

        // Stage 3C: Static Multi-Level Cluster-DAG Cut + Cluster-BLAS Build (0.00ms when camera & static scene unchanged)
        p.clasPtlas.recordStaticMultiLevelCutAndBlas(
            frameIndex,
            p.meshes.getMeshHighWater(),
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            cmd);

        // Barrier 3: Dynamic & Static Cluster-BLAS Builds + Address Scatter + lastSkinnedFrame -> PTLAS + Next-Frame Cut + RT
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT |
            VK_ACCESS_2_SHADER_WRITE_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_MEMORY_READ_BIT);

        if (recordProfilerMarks) {
            profiler_.mark(frameIndex, cmd.vkCommandBuffer, 3u,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
        }

        // Stage 4: 259-Partition PTLAS Instance Builder -> vkCmdBuildPartitionedAccelerationStructuresNV
        p.clasPtlas.recordPtlasBuild(
            frameIndex,
            p.meshes.getMeshHighWater(),
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            cmd);

        // Barrier 4: PTLAS Build -> Ray Tracing Shaders AND next frame's incremental PTLAS src read!
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

        if (recordProfilerMarks) {
            profiler_.mark(frameIndex, cmd.vkCommandBuffer, 4u, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
        }
    }

    void RenderScene::recordFullFrame(uint32_t frameIndex, const Command& cmd) {
        auto& p = *packages_;

        profiler_.beginFrame(frameIndex, cmd.vkCommandBuffer);
        recordUploadsOnly(frameIndex, cmd, /*recordProfilerMarks=*/true);

        // Stage 6: Hardware Ray Tracing Pass (HDR R16G16B16A16_SFLOAT output)
        p.postProcess.transitionHdrForRayTracing(cmd.vkCommandBuffer);
        p.rtPipeline.traceRays(frameIndex, p.lights.getLightCount(), cmd);
        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 5u, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);

        // Stage 7: Optional Compute Kawase HDR Bloom + VK_KHR_dynamic_rendering ACES Filmic Tone-Mapping + FXAA 3.11
        const auto& rtCfg = p.rtPipeline.getConfig();
        p.postProcess.recordToneMapAndPresent(
            frameIndex, rtCfg.exposure, rtCfg.bloomIntensity, rtCfg.bloomThreshold, cmd);
        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 6u, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
    }

    void RenderScene::onSwapchainRecreated() {
        auto& p = *packages_;
        p.camera.onSwapchainRecreated();
        p.postProcess.onSwapchainRecreated();
        // Update binding 1 (HDR storage image view) across all frames (vkDeviceWaitIdle already ran)
        p.rtPipeline.updateDescriptorSetWrites();
        descriptorDirtyFrames_ = 0u;
    }

    std::string RenderScene::getProfilerSummary() const {
        std::string s = profiler_.formatSummary();
        if (packages_) {
            const std::string lodStr = packages_->clasPtlas.formatLodSummary();
            if (!lodStr.empty()) {
                s += " | " + lodStr;
            }
        }
        return s;
    }

} // namespace Lynn::Core
