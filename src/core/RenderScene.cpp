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

    void RenderScene::processEcsRequests(uint32_t frameIndex, uint32_t maxRequests) {
        ScopedDescriptorPool scope(descriptorPool_.get());
        auto& p = *packages_;

        // 1. Read back completed BLAS compaction size queries, LOD telemetry, & active deformer bitmask from MAX_FRAMES_IN_FLIGHT ago
        const bool compactionChanged = p.accelStruct.processCompactionReadbacks(
            frameIndex, p.geometries, deletionQueue_);
        p.accelStruct.processLodTelemetryReadback(frameIndex);
        p.accelStruct.processDeformActiveBitsReadback(frameIndex);
        p.deform.processPendingFrameInits(frameIndex, p.geometries, p.accelStruct);

        // 2. Drain atomically transferred ECS commands (transferred at end of each ECS tick)
        auto reqs = bridge_->channel.drain(maxRequests);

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

                    uint32_t texIds[8]{
                        INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX,
                        INVALID_INDEX, INVALID_INDEX, INVALID_INDEX, INVALID_INDEX
                    };
                    for (uint32_t i = 0; i < Component::Material::MAX_TEXTURES; ++i) {
                        if (r.material.textures[i] != 0u) {
                            texIds[i] = p.textures.getTextureId(r.material.textures[i]);
                        }
                    }

                    const Material gpuMat(
                        texIds,
                        r.material.albedo,
                        r.material.ambient,
                        r.material.emission,
                        r.material.specularColor,
                        glm::vec4(r.material.roughness, r.material.metallic, r.material.ior, r.material.reflectivity),
                        glm::vec4(r.material.clearcoat, r.material.clearcoatRoughness, r.material.anisotropy, r.material.subsurface),
                        glm::vec4(r.material.uvScale.x, r.material.uvScale.y, r.material.detailUvScale, r.material.normalStrength));

                    p.meshes.createMesh(r.entity, pipeId, tId, localTId, geoId, gpuMat, r.flags, r.visibilityMask,
                                        r.lodClampAndFlags, r.lodBias, r.cullScreenRadius, r.shadowCullScale);
                    p.deform.onMeshCreated(r.entity, geoId, frameIndex, p.geometries, p.meshes, p.accelStruct, deletionQueue_);
                },
                [&](const EcsRequest::DestroyMesh& r) {
                    p.deform.onMeshDestroyed(r.entity, frameIndex, p.geometries, p.meshes, p.accelStruct, deletionQueue_);
                    p.meshes.destroyMesh(r.entity);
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
                        r.entity, std::move(r.vertices), std::move(r.indices));
                    p.accelStruct.onGeometryAdded(infoId, p.geometries, r.allowBlasUpdate);
                },
                [&](EcsRequest::RegisterMeshGeometryLod& r) {
                    const auto ids = p.geometries.addGeometryLodChain(
                        r.entity, std::move(r.lodLevels), r.screenThresholds);
                    for (const GeometryInfoId id : ids) {
                        p.accelStruct.onGeometryAdded(id, p.geometries, r.allowBlasUpdate);
                    }
                },
                [&](const EcsRequest::UnregisterMeshGeometry& r) {
                    p.deform.onGeometryUnregistered(r.entity, frameIndex, p.geometries, p.meshes, p.accelStruct, deletionQueue_);
                    const auto removedIds = p.geometries.removeGeometryAllLods(r.entity, frameIndex, deletionQueue_);
                    for (const GeometryInfoId infoId : removedIds) {
                        if (infoId != INVALID_INDEX) {
                            p.accelStruct.onGeometryRemoved(infoId, frameIndex, deletionQueue_);
                        }
                    }
                },
                [&](EcsRequest::RegisterTexture& r) {
                    p.textures.createTexture(r.entity, std::move(r.texture));
                    descriptorsNeedUpdate = true;
                },
                [&](const EcsRequest::UnregisterTexture& r) {
                    if (p.textures.destroyTexture(r.entity, frameIndex, deletionQueue_)) {
                        descriptorsNeedUpdate = true;
                    }
                },
                [&](const EcsRequest::RegisterMeshPipe& r) {
                    p.rtPipeline.registerMeshPipe(r.entity, r.config);
                    p.accelStruct.markTlasDirty();
                },
                [&](const EcsRequest::UnregisterMeshPipe& r) {
                    if (p.rtPipeline.unregisterMeshPipe(r.entity, frameIndex, deletionQueue_)) {
                        p.accelStruct.markTlasDirty();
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
                        frameIndex, p.geometries, p.meshes, p.accelStruct, deletionQueue_);
                },
                [&](EcsRequest::UpdateDeformAuxData& r) {
                    p.deform.updateAuxData(r.targetEntity, r.byteOffset, std::move(r.bytes));
                },
                [&](const EcsRequest::DetachDeformer& r) {
                    p.deform.detachDeformer(
                        r.targetEntity, frameIndex, p.geometries, p.meshes, p.accelStruct, deletionQueue_);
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

        // 3. Consume lock-free transform triple buffers
        const bool transformsMoved = p.transforms.updateTransforms(
            bridge_->transformTripleBuffer,
            bridge_->meshTransformTripleBuffer);

        // 4. Collect dirty transform & mesh updates for this frame
        p.transforms.collectDirty(frameIndex);
        p.meshes.collectDirty(frameIndex);

        if (transformsMoved ||
            p.transforms.consumeChangedFlag() ||
            p.meshes.consumeChangedFlag() ||
            compactionChanged ||
            p.rtPipeline.isPipeInfoChanged() ||
            p.accelStruct.hasPendingBlasWork()) {
            p.accelStruct.markTlasDirty();
        }

        // Camera-motion & LOD config check for GPU-driven BLAS LOD re-evaluation
        const Camera& latestCam = p.camera.getLatestCamera();
        p.accelStruct.checkCameraLodDirty(
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            p.geometries.hasAnyLodChains());

        // 5. Batched unified RT pipeline + SBT rebuild (at most once per frame)
        p.rtPipeline.rebuildIfDirty(frameIndex, deletionQueue_);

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
        if (maxBarrierToken > 0u) {
            deletionQueue_.enqueue(frameIndex, [this, maxBarrierToken]() {
                uint64_t prev = completedBarrierToken_.load(std::memory_order_relaxed);
                while (prev < maxBarrierToken &&
                       !completedBarrierToken_.compare_exchange_weak(
                           prev, maxBarrierToken, std::memory_order_release, std::memory_order_relaxed)) {
                }
            });
        }
    }

    void RenderScene::recordUploadsOnly(uint32_t frameIndex, const Command& cmd) {
        auto& p = *packages_;

        // Stage 0: All staging -> device-local transfers (Camera, Transforms, Meshes, Lights, Textures, Geometries, SBT)
        p.camera.copy(frameIndex, cmd);
        p.transforms.copy(frameIndex, cmd);
        p.meshes.copy(frameIndex, cmd);
        p.lights.copy(frameIndex, cmd);
        p.textures.copy(frameIndex, cmd);
        p.geometries.copy(frameIndex, cmd);
        p.rtPipeline.copy(frameIndex, cmd);

        // Order rest-pose geometry uploads before 1-time Rest -> OutVertex[frameIndex] copies in DeformPackage!
        if (p.deform.hasActiveDeformers()) {
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            p.deform.recordStagingUploads(frameIndex, p.geometries, cmd);
        }

        // Barrier 1: Transfers/Blits/Clears -> Compute Scatter/Deform + AS Build + RT Shader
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

        // Stage 1: GPU Compute Scatter (TransformInstance -> TransformBuffer, MeshInstance -> MeshBuffer)
        p.transforms.transfer(frameIndex, cmd);
        p.meshes.transfer(frameIndex, cmd);

        // Barrier 2: Compute Scatter -> Compute Deform + Compute TLAS Builder + RT Shaders
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 1u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

        // Stage 2: GPU Compute Mesh Deformation + Optional Built-in Automatic Normal/Tangent Recompute
        const Camera& latestCam = p.camera.getLatestCamera();
        const auto& refitRequests = p.deform.recordDeformations(
            frameIndex,
            latestCam.time,
            (latestCam.deltaTime > 0.0f) ? latestCam.deltaTime : 0.016f,
            p.textures,
            p.accelStruct,
            cmd);

        if (!refitRequests.empty()) {
            // Synchronize deformed OutVertex[frameIndex] -> BLAS Build/Refit + RT Shaders + Next-Frame PrevVertices Read
            recordMemoryBarrier2(cmd.vkCommandBuffer,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                VK_ACCESS_2_SHADER_READ_BIT |
                VK_ACCESS_2_MEMORY_READ_BIT);
        }

        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 2u, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

        // Stage 3A: Batched static & initial BLAS Builds + Compaction Size Queries
        const bool builtStaticBlas = p.accelStruct.recordBlasBuildsAndCompactions(frameIndex, cmd, deletionQueue_);

        // Stage 3B: Dynamic Deformable BLAS Refits (MODE_UPDATE_KHR) & Periodic Full Rebuilds (MODE_BUILD_KHR)
        if (!refitRequests.empty()) {
            p.accelStruct.recordDynamicBlasRefits(frameIndex, refitRequests, builtStaticBlas, cmd, deletionQueue_);
            p.accelStruct.markTlasDirty();
        }

        // Barrier 3: BLAS Build/Refit -> Compute TLAS Builder + TLAS Build + RT Shaders
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_SHADER_READ_BIT |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_MEMORY_READ_BIT);

        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 3u,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);

        // Stage 4 & 5: Compute TLAS Instance & LOD Builder -> Double-buffered TLAS Build
        p.accelStruct.recordTlasBuild(
            frameIndex,
            p.meshes.getMeshHighWater(),
            glm::vec3(latestCam.camPos),
            latestCam.camPos.w,
            p.rtPipeline.getConfig(),
            cmd);

        // Barrier 4: TLAS Build -> Ray Tracing Shaders
        recordMemoryBarrier2(cmd.vkCommandBuffer,
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

        profiler_.mark(frameIndex, cmd.vkCommandBuffer, 4u, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
    }

    void RenderScene::recordFullFrame(uint32_t frameIndex, const Command& cmd) {
        auto& p = *packages_;

        profiler_.beginFrame(frameIndex, cmd.vkCommandBuffer);
        recordUploadsOnly(frameIndex, cmd);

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
        if (packages_ && packages_->geometries.hasAnyLodChains()) {
            const std::string lodStr = packages_->accelStruct.formatLodSummary();
            if (!lodStr.empty()) {
                s += " | " + lodStr;
            }
        }
        return s;
    }

} // namespace Lynn::Core
