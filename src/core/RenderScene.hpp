#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Command.hpp"
#include "DescriptorPool.hpp"
#include "DeferredDeletionQueue.hpp"
#include "GpuProfiler.hpp"
#include "RenderSceneConfig.hpp"
#include "WorldRenderBridge.hpp"
#include "PostProcessPackage.hpp"
#include "CameraPackage.hpp"
#include "TransformPackage.hpp"
#include "LightPackage.hpp"
#include "TexturePackage.hpp"
#include "GeometryPackage.hpp"
#include "MeshPackage.hpp"
#include "RayTracingPipelinePackage.hpp"
#include "AccelerationStructurePackage.hpp"
#include "DeformPackage.hpp"

namespace Lynn::Core {

    // Self-contained ray-traced GPU scene bound to one WorldRenderBridge.
    // Structurally designed so a second RenderScene(LoadingPreset) can be attached later
    // for LuEngine's 4-thread Dual-World (Game + Loading) architecture with zero refactoring.
    class RenderScene {
    public:
        RenderScene(const RenderSceneConfig& config, WorldRenderBridge& bridge);
        ~RenderScene();

        RenderScene(const RenderScene&) = delete;
        RenderScene& operator=(const RenderScene&) = delete;

        // Safe point right after fence wait for frameIndex: destroys retired GPU objects from MAX_FRAMES_IN_FLIGHT ago.
        void flushDeletions(uint32_t frameIndex);

        // Drains ECS Channel + TripleBuffers, updates BLAS compaction readbacks, rebuilds RT pipeline/SBT if dirty.
        void processEcsRequests(uint32_t frameIndex, uint32_t maxRequests = 65536u);

        // Stages 1-5: Uploads, Compute Scatter, BLAS Build/Compaction, Compute TLAS Instance Build, TLAS Build.
        // Reusable directly by a background Loading-mode transfer pass without tracing rays or presenting.
        void recordUploadsOnly(uint32_t frameIndex, const Command& cmd);

        // Stages 1-7: Full frame including Stage 6 Ray Tracing + Stage 7 Dynamic Rendering ACES Tone-Mapping.
        void recordFullFrame(uint32_t frameIndex, const Command& cmd);

        void onSwapchainRecreated();

        uint64_t getCompletedBarrierToken() const {
            return completedBarrierToken_.load(std::memory_order_acquire);
        }

        std::string getProfilerSummary() const;
        GpuProfiler::TimingsMs getGpuTimings() const { return profiler_.getTimings(); }
        LodStats getLodStats() const { return packages_ ? packages_->accelStruct.getLodStats() : LodStats{}; }

    private:
        struct Packages {
            PostProcessPackage           postProcess;
            CameraPackage                camera;
            TransformPackage             transforms;
            LightPackage                 lights;
            TexturePackage               textures;
            GeometryPackage              geometries;
            MeshPackage                  meshes;
            RayTracingPipelinePackage    rtPipeline;
            AccelerationStructurePackage accelStruct;
            DeformPackage                deform;

            explicit Packages(const RenderSceneConfig& cfg)
                : postProcess(),
                  camera(),
                  transforms(cfg.maxTransforms),
                  lights(cfg.maxLights),
                  textures(cfg.maxTextures),
                  geometries(cfg.maxMeshVertices, cfg.maxMeshIndices, cfg.maxGeometryInfos),
                  meshes(cfg.maxMeshes),
                  rtPipeline(cfg.maxMeshPipelines, cfg.rayTracing),
                  accelStruct(cfg.maxMeshes, cfg.maxGeometryInfos, cfg.blasScratchBudgetBytes,
                              transforms, meshes, geometries, rtPipeline.getPipeInfoBuffer()),
                  deform(cfg.maxDeformTargets, cfg.maxDeformVertices, camera, textures) {
                rtPipeline.buildDescriptorSet(
                    accelStruct.getTlasArray(),
                    postProcess.getHdrImageView(),
                    camera, transforms, meshes, geometries, lights, textures,
                    accelStruct.getMeshLodRuntimeBuffer());
            }
        };

        RenderSceneConfig config_{};
        WorldRenderBridge* bridge_{nullptr};
        SceneDescriptorPool descriptorPool_;
        DeferredDeletionQueue deletionQueue_;
        std::unique_ptr<Packages> packages_;
        GpuProfiler profiler_;

        uint32_t descriptorDirtyFrames_{0u};
        std::atomic<uint64_t> completedBarrierToken_{0u};
    };

} // namespace Lynn::Core
