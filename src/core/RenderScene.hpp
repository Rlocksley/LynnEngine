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
#include "SkeletonPackage.hpp"
#include "ClasPtlasPackage.hpp"
#include "ClasStreamingPool.hpp"
#include "DeformPackage.hpp"

namespace Lynn::Core {

    // Self-contained ray-traced GPU scene bound to one WorldRenderBridge.
    class RenderScene {
    public:
        RenderScene(const RenderSceneConfig& config, WorldRenderBridge& bridge);
        ~RenderScene();

        RenderScene(const RenderScene&) = delete;
        RenderScene& operator=(const RenderScene&) = delete;

        void flushDeletions(uint32_t frameIndex);
        void flushAllDeletions();
        bool processEcsRequests(uint32_t frameIndex, uint32_t maxRequests = 65536u, uint64_t* outBarrierToken = nullptr);
        void recordUploadsOnly(uint32_t frameIndex, const Command& cmd, bool recordProfilerMarks = false);
        void recordFullFrame(uint32_t frameIndex, const Command& cmd);
        void onSwapchainRecreated();
        void setOverlayPass(IPostToneMapOverlayPass* overlay);

        void publishCompletedBarrierToken(uint64_t token) {
            if (token == 0u) return;
            uint64_t prev = completedBarrierToken_.load(std::memory_order_relaxed);
            while (prev < token &&
                   !completedBarrierToken_.compare_exchange_weak(
                       prev, token, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }

        uint64_t getCompletedBarrierToken() const {
            return completedBarrierToken_.load(std::memory_order_acquire);
        }

        std::string getProfilerSummary() const;
        GpuProfiler::TimingsMs getGpuTimings() const { return profiler_.getTimings(); }
        LodStats getLodStats() const { return packages_ ? packages_->clasPtlas.getLodStats() : LodStats{}; }
        TextureStreamingStats getTextureStreamingStats() const {
            return packages_ ? packages_->textures.getStreamingStats() : TextureStreamingStats{};
        }
        ClasStreamingStats getClasStreamingStats() const {
            return packages_ ? packages_->clasStreamingPool.getStats() : ClasStreamingStats{};
        }

    private:
        struct Packages {
            PostProcessPackage        postProcess;
            CameraPackage             camera;
            TransformPackage          transforms;
            LightPackage              lights;
            TexturePackage            textures;
            GeometryPackage           geometries;
            MeshPackage               meshes;
            RayTracingPipelinePackage rtPipeline;
            SkeletonPackage           skeletons;
            ClasPtlasPackage          clasPtlas;
            ClasStreamingPool         clasStreamingPool;
            DeformPackage             deform;

            explicit Packages(const RenderSceneConfig& cfg)
                : postProcess(),
                  camera(),
                  transforms(cfg.maxTransforms),
                  lights(cfg.maxLights),
                  textures(cfg.maxTextures, cfg.textureStreamingBudgetBytes),
                  geometries(cfg.maxMeshVertices, cfg.maxMeshIndices, cfg.maxGeometryInfos,
                             cfg.maxClusterNodes, cfg.maxSkeletonVertices),
                  meshes(cfg.maxMeshes),
                  rtPipeline(cfg.maxMeshPipelines, cfg.rayTracing),
                  skeletons(cfg.maxMeshes),
                  clasPtlas(cfg.maxMeshes, cfg.maxGeometryInfos, cfg.maxClusterNodes, cfg.blasScratchBudgetBytes,
                            transforms, meshes, geometries, rtPipeline.getPipeInfoBuffer(),
                            skeletons.getSkeletonMatrixBuffer()),
                  clasStreamingPool(cfg.clasStreamingPoolBudgetBytes),
                  deform(cfg.maxDeformTargets, cfg.maxDeformVertices, camera, textures) {
                skeletons.buildClasDescriptorSets(transforms, meshes, geometries, clasPtlas);
                rtPipeline.buildDescriptorSet(
                    clasPtlas.getPtlasAddresses(),
                    postProcess.getHdrImageView(),
                    camera, transforms, meshes, geometries, lights, textures,
                    clasPtlas.getClasRingGlobalsBuffer());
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
