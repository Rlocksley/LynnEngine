#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "PipelineConfig.hpp"

namespace Lynn::Core {

    struct RenderSceneConfig {
        uint32_t maxMeshVertices{2u * 1024u * 1024u};
        uint32_t maxMeshIndices{12u * 1024u * 1024u};
        uint32_t maxGeometryInfos{MAX_GEOMETRY_INFOS};
        uint32_t maxClusterNodes{131072u};
        uint32_t maxSkeletonVertices{1024u * 1024u};
        uint32_t maxTransforms{MAX_TRANSFORMS};
        uint32_t maxMeshes{MAX_MESHES};
        uint32_t maxTextures{MAX_TEXTURES};
        uint32_t maxLights{MAX_LIGHTS};
        uint32_t maxMeshPipelines{MAX_MESH_PIPELINES};
        uint32_t maxDeformPipes{MAX_DEFORM_PIPES};
        uint32_t maxDeformTargets{MAX_DEFORM_TARGETS};
        uint32_t maxDeformVertices{MAX_DEFORM_VERTICES};
        VkDeviceSize blasScratchBudgetBytes{DEFAULT_BLAS_SCRATCH_BUDGET_BYTES};

        // Per-scene VkDescriptorPool capacities (covers RT Set 0 + Deform Set 0 + Compute/PostProcess sets)
        uint32_t maxDescriptorSets{128u};
        uint32_t maxUniformBuffers{64u};
        uint32_t maxStorageBuffers{320u};
        uint32_t maxCombinedImageSamplers{MAX_TEXTURES * MAX_FRAMES_IN_FLIGHT * 2u + 256u};
        uint32_t maxStorageImages{64u};
        uint32_t maxAccelStructs{16u};

        RayTracingConfig rayTracing{};

        static RenderSceneConfig GameDefault() {
            return RenderSceneConfig{};
        }

        // Ready for future Dual-World Loading scene extension
        static RenderSceneConfig LoadingPreset() {
            RenderSceneConfig cfg{};
            cfg.maxMeshVertices   = 256u * 1024u;
            cfg.maxMeshIndices    = 768u * 1024u;
            cfg.maxGeometryInfos  = 512u;
            cfg.maxTransforms     = 4096u;
            cfg.maxMeshes         = 4096u;
            cfg.maxTextures       = 256u;
            cfg.maxLights         = 64u;
            cfg.maxDeformTargets  = 64u;
            cfg.maxDeformVertices = 64u * 1024u;
            cfg.maxCombinedImageSamplers = cfg.maxTextures * MAX_FRAMES_IN_FLIGHT * 2u + 64u;
            cfg.blasScratchBudgetBytes = 8ull * 1024ull * 1024ull;
            return cfg;
        }
    };

} // namespace Lynn::Core
