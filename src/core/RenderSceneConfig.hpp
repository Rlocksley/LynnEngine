#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "PipelineConfig.hpp"

namespace Lynn::Core {

    struct RenderSceneConfig {
        uint32_t maxMeshVertices{MAX_MESH_VERTICES};
        uint32_t maxMeshIndices{MAX_MESH_INDICES};
        uint32_t maxGeometryInfos{MAX_GEOMETRY_INFOS};
        uint32_t maxTransforms{MAX_TRANSFORMS};
        uint32_t maxMeshes{MAX_MESHES};
        uint32_t maxTextures{MAX_TEXTURES};
        uint32_t maxLights{MAX_LIGHTS};
        uint32_t maxMeshPipelines{MAX_MESH_PIPELINES};
        VkDeviceSize blasScratchBudgetBytes{DEFAULT_BLAS_SCRATCH_BUDGET_BYTES};

        // Per-scene VkDescriptorPool capacities
        uint32_t maxDescriptorSets{96u};
        uint32_t maxUniformBuffers{64u};
        uint32_t maxStorageBuffers{256u};
        uint32_t maxCombinedImageSamplers{MAX_TEXTURES * MAX_FRAMES_IN_FLIGHT + 128u};
        uint32_t maxStorageImages{64u};
        uint32_t maxAccelStructs{16u};

        RayTracingConfig rayTracing{};

        static RenderSceneConfig GameDefault() {
            return RenderSceneConfig{};
        }

        // Ready for future Dual-World Loading scene extension
        static RenderSceneConfig LoadingPreset() {
            RenderSceneConfig cfg{};
            cfg.maxMeshVertices  = 256u * 1024u;
            cfg.maxMeshIndices   = 768u * 1024u;
            cfg.maxGeometryInfos = 512u;
            cfg.maxTransforms    = 4096u;
            cfg.maxMeshes        = 4096u;
            cfg.maxTextures      = 256u;
            cfg.maxLights        = 64u;
            cfg.maxCombinedImageSamplers = cfg.maxTextures * MAX_FRAMES_IN_FLIGHT + 32u;
            cfg.blasScratchBudgetBytes = 8ull * 1024ull * 1024ull;
            return cfg;
        }
    };

} // namespace Lynn::Core
