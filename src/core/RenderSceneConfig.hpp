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

        // Tier 5 VRAM Streaming Pool budgets (clamped cleanly against VK_EXT_memory_budget)
        VkDeviceSize clasStreamingPoolBudgetBytes{256ull * 1024ull * 1024ull};
        VkDeviceSize textureStreamingBudgetBytes{512ull * 1024ull * 1024ull};

        // Per-scene VkDescriptorPool capacities (covers RT Set 0 + Deform Set 0 + Compute/PostProcess sets)
        uint32_t maxDescriptorSets{128u};
        uint32_t maxUniformBuffers{64u};
        uint32_t maxStorageBuffers{384u};
        uint32_t maxCombinedImageSamplers{MAX_TEXTURES * MAX_FRAMES_IN_FLIGHT * 2u + 256u};
        uint32_t maxStorageImages{64u};
        uint32_t maxAccelStructs{16u};

        RayTracingConfig rayTracing{};

        static RenderSceneConfig GameDefault() {
            return RenderSceneConfig{};
        }

        // High-capacity AAA Open-World Streaming Preset (up to 131K meshes, 4K skeletons, 256 spatial PTLAS partitions)
        static RenderSceneConfig OpenWorldPreset() {
            RenderSceneConfig cfg{};
            cfg.maxMeshVertices     = 4u * 1024u * 1024u;
            cfg.maxMeshIndices      = 24u * 1024u * 1024u;
            cfg.maxGeometryInfos    = 16384u;
            cfg.maxClusterNodes     = 262144u;
            cfg.maxSkeletonVertices = 2u * 1024u * 1024u;
            cfg.maxTransforms       = 131072u;
            cfg.maxMeshes           = 131072u;
            cfg.maxTextures         = 4096u;
            cfg.maxLights           = 1024u;
            cfg.blasScratchBudgetBytes       = 64ull * 1024ull * 1024ull;
            cfg.clasStreamingPoolBudgetBytes = 384ull * 1024ull * 1024ull;
            cfg.textureStreamingBudgetBytes  = 768ull * 1024ull * 1024ull;
            return cfg;
        }

        // Lean 3D Ray-Traced Loading World preset (compact VRAM footprint while supporting full 3D RT + Skeletons)
        static RenderSceneConfig LoadingPreset() {
            RenderSceneConfig cfg{};
            cfg.maxMeshVertices     = 128u * 1024u;
            cfg.maxMeshIndices      = 512u * 1024u;
            cfg.maxGeometryInfos    = 512u;
            cfg.maxClusterNodes     = 8192u;
            cfg.maxSkeletonVertices = 128u * 1024u;
            cfg.maxTransforms       = 2048u;
            cfg.maxMeshes           = 2048u;
            cfg.maxTextures         = 128u;
            cfg.maxLights           = 32u;
            cfg.maxDeformTargets    = 32u;
            cfg.maxDeformVertices   = 64u * 1024u;
            cfg.maxCombinedImageSamplers = cfg.maxTextures * MAX_FRAMES_IN_FLIGHT * 2u + 64u;
            cfg.blasScratchBudgetBytes       = 16ull * 1024ull * 1024ull;
            cfg.clasStreamingPoolBudgetBytes = 32ull * 1024ull * 1024ull;
            cfg.textureStreamingBudgetBytes  = 64ull * 1024ull * 1024ull;
            return cfg;
        }
    };

} // namespace Lynn::Core
