#pragma once

#include "Global.hpp"

namespace Lynn {

    struct ComputePipelineConfig {
        std::string name;
        std::string computeShader;
    };

    struct DeformPipeConfig {
        std::string name;                   // Named Flecs entity, e.g. "DeformPipe::GerstnerWater"
        std::string computeShader;          // Compiled .comp.spv using shader/lynn_deform_common.glsl
        bool        recomputeNormals{false}; // Default normal/tangent auto-recompute after this pass
    };

    struct RayTracingMeshPipelineConfig {
        std::string name;                        // Named Flecs entity, e.g. "MeshPipe::Basic"
        std::string closestHitShader;            // Required: path to compiled .rchit.spv
        std::string anyHitShader{};              // Optional: alpha-cutout / custom rejection .rahit.spv
        std::string shadowClosestHitShader{};    // Optional: usually empty (skip closest-hit on shadow rays)
        std::string shadowAnyHitShader{};        // Optional: alpha-cutout shadow .rahit.spv
        bool        opaque{true};                // true -> sets VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR when no anyHitShader
        bool        twoSided{false};             // true -> sets VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR
        uint8_t     defaultVisibilityMask{0xFFu};
    };

    enum class LodDebugMode : uint32_t {
        Off                = 0u, // Standard PBR + Hardware Ray Tracing
        ClusterDagLodLevel = 1u, // Continuous Cluster-DAG LOD depth gradient across each mesh
        GeometryLodColor   = 1u, // Backward-compatible alias for ClusterDagLodLevel
        ClusterIdColor     = 2u, // Per-cluster vivid hash color (gl_ClusterIDNV meshlet boundaries)
        RayConeMipLevel    = 3u, // Ray-Cone Texture Mip Heatmap: Mip0=Blue -> Mip6+=Red
        SkeletonUpdateRate = 4u  // Crowd Update-Rate Heatmap: 1f=Green, 2f=Yellow, 4f=Orange, Rigid=Cyan
    };

    struct RayTracingConfig {
        uint32_t     maxBounces{3u};
        uint32_t     maxRecursionDepth{2u};
        uint32_t     samplesPerPixel{1u};
        float        exposure{1.0f};
        float        bloomIntensity{0.0f};
        float        bloomThreshold{1.15f};
        bool         enableLod{true};
        bool         enableDistanceCulling{true};
        bool         enableStaggeredSkeletonUpdates{true};
        float        lodBias{0.0f};           // Global bias (-2.0..+2.0; >0 sharper, <0 coarser)
        float        lodErrorPixels{1.5f};    // Target Cluster-DAG screen-space geometric error in pixels
        float        lodHysteresis{0.12f};    // Anti-popping deadband fraction (0.0..0.30)
        LodDebugMode lodDebugMode{LodDebugMode::Off};
    };

} // namespace Lynn
