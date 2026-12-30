#pragma once

#include "Global.hpp"

namespace Lynn {

    struct ComputePipelineConfig {
        std::string name;
        std::string computeShader;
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

    struct RayTracingConfig {
        uint32_t maxBounces{3u};
        uint32_t maxRecursionDepth{2u};
        uint32_t samplesPerPixel{1u};
        float    exposure{1.0f};
        float    bloomIntensity{0.0f};
        float    bloomThreshold{1.15f};
    };

} // namespace Lynn
