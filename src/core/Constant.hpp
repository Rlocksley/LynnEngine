#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 2u;
    constexpr double   MAX_FRAMES_PER_SECOND_ECS = 240.0;
    constexpr uint32_t MAX_ECS_REQUESTS_PROCESSED_PER_FRAME = 16384u;

    // Ray types in the unified Shader Binding Table (SBT)
    constexpr uint32_t NUM_RAY_TYPES = 2u;
    constexpr uint32_t RAY_TYPE_RADIANCE = 0u;
    constexpr uint32_t RAY_TYPE_SHADOW   = 1u;

    // TLAS 8-bit visibility mask bits (mirrors shader/lynn_rt_common.glsl)
    constexpr uint8_t  MASK_PRIMARY        = 0x01u;
    constexpr uint8_t  MASK_REFLECTION     = 0x02u;
    constexpr uint8_t  MASK_SHADOW_CASTER  = 0x04u;

    // Asset-level Geometry/BLAS LOD capacity
    constexpr uint32_t MAX_GEOMETRY_LODS   = 4u;

    // GeometryInfo flags (clean seam for future Procedural AABB / SDF .rint geometry)
    constexpr uint32_t GEO_FLAG_DEFORMABLE      = 1u << 0;
    constexpr uint32_t GEO_FLAG_PROCEDURAL_AABB = 1u << 1;

    // GPU Compute Mesh Deformation capacities
    constexpr uint32_t MAX_DEFORM_PIPES    = 64u;
    constexpr uint32_t MAX_DEFORM_TARGETS  = 1024u;
    constexpr uint32_t MAX_DEFORM_PASSES   = 4u;
    constexpr uint32_t MAX_DEFORM_PARAMS   = 8u;
    constexpr uint32_t MAX_DEFORM_VERTICES = 2u * 1024u * 1024u;

    // Default Game scene capacities (parameterized via RenderSceneConfig)
    constexpr uint32_t MAX_MESH_PIPELINES      = 64u;
    constexpr uint32_t MAX_TEXTURES            = 4096u;
    constexpr uint32_t MAX_TRANSFORMS          = 65536u;
    constexpr uint32_t MAX_MESHES              = 65536u;
    constexpr uint32_t MAX_LIGHTS              = 1024u;
    constexpr uint32_t MAX_GEOMETRY_INFOS      = 16384u;
    constexpr uint32_t MAX_MESH_VERTICES       = 4u * 1024u * 1024u;
    constexpr uint32_t MAX_MESH_INDICES        = 12u * 1024u * 1024u;
    constexpr VkDeviceSize DEFAULT_BLAS_SCRATCH_BUDGET_BYTES = 32ull * 1024ull * 1024ull;

    constexpr uint32_t INVALID_INDEX = 0xFFFFFFFFu;

} // namespace Lynn::Core
