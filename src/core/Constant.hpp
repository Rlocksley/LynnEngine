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

    // Asset-level Geometry/BLAS LOD capacity (legacy constant preserved for API compatibility)
    constexpr uint32_t MAX_GEOMETRY_LODS   = 4u;

    // RTX Mega Geometry (VK_NV_cluster_acceleration_structure) Cluster-DAG parameters
    constexpr uint32_t CLUSTER_MAX_VERTICES       = 64u;
    constexpr uint32_t CLUSTER_MAX_TRIANGLES      = 64u;
    constexpr uint32_t CLUSTER_MIN_TRIANGLES      = 32u;
    constexpr uint32_t CLUSTER_GROUP_TARGET_SIZE  = 4u;
    constexpr uint32_t MAX_CLUSTER_DAG_LEVELS     = 8u;

    // PTLAS (VK_NV_partitioned_acceleration_structure) Spatial Partition Layout:
    //   [0..255] : 16x16 Torus Spatial Static Cell Partitions (adjacent 16x16 cells never collide!)
    //   [256]    : Spatial Cell HLOD Proxy Partition
    //   [257]    : Dynamic Mesh & DeformPackage Partition
    //   [258]    : Skinned & Rigid-Attached SkeletonMesh Partition
    constexpr uint32_t PTLAS_STATIC_PARTITIONS    = 256u;
    constexpr uint32_t PTLAS_HLOD_PARTITION       = 256u;
    constexpr uint32_t PTLAS_DYNAMIC_PARTITION    = 257u;
    constexpr uint32_t PTLAS_SKELETON_PARTITION   = 258u;
    constexpr uint32_t PTLAS_TOTAL_PARTITIONS     = 259u;

    inline uint32_t hashSpatialCellToPtlasPartition(int32_t cx, int32_t cz) noexcept {
        const uint32_t ux = static_cast<uint32_t>(cx) & 15u;
        const uint32_t uz = static_cast<uint32_t>(cz) & 15u;
        return (uz << 4u) | ux; // [0..255]
    }

    // Skeleton animation & crowd scaling capacities (1:1 LuEngine parity)
    constexpr uint32_t MAX_BONES_PER_SKELETON       = 128u;
    constexpr uint32_t MATS_PER_SKELETON            = MAX_BONES_PER_SKELETON * 2u;
    constexpr uint32_t MAX_SKELETON_ASSETS          = 128u;
    constexpr uint32_t MAX_SKELETONS                = 2048u;
    constexpr uint32_t MAX_SKELETON_POSES_PER_FRAME = MAX_SKELETONS * 64u;
    constexpr uint32_t MAX_SKINNED_RING_FRAMES      = 5u; // maxUpdateStride(4) + MAX_FRAMES_IN_FLIGHT(2) - 1

    // GeometryInfo flags
    constexpr uint32_t GEO_FLAG_DEFORMABLE       = 1u << 0;
    constexpr uint32_t GEO_FLAG_HAS_TEMPLATE     = 1u << 1;
    constexpr uint32_t GEO_FLAG_SKELETON_SKINNED = 1u << 2;
    constexpr uint32_t GEO_FLAG_PROCEDURAL_AABB  = 1u << 3;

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
    constexpr uint32_t MAX_CLUSTER_NODES       = 262144u;
    constexpr uint32_t MAX_MESH_VERTICES       = 8u * 1024u * 1024u;
    constexpr uint32_t MAX_MESH_INDICES        = 24u * 1024u * 1024u;
    constexpr uint32_t MAX_SKELETON_VERTICES   = 4u * 1024u * 1024u;
    constexpr VkDeviceSize DEFAULT_BLAS_SCRATCH_BUDGET_BYTES = 64ull * 1024ull * 1024ull;

    constexpr uint32_t INVALID_INDEX = 0xFFFFFFFFu;

} // namespace Lynn::Core
