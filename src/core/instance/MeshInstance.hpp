#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "instance/MaterialInstance.hpp"

namespace Lynn::Core {

    constexpr uint32_t MESH_FLAG_CAST_SHADOW  = 1u << 0;
    constexpr uint32_t MESH_FLAG_IS_STATIC    = 1u << 1;
    constexpr uint32_t MESH_FLAG_ALPHA_TESTED = 1u << 2;
    constexpr uint32_t MESH_FLAG_TWO_SIDED    = 1u << 3;
    constexpr uint32_t MESH_FLAG_IS_SKELETON  = 1u << 4; // Owned by Component::SkeletonMesh
    constexpr uint32_t MESH_FLAG_DEFORMABLE   = 1u << 5; // Driven by DeformPackage
    constexpr uint32_t MESH_FLAG_HIDDEN       = 1u << 6; // Warm-slot hidden (Tier 3 fast visibility toggle)
    constexpr uint32_t MESH_FLAG_HLOD         = 1u << 7; // Spatial cell HLOD proxy (PTLAS HLOD partition)

    constexpr uint32_t MESH_LOD_FLAG_DISABLE_LOD = 1u << 0;
    constexpr uint32_t MESH_LOD_FLAG_NEVER_CULL  = 1u << 1;

    inline uint32_t packMeshLodClampAndFlags(uint8_t minLod, uint8_t maxLod, uint8_t lodFlags) {
        return static_cast<uint32_t>(minLod & 0xFu)
             | (static_cast<uint32_t>(maxLod & 0xFu) << 8u)
             | (static_cast<uint32_t>(lodFlags) << 16u);
    }

    // Unified 208-byte GPU renderable record covering BOTH Component::Mesh AND Component::SkeletonMesh!
    struct Mesh {
        Material material{};                      // offset   0 (144 B)
        uint32_t transformId{0u};                 // offset 144 (  4 B)
        uint32_t pipelineId{0u};                  // offset 148 (  4 B)
        uint32_t geometryInfoId{0u};              // offset 152 (  4 B)
        uint32_t valid{0u};                       // offset 156 (  4 B)
        uint32_t localTransformId{0u};            // offset 160 (  4 B): MeshTransform slot (0 = identity)
        uint32_t flags{MESH_FLAG_CAST_SHADOW};    // offset 164 (  4 B)
        uint32_t visibilityMask{0xFFu};           // offset 168 (  4 B)
        uint32_t lodClampAndFlags{0x00000700u};   // offset 172 (  4 B): b0=minLod(0), b1=maxLod(7), b2=lodFlags
        float    lodBias{0.0f};                   // offset 176 (  4 B)
        float    cullScreenRadius{-1.0f};         // offset 180 (  4 B): <0 inherit asset, 0 never cull, >0 override
        float    shadowCullScale{0.35f};          // offset 184 (  4 B)
        uint32_t skeletonSlot{INVALID_INDEX};     // offset 188 (  4 B): SkeletonBuffer slot (INVALID_INDEX for non-skeleton)
        uint32_t boneNodeIndex{INVALID_INDEX};    // offset 192 (  4 B): UINT32_MAX = skinned, else rigid bone attach
        uint32_t ptlasPartition{0u};              // offset 196 (  4 B): assigned PTLAS partition [0..65]
        uint32_t _pad0{0u};                       // offset 200 (  4 B)
        uint32_t _pad1{0u};                       // offset 204 (  4 B)

        Mesh() = default;
        Mesh(const Material& mat, uint32_t tId, uint32_t localTId, uint32_t pipeId,
             uint32_t geoId, uint32_t inFlags, uint32_t mask,
             uint32_t inLodClampAndFlags = 0x00000700u,
             float inLodBias = 0.0f,
             float inCullScreenRadius = -1.0f,
             float inShadowCullScale = 0.35f,
             uint32_t inSkeletonSlot = INVALID_INDEX,
             uint32_t inBoneNodeIndex = INVALID_INDEX,
             uint32_t inPtlasPartition = PTLAS_DYNAMIC_PARTITION)
            : material(mat), transformId(tId), pipelineId(pipeId),
              geometryInfoId(geoId), valid(1u), localTransformId(localTId),
              flags(inFlags), visibilityMask(mask),
              lodClampAndFlags(inLodClampAndFlags), lodBias(inLodBias),
              cullScreenRadius(inCullScreenRadius), shadowCullScale(inShadowCullScale),
              skeletonSlot(inSkeletonSlot), boneNodeIndex(inBoneNodeIndex),
              ptlasPartition(inPtlasPartition) {}
    };

    using MeshId = uint32_t;

    struct MeshInstance {
        Mesh     mesh{};
        MeshId   id{0u};
        uint32_t _pad[3]{0u, 0u, 0u};

        MeshInstance() = default;
        MeshInstance(const Mesh& m, MeshId slotId) : mesh(m), id(slotId) {}
    };

    static_assert(sizeof(Mesh) == 208);
    static_assert(offsetof(Mesh, transformId)      == 144);
    static_assert(offsetof(Mesh, pipelineId)       == 148);
    static_assert(offsetof(Mesh, geometryInfoId)   == 152);
    static_assert(offsetof(Mesh, valid)            == 156);
    static_assert(offsetof(Mesh, localTransformId) == 160);
    static_assert(offsetof(Mesh, flags)            == 164);
    static_assert(offsetof(Mesh, visibilityMask)   == 168);
    static_assert(offsetof(Mesh, lodClampAndFlags) == 172);
    static_assert(offsetof(Mesh, lodBias)          == 176);
    static_assert(offsetof(Mesh, cullScreenRadius) == 180);
    static_assert(offsetof(Mesh, shadowCullScale)  == 184);
    static_assert(offsetof(Mesh, skeletonSlot)     == 188);
    static_assert(offsetof(Mesh, boneNodeIndex)    == 192);
    static_assert(offsetof(Mesh, ptlasPartition)   == 196);
    static_assert(offsetof(MeshInstance, id)       == 208);
    static_assert(sizeof(MeshInstance)             == 224);

} // namespace Lynn::Core
