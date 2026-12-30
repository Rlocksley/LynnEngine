#pragma once

#include "Global.hpp"
#include "instance/MaterialInstance.hpp"

namespace Lynn::Core {

    constexpr uint32_t MESH_FLAG_CAST_SHADOW  = 1u << 0;
    constexpr uint32_t MESH_FLAG_IS_STATIC    = 1u << 1;
    constexpr uint32_t MESH_FLAG_ALPHA_TESTED = 1u << 2;
    constexpr uint32_t MESH_FLAG_TWO_SIDED    = 1u << 3;

    constexpr uint32_t MESH_LOD_FLAG_DISABLE_LOD = 1u << 0;
    constexpr uint32_t MESH_LOD_FLAG_NEVER_CULL  = 1u << 1;

    inline uint32_t packMeshLodClampAndFlags(uint8_t minLod, uint8_t maxLod, uint8_t lodFlags) {
        return static_cast<uint32_t>(minLod & 0x3u)
             | (static_cast<uint32_t>(maxLod & 0x3u) << 8u)
             | (static_cast<uint32_t>(lodFlags) << 16u);
    }

    struct Mesh {
        Material material{};
        uint32_t transformId{0u};
        uint32_t pipelineId{0u};
        uint32_t geometryInfoId{0u}; // Canonical LOD0 GeometryInfoId (immutable once uploaded)
        uint32_t valid{0u};
        uint32_t localTransformId{0u};
        uint32_t flags{MESH_FLAG_CAST_SHADOW};
        uint32_t visibilityMask{0xFFu};
        uint32_t lodClampAndFlags{0x00000300u}; // b0=minLod(0), b1=maxLod(3), b2=lodFlags
        float    lodBias{0.0f};
        float    cullScreenRadius{-1.0f};       // <0 inherit asset, 0 never cull, >0 override
        float    shadowCullScale{0.35f};
        float    _lodPad{0.0f};

        Mesh() = default;
        Mesh(const Material& mat, uint32_t tId, uint32_t localTId, uint32_t pipeId,
             uint32_t geoId, uint32_t inFlags, uint32_t mask,
             uint32_t inLodClampAndFlags = 0x00000300u,
             float inLodBias = 0.0f,
             float inCullScreenRadius = -1.0f,
             float inShadowCullScale = 0.35f)
            : material(mat), transformId(tId), pipelineId(pipeId),
              geometryInfoId(geoId), valid(1u), localTransformId(localTId),
              flags(inFlags), visibilityMask(mask),
              lodClampAndFlags(inLodClampAndFlags), lodBias(inLodBias),
              cullScreenRadius(inCullScreenRadius), shadowCullScale(inShadowCullScale) {}
    };

    using MeshId = uint32_t;

    struct MeshInstance {
        Mesh mesh{};
        MeshId id{0u};
        uint32_t _pad[3]{0u, 0u, 0u};

        MeshInstance() = default;
        MeshInstance(const Mesh& m, MeshId slotId) : mesh(m), id(slotId) {}
    };

    static_assert(sizeof(Mesh) == 192);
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
    static_assert(offsetof(MeshInstance, id)       == 192);
    static_assert(sizeof(MeshInstance)             == 208);

} // namespace Lynn::Core
