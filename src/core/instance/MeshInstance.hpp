#pragma once

#include "Global.hpp"
#include "instance/MaterialInstance.hpp"

namespace Lynn::Core {

    constexpr uint32_t MESH_FLAG_CAST_SHADOW  = 1u << 0;
    constexpr uint32_t MESH_FLAG_IS_STATIC    = 1u << 1;
    constexpr uint32_t MESH_FLAG_ALPHA_TESTED = 1u << 2;
    constexpr uint32_t MESH_FLAG_TWO_SIDED    = 1u << 3;

    struct Mesh {
        Material material{};
        uint32_t transformId{0u};
        uint32_t pipelineId{0u};
        uint32_t geometryInfoId{0u};
        uint32_t valid{0u};
        uint32_t localTransformId{0u};
        uint32_t flags{MESH_FLAG_CAST_SHADOW};
        uint32_t visibilityMask{0xFFu};
        uint32_t _pad0{0u};

        Mesh() = default;
        Mesh(const Material& mat, uint32_t tId, uint32_t localTId, uint32_t pipeId,
             uint32_t geoId, uint32_t inFlags, uint32_t mask)
            : material(mat), transformId(tId), pipelineId(pipeId),
              geometryInfoId(geoId), valid(1u), localTransformId(localTId),
              flags(inFlags), visibilityMask(mask) {}
    };

    using MeshId = uint32_t;

    struct MeshInstance {
        Mesh mesh{};
        MeshId id{0u};
        uint32_t _pad[3]{0u, 0u, 0u};

        MeshInstance() = default;
        MeshInstance(const Mesh& m, MeshId slotId) : mesh(m), id(slotId) {}
    };

    static_assert(sizeof(Mesh) == 176);
    static_assert(offsetof(Mesh, transformId)      == 144);
    static_assert(offsetof(Mesh, pipelineId)       == 148);
    static_assert(offsetof(Mesh, geometryInfoId)   == 152);
    static_assert(offsetof(Mesh, valid)            == 156);
    static_assert(offsetof(Mesh, localTransformId) == 160);
    static_assert(offsetof(Mesh, flags)            == 164);
    static_assert(offsetof(Mesh, visibilityMask)   == 168);
    static_assert(offsetof(MeshInstance, id)       == 176);
    static_assert(sizeof(MeshInstance)             == 192);

} // namespace Lynn::Core
