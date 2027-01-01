#pragma once

#include <cstdint>

namespace Lynn::Component {

    // Optional per-entity override for LynnEngine's GPU-driven Geometry/BLAS LOD & omnidirectional culling.
    // Attach to a mesh entity OR its TransformGpu parent to bias/clamp LOD or lock hero silhouettes in mirrors.
    struct LodSettings {
        float   lodBias{0.0f};            // 0=neutral, >0 sharper (+1 = 2x screen size), <0 coarser
        uint8_t minLod{0u};               // 0..7 (pin hero centerpieces near mirrors to 0!)
        uint8_t maxLod{7u};               // 0..7 (Cluster-DAG max level)
        float   cullScreenRadius{-1.0f};  // <0 inherit asset threshold, 0 never cull, >0 override fraction
        float   shadowCullScale{0.35f};   // shadows persist down to 35% of primary cull threshold
        bool    disableLod{false};        // true -> always force minLod
        bool    neverCull{false};         // true -> never omnidirectionally culled
    };

} // namespace Lynn::Component
