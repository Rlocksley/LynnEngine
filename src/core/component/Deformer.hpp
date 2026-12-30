#pragma once

#include "flecs.h"
#include "../Global.hpp"
#include "../Constant.hpp"
#include <array>
#include <vector>

namespace Lynn::Component {

    // Single compute deformation pass targeting either the whole mesh or a vertex subrange [subrangeOffset, +subrangeCount).
    struct DeformPass {
        flecs::entity             pipe{};                  // Registered DeformPipe entity (Assets::registerDeformPipe)
        uint32_t                  subrangeOffset{0u};      // First vertex index to dispatch & mutate
        uint32_t                  subrangeCount{0u};       // 0 = full vertex buffer from subrangeOffset
        flecs::entity             maskTexture{};           // Optional bindless ProcTex / weight mask TextureEntity
        std::array<glm::vec4, Core::MAX_DEFORM_PARAMS> params{}; // 128 B live user shader parameters (waves, wind, morphs...)
        bool                      recomputeNormals{false}; // Run built-in GPU normal/tangent recompute after this pass
    };

    // Unified GPU Compute Deformation component:
    //  - Attach to a registered GeometryEntity  -> Shared Asset Mode (1x compute + 1x BLAS refit shared across all instances).
    //  - Attach to a scene entity with Mesh     -> Unique Instance Mode (own double-buffered output slice + BLAS, shared rest pose!).
    struct Deformer {
        std::vector<DeformPass> passes{};            // 1..4 ordered passes (multi-subrange or chained simulation passes)
        uint32_t                auxSizeBytes{0u};    // Optional per-target GPU Auxiliary SSBO (0 = none; e.g., 2D wave PDE state)
        glm::uvec2              gridDims{0u, 0u};    // Optional (cols, rows) metadata for 2D surface grids
        uint32_t                rebuildInterval{0u}; // 0 = pure BLAS refit forever; N > 0 = periodic full BLAS rebuild every N ticks
        bool                    paused{false};       // True = skip compute + BLAS refit cleanly (0.00 ms)
        bool                    enabled{true};
    };

} // namespace Lynn::Component
