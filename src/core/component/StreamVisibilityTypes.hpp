#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Component {

    // Tag: hides an entity's Mesh / SkeletonMesh (and any direct Mesh/SkeletonMesh children)
    // in O(1) while keeping GPU MeshId/TransformId slots warm (zero VMA allocation or material upload!).
    struct MeshHidden {};

    // Zero-archetype-churn visibility component for high-frequency bulk toggling (10,000+ toggles/frame).
    struct StreamVisibility {
        bool    visible{true};
        uint8_t maskOverride{0u}; // 0 = keep Mesh::visibilityMask
    };

    // Assigns static Mesh entities to a deterministic Spatial PTLAS Partition [0..255] or HLOD partition.
    // Set automatically by WorldStreamingModule (or explicitly by user code).
    struct SpatialPartitionHint {
        uint32_t partition{UINT32_MAX}; // UINT32_MAX = auto
        bool     isHlod{false};

        static SpatialPartitionHint fromCell(int32_t cx, int32_t cz, bool hlod = false) noexcept {
            return SpatialPartitionHint{
                hlod ? Core::PTLAS_HLOD_PARTITION : Core::hashSpatialCellToPtlasPartition(cx, cz),
                hlod
            };
        }
    };

    struct StreamVisibilityDirty {};

} // namespace Lynn::Component
