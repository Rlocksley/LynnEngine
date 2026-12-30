#pragma once

#include "Shape.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace Lynn::Shape {

    struct SimplifyParams {
        float    targetTriangleRatio{0.50f}; // Target fraction of source triangles (e.g. 0.45 -> 45%)
        uint32_t minTriangles{12u};          // Floor so closed meshes stay valid solid hulls
        float    maxGeometricError{0.06f};   // Max error relative to bounding-sphere radius
        float    boundaryWeight{25.0f};      // Strong penalty plane on open mesh boundaries
        float    uvSeamWeight{10.0f};        // Seam penalty plane to prevent UV/normal seam tearing
        bool     recomputeTangents{true};    // Re-orthogonalize tangent frames after simplification
    };

    struct LodChainConfig {
        std::array<float, 3> triangleRatios{0.45f, 0.20f, 0.08f};
        glm::vec4            screenThresholds{0.18f, 0.08f, 0.03f, 0.004f}; // x=0->1, y=1->2, z=2->3, w=cull
        uint32_t             minTriangles{16u};
        uint32_t             maxLods{4u};    // 1..4 (tiny meshes < 48 tris stay 1 LOD automatically)
        float                maxGeometricError{0.075f};
    };

    struct MeshLodChain {
        std::vector<MeshData> levels;        // levels[0] = LOD0 .. levels[N-1]
        glm::vec4             screenThresholds{0.18f, 0.08f, 0.03f, 0.004f};
    };

    // Zero-dependency Garland & Heckbert Quadric Error Metric (QEM) edge-collapse simplifier.
    // Preserves open mesh boundaries, UV seams, outward winding, normals, and tangent frames.
    MeshData simplifyMesh(const MeshData& src, const SimplifyParams& params = {});

    // Automatically generates a 1..4 tier LOD chain from an arbitrary LOD0 mesh via QEM simplification.
    MeshLodChain generateLodChain(const MeshData& lod0, const LodChainConfig& cfg = {});

    // Utility: recomputes Mikk-style averaged UV tangents + handedness for any Lynn::Vertex::Mesh buffer.
    void recomputeMeshTangents(std::vector<Vertex::Mesh>& vertices, const std::vector<uint32_t>& indices);

} // namespace Lynn::Shape
