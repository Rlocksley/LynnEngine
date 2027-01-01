#pragma once

#include "Global.hpp"
#include "Vertex.hpp"

namespace Lynn::Component {

    // Optional lightweight CPU geometry snapshot attached to a registered geometry entity
    // (used by Jolt TriangleMesh/ConvexHull shapes, navigation extraction, and RT debug proxies).
    struct CpuMeshGeometry {
        std::vector<glm::vec3> positions;
        std::vector<uint32_t>  indices;
        glm::vec3              aabbMin{0.0f};
        glm::vec3              aabbMax{0.0f};

        static CpuMeshGeometry fromVertices(const std::vector<Vertex::Mesh>& verts,
                                            const std::vector<uint32_t>& idx) {
            CpuMeshGeometry out{};
            out.positions.reserve(verts.size());
            out.indices = idx;
            if (!verts.empty()) {
                out.aabbMin = verts[0].position;
                out.aabbMax = verts[0].position;
                for (const auto& v : verts) {
                    out.positions.push_back(v.position);
                    out.aabbMin = glm::min(out.aabbMin, v.position);
                    out.aabbMax = glm::max(out.aabbMax, v.position);
                }
            }
            return out;
        }
    };

} // namespace Lynn::Component
