#pragma once

#include "Global.hpp"

namespace Lynn::Vertex {

    // 64-byte cache-line aligned vertex layout matching shader/lynn_rt_common.glsl (scalar layout).
    // Standard unaligned GLM guarantees offsetof(tangent) == 24 and sizeof(Mesh) == 64.
    struct Mesh {
        glm::vec3 position{0.0f};            // offset 0  (12 B)
        glm::vec3 normal{0.0f, 1.0f, 0.0f};  // offset 12 (12 B)
        glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f}; // offset 24 (16 B: xyz=tangent, w=bitangent sign)
        glm::vec4 color{1.0f};               // offset 40 (16 B)
        glm::vec2 texCoord{0.0f};            // offset 56 (8 B)
    };

    static_assert(offsetof(Mesh, position) == 0);
    static_assert(offsetof(Mesh, normal)   == 12);
    static_assert(offsetof(Mesh, tangent)  == 24);
    static_assert(offsetof(Mesh, color)    == 40);
    static_assert(offsetof(Mesh, texCoord) == 56);
    static_assert(sizeof(Mesh)             == 64);

    // 96-byte skinned rest-pose vertex extending Vertex::Mesh with 4 bone indices + 4 normalized weights.
    // GPU cluster skinning reads Vertex::Skeleton and outputs standard 64-byte Vertex::Mesh.
    struct Skeleton {
        glm::vec3  position{0.0f};                  // offset  0 (12 B)
        glm::vec3  normal{0.0f, 1.0f, 0.0f};        // offset 12 (12 B)
        glm::vec4  tangent{1.0f, 0.0f, 0.0f, 1.0f}; // offset 24 (16 B)
        glm::vec4  color{1.0f};                     // offset 40 (16 B)
        glm::vec2  texCoord{0.0f};                  // offset 56 ( 8 B)
        glm::ivec4 bones{0, 0, 0, 0};               // offset 64 (16 B)
        glm::vec4  weights{0.0f, 0.0f, 0.0f, 0.0f}; // offset 80 (16 B)
    };

    static_assert(offsetof(Skeleton, position) == 0);
    static_assert(offsetof(Skeleton, normal)   == 12);
    static_assert(offsetof(Skeleton, tangent)  == 24);
    static_assert(offsetof(Skeleton, color)    == 40);
    static_assert(offsetof(Skeleton, texCoord) == 56);
    static_assert(offsetof(Skeleton, bones)    == 64);
    static_assert(offsetof(Skeleton, weights)  == 80);
    static_assert(sizeof(Skeleton)             == 96);

} // namespace Lynn::Vertex
