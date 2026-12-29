#pragma once

#include "Global.hpp"
#include "Vertex.hpp"

namespace Lynn::Shape {

    struct MeshData {
        std::vector<Vertex::Mesh> vertices;
        std::vector<uint32_t>     indices;
    };

    // Generates a unit cube centered at origin (half-extent = 0.5, Right-Handed Y-Up CCW outward normals)
    MeshData createCube(float size = 1.0f);

    // Generates a UV sphere centered at origin (Right-Handed Y-Up CCW outward normals + valid tangents)
    MeshData createSphere(float radius = 0.5f, uint32_t sectors = 36u, uint32_t stacks = 18u);

    // Generates an XZ ground plane at y = 0 facing +Y (Right-Handed Y-Up CCW outward normals)
    MeshData createPlane(float width = 10.0f, float depth = 10.0f, float uvScale = 1.0f);

    // Convenience wrappers compatible with Lynn::Assets::registerShape<Shape::Cube>(...)
    struct Cube {
        static std::vector<Vertex::Mesh> vertices;
        static std::vector<uint32_t>     indices;
    };

    struct Sphere {
        static std::vector<Vertex::Mesh> vertices;
        static std::vector<uint32_t>     indices;
    };

    struct Plane {
        static std::vector<Vertex::Mesh> vertices;
        static std::vector<uint32_t>     indices;
    };

} // namespace Lynn::Shape
