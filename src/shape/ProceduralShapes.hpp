#pragma once

#include "Shape.hpp"

namespace Lynn::Shape::Procedural {

    // Composable procedural mesh builder emitting closed-manifold Lynn::Vertex::Mesh (64 B)
    // geometry with guaranteed Right-Handed Y-Up outward CCW winding, unit normals, and tangents.
    class MeshBuilder {
    public:
        MeshBuilder& append(
            const MeshData& mesh,
            const glm::mat4& xform = glm::mat4(1.0f),
            const glm::vec4& colorTint = glm::vec4(1.0f));

        MeshBuilder& appendRadialArray(
            const MeshData& mesh,
            uint32_t count,
            float radius,
            float startAngleRad = 0.0f,
            const glm::vec3& axis = {0.0f, 1.0f, 0.0f},
            bool orientOutward = true);

        MeshBuilder& recomputeFlatNormals();
        MeshBuilder& recomputeSmoothNormals();
        MeshBuilder& recomputeTangents();

        MeshData build() const;

        bool empty() const { return vertices_.empty() || indices_.empty(); }
        uint32_t vertexCount() const { return static_cast<uint32_t>(vertices_.size()); }
        uint32_t indexCount()  const { return static_cast<uint32_t>(indices_.size()); }

    private:
        std::vector<Vertex::Mesh> vertices_;
        std::vector<uint32_t>     indices_;
    };

    // --- Platonic & Crystalline Polyhedra ---
    MeshData createOctahedron(float radius = 1.0f, bool flatShaded = true);
    MeshData createIcosahedron(float radius = 1.0f, uint32_t subdivisions = 0u, bool flatShaded = true);
    MeshData createDodecahedron(float radius = 1.0f, bool flatShaded = true);
    MeshData createStellatedOctahedron(float radius = 1.0f, float spikeScale = 1.0f);
    MeshData createCrystalPrism(
        uint32_t sides = 6u,
        float radius = 0.5f,
        float bodyHeight = 2.0f,
        float tipHeight = 0.8f);

    // --- Architectural & Mechanical Primitives ---
    MeshData createBeveledBox(
        const glm::vec3& halfExtents = {0.5f, 0.5f, 0.5f},
        float bevel = 0.06f,
        uint32_t segments = 2u);

    MeshData createBeveledTorus(
        float majorRadius = 2.0f,
        float minorRadius = 0.25f,
        uint32_t majorSegs = 64u,
        uint32_t minorSegs = 8u,
        bool flatMinor = true);

    MeshData createPolygonalRing(
        uint32_t sides = 12u,
        float innerRadius = 1.5f,
        float outerRadius = 2.0f,
        float height = 0.4f,
        float bevel = 0.05f);

    MeshData createGearRing(
        uint32_t teeth = 24u,
        float innerRadius = 1.5f,
        float rootRadius = 1.9f,
        float tipRadius = 2.25f,
        float height = 0.35f);

    MeshData createArchGate(
        float spanWidth = 6.0f,
        float height = 7.0f,
        float depth = 1.2f,
        float thickness = 0.75f,
        uint32_t archSegs = 20u);

    MeshData createSteppedZiggurat(
        uint32_t tiers = 4u,
        float baseRadius = 4.0f,
        float topRadius = 1.4f,
        float totalHeight = 3.0f,
        uint32_t sides = 8u);

    MeshData createObelisk(
        float baseWidth = 1.0f,
        float topWidth = 0.55f,
        float shaftHeight = 7.0f,
        float pyramidHeight = 1.4f);

    // Pivot sits at local origin (0,0,0) on the outer mount ring; rotates around +Z to open/close.
    MeshData createIrisBlade(
        float innerRadius = 0.6f,
        float outerRadius = 4.2f,
        float thickness = 0.24f,
        float arcAngleRad = 0.62f);

    MeshData createGeodesicFrame(
        float radius = 3.0f,
        float strutRadius = 0.08f,
        uint32_t subdivisions = 1u);

    MeshData createTwistedRibbon(
        float radius = 2.0f,
        float height = 16.0f,
        float turns = 2.0f,
        float ribbonWidth = 0.45f,
        float thickness = 0.12f,
        uint32_t steps = 96u);

    // Top face sits flush at y = 0, extruding down to y = -thickness.
    MeshData createOctagonalPlate(
        float radius = 12.0f,
        float thickness = 0.6f,
        float bevel = 0.12f);

} // namespace Lynn::Shape::Procedural
