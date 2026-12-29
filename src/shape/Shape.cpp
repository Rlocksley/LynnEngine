#include "Shape.hpp"

namespace Lynn::Shape {

    MeshData createCube(float size) {
        const float h = size * 0.5f;
        MeshData out;
        out.vertices.reserve(24);
        out.indices.reserve(36);

        struct FaceDesc {
            glm::vec3 normal;
            glm::vec3 tangent;
            glm::vec3 p[4]; // CCW when looking from outside along -normal
        };

        const FaceDesc faces[6] = {
            // +Z (Front)
            {{0, 0, 1}, {1, 0, 0}, {{-h, -h,  h}, { h, -h,  h}, { h,  h,  h}, {-h,  h,  h}}},
            // -Z (Back)
            {{0, 0, -1}, {-1, 0, 0}, {{ h, -h, -h}, {-h, -h, -h}, {-h,  h, -h}, { h,  h, -h}}},
            // +X (Right)
            {{1, 0, 0}, {0, 0, -1}, {{ h, -h,  h}, { h, -h, -h}, { h,  h, -h}, { h,  h,  h}}},
            // -X (Left)
            {{-1, 0, 0}, {0, 0, 1}, {{-h, -h, -h}, {-h, -h,  h}, {-h,  h,  h}, {-h,  h, -h}}},
            // +Y (Top)
            {{0, 1, 0}, {1, 0, 0}, {{-h,  h,  h}, { h,  h,  h}, { h,  h, -h}, {-h,  h, -h}}},
            // -Y (Bottom)
            {{0, -1, 0}, {1, 0, 0}, {{-h, -h, -h}, { h, -h, -h}, { h, -h,  h}, {-h, -h,  h}}}
        };

        const glm::vec2 uvs[4] = {{0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}};

        for (uint32_t f = 0; f < 6u; ++f) {
            const uint32_t base = static_cast<uint32_t>(out.vertices.size());
            for (uint32_t c = 0; c < 4u; ++c) {
                Vertex::Mesh v{};
                v.position = faces[f].p[c];
                v.normal   = faces[f].normal;
                v.tangent  = glm::vec4(faces[f].tangent, 1.0f);
                v.color    = glm::vec4(1.0f);
                v.texCoord = uvs[c];
                out.vertices.push_back(v);
            }
            out.indices.push_back(base + 0u);
            out.indices.push_back(base + 1u);
            out.indices.push_back(base + 2u);
            out.indices.push_back(base + 0u);
            out.indices.push_back(base + 2u);
            out.indices.push_back(base + 3u);
        }

        return out;
    }

    MeshData createSphere(float radius, uint32_t sectors, uint32_t stacks) {
        MeshData out;
        const float pi = glm::pi<float>();
        const float twoPi = glm::two_pi<float>();

        for (uint32_t y = 0; y <= stacks; ++y) {
            const float v = static_cast<float>(y) / static_cast<float>(stacks);
            const float phi = v * pi; // 0 (top +Y) to pi (bottom -Y)
            const float sinPhi = std::sin(phi);
            const float cosPhi = std::cos(phi);

            for (uint32_t x = 0; x <= sectors; ++x) {
                const float u = static_cast<float>(x) / static_cast<float>(sectors);
                const float theta = u * twoPi;
                const float sinTheta = std::sin(theta);
                const float cosTheta = std::cos(theta);

                const glm::vec3 n(sinPhi * cosTheta, cosPhi, sinPhi * sinTheta);
                const glm::vec3 t(-sinTheta, 0.0f, cosTheta);

                Vertex::Mesh vert{};
                vert.position = n * radius;
                vert.normal   = glm::normalize(n);
                vert.tangent  = glm::vec4(glm::normalize(t), 1.0f);
                vert.color    = glm::vec4(1.0f);
                vert.texCoord = glm::vec2(u, v);
                out.vertices.push_back(vert);
            }
        }

        const uint32_t ring = sectors + 1u;
        for (uint32_t y = 0; y < stacks; ++y) {
            for (uint32_t x = 0; x < sectors; ++x) {
                const uint32_t i0 = y * ring + x;
                const uint32_t i1 = (y + 1u) * ring + x;
                const uint32_t i2 = (y + 1u) * ring + (x + 1u);
                const uint32_t i3 = y * ring + (x + 1u);

                // Outward-facing CCW winding for Right-Handed Y-Up
                if (y != 0u) {
                    out.indices.push_back(i0);
                    out.indices.push_back(i2);
                    out.indices.push_back(i1);
                }
                if (y != stacks - 1u) {
                    out.indices.push_back(i0);
                    out.indices.push_back(i3);
                    out.indices.push_back(i2);
                }
            }
        }
        return out;
    }

    MeshData createPlane(float width, float depth, float uvScale) {
        const float hw = width * 0.5f;
        const float hd = depth * 0.5f;
        MeshData out;
        out.vertices = {
            {{-hw, 0.0f,  hd}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f,    uvScale}},
            {{ hw, 0.0f,  hd}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {uvScale, uvScale}},
            {{ hw, 0.0f, -hd}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {uvScale, 0.0f}},
            {{-hw, 0.0f, -hd}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f,    0.0f}}
        };
        out.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        return out;
    }

    static MeshData sCube   = createCube(1.0f);
    static MeshData sSphere = createSphere(0.5f, 36u, 18u);
    static MeshData sPlane  = createPlane(10.0f, 10.0f, 1.0f);

    std::vector<Vertex::Mesh> Cube::vertices   = sCube.vertices;
    std::vector<uint32_t>     Cube::indices    = sCube.indices;
    std::vector<Vertex::Mesh> Sphere::vertices = sSphere.vertices;
    std::vector<uint32_t>     Sphere::indices  = sSphere.indices;
    std::vector<Vertex::Mesh> Plane::vertices  = sPlane.vertices;
    std::vector<uint32_t>     Plane::indices   = sPlane.indices;

} // namespace Lynn::Shape
