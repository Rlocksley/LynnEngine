#include "ProceduralShapes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <unordered_map>

namespace Lynn::Shape::Procedural {

    namespace {
        constexpr float PI = 3.14159265358979323846f;
        constexpr float TWO_PI = 6.28318530717958647692f;

        glm::vec3 safeNormalize(const glm::vec3& v, const glm::vec3& fallback = {0.0f, 1.0f, 0.0f}) {
            const float len2 = glm::dot(v, v);
            if (!(len2 > 1e-12f)) return fallback;
            return v * (1.0f / std::sqrt(len2));
        }

        glm::vec4 fallbackTangent(const glm::vec3& n) {
            const glm::vec3 ref = (std::abs(n.y) < 0.99f)
                ? glm::vec3(0.0f, 1.0f, 0.0f)
                : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 t = safeNormalize(glm::cross(ref, n), {1.0f, 0.0f, 0.0f});
            return glm::vec4(t, 1.0f);
        }

        void computeMeshTangents(std::vector<Vertex::Mesh>& verts, const std::vector<uint32_t>& indices) {
            std::vector<glm::vec3> tan1(verts.size(), glm::vec3(0.0f));
            std::vector<glm::vec3> tan2(verts.size(), glm::vec3(0.0f));

            const size_t triCount = indices.size() / 3u;
            for (size_t t = 0; t < triCount; ++t) {
                const uint32_t i0 = indices[t * 3u + 0u];
                const uint32_t i1 = indices[t * 3u + 1u];
                const uint32_t i2 = indices[t * 3u + 2u];
                if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;

                const glm::vec3& p0 = verts[i0].position;
                const glm::vec3& p1 = verts[i1].position;
                const glm::vec3& p2 = verts[i2].position;
                const glm::vec2& w0 = verts[i0].texCoord;
                const glm::vec2& w1 = verts[i1].texCoord;
                const glm::vec2& w2 = verts[i2].texCoord;

                const glm::vec3 e1 = p1 - p0;
                const glm::vec3 e2 = p2 - p0;
                const float x1 = w1.x - w0.x;
                const float x2 = w2.x - w0.x;
                const float y1 = w1.y - w0.y;
                const float y2 = w2.y - w0.y;

                const float det = x1 * y2 - x2 * y1;
                if (std::abs(det) < 1e-8f) continue;

                const float invDet = 1.0f / det;
                const glm::vec3 sdir = (e1 * y2 - e2 * y1) * invDet;
                const glm::vec3 tdir = (e2 * x1 - e1 * x2) * invDet;

                tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
                tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
            }

            for (size_t i = 0; i < verts.size(); ++i) {
                const glm::vec3 n = safeNormalize(verts[i].normal);
                verts[i].normal = n;
                const glm::vec3 t = tan1[i] - n * glm::dot(n, tan1[i]);
                if (glm::dot(t, t) > 1e-10f) {
                    const glm::vec3 tn = glm::normalize(t);
                    const float sign = (glm::dot(glm::cross(n, tn), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
                    verts[i].tangent = glm::vec4(tn, sign);
                } else {
                    verts[i].tangent = fallbackTangent(n);
                }
            }
        }

        // Emits a flat-shaded triangle oriented so its geometric normal agrees with hintNormal.
        void pushFlatTri(
            MeshData& out,
            const glm::vec3& p0, const glm::vec2& uv0,
            const glm::vec3& p1, const glm::vec2& uv1,
            const glm::vec3& p2, const glm::vec2& uv2,
            const glm::vec3& hintNormal,
            const glm::vec4& color = glm::vec4(1.0f)) {
            glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
            if (glm::dot(n, n) < 1e-14f) return;

            bool flip = (glm::dot(n, hintNormal) < 0.0f);
            glm::vec3 fn = safeNormalize(flip ? -n : n, safeNormalize(hintNormal));
            const glm::vec4 tan = fallbackTangent(fn);

            const uint32_t base = static_cast<uint32_t>(out.vertices.size());
            if (!flip) {
                out.vertices.push_back({p0, fn, tan, color, uv0});
                out.vertices.push_back({p1, fn, tan, color, uv1});
                out.vertices.push_back({p2, fn, tan, color, uv2});
            } else {
                out.vertices.push_back({p0, fn, tan, color, uv0});
                out.vertices.push_back({p2, fn, tan, color, uv2});
                out.vertices.push_back({p1, fn, tan, color, uv1});
            }
            out.indices.push_back(base + 0u);
            out.indices.push_back(base + 1u);
            out.indices.push_back(base + 2u);
        }

        void pushFlatQuad(
            MeshData& out,
            const glm::vec3& p0, const glm::vec2& uv0,
            const glm::vec3& p1, const glm::vec2& uv1,
            const glm::vec3& p2, const glm::vec2& uv2,
            const glm::vec3& p3, const glm::vec2& uv3,
            const glm::vec3& hintNormal,
            const glm::vec4& color = glm::vec4(1.0f)) {
            pushFlatTri(out, p0, uv0, p1, uv1, p2, uv2, hintNormal, color);
            pushFlatTri(out, p0, uv0, p2, uv2, p3, uv3, hintNormal, color);
        }

        // Projects a planar polygon into 2D UV coordinates from its local tangent basis.
        void pushFlatConvexPolygon(
            MeshData& out,
            const std::vector<glm::vec3>& pts,
            const glm::vec3& hintNormal,
            float uvScale = 1.0f,
            const glm::vec4& color = glm::vec4(1.0f)) {
            if (pts.size() < 3u) return;

            glm::vec3 center(0.0f);
            for (const auto& p : pts) center += p;
            center /= static_cast<float>(pts.size());

            glm::vec3 n = safeNormalize(hintNormal);
            glm::vec3 t = glm::vec3(fallbackTangent(n));
            glm::vec3 b = glm::cross(n, t);

            auto projectUv = [&](const glm::vec3& p) {
                const glm::vec3 d = p - center;
                return glm::vec2(glm::dot(d, t), glm::dot(d, b)) * uvScale + glm::vec2(0.5f);
            };

            const glm::vec2 cUv(0.5f, 0.5f);
            for (size_t i = 0; i < pts.size(); ++i) {
                const glm::vec3& a = pts[i];
                const glm::vec3& next = pts[(i + 1u) % pts.size()];
                pushFlatTri(out, center, cUv, a, projectUv(a), next, projectUv(next), n, color);
            }
        }

        // Creates a closed hexagonal prism strut connecting pA -> pB with radius r.
        void appendStrut(MeshData& out, const glm::vec3& pA, const glm::vec3& pB, float r, uint32_t sides = 6u) {
            const glm::vec3 axis = pB - pA;
            const float len = glm::length(axis);
            if (len < 1e-5f) return;
            const glm::vec3 dir = axis / len;
            const glm::vec3 ref = (std::abs(dir.y) < 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 u = safeNormalize(glm::cross(ref, dir));
            const glm::vec3 v = glm::cross(dir, u);

            std::vector<glm::vec3> ringA(sides), ringB(sides);
            for (uint32_t i = 0u; i < sides; ++i) {
                const float ang = (TWO_PI * static_cast<float>(i)) / static_cast<float>(sides);
                const glm::vec3 radial = (std::cos(ang) * u + std::sin(ang) * v) * r;
                ringA[i] = pA + radial;
                ringB[i] = pB + radial;
            }

            for (uint32_t i = 0u; i < sides; ++i) {
                const uint32_t j = (i + 1u) % sides;
                const float u0 = static_cast<float>(i) / static_cast<float>(sides);
                const float u1 = static_cast<float>(i + 1u) / static_cast<float>(sides);
                const glm::vec3 mid = 0.25f * (ringA[i] + ringA[j] + ringB[i] + ringB[j]);
                const glm::vec3 center = 0.5f * (pA + pB);
                const glm::vec3 hint = safeNormalize(mid - center);
                pushFlatQuad(out,
                    ringA[i], {u0, 0.0f},
                    ringA[j], {u1, 0.0f},
                    ringB[j], {u1, len},
                    ringB[i], {u0, len},
                    hint);
            }
            pushFlatConvexPolygon(out, ringA, -dir, 1.0f / std::max(r, 1e-3f));
            pushFlatConvexPolygon(out, ringB,  dir, 1.0f / std::max(r, 1e-3f));
        }

        // Revolves a closed 2D profile loop (radius, y) around the Y axis with crisp beveled faces.
        MeshData createRevolvedProfile(
            const std::vector<glm::vec2>& profile,
            uint32_t sides,
            bool flatShaded = true) {
            MeshData out;
            sides = std::max(3u, sides);
            const size_t pCount = profile.size();
            if (pCount < 3u) return out;

            // Compute profile centroid in (r, y) so outward normal hint is always exact
            glm::vec2 profCenter(0.0f);
            for (const auto& pt : profile) profCenter += pt;
            profCenter /= static_cast<float>(pCount);

            // Compute cumulative perimeter for clean V coordinates
            std::vector<float> vCoords(pCount + 1u, 0.0f);
            for (size_t k = 0; k < pCount; ++k) {
                const glm::vec2 d = profile[(k + 1u) % pCount] - profile[k];
                vCoords[k + 1u] = vCoords[k] + glm::length(d);
            }
            const float totalPerim = std::max(vCoords.back(), 1e-4f);

            for (uint32_t s = 0u; s < sides; ++s) {
                const float a0 = (TWO_PI * static_cast<float>(s)) / static_cast<float>(sides);
                const float a1 = (TWO_PI * static_cast<float>(s + 1u)) / static_cast<float>(sides);
                const float u0 = static_cast<float>(s) / static_cast<float>(sides);
                const float u1 = static_cast<float>(s + 1u) / static_cast<float>(sides);

                const glm::vec2 dir0(std::cos(a0), std::sin(a0));
                const glm::vec2 dir1(std::cos(a1), std::sin(a1));
                const glm::vec3 dm = safeNormalize(glm::vec3(dir0.x + dir1.x, 0.0f, dir0.y + dir1.y), {1.0f, 0.0f, 0.0f});
                const glm::vec2 dirMid(dm.x, dm.z);
                const glm::vec3 center3D(profCenter.x * dirMid.x, profCenter.y, profCenter.x * dirMid.y);

                for (size_t k = 0; k < pCount; ++k) {
                    const glm::vec2& pa = profile[k];
                    const glm::vec2& pb = profile[(k + 1u) % pCount];
                    const float v0 = vCoords[k] / totalPerim;
                    const float v1 = vCoords[k + 1u] / totalPerim;

                    const glm::vec3 p00(pa.x * dir0.x, pa.y, pa.x * dir0.y);
                    const glm::vec3 p10(pa.x * dir1.x, pa.y, pa.x * dir1.y);
                    const glm::vec3 p11(pb.x * dir1.x, pb.y, pb.x * dir1.y);
                    const glm::vec3 p01(pb.x * dir0.x, pb.y, pb.x * dir0.y);

                    // Outward edge normal in 2D profile plane (CCW profile -> outward is (dy, -dr))
                    const glm::vec2 edge = pb - pa;
                    glm::vec2 out2D(edge.y, -edge.x);
                    const glm::vec2 mid2D = 0.5f * (pa + pb);
                    if (glm::dot(out2D, mid2D - profCenter) < 0.0f) {
                        out2D = -out2D;
                    }
                    const glm::vec3 hint = safeNormalize(glm::vec3(out2D.x * dirMid.x, out2D.y, out2D.x * dirMid.y),
                                                         safeNormalize(0.25f * (p00 + p10 + p11 + p01) - center3D));

                    pushFlatQuad(out,
                        p00, {u0, v0},
                        p10, {u1, v0},
                        p11, {u1, v1},
                        p01, {u0, v1},
                        hint);
                }
            }

            if (!flatShaded) {
                MeshBuilder mb;
                mb.append(out).recomputeSmoothNormals().recomputeTangents();
                return mb.build();
            }
            computeMeshTangents(out.vertices, out.indices);
            return out;
        }
    } // anonymous namespace

    // =========================================================================
    // MeshBuilder
    // =========================================================================

    MeshBuilder& MeshBuilder::append(
        const MeshData& mesh,
        const glm::mat4& xform,
        const glm::vec4& colorTint) {
        if (mesh.vertices.empty() || mesh.indices.empty()) return *this;

        const uint32_t baseVertex = static_cast<uint32_t>(vertices_.size());
        const glm::mat3 upper3(xform);
        const float det = glm::determinant(upper3);
        const bool mirrored = (det < 0.0f);
        const glm::mat3 normalMat = (std::abs(det) > 1e-10f)
            ? glm::transpose(glm::inverse(upper3))
            : glm::mat3(1.0f);

        vertices_.reserve(vertices_.size() + mesh.vertices.size());
        for (const auto& v : mesh.vertices) {
            Vertex::Mesh nv = v;
            nv.position = glm::vec3(xform * glm::vec4(v.position, 1.0f));
            nv.normal   = safeNormalize(normalMat * v.normal);
            glm::vec3 t = safeNormalize(upper3 * glm::vec3(v.tangent), glm::vec3(fallbackTangent(nv.normal)));
            t = safeNormalize(t - nv.normal * glm::dot(nv.normal, t), glm::vec3(fallbackTangent(nv.normal)));
            nv.tangent  = glm::vec4(t, mirrored ? -v.tangent.w : v.tangent.w);
            nv.color   *= colorTint;
            vertices_.push_back(nv);
        }

        indices_.reserve(indices_.size() + mesh.indices.size());
        const size_t triCount = mesh.indices.size() / 3u;
        for (size_t i = 0; i < triCount; ++i) {
            const uint32_t i0 = baseVertex + mesh.indices[i * 3u + 0u];
            const uint32_t i1 = baseVertex + mesh.indices[i * 3u + 1u];
            const uint32_t i2 = baseVertex + mesh.indices[i * 3u + 2u];
            if (!mirrored) {
                indices_.push_back(i0);
                indices_.push_back(i1);
                indices_.push_back(i2);
            } else {
                indices_.push_back(i0);
                indices_.push_back(i2);
                indices_.push_back(i1);
            }
        }
        return *this;
    }

    MeshBuilder& MeshBuilder::appendRadialArray(
        const MeshData& mesh,
        uint32_t count,
        float radius,
        float startAngleRad,
        const glm::vec3& axis,
        bool orientOutward) {
        if (count == 0u) return *this;
        const glm::vec3 ax = safeNormalize(axis);
        const glm::vec3 ref = (std::abs(ax.y) < 0.95f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 u = safeNormalize(glm::cross(ref, ax));
        const glm::vec3 v = glm::cross(ax, u);

        for (uint32_t i = 0u; i < count; ++i) {
            const float ang = startAngleRad + (TWO_PI * static_cast<float>(i)) / static_cast<float>(count);
            const glm::vec3 radial = std::cos(ang) * u + std::sin(ang) * v;
            const glm::vec3 pos = radial * radius;

            glm::mat4 xf(1.0f);
            xf = glm::translate(xf, pos);
            if (orientOutward) {
                const glm::vec3 right = glm::cross(ax, radial);
                glm::mat4 rot(1.0f);
                rot[0] = glm::vec4(radial, 0.0f);
                rot[1] = glm::vec4(ax, 0.0f);
                rot[2] = glm::vec4(right, 0.0f);
                xf *= rot;
            }
            append(mesh, xf);
        }
        return *this;
    }

    MeshBuilder& MeshBuilder::recomputeFlatNormals() {
        std::vector<Vertex::Mesh> newVerts;
        std::vector<uint32_t> newIndices;
        newVerts.reserve(indices_.size());
        newIndices.reserve(indices_.size());

        const size_t triCount = indices_.size() / 3u;
        for (size_t t = 0; t < triCount; ++t) {
            Vertex::Mesh v0 = vertices_[indices_[t * 3u + 0u]];
            Vertex::Mesh v1 = vertices_[indices_[t * 3u + 1u]];
            Vertex::Mesh v2 = vertices_[indices_[t * 3u + 2u]];
            const glm::vec3 fn = safeNormalize(glm::cross(v1.position - v0.position, v2.position - v0.position), v0.normal);
            v0.normal = v1.normal = v2.normal = fn;

            const uint32_t base = static_cast<uint32_t>(newVerts.size());
            newVerts.push_back(v0);
            newVerts.push_back(v1);
            newVerts.push_back(v2);
            newIndices.push_back(base + 0u);
            newIndices.push_back(base + 1u);
            newIndices.push_back(base + 2u);
        }
        vertices_ = std::move(newVerts);
        indices_  = std::move(newIndices);
        computeMeshTangents(vertices_, indices_);
        return *this;
    }

    MeshBuilder& MeshBuilder::recomputeSmoothNormals() {
        for (auto& v : vertices_) v.normal = glm::vec3(0.0f);
        const size_t triCount = indices_.size() / 3u;
        for (size_t t = 0; t < triCount; ++t) {
            const uint32_t i0 = indices_[t * 3u + 0u];
            const uint32_t i1 = indices_[t * 3u + 1u];
            const uint32_t i2 = indices_[t * 3u + 2u];
            const glm::vec3 areaN = glm::cross(
                vertices_[i1].position - vertices_[i0].position,
                vertices_[i2].position - vertices_[i0].position);
            vertices_[i0].normal += areaN;
            vertices_[i1].normal += areaN;
            vertices_[i2].normal += areaN;
        }
        for (auto& v : vertices_) {
            v.normal = safeNormalize(v.normal);
        }
        computeMeshTangents(vertices_, indices_);
        return *this;
    }

    MeshBuilder& MeshBuilder::recomputeTangents() {
        computeMeshTangents(vertices_, indices_);
        return *this;
    }

    MeshData MeshBuilder::build() const {
        return MeshData{vertices_, indices_};
    }

    // =========================================================================
    // Platonic & Crystalline Polyhedra
    // =========================================================================

    MeshData createOctahedron(float radius, bool flatShaded) {
        const std::array<glm::vec3, 6> p = {{
            { 0.0f,  radius,  0.0f},
            { 0.0f, -radius,  0.0f},
            { radius,  0.0f,  0.0f},
            {-radius,  0.0f,  0.0f},
            { 0.0f,  0.0f,  radius},
            { 0.0f,  0.0f, -radius}
        }};
        const std::array<std::array<uint32_t, 3>, 8> faces = {{
            {0, 4, 2}, {0, 2, 5}, {0, 5, 3}, {0, 3, 4},
            {1, 2, 4}, {1, 5, 2}, {1, 3, 5}, {1, 4, 3}
        }};

        MeshData out;
        if (flatShaded) {
            for (const auto& f : faces) {
                const glm::vec3 c = (p[f[0]] + p[f[1]] + p[f[2]]) / 3.0f;
                pushFlatTri(out,
                    p[f[0]], {0.5f, 1.0f},
                    p[f[1]], {0.0f, 0.0f},
                    p[f[2]], {1.0f, 0.0f},
                    c);
            }
        } else {
            for (const auto& pos : p) {
                const glm::vec3 n = safeNormalize(pos);
                const float u = 0.5f + std::atan2(n.z, n.x) / TWO_PI;
                const float v = 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / PI;
                out.vertices.push_back({pos, n, fallbackTangent(n), glm::vec4(1.0f), {u, v}});
            }
            for (const auto& f : faces) {
                out.indices.push_back(f[0]);
                out.indices.push_back(f[1]);
                out.indices.push_back(f[2]);
            }
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createIcosahedron(float radius, uint32_t subdivisions, bool flatShaded) {
        const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
        std::vector<glm::vec3> verts = {
            {-1.0f,  phi,  0.0f}, { 1.0f,  phi,  0.0f}, {-1.0f, -phi,  0.0f}, { 1.0f, -phi,  0.0f},
            { 0.0f, -1.0f,  phi}, { 0.0f,  1.0f,  phi}, { 0.0f, -1.0f, -phi}, { 0.0f,  1.0f, -phi},
            { phi,  0.0f, -1.0f}, { phi,  0.0f,  1.0f}, {-phi,  0.0f, -1.0f}, {-phi,  0.0f,  1.0f}
        };
        for (auto& v : verts) v = glm::normalize(v) * radius;

        std::vector<std::array<uint32_t, 3>> tris = {
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        };

        subdivisions = std::min(subdivisions, 4u);
        for (uint32_t s = 0u; s < subdivisions; ++s) {
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;
            auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
                const auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
                auto it = midCache.find(key);
                if (it != midCache.end()) return it->second;
                const uint32_t idx = static_cast<uint32_t>(verts.size());
                verts.push_back(safeNormalize(verts[a] + verts[b]) * radius);
                midCache[key] = idx;
                return idx;
            };

            std::vector<std::array<uint32_t, 3>> nextTris;
            nextTris.reserve(tris.size() * 4u);
            for (const auto& t : tris) {
                const uint32_t ab = getMid(t[0], t[1]);
                const uint32_t bc = getMid(t[1], t[2]);
                const uint32_t ca = getMid(t[2], t[0]);
                nextTris.push_back({t[0], ab, ca});
                nextTris.push_back({t[1], bc, ab});
                nextTris.push_back({t[2], ca, bc});
                nextTris.push_back({ab, bc, ca});
            }
            tris = std::move(nextTris);
        }

        MeshData out;
        if (flatShaded) {
            for (const auto& t : tris) {
                const glm::vec3 c = (verts[t[0]] + verts[t[1]] + verts[t[2]]) / 3.0f;
                pushFlatTri(out,
                    verts[t[0]], {0.5f, 1.0f},
                    verts[t[1]], {0.0f, 0.0f},
                    verts[t[2]], {1.0f, 0.0f},
                    c);
            }
        } else {
            out.vertices.reserve(verts.size());
            for (const auto& pos : verts) {
                const glm::vec3 n = safeNormalize(pos);
                const float u = 0.5f + std::atan2(n.z, n.x) / TWO_PI;
                const float v = 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / PI;
                out.vertices.push_back({pos, n, fallbackTangent(n), glm::vec4(1.0f), {u, v}});
            }
            out.indices.reserve(tris.size() * 3u);
            for (const auto& t : tris) {
                out.indices.push_back(t[0]);
                out.indices.push_back(t[1]);
                out.indices.push_back(t[2]);
            }
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createDodecahedron(float radius, bool flatShaded) {
        // Construct exact dual of regular icosahedron:
        // The 20 face centers of the icosahedron are the 20 vertices of the dodecahedron,
        // and each of the 12 icosahedron vertices corresponds to one regular pentagonal face!
        const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
        std::array<glm::vec3, 12> icoV = {{
            {-1.0f,  phi,  0.0f}, { 1.0f,  phi,  0.0f}, {-1.0f, -phi,  0.0f}, { 1.0f, -phi,  0.0f},
            { 0.0f, -1.0f,  phi}, { 0.0f,  1.0f,  phi}, { 0.0f, -1.0f, -phi}, { 0.0f,  1.0f, -phi},
            { phi,  0.0f, -1.0f}, { phi,  0.0f,  1.0f}, {-phi,  0.0f, -1.0f}, {-phi,  0.0f,  1.0f}
        }};
        for (auto& v : icoV) v = glm::normalize(v);

        const std::array<std::array<uint32_t, 3>, 20> icoF = {{
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        }};

        std::array<glm::vec3, 20> dodecV{};
        for (size_t i = 0; i < 20; ++i) {
            dodecV[i] = safeNormalize(icoV[icoF[i][0]] + icoV[icoF[i][1]] + icoV[icoF[i][2]]) * radius;
        }

        MeshData out;
        for (uint32_t iv = 0u; iv < 12u; ++iv) {
            const glm::vec3 faceNormal = icoV[iv];
            std::vector<glm::vec3> ring;
            ring.reserve(5u);
            for (size_t f = 0; f < 20; ++f) {
                if (icoF[f][0] == iv || icoF[f][1] == iv || icoF[f][2] == iv) {
                    ring.push_back(dodecV[f]);
                }
            }
            if (ring.size() != 5u) continue;

            // Sort the 5 ring vertices counter-clockwise around faceNormal
            const glm::vec3 t = glm::vec3(fallbackTangent(faceNormal));
            const glm::vec3 b = glm::cross(faceNormal, t);
            std::sort(ring.begin(), ring.end(), [&](const glm::vec3& a, const glm::vec3& c) {
                const float angA = std::atan2(glm::dot(a, b), glm::dot(a, t));
                const float angC = std::atan2(glm::dot(c, b), glm::dot(c, t));
                return angA < angC;
            });

            pushFlatConvexPolygon(out, ring, faceNormal, 0.5f / std::max(radius, 1e-3f));
        }

        if (!flatShaded) {
            MeshBuilder mb;
            mb.append(out).recomputeSmoothNormals().recomputeTangents();
            return mb.build();
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createStellatedOctahedron(float radius, float spikeScale) {
        // Merkaba (Stella Octangula): two dual regular tetrahedra interlocked at origin.
        const float r = radius * std::max(0.25f, spikeScale) / std::sqrt(3.0f);
        const std::array<glm::vec3, 4> tetA = {{
            { r,  r,  r},
            { r, -r, -r},
            {-r,  r, -r},
            {-r, -r,  r}
        }};
        const std::array<glm::vec3, 4> tetB = {{
            {-r, -r, -r},
            {-r,  r,  r},
            { r, -r,  r},
            { r,  r, -r}
        }};
        const std::array<std::array<uint32_t, 3>, 4> faces = {{
            {0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}
        }};

        MeshData out;
        auto emitTet = [&](const std::array<glm::vec3, 4>& v) {
            for (const auto& f : faces) {
                const glm::vec3 c = (v[f[0]] + v[f[1]] + v[f[2]]) / 3.0f;
                pushFlatTri(out,
                    v[f[0]], {0.5f, 1.0f},
                    v[f[1]], {0.0f, 0.0f},
                    v[f[2]], {1.0f, 0.0f},
                    c);
            }
        };
        emitTet(tetA);
        emitTet(tetB);
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createCrystalPrism(uint32_t sides, float radius, float bodyHeight, float tipHeight) {
        sides = std::max(3u, sides);
        const float halfH = bodyHeight * 0.5f;
        const glm::vec3 topApex(0.0f, halfH + tipHeight, 0.0f);
        const glm::vec3 botApex(0.0f, -(halfH + tipHeight), 0.0f);

        std::vector<glm::vec3> topRing(sides), botRing(sides);
        for (uint32_t i = 0u; i < sides; ++i) {
            const float ang = (TWO_PI * static_cast<float>(i)) / static_cast<float>(sides);
            const float x = std::cos(ang) * radius;
            const float z = std::sin(ang) * radius;
            topRing[i] = {x,  halfH, z};
            botRing[i] = {x, -halfH, z};
        }

        MeshData out;
        for (uint32_t i = 0u; i < sides; ++i) {
            const uint32_t j = (i + 1u) % sides;
            const float u0 = static_cast<float>(i) / static_cast<float>(sides);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(sides);

            // Shaft facet
            const glm::vec3 sideHint = safeNormalize(topRing[i] + topRing[j] + botRing[i] + botRing[j]);
            pushFlatQuad(out,
                botRing[i], {u0, 0.25f},
                botRing[j], {u1, 0.25f},
                topRing[j], {u1, 0.75f},
                topRing[i], {u0, 0.75f},
                sideHint);

            // Top pyramid facet
            const glm::vec3 topHint = safeNormalize((topRing[i] + topRing[j] + topApex) / 3.0f);
            pushFlatTri(out,
                topRing[i], {u0, 0.75f},
                topRing[j], {u1, 0.75f},
                topApex,    {0.5f * (u0 + u1), 1.0f},
                topHint);

            // Bottom pyramid facet
            const glm::vec3 botHint = safeNormalize((botRing[i] + botRing[j] + botApex) / 3.0f);
            pushFlatTri(out,
                botRing[j], {u1, 0.25f},
                botRing[i], {u0, 0.25f},
                botApex,    {0.5f * (u0 + u1), 0.0f},
                botHint);
        }

        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    // =========================================================================
    // Architectural & Mechanical Primitives
    // =========================================================================

    MeshData createBeveledBox(const glm::vec3& halfExtents, float bevel, uint32_t segments) {
        const float minHalf = std::min({halfExtents.x, halfExtents.y, halfExtents.z});
        const float b = std::clamp(bevel, 0.0f, minHalf * 0.45f);
        if (b <= 1e-5f) {
            // Fall back to scaled cube
            MeshData c = createCube(2.0f);
            for (auto& v : c.vertices) {
                v.position *= halfExtents;
            }
            return c;
        }

        segments = std::clamp(segments, 1u, 6u);
        const glm::vec3 inner = halfExtents - glm::vec3(b);

        // Build parametric rounded-box grid on each of the 6 faces.
        // Grid samples along each axis: -1 .. -(1-t) .. 0 .. +(1-t) .. +1
        // We map a unit cube parameter q in [-1,1]^3 to the exact offset surface of the inner box!
        const uint32_t n = 2u * segments + 1u; // cells per axis per face
        std::vector<float> coords(n + 1u);
        for (uint32_t i = 0u; i <= n; ++i) {
            if (i <= segments) {
                const float f = static_cast<float>(i) / static_cast<float>(segments);
                coords[i] = -1.0f + 0.25f * f; // dense in bevel region [-1, -0.75]
            } else if (i >= n - segments) {
                const float f = static_cast<float>(i - (n - segments)) / static_cast<float>(segments);
                coords[i] = 0.75f + 0.25f * f; // dense in bevel region [0.75, 1]
            }
        }

        // Map cube surface coordinate c in [-1,1]^3 to exact beveled box (pos, normal)
        auto evalBevel = [&](const glm::vec3& c) -> std::pair<glm::vec3, glm::vec3> {
            // Remap [-0.75, 0.75] to flat inner region, and [0.75, 1.0] to bevel arc [0, 1]
            auto mapAxis = [](float v) -> std::pair<float, float> {
                const float s = (v < 0.0f) ? -1.0f : 1.0f;
                const float a = std::abs(v);
                if (a <= 0.75f) {
                    return {v / 0.75f, 0.0f}; // inside flat span, bevel weight 0
                }
                return {s, s * ((a - 0.75f) / 0.25f)}; // on corner edge, bevel weight in [0, 1]
            };

            const auto [ix, bx] = mapAxis(c.x);
            const auto [iy, by] = mapAxis(c.y);
            const auto [iz, bz] = mapAxis(c.z);

            const glm::vec3 basePos(ix * inner.x, iy * inner.y, iz * inner.z);
            const glm::vec3 rawN(bx, by, bz);
            const glm::vec3 n = safeNormalize(rawN, safeNormalize(c));
            return {basePos + n * b, n};
        };

        struct FaceDef {
            glm::vec3 normal;
            glm::vec3 uAxis;
            glm::vec3 vAxis;
        };
        const std::array<FaceDef, 6> faceDefs = {{
            {{ 0,  0,  1}, { 1,  0,  0}, { 0,  1,  0}},
            {{ 0,  0, -1}, {-1,  0,  0}, { 0,  1,  0}},
            {{ 1,  0,  0}, { 0,  0, -1}, { 0,  1,  0}},
            {{-1,  0,  0}, { 0,  0,  1}, { 0,  1,  0}},
            {{ 0,  1,  0}, { 1,  0,  0}, { 0,  0, -1}},
            {{ 0, -1,  0}, { 1,  0,  0}, { 0,  0,  1}}
        }};

        MeshData out;
        for (const auto& fd : faceDefs) {
            const uint32_t base = static_cast<uint32_t>(out.vertices.size());
            for (uint32_t iy = 0u; iy <= n; ++iy) {
                for (uint32_t ix = 0u; ix <= n; ++ix) {
                    const glm::vec3 cubeP = fd.normal + fd.uAxis * coords[ix] + fd.vAxis * coords[iy];
                    const auto [pos, norm] = evalBevel(cubeP);
                    const glm::vec2 uv(
                        0.5f * (coords[ix] + 1.0f),
                        0.5f * (coords[iy] + 1.0f));
                    out.vertices.push_back({pos, norm, fallbackTangent(norm), glm::vec4(1.0f), uv});
                }
            }
            const uint32_t stride = n + 1u;
            for (uint32_t iy = 0u; iy < n; ++iy) {
                for (uint32_t ix = 0u; ix < n; ++ix) {
                    const uint32_t i00 = base + iy * stride + ix;
                    const uint32_t i10 = base + iy * stride + (ix + 1u);
                    const uint32_t i11 = base + (iy + 1u) * stride + (ix + 1u);
                    const uint32_t i01 = base + (iy + 1u) * stride + ix;
                    out.indices.push_back(i00);
                    out.indices.push_back(i10);
                    out.indices.push_back(i11);
                    out.indices.push_back(i00);
                    out.indices.push_back(i11);
                    out.indices.push_back(i01);
                }
            }
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createBeveledTorus(
        float majorRadius,
        float minorRadius,
        uint32_t majorSegs,
        uint32_t minorSegs,
        bool flatMinor) {
        majorSegs = std::max(6u, majorSegs);
        minorSegs = std::max(3u, minorSegs);

        std::vector<glm::vec2> profile;
        profile.reserve(minorSegs);
        for (uint32_t i = 0u; i < minorSegs; ++i) {
            const float ang = (TWO_PI * static_cast<float>(i)) / static_cast<float>(minorSegs);
            profile.emplace_back(
                majorRadius + std::cos(ang) * minorRadius,
                std::sin(ang) * minorRadius);
        }
        return createRevolvedProfile(profile, majorSegs, flatMinor);
    }

    MeshData createPolygonalRing(
        uint32_t sides,
        float innerRadius,
        float outerRadius,
        float height,
        float bevel) {
        sides = std::max(3u, sides);
        const float rIn  = std::max(0.05f, std::min(innerRadius, outerRadius - 0.05f));
        const float rOut = std::max(rIn + 0.05f, outerRadius);
        const float hh   = std::max(0.04f, height * 0.5f);
        const float b    = std::clamp(bevel, 0.0f, std::min((rOut - rIn) * 0.35f, hh * 0.45f));

        std::vector<glm::vec2> profile;
        if (b > 1e-4f) {
            profile = {
                {rIn + b,  -hh},
                {rOut - b, -hh},
                {rOut,     -hh + b},
                {rOut,      hh - b},
                {rOut - b,  hh},
                {rIn + b,   hh},
                {rIn,       hh - b},
                {rIn,      -hh + b}
            };
        } else {
            profile = {
                {rIn,  -hh},
                {rOut, -hh},
                {rOut,  hh},
                {rIn,   hh}
            };
        }
        return createRevolvedProfile(profile, sides, true);
    }

    MeshData createGearRing(
        uint32_t teeth,
        float innerRadius,
        float rootRadius,
        float tipRadius,
        float height) {
        teeth = std::max(6u, teeth);
        const float hh = height * 0.5f;
        const float step = TWO_PI / static_cast<float>(teeth);

        // 4 outer vertices per tooth (trapezoidal tooth) + 4 matching inner vertices
        const uint32_t totalPts = teeth * 4u;
        std::vector<glm::vec2> outerPts(totalPts), innerPts(totalPts);

        for (uint32_t t = 0u; t < teeth; ++t) {
            const float aBase = static_cast<float>(t) * step;
            const std::array<float, 4> aOff = {0.0f, step * 0.22f, step * 0.34f, step * 0.66f};
            const std::array<float, 4> rVal = {rootRadius, rootRadius, tipRadius, tipRadius};
            for (uint32_t k = 0u; k < 4u; ++k) {
                const float ang = aBase + aOff[k];
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                outerPts[t * 4u + k] = {c * rVal[k], s * rVal[k]};
                innerPts[t * 4u + k] = {c * innerRadius, s * innerRadius};
            }
        }

        MeshData out;
        for (uint32_t i = 0u; i < totalPts; ++i) {
            const uint32_t j = (i + 1u) % totalPts;
            const float u0 = static_cast<float>(i) / static_cast<float>(totalPts);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(totalPts);

            const glm::vec3 o0b(outerPts[i].x, -hh, outerPts[i].y);
            const glm::vec3 o1b(outerPts[j].x, -hh, outerPts[j].y);
            const glm::vec3 o1t(outerPts[j].x,  hh, outerPts[j].y);
            const glm::vec3 o0t(outerPts[i].x,  hh, outerPts[i].y);

            const glm::vec3 i0b(innerPts[i].x, -hh, innerPts[i].y);
            const glm::vec3 i1b(innerPts[j].x, -hh, innerPts[j].y);
            const glm::vec3 i1t(innerPts[j].x,  hh, innerPts[j].y);
            const glm::vec3 i0t(innerPts[i].x,  hh, innerPts[i].y);

            // Top & Bottom annular quads
            pushFlatQuad(out, i0t, {u0, 0.0f}, o0t, {u0, 1.0f}, o1t, {u1, 1.0f}, i1t, {u1, 0.0f}, {0,  1, 0});
            pushFlatQuad(out, i0b, {u0, 0.0f}, i1b, {u1, 0.0f}, o1b, {u1, 1.0f}, o0b, {u0, 1.0f}, {0, -1, 0});

            // Outer tooth wall (outward normal perpendicular to segment)
            const glm::vec2 seg = outerPts[j] - outerPts[i];
            glm::vec3 outN = safeNormalize(glm::vec3(seg.y, 0.0f, -seg.x));
            if (glm::dot(outN, 0.5f * (o0b + o1b)) < 0.0f) outN = -outN;
            pushFlatQuad(out, o0b, {u0, 0.0f}, o1b, {u1, 0.0f}, o1t, {u1, 1.0f}, o0t, {u0, 1.0f}, outN);

            // Inner bore wall (points inward toward origin)
            const glm::vec3 inN = safeNormalize(-0.5f * (i0b + i1b));
            pushFlatQuad(out, i0b, {u0, 0.0f}, i0t, {u0, 1.0f}, i1t, {u1, 1.0f}, i1b, {u1, 0.0f}, inN);
        }

        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createArchGate(
        float spanWidth,
        float height,
        float depth,
        float thickness,
        uint32_t archSegs) {
        archSegs = std::max(8u, archSegs);
        const float halfSpan  = spanWidth * 0.5f;
        const float innerR    = std::max(0.4f, halfSpan - thickness);
        const float outerR    = halfSpan;
        const float springY   = std::max(thickness, height - outerR);
        const float hd        = depth * 0.5f;

        MeshBuilder mb;

        // Left and right monolithic pillars (base at y = 0 up to springY)
        const MeshData pillar = createBeveledBox({thickness * 0.5f, springY * 0.5f, hd}, std::min(thickness, depth) * 0.12f, 1u);
        const float pillarX = innerR + thickness * 0.5f;
        mb.append(pillar, glm::translate(glm::mat4(1.0f), {-pillarX, springY * 0.5f, 0.0f}));
        mb.append(pillar, glm::translate(glm::mat4(1.0f), { pillarX, springY * 0.5f, 0.0f}));

        // Stepped plinth bases on each pillar
        const MeshData plinth = createBeveledBox({thickness * 0.68f, 0.28f, hd * 1.18f}, 0.06f, 1u);
        mb.append(plinth, glm::translate(glm::mat4(1.0f), {-pillarX, 0.28f, 0.0f}));
        mb.append(plinth, glm::translate(glm::mat4(1.0f), { pillarX, 0.28f, 0.0f}));

        // Semicircular faceted arch span from angle 0 (+X) to PI (-X)
        MeshData arch;
        for (uint32_t i = 0u; i < archSegs; ++i) {
            const float a0 = (PI * static_cast<float>(i)) / static_cast<float>(archSegs);
            const float a1 = (PI * static_cast<float>(i + 1u)) / static_cast<float>(archSegs);
            const float u0 = static_cast<float>(i) / static_cast<float>(archSegs);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(archSegs);

            const glm::vec2 d0(std::cos(a0), std::sin(a0));
            const glm::vec2 d1(std::cos(a1), std::sin(a1));
            const glm::vec3 midDir = safeNormalize(glm::vec3(d0.x + d1.x, d0.y + d1.y, 0.0f));

            const glm::vec3 in0F(d0.x * innerR, springY + d0.y * innerR,  hd);
            const glm::vec3 in1F(d1.x * innerR, springY + d1.y * innerR,  hd);
            const glm::vec3 ou1F(d1.x * outerR, springY + d1.y * outerR,  hd);
            const glm::vec3 ou0F(d0.x * outerR, springY + d0.y * outerR,  hd);

            const glm::vec3 in0B(d0.x * innerR, springY + d0.y * innerR, -hd);
            const glm::vec3 in1B(d1.x * innerR, springY + d1.y * innerR, -hd);
            const glm::vec3 ou1B(d1.x * outerR, springY + d1.y * outerR, -hd);
            const glm::vec3 ou0B(d0.x * outerR, springY + d0.y * outerR, -hd);

            // Front (+Z) and Back (-Z) arch faces
            pushFlatQuad(arch, in0F, {u0, 0.0f}, ou0F, {u0, 1.0f}, ou1F, {u1, 1.0f}, in1F, {u1, 0.0f}, {0, 0,  1});
            pushFlatQuad(arch, in0B, {u0, 0.0f}, in1B, {u1, 0.0f}, ou1B, {u1, 1.0f}, ou0B, {u0, 1.0f}, {0, 0, -1});
            // Extrados (outer curve) and Intrados (inner curve)
            pushFlatQuad(arch, ou0B, {u0, 0.0f}, ou1B, {u1, 0.0f}, ou1F, {u1, 1.0f}, ou0F, {u0, 1.0f},  midDir);
            pushFlatQuad(arch, in0B, {u0, 0.0f}, in0F, {u0, 1.0f}, in1F, {u1, 1.0f}, in1B, {u1, 0.0f}, -midDir);
        }
        // Keystone crown crest at the apex
        const MeshData keystone = createBeveledBox({thickness * 0.45f, thickness * 0.65f, hd * 1.16f}, 0.06f, 1u);
        mb.append(arch);
        mb.append(keystone, glm::translate(glm::mat4(1.0f), {0.0f, springY + outerR - thickness * 0.2f, 0.0f}));
        mb.recomputeTangents();
        return mb.build();
    }

    MeshData createSteppedZiggurat(
        uint32_t tiers,
        float baseRadius,
        float topRadius,
        float totalHeight,
        uint32_t sides) {
        tiers = std::max(1u, tiers);
        sides = std::max(3u, sides);

        MeshData out;
        const float tierH = totalHeight / static_cast<float>(tiers);

        for (uint32_t t = 0u; t < tiers; ++t) {
            const float f = (tiers == 1u) ? 0.0f : static_cast<float>(t) / static_cast<float>(tiers - 1u);
            const float rBot = glm::mix(baseRadius, topRadius, f);
            const float rTop = rBot * 0.94f; // slight monumental batter slope per tier
            const float y0 = static_cast<float>(t) * tierH;
            const float y1 = y0 + tierH;

            std::vector<glm::vec3> botRing(sides), topRing(sides);
            for (uint32_t s = 0u; s < sides; ++s) {
                const float ang = (TWO_PI * static_cast<float>(s) + PI) / static_cast<float>(sides);
                const float c = std::cos(ang);
                const float sn = std::sin(ang);
                botRing[s] = {c * rBot, y0, sn * rBot};
                topRing[s] = {c * rTop, y1, sn * rTop};
            }

            for (uint32_t s = 0u; s < sides; ++s) {
                const uint32_t n = (s + 1u) % sides;
                const float u0 = static_cast<float>(s) / static_cast<float>(sides);
                const float u1 = static_cast<float>(s + 1u) / static_cast<float>(sides);
                const glm::vec3 hint = safeNormalize(botRing[s] + botRing[n] + topRing[s] + topRing[n] - glm::vec3(0, 2.0f * (y0 + y1), 0));
                pushFlatQuad(out,
                    botRing[s], {u0, 0.0f},
                    botRing[n], {u1, 0.0f},
                    topRing[n], {u1, 1.0f},
                    topRing[s], {u0, 1.0f},
                    hint);
            }
            pushFlatConvexPolygon(out, topRing, {0.0f,  1.0f, 0.0f}, 0.5f / std::max(rTop, 1e-3f));
            if (t == 0u) {
                pushFlatConvexPolygon(out, botRing, {0.0f, -1.0f, 0.0f}, 0.5f / std::max(rBot, 1e-3f));
            }
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createObelisk(float baseWidth, float topWidth, float shaftHeight, float pyramidHeight) {
        // Chamfered 8-corner octagon cross-section (beveled square) tapered from base to shaft top + pyramidion
        auto makeChamferedSquare = [](float width, float y) -> std::vector<glm::vec3> {
            const float h = width * 0.5f;
            const float c = h * 0.78f; // chamfer inset
            return {
                { h, y,  c}, { c, y,  h}, {-c, y,  h}, {-h, y,  c},
                {-h, y, -c}, {-c, y, -h}, { c, y, -h}, { h, y, -c}
            };
        };

        const auto bot = makeChamferedSquare(baseWidth, 0.0f);
        const auto top = makeChamferedSquare(topWidth,  shaftHeight);
        const glm::vec3 apex(0.0f, shaftHeight + pyramidHeight, 0.0f);

        MeshData out;
        const size_t n = bot.size();
        for (size_t i = 0; i < n; ++i) {
            const size_t j = (i + 1u) % n;
            const float u0 = static_cast<float>(i) / static_cast<float>(n);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(n);
            const glm::vec3 sideMid = 0.25f * (bot[i] + bot[j] + top[i] + top[j]);
            const glm::vec3 hint = safeNormalize(glm::vec3(sideMid.x, 0.05f, sideMid.z));
            pushFlatQuad(out,
                bot[i], {u0, 0.0f},
                bot[j], {u1, 0.0f},
                top[j], {u1, 1.0f},
                top[i], {u0, 1.0f},
                hint);

            const glm::vec3 capMid = (top[i] + top[j] + apex) / 3.0f;
            const glm::vec3 capHint = safeNormalize(glm::vec3(capMid.x, 0.45f, capMid.z));
            pushFlatTri(out,
                top[i], {u0, 0.0f},
                top[j], {u1, 0.0f},
                apex,   {0.5f * (u0 + u1), 1.0f},
                capHint);
        }
        pushFlatConvexPolygon(out, bot, {0.0f, -1.0f, 0.0f}, 1.0f / std::max(baseWidth, 1e-3f));
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createIrisBlade(float innerRadius, float outerRadius, float thickness, float arcAngleRad) {
        // Mechanical iris leaf with pivot at local origin (0, 0, 0).
        // When placed on a mounting ring of radius R_mount = outerRadius and rotated around local +Z,
        // the blade sweeps cleanly from closed (angle = 0, tip reaching near center) to retracted open (angle = +1.05 rad).
        const float span = std::max(0.5f, outerRadius - innerRadius);
        const float w    = span * std::sin(arcAngleRad * 0.55f);
        const float hz   = thickness * 0.5f;

        // Tapered sickle/scimitar polygon in XY plane anchored at pivot (0,0) extending inward along -X
        const std::vector<glm::vec2> poly = {
            { 0.18f,          -w * 0.25f},
            { 0.18f,           w * 0.28f},
            {-span * 0.35f,    w * 0.62f},
            {-span * 0.78f,    w * 0.38f},
            {-span * 1.06f,    0.04f},
            {-span * 0.85f,   -w * 0.22f},
            {-span * 0.32f,   -w * 0.35f}
        };

        const size_t n = poly.size();
        std::vector<glm::vec3> front(n), back(n);
        for (size_t i = 0; i < n; ++i) {
            front[i] = {poly[i].x, poly[i].y,  hz};
            back[i]  = {poly[i].x, poly[i].y, -hz};
        }

        MeshData out;
        pushFlatConvexPolygon(out, front, {0.0f, 0.0f,  1.0f}, 0.4f / span);
        pushFlatConvexPolygon(out, back,  {0.0f, 0.0f, -1.0f}, 0.4f / span);

        glm::vec2 polyCenter(0.0f);
        for (const auto& p : poly) polyCenter += p;
        polyCenter /= static_cast<float>(n);

        for (size_t i = 0; i < n; ++i) {
            const size_t j = (i + 1u) % n;
            const glm::vec2 seg = poly[j] - poly[i];
            glm::vec2 out2D(seg.y, -seg.x);
            if (glm::dot(out2D, 0.5f * (poly[i] + poly[j]) - polyCenter) < 0.0f) {
                out2D = -out2D;
            }
            const glm::vec3 hint = safeNormalize(glm::vec3(out2D.x, out2D.y, 0.0f));
            const float u0 = static_cast<float>(i) / static_cast<float>(n);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(n);
            pushFlatQuad(out,
                back[i],  {u0, 0.0f},
                back[j],  {u1, 0.0f},
                front[j], {u1, 1.0f},
                front[i], {u0, 1.0f},
                hint);
        }

        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createGeodesicFrame(float radius, float strutRadius, uint32_t subdivisions) {
        const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
        std::vector<glm::vec3> verts = {
            {-1.0f,  phi,  0.0f}, { 1.0f,  phi,  0.0f}, {-1.0f, -phi,  0.0f}, { 1.0f, -phi,  0.0f},
            { 0.0f, -1.0f,  phi}, { 0.0f,  1.0f,  phi}, { 0.0f, -1.0f, -phi}, { 0.0f,  1.0f, -phi},
            { phi,  0.0f, -1.0f}, { phi,  0.0f,  1.0f}, {-phi,  0.0f, -1.0f}, {-phi,  0.0f,  1.0f}
        };
        for (auto& v : verts) v = glm::normalize(v) * radius;

        std::vector<std::array<uint32_t, 3>> tris = {
            {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11},
            {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
            {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9},
            {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}
        };

        subdivisions = std::min(subdivisions, 2u);
        for (uint32_t s = 0u; s < subdivisions; ++s) {
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;
            auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
                const auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
                auto it = midCache.find(key);
                if (it != midCache.end()) return it->second;
                const uint32_t idx = static_cast<uint32_t>(verts.size());
                verts.push_back(safeNormalize(verts[a] + verts[b]) * radius);
                midCache[key] = idx;
                return idx;
            };

            std::vector<std::array<uint32_t, 3>> nextTris;
            nextTris.reserve(tris.size() * 4u);
            for (const auto& t : tris) {
                const uint32_t ab = getMid(t[0], t[1]);
                const uint32_t bc = getMid(t[1], t[2]);
                const uint32_t ca = getMid(t[2], t[0]);
                nextTris.push_back({t[0], ab, ca});
                nextTris.push_back({t[1], bc, ab});
                nextTris.push_back({t[2], ca, bc});
                nextTris.push_back({ab, bc, ca});
            }
            tris = std::move(nextTris);
        }

        // Collect unique undirected edges
        std::map<std::pair<uint32_t, uint32_t>, bool> edges;
        for (const auto& t : tris) {
            const std::array<std::pair<uint32_t, uint32_t>, 3> es = {{
                {std::min(t[0], t[1]), std::max(t[0], t[1])},
                {std::min(t[1], t[2]), std::max(t[1], t[2])},
                {std::min(t[2], t[0]), std::max(t[2], t[0])}
            }};
            for (const auto& e : es) edges[e] = true;
        }

        MeshData out;
        for (const auto& [edge, _] : edges) {
            appendStrut(out, verts[edge.first], verts[edge.second], strutRadius, 6u);
        }

        // Place small faceted joint nodes at every vertex so strut intersections look machined
        MeshBuilder mb;
        mb.append(out);
        const MeshData node = createOctahedron(strutRadius * 1.45f, true);
        for (const auto& v : verts) {
            mb.append(node, glm::translate(glm::mat4(1.0f), v));
        }
        mb.recomputeTangents();
        return mb.build();
    }

    MeshData createTwistedRibbon(
        float radius,
        float height,
        float turns,
        float ribbonWidth,
        float thickness,
        uint32_t steps) {
        steps = std::max(12u, steps);
        const float hw = ribbonWidth * 0.5f;
        const float ht = thickness * 0.5f;

        // 4-point beveled rectangular cross section in (radial, binormal) coordinates
        const std::array<glm::vec2, 4> sec = {{
            {-ht, -hw},
            { ht, -hw},
            { ht,  hw},
            {-ht,  hw}
        }};

        std::vector<std::array<glm::vec3, 4>> rings(steps + 1u);
        std::vector<glm::vec3> centers(steps + 1u);

        for (uint32_t i = 0u; i <= steps; ++i) {
            const float f   = static_cast<float>(i) / static_cast<float>(steps);
            const float ang = TWO_PI * turns * f;
            const float c   = std::cos(ang);
            const float s   = std::sin(ang);

            const glm::vec3 center(c * radius, f * height, s * radius);
            const glm::vec3 radial(c, 0.0f, s);
            const glm::vec3 tangent = safeNormalize(glm::vec3(-s * radius * TWO_PI * turns, height, c * radius * TWO_PI * turns));
            const glm::vec3 binormal = safeNormalize(glm::cross(tangent, radial));

            centers[i] = center;
            for (size_t k = 0; k < 4; ++k) {
                rings[i][k] = center + radial * sec[k].x + binormal * sec[k].y;
            }
        }

        MeshData out;
        for (uint32_t i = 0u; i < steps; ++i) {
            const float v0 = static_cast<float>(i) / static_cast<float>(steps) * (turns * 4.0f);
            const float v1 = static_cast<float>(i + 1u) / static_cast<float>(steps) * (turns * 4.0f);
            const glm::vec3 cMid = 0.5f * (centers[i] + centers[i + 1u]);

            for (size_t k = 0; k < 4; ++k) {
                const size_t kn = (k + 1u) % 4u;
                const float u0 = static_cast<float>(k) * 0.25f;
                const float u1 = static_cast<float>(k + 1u) * 0.25f;
                const glm::vec3 mid = 0.25f * (rings[i][k] + rings[i][kn] + rings[i + 1u][k] + rings[i + 1u][kn]);
                pushFlatQuad(out,
                    rings[i][k],      {u0, v0},
                    rings[i][kn],     {u1, v0},
                    rings[i + 1u][kn],{u1, v1},
                    rings[i + 1u][k], {u0, v1},
                    safeNormalize(mid - cMid));
            }
        }

        // End caps
        const std::vector<glm::vec3> startCap(rings.front().begin(), rings.front().end());
        const std::vector<glm::vec3> endCap(rings.back().begin(), rings.back().end());
        pushFlatConvexPolygon(out, startCap, safeNormalize(centers[0] - centers[1]));
        pushFlatConvexPolygon(out, endCap,   safeNormalize(centers[steps] - centers[steps - 1u]));

        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createOctagonalPlate(float radius, float thickness, float bevel) {
        constexpr uint32_t SIDES = 8u;
        const float b = std::clamp(bevel, 0.0f, std::min(radius * 0.15f, thickness * 0.45f));
        const float rOuter = radius;
        const float rTop   = radius - b;

        std::vector<glm::vec3> topRing(SIDES), upperEdge(SIDES), lowerEdge(SIDES), botRing(SIDES);
        for (uint32_t i = 0u; i < SIDES; ++i) {
            const float ang = (TWO_PI * static_cast<float>(i) + PI) / static_cast<float>(SIDES);
            const float c = std::cos(ang);
            const float s = std::sin(ang);
            topRing[i]   = {c * rTop,    0.0f,           s * rTop};
            upperEdge[i] = {c * rOuter, -b,              s * rOuter};
            lowerEdge[i] = {c * rOuter, -thickness + b,  s * rOuter};
            botRing[i]   = {c * rTop,   -thickness,      s * rTop};
        }

        MeshData out;
        // Top planar surface at y = 0 with world-scale planar XZ UVs so procedural floor patterns align seamlessly
        const glm::vec3 centerTop(0.0f, 0.0f, 0.0f);
        const glm::vec3 centerBot(0.0f, -thickness, 0.0f);
        for (uint32_t i = 0u; i < SIDES; ++i) {
            const uint32_t j = (i + 1u) % SIDES;
            const auto xzUv = [](const glm::vec3& p) { return glm::vec2(p.x, p.z) * 0.25f; };
            pushFlatTri(out, centerTop, {0, 0}, topRing[j], xzUv(topRing[j]), topRing[i], xzUv(topRing[i]), {0, 1, 0});
            pushFlatTri(out, centerBot, {0, 0}, botRing[i], xzUv(botRing[i]), botRing[j], xzUv(botRing[j]), {0, -1, 0});

            const glm::vec3 radHint = safeNormalize(glm::vec3(upperEdge[i].x + upperEdge[j].x, 0.0f, upperEdge[i].z + upperEdge[j].z));
            const float u0 = static_cast<float>(i) / static_cast<float>(SIDES);
            const float u1 = static_cast<float>(i + 1u) / static_cast<float>(SIDES);

            if (b > 1e-4f) {
                pushFlatQuad(out, topRing[i], {u0, 0.0f}, topRing[j], {u1, 0.0f}, upperEdge[j], {u1, 0.2f}, upperEdge[i], {u0, 0.2f},
                    safeNormalize(radHint + glm::vec3(0, 1, 0)));
                pushFlatQuad(out, lowerEdge[i], {u0, 0.8f}, lowerEdge[j], {u1, 0.8f}, botRing[j], {u1, 1.0f}, botRing[i], {u0, 1.0f},
                    safeNormalize(radHint + glm::vec3(0, -1, 0)));
            }
            pushFlatQuad(out, upperEdge[i], {u0, 0.2f}, upperEdge[j], {u1, 0.2f}, lowerEdge[j], {u1, 0.8f}, lowerEdge[i], {u0, 0.8f},
                radHint);
        }

        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    // =========================================================================
    // Exact Analytic Multi-Tessellation Procedural LOD Chains (LOD0..LOD3)
    // =========================================================================

    MeshLodChain createSphereLodChain(
        float radius, uint32_t sectorsLod0, uint32_t stacksLod0, const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t s0 = std::max(16u, sectorsLod0);
        const uint32_t t0 = std::max(10u, stacksLod0);
        c.levels.push_back(createSphere(radius, s0, t0));
        c.levels.push_back(createSphere(radius, std::max(12u, s0 / 2u), std::max(8u, t0 / 2u)));
        c.levels.push_back(createSphere(radius, std::max(10u, s0 / 4u), std::max(6u, t0 / 3u)));
        c.levels.push_back(createSphere(radius, 8u, 5u));
        return c;
    }

    MeshLodChain createBeveledTorusLodChain(
        float majorRadius, float minorRadius, uint32_t majorSegsLod0, uint32_t minorSegsLod0,
        bool flatMinor, const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t m0 = std::max(24u, majorSegsLod0);
        const uint32_t n0 = std::max(6u, minorSegsLod0);
        c.levels.push_back(createBeveledTorus(majorRadius, minorRadius, m0, n0, flatMinor));
        c.levels.push_back(createBeveledTorus(majorRadius, minorRadius, std::max(16u, (m0 * 55u) / 100u), std::max(5u, (n0 * 75u) / 100u), flatMinor));
        c.levels.push_back(createBeveledTorus(majorRadius, minorRadius, std::max(12u, (m0 * 30u) / 100u), std::max(4u, n0 / 2u), flatMinor));
        c.levels.push_back(createBeveledTorus(majorRadius, minorRadius, std::max(8u, (m0 * 18u) / 100u), 4u, true));
        return c;
    }

    MeshLodChain createPolygonalRingLodChain(
        uint32_t sidesLod0, float innerRadius, float outerRadius, float height, float bevel,
        const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t s0 = std::max(12u, sidesLod0);
        c.levels.push_back(createPolygonalRing(s0, innerRadius, outerRadius, height, bevel));
        c.levels.push_back(createPolygonalRing(std::max(10u, (s0 * 60u) / 100u), innerRadius, outerRadius, height, bevel));
        c.levels.push_back(createPolygonalRing(std::max(8u, (s0 * 38u) / 100u), innerRadius, outerRadius, height, 0.0f));
        c.levels.push_back(createPolygonalRing(std::max(6u, s0 / 4u), innerRadius, outerRadius, height, 0.0f));
        return c;
    }

    MeshLodChain createGearRingLodChain(
        uint32_t teethLod0, float innerRadius, float rootRadius, float tipRadius, float height,
        const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t t0 = std::max(12u, teethLod0);
        const float meanOuter = 0.5f * (rootRadius + tipRadius);
        c.levels.push_back(createGearRing(t0, innerRadius, rootRadius, tipRadius, height));
        c.levels.push_back(createGearRing(std::max(8u, t0 / 2u), innerRadius, rootRadius, tipRadius, height));
        c.levels.push_back(createPolygonalRing(std::max(12u, t0 / 2u), innerRadius, meanOuter, height, 0.0f));
        c.levels.push_back(createPolygonalRing(8u, innerRadius, meanOuter, height, 0.0f));
        return c;
    }

    MeshLodChain createArchGateLodChain(
        float spanWidth, float height, float depth, float thickness, uint32_t archSegsLod0,
        const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t a0 = std::max(12u, archSegsLod0);
        c.levels.push_back(createArchGate(spanWidth, height, depth, thickness, a0));
        c.levels.push_back(createArchGate(spanWidth, height, depth, thickness, std::max(10u, a0 / 2u)));
        c.levels.push_back(createArchGate(spanWidth, height, depth, thickness, std::max(6u, a0 / 3u)));
        c.levels.push_back(createArchGate(spanWidth, height, depth, thickness, 4u));
        return c;
    }

    MeshLodChain createTwistedRibbonLodChain(
        float radius, float height, float turns, float ribbonWidth, float thickness, uint32_t stepsLod0,
        const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t st0 = std::max(32u, stepsLod0);
        c.levels.push_back(createTwistedRibbon(radius, height, turns, ribbonWidth, thickness, st0));
        c.levels.push_back(createTwistedRibbon(radius, height, turns, ribbonWidth, thickness, std::max(24u, st0 / 2u)));
        c.levels.push_back(createTwistedRibbon(radius, height, turns, ribbonWidth, thickness, std::max(16u, st0 / 4u)));
        c.levels.push_back(createTwistedRibbon(radius, height, turns, ribbonWidth, thickness, std::max(12u, st0 / 6u)));
        return c;
    }

    MeshLodChain createGeodesicFrameLodChain(
        float radius, float strutRadius, uint32_t subdivisionsLod0,
        const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        c.levels.push_back(createGeodesicFrame(radius, strutRadius, subdivisionsLod0));
        if (subdivisionsLod0 > 0u) {
            c.levels.push_back(createGeodesicFrame(radius, strutRadius * 1.15f, subdivisionsLod0 - 1u));
        }
        c.levels.push_back(createGeodesicFrame(radius, strutRadius * 1.30f, 0u));
        c.levels.push_back(createIcosahedron(radius * 0.96f, 0u, true));
        return c;
    }

    // =========================================================================
    // Deformable 2D Surface Grids & Subrange Combined Meshes
    // =========================================================================

    MeshData createSubdividedGrid(
        float width, float depth, uint32_t segsX, uint32_t segsZ,
        float uvRepeat, float edgeFadeFraction) {
        segsX = std::max(2u, segsX);
        segsZ = std::max(2u, segsZ);
        const uint32_t cols = segsX + 1u;
        const uint32_t rows = segsZ + 1u;

        MeshData out;
        out.vertices.reserve(static_cast<size_t>(cols) * rows);
        out.indices.reserve(static_cast<size_t>(segsX) * segsZ * 6u);

        const float halfW = width * 0.5f;
        const float halfD = depth * 0.5f;
        const float fade  = std::clamp(edgeFadeFraction, 0.0f, 0.45f);

        for (uint32_t z = 0u; z < rows; ++z) {
            const float vz = static_cast<float>(z) / static_cast<float>(segsZ);
            const float pz = -halfD + vz * depth;
            for (uint32_t x = 0u; x < cols; ++x) {
                const float ux = static_cast<float>(x) / static_cast<float>(segsX);
                const float px = -halfW + ux * width;

                float alphaWeight = 1.0f;
                if (fade > 1e-4f) {
                    const float dEdge = std::min(std::min(ux, 1.0f - ux), std::min(vz, 1.0f - vz));
                    const float t = std::clamp(dEdge / fade, 0.0f, 1.0f);
                    alphaWeight = t * t * (3.0f - 2.0f * t);
                }

                Vertex::Mesh v{};
                v.position = {px, 0.0f, pz};
                v.normal   = {0.0f, 1.0f, 0.0f};
                v.tangent  = {1.0f, 0.0f, 0.0f, 1.0f};
                v.color    = {1.0f, 1.0f, 1.0f, alphaWeight};
                v.texCoord = {ux * uvRepeat, vz * uvRepeat};
                out.vertices.push_back(v);
            }
        }

        for (uint32_t z = 0u; z < segsZ; ++z) {
            for (uint32_t x = 0u; x < segsX; ++x) {
                const uint32_t i0 = z * cols + x;
                const uint32_t i1 = i0 + 1u;
                const uint32_t i2 = i0 + cols;
                const uint32_t i3 = i2 + 1u;
                // CCW winding viewed from +Y so geometric normal points strictly +Y!
                out.indices.push_back(i0);
                out.indices.push_back(i2);
                out.indices.push_back(i1);
                out.indices.push_back(i1);
                out.indices.push_back(i2);
                out.indices.push_back(i3);
            }
        }
        return out;
    }

    MeshLodChain createSubdividedGridLodChain(
        float width, float depth, uint32_t segsXLod0, uint32_t segsZLod0,
        float uvRepeat, float edgeFadeFraction, const glm::vec4& screenThresholds) {
        MeshLodChain c{};
        c.screenThresholds = screenThresholds;
        const uint32_t sx0 = std::max(16u, segsXLod0);
        const uint32_t sz0 = std::max(16u, segsZLod0);
        c.levels.push_back(createSubdividedGrid(width, depth, sx0, sz0, uvRepeat, edgeFadeFraction));
        c.levels.push_back(createSubdividedGrid(width, depth, std::max(8u, sx0 / 2u), std::max(8u, sz0 / 2u), uvRepeat, edgeFadeFraction));
        c.levels.push_back(createSubdividedGrid(width, depth, std::max(4u, sx0 / 4u), std::max(4u, sz0 / 4u), uvRepeat, edgeFadeFraction));
        return c;
    }

    SubrangeMeshData createPoleAndBanner(
        float poleHeight, float poleRadius,
        float bannerWidth, float bannerHeight,
        uint32_t clothSegsX, uint32_t clothSegsY) {
        clothSegsX = std::max(4u, clothSegsX);
        clothSegsY = std::max(2u, clothSegsY);

        SubrangeMeshData res{};
        MeshBuilder rigid;
        // Rigid vertical metallic pole + stepped base plinth + crown finial sphere (vertices [0..rigidVertexCount))
        rigid.append(createSteppedZiggurat(2u, poleRadius * 4.5f, poleRadius * 2.2f, 0.35f, 8u));
        MeshData shaft;
        appendStrut(shaft, {0.0f, 0.30f, 0.0f}, {0.0f, poleHeight, 0.0f}, poleRadius, 12u);
        computeMeshTangents(shaft.vertices, shaft.indices);
        rigid.append(shaft);
        rigid.append(Shape::createSphere(poleRadius * 2.1f, 16u, 10u),
            glm::translate(glm::mat4(1.0f), {0.0f, poleHeight + poleRadius * 1.4f, 0.0f}));

        res.mesh = rigid.build();
        for (auto& v : res.mesh.vertices) {
            v.color = {0.82f, 0.84f, 0.88f, 0.0f};
        }
        res.rigidVertexCount   = static_cast<uint32_t>(res.mesh.vertices.size());
        res.deformVertexOffset = res.rigidVertexCount;

        const uint32_t cols = clothSegsX + 1u;
        const uint32_t rows = clothSegsY + 1u;
        const float yTop = poleHeight - 0.12f;
        const float yBot = yTop - bannerHeight;

        const uint32_t baseV = static_cast<uint32_t>(res.mesh.vertices.size());
        res.mesh.vertices.reserve(baseV + static_cast<size_t>(cols) * rows);
        res.mesh.indices.reserve(res.mesh.indices.size() + static_cast<size_t>(clothSegsX) * clothSegsY * 6u);

        for (uint32_t r = 0u; r < rows; ++r) {
            const float vy = static_cast<float>(r) / static_cast<float>(clothSegsY);
            const float py = glm::mix(yBot, yTop, vy);
            for (uint32_t c = 0u; c < cols; ++c) {
                const float ux = static_cast<float>(c) / static_cast<float>(clothSegsX);
                const float taper = 1.0f - 0.12f * ux * std::abs(vy - 0.5f) * 2.0f;
                const float px = poleRadius + ux * bannerWidth * taper;

                Vertex::Mesh v{};
                v.position = {px, py, 0.0f};
                v.normal   = {0.0f, 0.0f, 1.0f};
                v.tangent  = {1.0f, 0.0f, 0.0f, 1.0f};
                v.color    = {1.0f, 1.0f, 1.0f, ux};
                v.texCoord = {ux, vy};
                res.mesh.vertices.push_back(v);
            }
        }

        for (uint32_t r = 0u; r < clothSegsY; ++r) {
            for (uint32_t c = 0u; c < clothSegsX; ++c) {
                const uint32_t i0 = baseV + r * cols + c;
                const uint32_t i1 = i0 + 1u;
                const uint32_t i2 = i0 + cols;
                const uint32_t i3 = i2 + 1u;
                res.mesh.indices.push_back(i0);
                res.mesh.indices.push_back(i1);
                res.mesh.indices.push_back(i2);
                res.mesh.indices.push_back(i1);
                res.mesh.indices.push_back(i3);
                res.mesh.indices.push_back(i2);
            }
        }

        res.deformVertexCount = static_cast<uint32_t>(res.mesh.vertices.size()) - res.deformVertexOffset;
        return res;
    }

    // =========================================================================
    // Sculptural Primitives & Handcrafted Royal Weapons / Regalia
    // =========================================================================

    MeshData createLatheSurface(
        const std::vector<glm::vec2>& profile,
        uint32_t sides,
        bool flatShaded) {
        MeshData out;
        sides = std::max(3u, sides);
        if (profile.size() < 2u) return out;

        // Compute total arc length for clean V coordinates
        std::vector<float> vCoord(profile.size(), 0.0f);
        float totalLen = 0.0f;
        for (size_t i = 1u; i < profile.size(); ++i) {
            totalLen += glm::length(profile[i] - profile[i - 1u]);
            vCoord[i] = totalLen;
        }
        if (totalLen > 1e-6f) {
            for (float& v : vCoord) v /= totalLen;
        }

        auto ringPt = [&](float r, float y, uint32_t s) -> glm::vec3 {
            const float a = (TWO_PI * static_cast<float>(s % sides)) / static_cast<float>(sides);
            return {std::cos(a) * r, y, std::sin(a) * r};
        };

        for (size_t i = 0u; i + 1u < profile.size(); ++i) {
            const float r0 = std::max(profile[i].x, 0.0f);
            const float y0 = profile[i].y;
            const float r1 = std::max(profile[i + 1u].x, 0.0f);
            const float y1 = profile[i + 1u].y;
            const float dr = r1 - r0;
            const float dy = y1 - y0;
            if (dr * dr + dy * dy < 1e-12f) continue;

            // Outward 2D normal in (r, y) assuming profile goes bottom -> top (dy >= 0 -> outward = (dy, -dr))
            glm::vec2 n2(dy, -dr);
            const float nLen = glm::length(n2);
            n2 = (nLen > 1e-6f) ? (n2 / nLen) : glm::vec2(1.0f, 0.0f);

            for (uint32_t s = 0u; s < sides; ++s) {
                const float u0 = static_cast<float>(s) / static_cast<float>(sides);
                const float u1 = static_cast<float>(s + 1u) / static_cast<float>(sides);
                const float midAng = (TWO_PI * (static_cast<float>(s) + 0.5f)) / static_cast<float>(sides);
                const glm::vec3 hint = safeNormalize({std::cos(midAng) * n2.x, n2.y, std::sin(midAng) * n2.x});

                if (r0 < 1e-5f && r1 >= 1e-5f) {
                    const glm::vec3 pPole(0.0f, y0, 0.0f);
                    pushFlatTri(out, pPole, {0.5f * (u0 + u1), vCoord[i]},
                        ringPt(r1, y1, s + 1u), {u1, vCoord[i + 1u]},
                        ringPt(r1, y1, s),      {u0, vCoord[i + 1u]}, hint);
                } else if (r1 < 1e-5f && r0 >= 1e-5f) {
                    const glm::vec3 pPole(0.0f, y1, 0.0f);
                    pushFlatTri(out,
                        ringPt(r0, y0, s),      {u0, vCoord[i]},
                        ringPt(r0, y0, s + 1u), {u1, vCoord[i]},
                        pPole,                  {0.5f * (u0 + u1), vCoord[i + 1u]}, hint);
                } else if (r0 >= 1e-5f && r1 >= 1e-5f) {
                    pushFlatQuad(out,
                        ringPt(r0, y0, s),      {u0, vCoord[i]},
                        ringPt(r0, y0, s + 1u), {u1, vCoord[i]},
                        ringPt(r1, y1, s + 1u), {u1, vCoord[i + 1u]},
                        ringPt(r1, y1, s),      {u0, vCoord[i + 1u]}, hint);
                }
            }
        }

        // Optional smooth normal averaging across welded vertex positions for rounded turned hafts
        if (!flatShaded && !out.vertices.empty()) {
            MeshBuilder mb;
            mb.append(out).recomputeSmoothNormals().recomputeTangents();
            return mb.build();
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createLoftedRings(
        const std::vector<std::vector<glm::vec3>>& rings,
        bool closeCaps,
        bool flatShaded) {
        MeshData out;
        if (rings.size() < 2u || rings.front().size() < 3u) return out;
        const size_t nPts = rings.front().size();

        auto ringCenter = [](const std::vector<glm::vec3>& r) -> glm::vec3 {
            glm::vec3 c(0.0f);
            for (const auto& p : r) c += p;
            return c / static_cast<float>(r.size());
        };

        std::vector<glm::vec3> centers(rings.size());
        for (size_t k = 0u; k < rings.size(); ++k) centers[k] = ringCenter(rings[k]);

        for (size_t k = 0u; k + 1u < rings.size(); ++k) {
            if (rings[k].size() != nPts || rings[k + 1u].size() != nPts) continue;
            const float v0 = static_cast<float>(k) / static_cast<float>(rings.size() - 1u);
            const float v1 = static_cast<float>(k + 1u) / static_cast<float>(rings.size() - 1u);
            const glm::vec3 midC = 0.5f * (centers[k] + centers[k + 1u]);

            for (size_t s = 0u; s < nPts; ++s) {
                const size_t sn = (s + 1u) % nPts;
                const float u0 = static_cast<float>(s) / static_cast<float>(nPts);
                const float u1 = static_cast<float>(s + 1u) / static_cast<float>(nPts);
                const glm::vec3& a0 = rings[k][s];
                const glm::vec3& a1 = rings[k][sn];
                const glm::vec3& b0 = rings[k + 1u][s];
                const glm::vec3& b1 = rings[k + 1u][sn];

                const glm::vec3 qMid = 0.25f * (a0 + a1 + b0 + b1);
                const glm::vec3 hint = safeNormalize(qMid - midC, {0.0f, 0.0f, 1.0f});
                pushFlatQuad(out, a0, {u0, v0}, a1, {u1, v0}, b1, {u1, v1}, b0, {u0, v1}, hint);
            }
        }

        if (closeCaps) {
            const glm::vec3 startDir = safeNormalize(centers[0] - centers[1], {0.0f, -1.0f, 0.0f});
            const glm::vec3 endDir   = safeNormalize(centers.back() - centers[centers.size() - 2u], {0.0f, 1.0f, 0.0f});
            pushFlatConvexPolygon(out, rings.front(), startDir, 2.0f);
            pushFlatConvexPolygon(out, rings.back(),  endDir,   2.0f);
        }

        if (!flatShaded && !out.vertices.empty()) {
            MeshBuilder mb;
            mb.append(out).recomputeSmoothNormals().recomputeTangents();
            return mb.build();
        }
        computeMeshTangents(out.vertices, out.indices);
        return out;
    }

    MeshData createRoyalGreatsword(float scale) {
        MeshBuilder mb;
        const glm::vec4 colHilt(0.84f, 0.78f, 0.68f, 1.0f);
        const glm::vec4 colGuard(1.00f, 0.94f, 0.80f, 1.0f);
        const glm::vec4 colBlade(1.00f, 1.00f, 1.00f, 1.0f);

        // 1. Turned ribbed leather/metal grip + pommel neck + collar (grip centered at y = 0!)
        const std::vector<glm::vec2> gripProfile = {
            {0.000f, -0.225f},
            {0.032f, -0.195f},
            {0.044f, -0.165f},
            {0.030f, -0.135f},
            {0.017f, -0.118f},
            {0.022f, -0.095f},
            {0.018f, -0.065f},
            {0.023f, -0.032f},
            {0.019f,  0.000f},
            {0.024f,  0.035f},
            {0.020f,  0.068f},
            {0.028f,  0.095f},
            {0.042f,  0.115f},
            {0.000f,  0.125f}
        };
        mb.append(createLatheSurface(gripProfile, 10u, true), glm::mat4(1.0f), colHilt);

        // Faceted octagonal pommel gem inset at base
        mb.append(createOctahedron(0.046f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, -0.175f, 0.0f}) * glm::scale(glm::mat4(1.0f), {1.0f, 1.25f, 0.72f}),
            colBlade);

        // 2. Sculpted swept winged crossguard (arched double wings with upturned tips!)
        auto buildCrossguardWing = [&](float sideSign) {
            std::vector<std::vector<glm::vec3>> rings;
            constexpr int kSteps = 6;
            for (int i = 0; i <= kSteps; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(kSteps);
                const float x = sideSign * (0.015f + u * 0.195f);
                const float yArch = 0.118f + 0.048f * u * u + 0.016f * std::sin(u * PI);
                const float halfH = glm::mix(0.030f, 0.010f, u) * (1.0f + 0.28f * std::sin(u * PI));
                const float halfZ = glm::mix(0.034f, 0.009f, u);
                rings.push_back({
                    {x, yArch - halfH,  0.0f},
                    {x, yArch,          halfZ},
                    {x, yArch + halfH,  0.0f},
                    {x, yArch,         -halfZ}
                });
            }
            return createLoftedRings(rings, true, true);
        };
        mb.append(buildCrossguardWing(-1.0f), glm::mat4(1.0f), colGuard);
        mb.append(buildCrossguardWing( 1.0f), glm::mat4(1.0f), colGuard);

        // Central crossguard escutcheon jewel
        mb.append(createOctahedron(0.048f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.128f, 0.0f}) * glm::scale(glm::mat4(1.0f), {0.95f, 1.30f, 0.85f}),
            colBlade);

        // 3. Authentic lofted double-edged 6-facet fuller greatsword blade (ricasso -> fuller -> tapered spear tip!)
        auto makeBladeRing = [](float y, float halfW, float ridgeZ, float edgeW) -> std::vector<glm::vec3> {
            return {
                { halfW,  y,  0.0f},       // sharp right cutting edge
                { edgeW,  y,  ridgeZ},     // front-right bevel ridge
                {-edgeW,  y,  ridgeZ},     // front-left bevel ridge
                {-halfW,  y,  0.0f},       // sharp left cutting edge
                {-edgeW,  y, -ridgeZ},     // back-left bevel ridge
                { edgeW,  y, -ridgeZ}      // back-right bevel ridge
            };
        };
        std::vector<std::vector<glm::vec3>> bladeRings = {
            makeBladeRing(0.125f, 0.056f, 0.022f, 0.024f), // ricasso base
            makeBladeRing(0.240f, 0.068f, 0.024f, 0.026f), // flared waist
            makeBladeRing(0.460f, 0.058f, 0.021f, 0.020f), // mid fuller
            makeBladeRing(0.720f, 0.047f, 0.017f, 0.014f), // upper fuller
            makeBladeRing(0.920f, 0.032f, 0.012f, 0.008f), // taper start
            makeBladeRing(1.060f, 0.012f, 0.005f, 0.003f), // razor point approach
            makeBladeRing(1.135f, 0.0015f,0.0015f,0.0005f) // sharp sword tip
        };
        mb.append(createLoftedRings(bladeRings, true, true), glm::mat4(1.0f), colBlade);

        MeshData res = mb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

    MeshData createSolarWarhammer(float scale) {
        MeshBuilder mb;
        const glm::vec4 colHaft(0.78f, 0.72f, 0.66f, 1.0f);
        const glm::vec4 colHead(1.00f, 0.96f, 0.90f, 1.0f);
        const glm::vec4 colSpike(1.00f, 1.00f, 1.00f, 1.0f);

        // 1. Turned long war-maul haft with pommel spike, grip rings & flared head socket
        const std::vector<glm::vec2> haftProfile = {
            {0.000f, -0.320f},
            {0.036f, -0.255f},
            {0.024f, -0.215f},
            {0.021f, -0.090f},
            {0.028f, -0.075f},
            {0.022f, -0.060f},
            {0.022f,  0.065f},
            {0.030f,  0.085f},
            {0.023f,  0.105f},
            {0.024f,  0.540f},
            {0.038f,  0.585f},
            {0.048f,  0.640f},
            {0.048f,  0.800f},
            {0.036f,  0.840f},
            {0.024f,  0.900f},
            {0.000f,  1.050f}  // sharp crowned top war-spike!
        };
        mb.append(createLatheSurface(haftProfile, 8u, true), glm::mat4(1.0f), colHaft);

        // 2. Sculpted twin-faced octagonal forge-hammer head extending along -X and +X at y = 0.72
        auto buildHammerSide = [&](float sideSign) {
            auto octRing = [&](float x, float rY, float rZ) -> std::vector<glm::vec3> {
                std::vector<glm::vec3> pts(8u);
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const float a = (TWO_PI * (static_cast<float>(k) + 0.5f)) / 8.0f;
                    pts[k] = {x, 0.72f + std::sin(a) * rY, std::cos(a) * rZ};
                }
                return pts;
            };
            std::vector<std::vector<glm::vec3>> rings = {
                octRing(sideSign * 0.030f, 0.072f, 0.068f), // central socket collar
                octRing(sideSign * 0.085f, 0.062f, 0.058f), // waisted neck
                octRing(sideSign * 0.135f, 0.095f, 0.086f), // flared striking head rear bevel
                octRing(sideSign * 0.215f, 0.108f, 0.096f), // full forge face width
                octRing(sideSign * 0.245f, 0.088f, 0.078f), // chamfered anvil rim
                octRing(sideSign * 0.258f, 0.058f, 0.052f)  // raised embossed striking boss
            };
            return createLoftedRings(rings, true, true);
        };
        mb.append(buildHammerSide(-1.0f), glm::mat4(1.0f), colHead);
        mb.append(buildHammerSide( 1.0f), glm::mat4(1.0f), colHead);

        // Central faceted ember/gemstone collar ornament flanking front & back of the hammer head
        mb.append(createOctahedron(0.062f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.72f, 0.0f}) * glm::scale(glm::mat4(1.0f), {1.05f, 1.35f, 1.45f}),
            colSpike);

        // Four radial bevel ribs gripping the crown spike
        mb.appendRadialArray(
            createCrystalPrism(4u, 0.022f, 0.11f, 0.06f),
            4u, 0.032f, PI * 0.25f, {0.0f, 1.0f, 0.0f}, true);
        // Shift radial prongs? Wait - appendRadialArray places at y=0, so let's build a sub-builder and translate to y=0.81!
        MeshData built = mb.build();
        // Rebuild cleanly without the y=0 radial array (place crown collar properly at y=0.80)
        MeshBuilder finalMb;
        finalMb.append(createLatheSurface(haftProfile, 8u, true), glm::mat4(1.0f), colHaft);
        finalMb.append(buildHammerSide(-1.0f), glm::mat4(1.0f), colHead);
        finalMb.append(buildHammerSide( 1.0f), glm::mat4(1.0f), colHead);
        finalMb.append(createOctahedron(0.066f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.72f, 0.0f}) * glm::scale(glm::mat4(1.0f), {1.15f, 1.40f, 1.45f}),
            colSpike);
        finalMb.append(createPolygonalRing(8u, 0.032f, 0.068f, 0.042f, 0.010f),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.835f, 0.0f}), colHead);

        MeshData res = finalMb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

    MeshData createGlacialBattleAxe(float scale) {
        MeshBuilder mb;
        const glm::vec4 colShaft(0.84f, 0.90f, 0.96f, 1.0f);
        const glm::vec4 colBlade(1.00f, 1.00f, 1.00f, 1.0f);

        // 1. Turned royal pole-axe haft with crystal pommel & dual collar rings
        const std::vector<glm::vec2> haftProfile = {
            {0.000f, -0.340f},
            {0.034f, -0.275f},
            {0.022f, -0.230f},
            {0.021f,  0.075f},
            {0.030f,  0.095f},
            {0.022f,  0.115f},
            {0.023f,  0.560f},
            {0.036f,  0.605f},
            {0.042f,  0.760f},
            {0.034f,  0.835f},
            {0.024f,  0.900f},
            {0.000f,  1.100f} // sharp crystal spear finial!
        };
        mb.append(createLatheSurface(haftProfile, 8u, true), glm::mat4(1.0f), colShaft);

        // 2. Mirror-symmetric swept crescent double battle-axe blades (lofted from socket -> wide bearded crescent edge!)
        auto buildCrescentBlade = [&](float sideSign) {
            std::vector<std::vector<glm::vec3>> rings;
            constexpr int kSteps = 6;
            for (int i = 0; i <= kSteps; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(kSteps);
                const float x = sideSign * (0.028f + u * 0.275f);
                // Dramatic flaring crescent profile: narrow strong cheek at socket, sweeping wide top & bearded lower horn!
                const float yCenter = 0.720f - 0.025f * u;
                const float topH    = 0.068f + 0.145f * std::pow(u, 1.25f) + 0.035f * std::sin(u * PI);
                const float botH    = 0.068f + 0.185f * std::pow(u, 1.35f) + 0.040f * std::sin(u * PI);
                const float thickZ  = glm::mix(0.032f, 0.0025f, std::pow(u, 0.85f));
                const float midZ    = thickZ * 0.78f;

                rings.push_back({
                    {x, yCenter + topH,        0.0f},   // top horn tip
                    {x, yCenter + topH * 0.48f, midZ},  // front upper bevel
                    {x, yCenter,               thickZ}, // front spine
                    {x, yCenter - botH * 0.48f, midZ},  // front lower bevel
                    {x, yCenter - botH,        0.0f},   // bearded lower horn
                    {x, yCenter - botH * 0.48f,-midZ},  // back lower bevel
                    {x, yCenter,              -thickZ}, // back spine
                    {x, yCenter + topH * 0.48f,-midZ}   // back upper bevel
                });
            }
            return createLoftedRings(rings, true, true);
        };
        mb.append(buildCrescentBlade(-1.0f), glm::mat4(1.0f), colBlade);
        mb.append(buildCrescentBlade( 1.0f), glm::mat4(1.0f), colBlade);

        // Central sculpted frost-crystal medallion on the axe head
        mb.append(createStellatedOctahedron(0.056f, 0.9f),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.72f, 0.0f}) * glm::scale(glm::mat4(1.0f), {0.9f, 1.15f, 1.15f}),
            colBlade);

        MeshData res = mb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

    MeshData createAstralScepter(float scale) {
        MeshBuilder mb;
        const glm::vec4 colShaft(0.86f, 0.84f, 0.94f, 1.0f);
        const glm::vec4 colCrown(1.00f, 0.94f, 0.82f, 1.0f);
        const glm::vec4 colCore(1.00f, 1.00f, 1.00f, 1.0f);

        // 1. Fluted royal scepter shaft + flared lotus chalice base at y = 0.68
        const std::vector<glm::vec2> scepterProfile = {
            {0.000f, -0.320f},
            {0.032f, -0.260f},
            {0.019f, -0.210f},
            {0.020f,  0.075f},
            {0.029f,  0.095f},
            {0.021f,  0.115f},
            {0.022f,  0.540f},
            {0.036f,  0.585f},
            {0.028f,  0.625f},
            {0.064f,  0.680f},
            {0.048f,  0.710f},
            {0.000f,  0.725f}
        };
        mb.append(createLatheSurface(scepterProfile, 12u, true), glm::mat4(1.0f), colShaft);

        // 2. Four gracefully curved crown prongs arching around the floating Merkaba crystal core!
        for (int p = 0; p < 4; ++p) {
            const float ang = (TWO_PI * static_cast<float>(p)) / 4.0f;
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            const glm::vec3 rad(ca, 0.0f, sa);
            const glm::vec3 tan(-sa, 0.0f, ca);

            std::vector<std::vector<glm::vec3>> rings;
            constexpr int kSteps = 7;
            for (int i = 0; i <= kSteps; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(kSteps);
                const float rCurve = 0.045f + 0.115f * std::sin(u * PI * 0.92f) - 0.025f * u;
                const float yCurve = 0.675f + u * 0.340f;
                const float w = glm::mix(0.016f, 0.005f, u);
                const glm::vec3 c = rad * rCurve + glm::vec3(0.0f, yCurve, 0.0f);
                rings.push_back({
                    c + rad * w,
                    c + tan * w,
                    c - rad * w,
                    c - tan * w
                });
            }
            mb.append(createLoftedRings(rings, true, true), glm::mat4(1.0f), colCrown);
        }

        // 3. Beveled celestial astrolabe ring framing the Merkaba star core
        mb.append(createBeveledTorus(0.148f, 0.014f, 28u, 6u, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.86f, 0.0f})
            * glm::rotate(glm::mat4(1.0f), PI * 0.5f, {1.0f, 0.0f, 0.0f}),
            colCrown);

        // 4. Floating faceted Merkaba star-crystal core & crown spire finial!
        mb.append(createStellatedOctahedron(0.095f, 1.0f),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.86f, 0.0f}), colCore);
        mb.append(createCrystalPrism(6u, 0.020f, 0.09f, 0.08f),
            glm::translate(glm::mat4(1.0f), {0.0f, 1.045f, 0.0f}), colCore);

        MeshData res = mb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

    MeshData createRoyalKiteShield(float scale) {
        MeshBuilder mb;
        const glm::vec4 colBody(0.92f, 0.94f, 1.00f, 1.0f);
        const glm::vec4 colTrim(1.00f, 0.94f, 0.82f, 1.0f);

        // 1. Curved heraldic heater/kite shield body lofted across 7 height slices (faces +Z outward!)
        auto buildShieldSlab = [&](float wScale, float hScale, float zFrontBase, float zBackBase, float curveDepth) {
            // 7 horizontal cross-sections from pointed bottom tip (y=-0.34) to arched top brow (y=+0.26)
            struct Slice { float y; float halfW; };
            const std::array<Slice, 7> slices = {{
                {-0.350f, 0.012f},
                {-0.250f, 0.095f},
                {-0.120f, 0.168f},
                { 0.020f, 0.215f},
                { 0.145f, 0.228f},
                { 0.235f, 0.195f},
                { 0.275f, 0.045f}
            }};
            std::vector<std::vector<glm::vec3>> rings;
            rings.reserve(slices.size());
            for (const auto& sl : slices) {
                const float y  = sl.y * hScale;
                const float hw = sl.halfW * wScale;
                const float midX = hw * 0.52f;
                const float zEdgeF = zFrontBase;
                const float zMidF  = zFrontBase + curveDepth * 0.72f;
                const float zCtrF  = zFrontBase + curveDepth;
                const float zEdgeB = zBackBase;
                const float zCtrB  = zBackBase + curveDepth * 0.45f;
                rings.push_back({
                    {-hw,   y, zEdgeF},
                    {-midX, y, zMidF},
                    { 0.0f, y, zCtrF},
                    { midX, y, zMidF},
                    { hw,   y, zEdgeF},
                    { midX, y, zCtrB},
                    { 0.0f, y, zCtrB},
                    {-midX, y, zCtrB}
                });
            }
            return createLoftedRings(rings, true, true);
        };

        // Main outer beveled rim plate + raised inner heraldic face panel
        mb.append(buildShieldSlab(1.00f, 1.00f, 0.020f, -0.026f, 0.068f), glm::mat4(1.0f), colTrim);
        mb.append(buildShieldSlab(0.84f, 0.86f, 0.036f,  0.004f, 0.072f), glm::mat4(1.0f), colBody);

        // Embossed heraldic vertical & horizontal cross ribs on the front face
        mb.append(createBeveledBox({0.022f, 0.240f, 0.018f}, 0.006f, 1u),
            glm::translate(glm::mat4(1.0f), {0.0f, -0.025f, 0.106f}), colTrim);
        mb.append(createBeveledBox({0.145f, 0.022f, 0.018f}, 0.006f, 1u),
            glm::translate(glm::mat4(1.0f), {0.0f,  0.065f, 0.098f}), colTrim);

        // Faceted central diamond shield boss!
        mb.append(createOctahedron(0.068f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.065f, 0.122f}) * glm::scale(glm::mat4(1.0f), {0.95f, 1.25f, 0.58f}),
            colBody);

        MeshData res = mb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

    MeshData createRoyalOrb(float scale) {
        MeshBuilder mb;
        const glm::vec4 colMetal(1.00f, 0.94f, 0.80f, 1.0f);
        const glm::vec4 colCore(1.00f, 1.00f, 1.00f, 1.0f);

        // Faceted crystal orb core
        mb.append(createIcosahedron(0.115f, 1u, true), glm::mat4(1.0f), colCore);

        // Dual orthogonal beveled sovereign meridian bands
        mb.append(createBeveledTorus(0.132f, 0.014f, 28u, 6u, true), glm::mat4(1.0f), colMetal);
        mb.append(createBeveledTorus(0.132f, 0.014f, 28u, 6u, true),
            glm::rotate(glm::mat4(1.0f), PI * 0.5f, {1.0f, 0.0f, 0.0f}), colMetal);
        mb.append(createBeveledTorus(0.156f, 0.010f, 28u, 6u, true),
            glm::rotate(glm::mat4(1.0f), 0.65f, {0.7f, 0.0f, 0.7f}), colMetal);

        // Sculpted royal cross finial crowning the orb (Globus Cruciger!)
        mb.append(createBeveledBox({0.014f, 0.075f, 0.014f}, 0.004f, 1u),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.200f, 0.0f}), colMetal);
        mb.append(createBeveledBox({0.056f, 0.014f, 0.014f}, 0.004f, 1u),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.215f, 0.0f}), colMetal);
        mb.append(createOctahedron(0.024f, true),
            glm::translate(glm::mat4(1.0f), {0.0f, 0.145f, 0.0f}), colCore);

        MeshData res = mb.build();
        if (std::abs(scale - 1.0f) > 1e-4f) {
            for (auto& v : res.vertices) v.position *= scale;
        }
        return res;
    }

} // namespace Lynn::Shape::Procedural
