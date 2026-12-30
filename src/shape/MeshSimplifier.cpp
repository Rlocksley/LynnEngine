#include "MeshSimplifier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace Lynn::Shape {

    namespace {

        // Symmetric 4x4 double-precision quadric error matrix (10 unique upper-triangular entries)
        struct SymMat {
            double m[10]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

            // Layout:
            // [ 0  1  2  3 ]
            // [ 1  4  5  6 ]
            // [ 2  5  7  8 ]
            // [ 3  6  8  9 ]
            static SymMat fromPlane(double a, double b, double c, double d, double weight = 1.0) {
                SymMat q{};
                q.m[0] = a * a * weight; q.m[1] = a * b * weight; q.m[2] = a * c * weight; q.m[3] = a * d * weight;
                q.m[4] = b * b * weight; q.m[5] = b * c * weight; q.m[6] = b * d * weight;
                q.m[7] = c * c * weight; q.m[8] = c * d * weight;
                q.m[9] = d * d * weight;
                return q;
            }

            SymMat& operator+=(const SymMat& o) {
                for (int i = 0; i < 10; ++i) m[i] += o.m[i];
                return *this;
            }

            SymMat operator+(const SymMat& o) const {
                SymMat r = *this;
                r += o;
                return r;
            }

            double eval(double x, double y, double z) const {
                const double e =
                    m[0] * x * x + 2.0 * m[1] * x * y + 2.0 * m[2] * x * z + 2.0 * m[3] * x +
                    m[4] * y * y + 2.0 * m[5] * y * z + 2.0 * m[6] * y +
                    m[7] * z * z + 2.0 * m[8] * z +
                    m[9];
                return std::max(0.0, e);
            }

            double det3(int a11, int a12, int a13,
                        int a21, int a22, int a23,
                        int a31, int a32, int a33) const {
                return m[a11] * (m[a22] * m[a33] - m[a23] * m[a32])
                     - m[a12] * (m[a21] * m[a33] - m[a23] * m[a31])
                     + m[a13] * (m[a21] * m[a32] - m[a22] * m[a31]);
            }

            bool solveOptimal(double& ox, double& oy, double& oz) const {
                const double d = det3(0, 1, 2, 1, 4, 5, 2, 5, 7);
                if (std::abs(d) < 1e-10) return false;
                const double invD = -1.0 / d;
                ox = det3(1, 2, 3, 4, 5, 6, 5, 7, 8) * invD;
                oy = -det3(0, 2, 3, 1, 5, 6, 2, 7, 8) * invD;
                oz = det3(0, 1, 3, 1, 4, 6, 2, 5, 8) * invD;
                return std::isfinite(ox) && std::isfinite(oy) && std::isfinite(oz);
            }
        };

        struct PosKey {
            int64_t x, y, z;
            bool operator==(const PosKey& o) const { return x == o.x && y == o.y && z == o.z; }
        };
        struct PosKeyHash {
            size_t operator()(const PosKey& k) const {
                size_t h = static_cast<size_t>(k.x) * 73856093ull;
                h ^= static_cast<size_t>(k.y) * 19349663ull;
                h ^= static_cast<size_t>(k.z) * 83492791ull;
                return h;
            }
        };

        struct EdgeKey {
            uint32_t a, b;
            EdgeKey(uint32_t u, uint32_t v) : a(std::min(u, v)), b(std::max(u, v)) {}
            bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
        };
        struct EdgeKeyHash {
            size_t operator()(const EdgeKey& k) const {
                return (static_cast<size_t>(k.a) << 32) | static_cast<size_t>(k.b);
            }
        };

        struct OutputVertKey {
            int64_t px, py, pz;
            int32_t nx, ny, nz;
            int32_t u, v;
            bool operator==(const OutputVertKey& o) const {
                return px == o.px && py == o.py && pz == o.pz
                    && nx == o.nx && ny == o.ny && nz == o.nz
                    && u == o.u && v == o.v;
            }
        };
        struct OutputVertKeyHash {
            size_t operator()(const OutputVertKey& k) const {
                size_t h = static_cast<size_t>(k.px) * 73856093ull;
                h ^= static_cast<size_t>(k.py) * 19349663ull;
                h ^= static_cast<size_t>(k.pz) * 83492791ull;
                h ^= static_cast<size_t>(k.nx) * 2654435761ull;
                h ^= static_cast<size_t>(k.ny) * 1597334677ull;
                h ^= static_cast<size_t>(k.nz) * 3812015801ull;
                h ^= static_cast<size_t>(k.u)  * 2246822519ull;
                h ^= static_cast<size_t>(k.v)  * 3266489917ull;
                return h;
            }
        };

        struct TopoVert {
            glm::dvec3 pos{0.0};
            SymMat     q{};
            uint32_t   version{0u};
            bool       alive{true};
            bool       isSeam{false};
            bool       isBoundary{false};
            std::vector<uint32_t> tris;
        };

        struct SimpTri {
            uint32_t  v[3]{0u, 0u, 0u};
            glm::vec3 n[3]{};
            glm::vec2 uv[3]{};
            glm::vec4 col[3]{};
            glm::dvec3 geoNormal{0.0, 1.0, 0.0};
            bool      deleted{false};
        };

        struct CollapseCandidate {
            double     cost{0.0};
            uint32_t   v0{0u};
            uint32_t   v1{0u};
            uint32_t   ver0{0u};
            uint32_t   ver1{0u};
            glm::dvec3 targetPos{0.0};
            float      interpT{0.5f};

            bool operator>(const CollapseCandidate& o) const { return cost > o.cost; }
        };

        inline glm::vec3 safeNorm3(const glm::vec3& v, const glm::vec3& fb = {0.0f, 1.0f, 0.0f}) {
            const float l2 = glm::dot(v, v);
            if (!(l2 > 1e-12f) || !std::isfinite(l2)) return fb;
            return v * (1.0f / std::sqrt(l2));
        }

        inline glm::vec4 fallbackTan4(const glm::vec3& n) {
            const glm::vec3 up = (std::abs(n.y) < 0.99f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            return glm::vec4(safeNorm3(glm::cross(up, n), {1.0f, 0.0f, 0.0f}), 1.0f);
        }

    } // anonymous namespace

    void recomputeMeshTangents(std::vector<Vertex::Mesh>& vertices, const std::vector<uint32_t>& indices) {
        std::vector<glm::vec3> tan1(vertices.size(), glm::vec3(0.0f));
        std::vector<glm::vec3> tan2(vertices.size(), glm::vec3(0.0f));

        const size_t triCount = indices.size() / 3u;
        for (size_t t = 0; t < triCount; ++t) {
            const uint32_t i0 = indices[t * 3u + 0u];
            const uint32_t i1 = indices[t * 3u + 1u];
            const uint32_t i2 = indices[t * 3u + 2u];
            if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) continue;

            const glm::vec3& p0 = vertices[i0].position;
            const glm::vec3& p1 = vertices[i1].position;
            const glm::vec3& p2 = vertices[i2].position;
            const glm::vec2& w0 = vertices[i0].texCoord;
            const glm::vec2& w1 = vertices[i1].texCoord;
            const glm::vec2& w2 = vertices[i2].texCoord;

            const glm::vec3 e1 = p1 - p0;
            const glm::vec3 e2 = p2 - p0;
            const glm::vec2 d1 = w1 - w0;
            const glm::vec2 d2 = w2 - w0;
            const float det = d1.x * d2.y - d2.x * d1.y;
            if (std::abs(det) < 1e-8f) continue;

            const float invD = 1.0f / det;
            const glm::vec3 sdir = (e1 * d2.y - e2 * d1.y) * invD;
            const glm::vec3 tdir = (e2 * d1.x - e1 * d2.x) * invD;
            tan1[i0] += sdir; tan1[i1] += sdir; tan1[i2] += sdir;
            tan2[i0] += tdir; tan2[i1] += tdir; tan2[i2] += tdir;
        }

        for (size_t i = 0; i < vertices.size(); ++i) {
            const glm::vec3 n = safeNorm3(vertices[i].normal);
            vertices[i].normal = n;
            const glm::vec3& t1 = tan1[i];
            const glm::vec3 ortho = t1 - n * glm::dot(n, t1);
            if (glm::dot(ortho, ortho) > 1e-10f) {
                const glm::vec3 T = glm::normalize(ortho);
                const float w = (glm::dot(glm::cross(n, T), tan2[i]) < 0.0f) ? -1.0f : 1.0f;
                vertices[i].tangent = glm::vec4(T, w);
            } else {
                vertices[i].tangent = fallbackTan4(n);
            }
        }
    }

    MeshData simplifyMesh(const MeshData& src, const SimplifyParams& params) {
        const uint32_t srcTriCount = static_cast<uint32_t>(src.indices.size() / 3u);
        if (src.vertices.empty() || srcTriCount == 0u) return src;

        const uint32_t targetTris = std::max(
            params.minTriangles,
            static_cast<uint32_t>(std::round(static_cast<float>(srcTriCount) * std::clamp(params.targetTriangleRatio, 0.02f, 1.0f))));
        if (targetTris >= srcTriCount) return src;

        // 1. Compute bounding sphere for scale-invariant weld epsilon & geometric error bound
        glm::vec3 minP = src.vertices.front().position;
        glm::vec3 maxP = minP;
        for (const auto& v : src.vertices) {
            minP = glm::min(minP, v.position);
            maxP = glm::max(maxP, v.position);
        }
        const glm::vec3 center = 0.5f * (minP + maxP);
        double maxR = 1e-4;
        for (const auto& v : src.vertices) {
            maxR = std::max(maxR, static_cast<double>(glm::distance(v.position, center)));
        }
        const double invWeldEps = 1.0 / std::max(maxR * 1e-5, 1e-7);
        const double maxErrorSq = static_cast<double>(params.maxGeometricError) * maxR
                                * static_cast<double>(params.maxGeometricError) * maxR;

        // 2. Weld coincident positions into topological vertices & detect UV/normal seam vertices
        std::vector<TopoVert> verts;
        verts.reserve(src.vertices.size());
        std::vector<uint32_t> rawToTopo(src.vertices.size(), 0u);
        std::vector<uint32_t> firstRawForTopo;
        std::unordered_map<PosKey, uint32_t, PosKeyHash> posMap;
        posMap.reserve(src.vertices.size());

        for (uint32_t i = 0u; i < static_cast<uint32_t>(src.vertices.size()); ++i) {
            const glm::vec3& p = src.vertices[i].position;
            const PosKey key{
                static_cast<int64_t>(std::llround(static_cast<double>(p.x) * invWeldEps)),
                static_cast<int64_t>(std::llround(static_cast<double>(p.y) * invWeldEps)),
                static_cast<int64_t>(std::llround(static_cast<double>(p.z) * invWeldEps))
            };
            auto it = posMap.find(key);
            if (it == posMap.end()) {
                const uint32_t tid = static_cast<uint32_t>(verts.size());
                TopoVert tv{};
                tv.pos = glm::dvec3(p.x, p.y, p.z);
                verts.push_back(std::move(tv));
                firstRawForTopo.push_back(i);
                posMap.emplace(key, tid);
                rawToTopo[i] = tid;
            } else {
                const uint32_t tid = it->second;
                rawToTopo[i] = tid;
                const auto& ref = src.vertices[firstRawForTopo[tid]];
                const auto& cur = src.vertices[i];
                if (glm::distance(ref.texCoord, cur.texCoord) > 1e-3f ||
                    glm::dot(ref.normal, cur.normal) < 0.92f) {
                    verts[tid].isSeam = true;
                }
            }
        }

        // 3. Build topological triangle list + initial fundamental quadrics
        std::vector<SimpTri> tris;
        tris.reserve(srcTriCount);
        std::unordered_map<EdgeKey, uint32_t, EdgeKeyHash> edgeUseCount;
        edgeUseCount.reserve(srcTriCount * 2u);

        for (uint32_t t = 0u; t < srcTriCount; ++t) {
            const uint32_t r0 = src.indices[t * 3u + 0u];
            const uint32_t r1 = src.indices[t * 3u + 1u];
            const uint32_t r2 = src.indices[t * 3u + 2u];
            if (r0 >= src.vertices.size() || r1 >= src.vertices.size() || r2 >= src.vertices.size()) continue;

            const uint32_t v0 = rawToTopo[r0];
            const uint32_t v1 = rawToTopo[r1];
            const uint32_t v2 = rawToTopo[r2];
            if (v0 == v1 || v1 == v2 || v2 == v0) continue;

            const glm::dvec3 e1 = verts[v1].pos - verts[v0].pos;
            const glm::dvec3 e2 = verts[v2].pos - verts[v0].pos;
            const glm::dvec3 cr = glm::cross(e1, e2);
            const double crLen  = glm::length(cr);
            if (!(crLen > 1e-12)) continue;

            const glm::dvec3 n = cr / crLen;
            const double d     = -glm::dot(n, verts[v0].pos);
            const double areaW = 0.5 * crLen; // area-weighted plane quadric

            const SymMat qPlane = SymMat::fromPlane(n.x, n.y, n.z, d, std::max(areaW, 1e-8));
            verts[v0].q += qPlane;
            verts[v1].q += qPlane;
            verts[v2].q += qPlane;

            SimpTri st{};
            st.v[0] = v0; st.v[1] = v1; st.v[2] = v2;
            st.n[0] = src.vertices[r0].normal;   st.n[1] = src.vertices[r1].normal;   st.n[2] = src.vertices[r2].normal;
            st.uv[0] = src.vertices[r0].texCoord; st.uv[1] = src.vertices[r1].texCoord; st.uv[2] = src.vertices[r2].texCoord;
            st.col[0] = src.vertices[r0].color;   st.col[1] = src.vertices[r1].color;   st.col[2] = src.vertices[r2].color;
            st.geoNormal = n;

            const uint32_t triIdx = static_cast<uint32_t>(tris.size());
            tris.push_back(st);
            verts[v0].tris.push_back(triIdx);
            verts[v1].tris.push_back(triIdx);
            verts[v2].tris.push_back(triIdx);

            ++edgeUseCount[EdgeKey(v0, v1)];
            ++edgeUseCount[EdgeKey(v1, v2)];
            ++edgeUseCount[EdgeKey(v2, v0)];
        }

        // 4. Add perpendicular boundary & UV/hard-edge seam penalty planes so open edges & seams stay sharp!
        for (const auto& st : tris) {
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = st.v[e];
                const uint32_t b = st.v[(e + 1) % 3];
                const EdgeKey ek(a, b);
                const bool isBound = (edgeUseCount[ek] == 1u);
                const bool isSeamE = (verts[a].isSeam && verts[b].isSeam);
                if (!isBound && !isSeamE) continue;

                const glm::dvec3 edgeVec = verts[b].pos - verts[a].pos;
                const double eLen = glm::length(edgeVec);
                if (!(eLen > 1e-10)) continue;
                const glm::dvec3 perp = glm::cross(edgeVec / eLen, st.geoNormal);
                const double pLen = glm::length(perp);
                if (!(pLen > 1e-10)) continue;
                const glm::dvec3 pn = perp / pLen;
                const double pd = -glm::dot(pn, verts[a].pos);

                const double w = (isBound ? static_cast<double>(params.boundaryWeight)
                                          : static_cast<double>(params.uvSeamWeight)) * eLen * eLen;
                const SymMat qPen = SymMat::fromPlane(pn.x, pn.y, pn.z, pd, w);
                verts[a].q += qPen;
                verts[b].q += qPen;
                if (isBound) {
                    verts[a].isBoundary = true;
                    verts[b].isBoundary = true;
                }
            }
        }

        // Helper: evaluate collapse candidate for edge (a, b)
        auto evalEdge = [&](uint32_t a, uint32_t b) -> CollapseCandidate {
            CollapseCandidate c{};
            c.v0 = a; c.v1 = b;
            c.ver0 = verts[a].version;
            c.ver1 = verts[b].version;

            const SymMat qSum = verts[a].q + verts[b].q;
            const glm::dvec3& p0 = verts[a].pos;
            const glm::dvec3& p1 = verts[b].pos;
            const glm::dvec3  pm = 0.5 * (p0 + p1);

            double ox = 0.0, oy = 0.0, oz = 0.0;
            bool solved = false;
            if (!verts[a].isBoundary && !verts[b].isBoundary) {
                solved = qSum.solveOptimal(ox, oy, oz);
                // Reject wild extrapolations far outside the edge bounding box
                if (solved) {
                    const double eLen = std::max(glm::length(p1 - p0), 1e-6);
                    if (glm::length(glm::dvec3(ox, oy, oz) - pm) > eLen * 1.5) {
                        solved = false;
                    }
                }
            }

            if (solved) {
                c.targetPos = {ox, oy, oz};
                c.cost = qSum.eval(ox, oy, oz);
                const glm::dvec3 e = p1 - p0;
                const double e2 = glm::dot(e, e);
                c.interpT = (e2 > 1e-12)
                    ? static_cast<float>(std::clamp(glm::dot(c.targetPos - p0, e) / e2, 0.0, 1.0))
                    : 0.5f;
            } else {
                const double c0 = qSum.eval(p0.x, p0.y, p0.z);
                const double c1 = qSum.eval(p1.x, p1.y, p1.z);
                const double cm = qSum.eval(pm.x, pm.y, pm.z);
                if (c0 <= c1 && c0 <= cm) {
                    c.targetPos = p0; c.cost = c0; c.interpT = 0.0f;
                } else if (c1 <= cm) {
                    c.targetPos = p1; c.cost = c1; c.interpT = 1.0f;
                } else {
                    c.targetPos = pm; c.cost = cm; c.interpT = 0.5f;
                }
            }
            return c;
        };

        // 5. Seed min-heap with all unique edges
        std::priority_queue<CollapseCandidate, std::vector<CollapseCandidate>, std::greater<CollapseCandidate>> heap;
        for (const auto& kv : edgeUseCount) {
            heap.push(evalEdge(kv.first.a, kv.first.b));
        }

        // Helper: check if moving v0/v1 -> targetPos flips any surviving adjacent triangle normal
        auto causesNormalFlip = [&](uint32_t vKeep, uint32_t vDrop, const glm::dvec3& targetPos) -> bool {
            auto checkList = [&](uint32_t vid) -> bool {
                for (uint32_t ti : verts[vid].tris) {
                    const SimpTri& tr = tris[ti];
                    if (tr.deleted) continue;
                    // Triangle containing BOTH endpoints will collapse & be deleted — skip it
                    const bool hasK = (tr.v[0] == vKeep || tr.v[1] == vKeep || tr.v[2] == vKeep);
                    const bool hasD = (tr.v[0] == vDrop || tr.v[1] == vDrop || tr.v[2] == vDrop);
                    if (hasK && hasD) continue;

                    glm::dvec3 p[3];
                    for (int k = 0; k < 3; ++k) {
                        p[k] = (tr.v[k] == vKeep || tr.v[k] == vDrop) ? targetPos : verts[tr.v[k]].pos;
                    }
                    const glm::dvec3 cr = glm::cross(p[1] - p[0], p[2] - p[0]);
                    const double crLen2 = glm::dot(cr, cr);
                    if (!(crLen2 > 1e-18)) return true;
                    const glm::dvec3 newN = cr / std::sqrt(crLen2);
                    if (glm::dot(newN, tr.geoNormal) < 0.25) return true;
                }
                return false;
            };
            return checkList(vKeep) || checkList(vDrop);
        };

        // 6. Iterative QEM edge-collapse loop
        uint32_t liveTris = static_cast<uint32_t>(tris.size());
        std::vector<uint32_t> neighborBuf;
        neighborBuf.reserve(32u);

        while (liveTris > targetTris && !heap.empty()) {
            const CollapseCandidate cand = heap.top();
            heap.pop();

            if (!verts[cand.v0].alive || !verts[cand.v1].alive) continue;
            if (verts[cand.v0].version != cand.ver0 || verts[cand.v1].version != cand.ver1) continue;
            if (cand.v0 == cand.v1) continue;
            if (cand.cost > maxErrorSq && liveTris <= srcTriCount / 2u) break;
            if (causesNormalFlip(cand.v0, cand.v1, cand.targetPos)) continue;

            // Gather interpolated attributes from one of the collapsed edge's triangles (if continuous)
            glm::vec3 avgN0(0.0f), avgN1(0.0f);
            glm::vec2 refUv0(0.0f), refUv1(0.0f);
            glm::vec4 refCol0(1.0f), refCol1(1.0f);
            bool foundShared = false;
            for (uint32_t ti : verts[cand.v0].tris) {
                const SimpTri& tr = tris[ti];
                if (tr.deleted) continue;
                int idx0 = -1, idx1 = -1;
                for (int k = 0; k < 3; ++k) {
                    if (tr.v[k] == cand.v0) idx0 = k;
                    if (tr.v[k] == cand.v1) idx1 = k;
                }
                if (idx0 >= 0 && idx1 >= 0) {
                    avgN0 = tr.n[idx0];   avgN1 = tr.n[idx1];
                    refUv0 = tr.uv[idx0]; refUv1 = tr.uv[idx1];
                    refCol0 = tr.col[idx0]; refCol1 = tr.col[idx1];
                    foundShared = true;
                    break;
                }
            }

            // Commit collapse: merge v1 into v0
            const uint32_t vKeep = cand.v0;
            const uint32_t vDrop = cand.v1;
            verts[vKeep].pos        = cand.targetPos;
            verts[vKeep].q         += verts[vDrop].q;
            verts[vKeep].isSeam     = verts[vKeep].isSeam || verts[vDrop].isSeam;
            verts[vKeep].isBoundary = verts[vKeep].isBoundary || verts[vDrop].isBoundary;
            verts[vKeep].version   += 1u;
            verts[vDrop].alive      = false;

            const float t = cand.interpT;

            // Update triangles previously attached to vKeep & vDrop
            auto processTriList = [&](const std::vector<uint32_t>& tlist, bool fromDrop) {
                for (uint32_t ti : tlist) {
                    SimpTri& tr = tris[ti];
                    if (tr.deleted) continue;

                    int kKeep = -1, kDrop = -1;
                    for (int k = 0; k < 3; ++k) {
                        if (tr.v[k] == vKeep) kKeep = k;
                        if (tr.v[k] == vDrop) kDrop = k;
                    }
                    if (kKeep >= 0 && kDrop >= 0) {
                        tr.deleted = true;
                        if (liveTris > 0u) --liveTris;
                        continue;
                    }

                    if (fromDrop && kDrop >= 0) {
                        tr.v[kDrop] = vKeep;
                        if (foundShared && glm::dot(tr.n[kDrop], avgN1) > 0.85f &&
                            glm::distance(tr.uv[kDrop], refUv1) < 0.05f) {
                            tr.n[kDrop]   = safeNorm3(glm::mix(avgN0, tr.n[kDrop], t));
                            tr.uv[kDrop]  = glm::mix(refUv0, tr.uv[kDrop], t);
                            tr.col[kDrop] = glm::mix(refCol0, tr.col[kDrop], t);
                        }
                        verts[vKeep].tris.push_back(ti);
                    } else if (!fromDrop && kKeep >= 0) {
                        if (foundShared && glm::dot(tr.n[kKeep], avgN0) > 0.85f &&
                            glm::distance(tr.uv[kKeep], refUv0) < 0.05f) {
                            tr.n[kKeep]   = safeNorm3(glm::mix(tr.n[kKeep], avgN1, t));
                            tr.uv[kKeep]  = glm::mix(tr.uv[kKeep], refUv1, t);
                            tr.col[kKeep] = glm::mix(tr.col[kKeep], refCol1, t);
                        }
                    }

                    // Recompute geometric normal for surviving triangle
                    const glm::dvec3 cr = glm::cross(
                        verts[tr.v[1]].pos - verts[tr.v[0]].pos,
                        verts[tr.v[2]].pos - verts[tr.v[0]].pos);
                    const double l2 = glm::dot(cr, cr);
                    if (l2 > 1e-18) {
                        tr.geoNormal = cr / std::sqrt(l2);
                    } else {
                        tr.deleted = true;
                        if (liveTris > 0u) --liveTris;
                    }
                }
            };

            processTriList(verts[vKeep].tris, false);
            processTriList(verts[vDrop].tris, true);
            verts[vDrop].tris.clear();

            // Compact dead triangle references on vKeep and re-enqueue incident edges
            std::erase_if(verts[vKeep].tris, [&](uint32_t ti) { return tris[ti].deleted; });
            neighborBuf.clear();
            for (uint32_t ti : verts[vKeep].tris) {
                const SimpTri& tr = tris[ti];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t nb = tr.v[k];
                    if (nb != vKeep && verts[nb].alive) {
                        if (std::find(neighborBuf.begin(), neighborBuf.end(), nb) == neighborBuf.end()) {
                            neighborBuf.push_back(nb);
                        }
                    }
                }
            }
            for (uint32_t nb : neighborBuf) {
                heap.push(evalEdge(vKeep, nb));
            }
        }

        // 7. Re-emit compact deduplicated Lynn::Vertex::Mesh buffers
        MeshData out{};
        out.vertices.reserve(liveTris * 2u);
        out.indices.reserve(liveTris * 3u);

        std::unordered_map<OutputVertKey, uint32_t, OutputVertKeyHash> outMap;
        outMap.reserve(liveTris * 2u);

        for (const auto& tr : tris) {
            if (tr.deleted) continue;
            if (tr.v[0] == tr.v[1] || tr.v[1] == tr.v[2] || tr.v[2] == tr.v[0]) continue;

            uint32_t triIdx[3]{};
            for (int k = 0; k < 3; ++k) {
                const glm::dvec3& dp = verts[tr.v[k]].pos;
                const glm::vec3 p(static_cast<float>(dp.x), static_cast<float>(dp.y), static_cast<float>(dp.z));
                const glm::vec3 n = safeNorm3(tr.n[k], glm::vec3(tr.geoNormal));
                const glm::vec2 uv = tr.uv[k];

                const OutputVertKey ok{
                    static_cast<int64_t>(std::llround(dp.x * invWeldEps)),
                    static_cast<int64_t>(std::llround(dp.y * invWeldEps)),
                    static_cast<int64_t>(std::llround(dp.z * invWeldEps)),
                    static_cast<int32_t>(std::lround(n.x * 1024.0f)),
                    static_cast<int32_t>(std::lround(n.y * 1024.0f)),
                    static_cast<int32_t>(std::lround(n.z * 1024.0f)),
                    static_cast<int32_t>(std::lround(uv.x * 4096.0f)),
                    static_cast<int32_t>(std::lround(uv.y * 4096.0f))
                };
                auto it = outMap.find(ok);
                if (it == outMap.end()) {
                    const uint32_t id = static_cast<uint32_t>(out.vertices.size());
                    Vertex::Mesh vm{};
                    vm.position = p;
                    vm.normal   = n;
                    vm.tangent  = fallbackTan4(n);
                    vm.color    = tr.col[k];
                    vm.texCoord = uv;
                    out.vertices.push_back(vm);
                    outMap.emplace(ok, id);
                    triIdx[k] = id;
                } else {
                    triIdx[k] = it->second;
                }
            }
            if (triIdx[0] != triIdx[1] && triIdx[1] != triIdx[2] && triIdx[2] != triIdx[0]) {
                out.indices.push_back(triIdx[0]);
                out.indices.push_back(triIdx[1]);
                out.indices.push_back(triIdx[2]);
            }
        }

        if (out.vertices.empty() || out.indices.empty()) {
            return src;
        }
        if (params.recomputeTangents) {
            recomputeMeshTangents(out.vertices, out.indices);
        }
        return out;
    }

    MeshLodChain generateLodChain(const MeshData& lod0, const LodChainConfig& cfg) {
        MeshLodChain chain{};
        chain.screenThresholds = cfg.screenThresholds;
        chain.levels.push_back(lod0);

        const uint32_t maxLods = std::clamp(cfg.maxLods, 1u, 4u);
        const uint32_t baseTris = static_cast<uint32_t>(lod0.indices.size() / 3u);
        if (maxLods <= 1u || baseTris < 48u) {
            return chain;
        }

        uint32_t prevTris = baseTris;
        for (uint32_t lvl = 1u; lvl < maxLods; ++lvl) {
            const float ratio = cfg.triangleRatios[lvl - 1u];
            const uint32_t desired = std::max(cfg.minTriangles, static_cast<uint32_t>(std::round(baseTris * ratio)));
            if (desired >= prevTris) break;

            SimplifyParams sp{};
            sp.targetTriangleRatio = ratio;
            sp.minTriangles        = cfg.minTriangles;
            sp.maxGeometricError   = cfg.maxGeometricError * static_cast<float>(lvl);

            MeshData simplified = simplifyMesh(lod0, sp);
            const uint32_t gotTris = static_cast<uint32_t>(simplified.indices.size() / 3u);
            if (gotTris == 0u || gotTris >= static_cast<uint32_t>(prevTris * 0.90f)) {
                break; // No meaningful further reduction possible
            }
            chain.levels.push_back(std::move(simplified));
            prevTris = gotTris;
        }
        return chain;
    }

} // namespace Lynn::Shape
