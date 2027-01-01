#include "ClusterDagBuilder.hpp"

#include <meshoptimizer.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace Lynn::Shape {

    namespace {

        constexpr float kRootParentError = 1e30f;

        struct WorkCluster {
            std::vector<uint32_t> triIndices; // global indices into source vertex buffer (3 * triCount)
            glm::vec4 ownGroupSphere{0.0f};
            glm::vec4 parentGroupSphere{0.0f};
            float     ownGroupError{0.0f};
            float     parentGroupError{kRootParentError};
            uint32_t  lodLevel{0u};
        };

        template<typename VertexT>
        glm::vec4 computeBoundsSphere(
            const std::vector<uint32_t>& triIndices,
            const std::vector<VertexT>& vertices) {
            if (triIndices.empty()) return glm::vec4(0.0f);
            // Compute tight sphere using meshopt_computeClusterBounds if <= 256 unique verts, else AABB + Ritter refine
            std::vector<uint32_t> uniq;
            uniq.reserve(triIndices.size());
            for (uint32_t idx : triIndices) uniq.push_back(idx);
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

            if (uniq.size() <= 256u && (triIndices.size() / 3u) <= 512u) {
                const meshopt_Bounds b = meshopt_computeClusterBounds(
                    triIndices.data(), triIndices.size(),
                    &vertices[0].position.x, vertices.size(), sizeof(VertexT));
                return glm::vec4(b.center[0], b.center[1], b.center[2], std::max(b.radius, 1e-4f));
            }

            std::vector<glm::vec3> pts;
            pts.reserve(uniq.size());
            for (uint32_t idx : uniq) pts.push_back(vertices[idx].position);
            const meshopt_Bounds sb = meshopt_computeSphereBounds(
                &pts[0].x, pts.size(), sizeof(glm::vec3), nullptr, 0u);
            return glm::vec4(sb.center[0], sb.center[1], sb.center[2], std::max(sb.radius, 1e-4f));
        }

        glm::vec4 mergeBoundingSpheres(const std::vector<glm::vec4>& spheres) {
            if (spheres.empty()) return glm::vec4(0.0f);
            if (spheres.size() == 1u) return spheres[0];
            std::vector<float> centers(spheres.size() * 3u);
            std::vector<float> radii(spheres.size());
            for (size_t i = 0; i < spheres.size(); ++i) {
                centers[i * 3u + 0u] = spheres[i].x;
                centers[i * 3u + 1u] = spheres[i].y;
                centers[i * 3u + 2u] = spheres[i].z;
                radii[i]             = spheres[i].w;
            }
            const meshopt_Bounds b = meshopt_computeSphereBounds(
                centers.data(), spheres.size(), 3u * sizeof(float),
                radii.data(), sizeof(float));
            return glm::vec4(b.center[0], b.center[1], b.center[2], std::max(b.radius, 1e-4f));
        }

        template<typename VertexT>
        std::vector<WorkCluster> splitIntoSpatialClusters(
            const std::vector<uint32_t>& indices,
            const std::vector<VertexT>& vertices,
            uint32_t maxVerts,
            uint32_t minTris,
            uint32_t maxTris,
            float fillWeight,
            uint32_t lodLevel) {
            std::vector<WorkCluster> out;
            if (indices.size() < 3u) return out;

            const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);
            const uint32_t effMinTris = std::min(minTris, std::max(1u, std::min(maxTris, triCount)));

            const size_t maxMeshlets = meshopt_buildMeshletsBound(indices.size(), maxVerts, effMinTris);
            std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
            std::vector<unsigned int>    meshletVerts(indices.size());
            std::vector<unsigned char>   meshletTris(indices.size());

            const size_t meshletCount = meshopt_buildMeshletsSpatial(
                meshlets.data(),
                meshletVerts.data(),
                meshletTris.data(),
                indices.data(),
                indices.size(),
                &vertices[0].position.x,
                vertices.size(),
                sizeof(VertexT),
                maxVerts,
                effMinTris,
                maxTris,
                fillWeight);

            out.reserve(meshletCount);
            for (size_t m = 0; m < meshletCount; ++m) {
                const meshopt_Meshlet& ml = meshlets[m];
                if (ml.triangle_count == 0u) continue;

                meshopt_optimizeMeshletLevel(
                    meshletVerts.data() + ml.vertex_offset,
                    ml.vertex_count,
                    meshletTris.data() + ml.triangle_offset,
                    ml.triangle_count,
                    2);

                WorkCluster wc{};
                wc.lodLevel = lodLevel;
                wc.triIndices.resize(static_cast<size_t>(ml.triangle_count) * 3u);
                for (uint32_t k = 0; k < ml.triangle_count * 3u; ++k) {
                    const uint8_t localIdx = meshletTris[ml.triangle_offset + k];
                    wc.triIndices[k] = meshletVerts[ml.vertex_offset + localIdx];
                }
                const meshopt_Bounds b = meshopt_computeMeshletBounds(
                    meshletVerts.data() + ml.vertex_offset,
                    meshletTris.data() + ml.triangle_offset,
                    ml.triangle_count,
                    &vertices[0].position.x,
                    vertices.size(),
                    sizeof(VertexT));
                wc.ownGroupSphere    = glm::vec4(b.center[0], b.center[1], b.center[2], std::max(b.radius, 1e-4f));
                wc.parentGroupSphere = wc.ownGroupSphere;
                wc.ownGroupError     = 0.0f;
                wc.parentGroupError  = kRootParentError;
                out.push_back(std::move(wc));
            }
            return out;
        }

        template<typename VertexT>
        struct ClusterDagResult {
            glm::vec4               boundingSphere{0.0f};
            uint32_t                leafClusterCount{0u};
            uint32_t                maxDagLevel{0u};
            std::vector<ClusterCpu> clusters;
            std::vector<VertexT>    clusterVertices;
            std::vector<uint8_t>    microIndices;
            std::vector<uint32_t>   sourceVertexMap;
        };

        template<typename VertexT, bool IsSkeleton>
        ClusterDagResult<VertexT> buildGenericClusterDag(
            const std::vector<VertexT>& vertices,
            const std::vector<uint32_t>& indices,
            const ClusterDagBuildConfig& cfg) {
            ClusterDagResult<VertexT> result{};
            if (vertices.empty() || indices.size() < 3u) return result;

            const uint32_t maxV = std::clamp(cfg.maxVerticesPerCluster, 16u, 255u);
            const uint32_t maxT = std::clamp(cfg.maxTrianglesPerCluster, 16u, 256u);
            const uint32_t minT = std::clamp(cfg.minTrianglesPerCluster, 8u, maxT);

            // Global mesh bounding sphere
            {
                const meshopt_Bounds mb = meshopt_computeSphereBounds(
                    &vertices[0].position.x, vertices.size(), sizeof(VertexT), nullptr, 0u);
                result.boundingSphere = glm::vec4(mb.center[0], mb.center[1], mb.center[2], std::max(mb.radius, 1e-4f));
            }

            // Build level-0 spatial clusters
            std::vector<WorkCluster> allClusters = splitIntoSpatialClusters(
                indices, vertices, maxV, minT, maxT, cfg.fillWeight, 0u);
            if (allClusters.empty()) return result;

            result.leafClusterCount = static_cast<uint32_t>(allClusters.size());
            result.maxDagLevel      = 0u;

            // Single-cluster or flat build -> done immediately!
            if (cfg.buildHierarchy && allClusters.size() > 1u && cfg.maxLevels > 1u) {
                const float meshScale = std::max(
                    meshopt_simplifyScale(&vertices[0].position.x, vertices.size(), sizeof(VertexT)),
                    1e-4f);

                // Positional welding map so vertices at the same 3D coordinate across UV/normal seams
                // are properly recognized as shared group boundaries -> 100% watertight cuts!
                std::vector<unsigned int> posRemap(vertices.size());
                meshopt_generatePositionRemap(
                    posRemap.data(), &vertices[0].position.x, vertices.size(), sizeof(VertexT));

                // Prepare attribute stream for meshopt_simplifyWithAttributes:
                // Static/Deform: normal(3) + uv(2) = 5 floats
                // Skeleton:      normal(3) + uv(2) + bone weights(4) + encoded dominant bone(1) = 10 floats
                constexpr size_t kAttrFloats = IsSkeleton ? 10u : 5u;
                std::vector<float> attrStream(vertices.size() * kAttrFloats, 0.0f);
                for (size_t i = 0; i < vertices.size(); ++i) {
                    float* dst = attrStream.data() + i * kAttrFloats;
                    dst[0] = vertices[i].normal.x;
                    dst[1] = vertices[i].normal.y;
                    dst[2] = vertices[i].normal.z;
                    dst[3] = vertices[i].texCoord.x;
                    dst[4] = vertices[i].texCoord.y;
                    if constexpr (IsSkeleton) {
                        dst[5] = vertices[i].weights.x;
                        dst[6] = vertices[i].weights.y;
                        dst[7] = vertices[i].weights.z;
                        dst[8] = vertices[i].weights.w;
                        // Encode primary bone ID softly so distinct rigid limb segments resist collapsing together
                        dst[9] = static_cast<float>(vertices[i].bones.x) * (1.0f / 32.0f);
                    }
                }
                const float attrWeightsStatic[5] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
                const float attrWeightsSkel[10]  = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.6f, 0.6f, 0.6f, 0.6f, 0.8f};
                const float* attrWeights = IsSkeleton ? attrWeightsSkel : attrWeightsStatic;

                // Track indices into `allClusters` for the current active frontier level
                std::vector<uint32_t> levelIndices(allClusters.size());
                for (uint32_t i = 0; i < static_cast<uint32_t>(allClusters.size()); ++i) {
                    levelIndices[i] = i;
                }

                std::vector<int32_t> posOwnerGroup(vertices.size(), -1);
                std::vector<uint8_t> posIsBoundary(vertices.size(), 0u);
                std::vector<unsigned char> vertexLock(vertices.size(), 0u);

                for (uint32_t level = 0u; level + 1u < cfg.maxLevels && levelIndices.size() > 1u; ++level) {
                    const uint32_t frontierCount = static_cast<uint32_t>(levelIndices.size());

                    // 1. Partition frontier clusters into spatially/topologically cohesive groups of ~4
                    std::vector<unsigned int> clusterConcat;
                    std::vector<unsigned int> clusterCounts(frontierCount);
                    size_t totalIdx = 0u;
                    for (uint32_t ci = 0; ci < frontierCount; ++ci) {
                        const auto& tris = allClusters[levelIndices[ci]].triIndices;
                        clusterCounts[ci] = static_cast<unsigned int>(tris.size());
                        totalIdx += tris.size();
                    }
                    clusterConcat.reserve(totalIdx);
                    for (uint32_t ci = 0; ci < frontierCount; ++ci) {
                        const auto& tris = allClusters[levelIndices[ci]].triIndices;
                        for (uint32_t idx : tris) {
                            // Use positional remap so clusters meeting across UV seams still partition together!
                            clusterConcat.push_back(posRemap[idx]);
                        }
                    }

                    std::vector<unsigned int> partIds(frontierCount, 0u);
                    const size_t groupCount = (frontierCount <= cfg.targetGroupSize)
                        ? 1u
                        : meshopt_partitionClusters(
                            partIds.data(),
                            clusterConcat.data(),
                            clusterConcat.size(),
                            clusterCounts.data(),
                            frontierCount,
                            &vertices[0].position.x,
                            vertices.size(),
                            sizeof(VertexT),
                            cfg.targetGroupSize);

                    std::vector<std::vector<uint32_t>> groups(groupCount);
                    for (uint32_t ci = 0; ci < frontierCount; ++ci) {
                        groups[partIds[ci]].push_back(levelIndices[ci]);
                    }

                    // 2. Detect inter-group boundary positions (shared by >= 2 distinct groups)
                    std::fill(posOwnerGroup.begin(), posOwnerGroup.end(), -1);
                    std::fill(posIsBoundary.begin(), posIsBoundary.end(), 0u);

                    for (size_t g = 0; g < groupCount; ++g) {
                        const int32_t gId = static_cast<int32_t>(g);
                        for (uint32_t clusterGlobalIdx : groups[g]) {
                            for (uint32_t vIdx : allClusters[clusterGlobalIdx].triIndices) {
                                const uint32_t p = posRemap[vIdx];
                                if (posOwnerGroup[p] == -1) {
                                    posOwnerGroup[p] = gId;
                                } else if (posOwnerGroup[p] != gId) {
                                    posIsBoundary[p] = 1u;
                                }
                            }
                        }
                    }

                    for (size_t v = 0; v < vertices.size(); ++v) {
                        vertexLock[v] = posIsBoundary[posRemap[v]];
                    }

                    // 3. Simplify each group & build parent clusters
                    std::vector<uint32_t> nextLevelIndices;
                    bool anyGroupReduced = false;

                    // Target error increases gently with DAG level so coarse silhouettes stay clean
                    const float levelTargetErr = std::min(0.35f, 0.04f * std::pow(1.65f, static_cast<float>(level)));

                    for (size_t g = 0; g < groupCount; ++g) {
                        const auto& memberIds = groups[g];
                        if (memberIds.empty()) continue;

                        // Single isolated cluster in a group: carry upward only if other groups reduced,
                        // otherwise keep it as a root at this level.
                        if (memberIds.size() == 1u && groupCount > 1u) {
                            nextLevelIndices.push_back(memberIds[0]);
                            continue;
                        }

                        std::vector<uint32_t> mergedTris;
                        std::vector<glm::vec4> childSpheres;
                        float maxChildOwnError = 0.0f;
                        for (uint32_t cid : memberIds) {
                            const auto& c = allClusters[cid];
                            mergedTris.insert(mergedTris.end(), c.triIndices.begin(), c.triIndices.end());
                            childSpheres.push_back(c.ownGroupSphere);
                            maxChildOwnError = std::max(maxChildOwnError, c.ownGroupError);
                        }

                        const size_t groupTriCount = mergedTris.size() / 3u;
                        const size_t targetTriCount = std::max<size_t>(
                            std::min<size_t>(groupTriCount, 4u),
                            std::min<size_t>(groupTriCount / 2u, static_cast<size_t>(maxT) * std::max<size_t>(1u, memberIds.size() / 2u)));
                        const size_t targetIndexCount = targetTriCount * 3u;

                        std::vector<uint32_t> simplified(mergedTris.size());
                        float relError = 0.0f;
                        size_t newIdxCount = meshopt_simplifyWithAttributes(
                            simplified.data(),
                            mergedTris.data(),
                            mergedTris.size(),
                            &vertices[0].position.x,
                            vertices.size(),
                            sizeof(VertexT),
                            attrStream.data(),
                            kAttrFloats * sizeof(float),
                            attrWeights,
                            kAttrFloats,
                            vertexLock.data(),
                            targetIndexCount,
                            levelTargetErr,
                            meshopt_SimplifyLockBorder,
                            &relError);

                        // Permissive fallback keeping strict inter-group vertex locks so seams NEVER crack!
                        if (newIdxCount > static_cast<size_t>(static_cast<float>(mergedTris.size()) * 0.85f)) {
                            float fbError = 0.0f;
                            const size_t fbCount = meshopt_simplifyWithAttributes(
                                simplified.data(),
                                mergedTris.data(),
                                mergedTris.size(),
                                &vertices[0].position.x,
                                vertices.size(),
                                sizeof(VertexT),
                                attrStream.data(),
                                kAttrFloats * sizeof(float),
                                attrWeights,
                                kAttrFloats,
                                vertexLock.data(),
                                targetIndexCount,
                                std::min(0.65f, levelTargetErr * 2.5f),
                                meshopt_SimplifyLockBorder | meshopt_SimplifyPermissive,
                                &fbError);
                            if (fbCount >= 3u && fbCount < newIdxCount) {
                                newIdxCount = fbCount;
                                relError    = fbError;
                            }
                        }

                        // If we are at the final top group (groupCount == 1) and still couldn't reduce enough,
                        // try locking only true open mesh borders (no inter-group boundaries exist when groupCount==1!)
                        if (groupCount == 1u && newIdxCount > static_cast<size_t>(static_cast<float>(mergedTris.size()) * 0.85f)) {
                            float topError = 0.0f;
                            const size_t topCount = meshopt_simplify(
                                simplified.data(),
                                mergedTris.data(),
                                mergedTris.size(),
                                &vertices[0].position.x,
                                vertices.size(),
                                sizeof(VertexT),
                                targetIndexCount,
                                0.5f,
                                meshopt_SimplifyPermissive,
                                &topError);
                            if (topCount >= 3u && topCount < newIdxCount) {
                                newIdxCount = topCount;
                                relError    = topError;
                            }
                        }

                        // Did this group actually reduce meaningfully?
                        if (newIdxCount < 3u || newIdxCount > static_cast<size_t>(static_cast<float>(mergedTris.size()) * 0.88f)) {
                            // Keep children as local roots (parentGroupError stays kRootParentError)
                            for (uint32_t cid : memberIds) {
                                nextLevelIndices.push_back(cid);
                            }
                            continue;
                        }

                        simplified.resize(newIdxCount);
                        auto parentClusters = splitIntoSpatialClusters(
                            simplified, vertices, maxV, minT, maxT, cfg.fillWeight, level + 1u);

                        // Require parent cluster count strictly smaller than child count (or fewer triangles on top group)
                        if (parentClusters.empty() ||
                            (parentClusters.size() >= memberIds.size() && groupCount > 1u)) {
                            for (uint32_t cid : memberIds) {
                                nextLevelIndices.push_back(cid);
                            }
                            continue;
                        }

                        // Watertight invariant: ALL children in group G share the EXACT same (parentSphere, parentError)
                        // and ALL parents created from group G share the EXACT same (ownSphere, ownError)!
                        const glm::vec4 groupSphere = mergeBoundingSpheres(childSpheres);
                        const float groupError = std::max(maxChildOwnError, relError * meshScale) + 1e-4f * meshScale;

                        for (uint32_t cid : memberIds) {
                            allClusters[cid].parentGroupSphere = groupSphere;
                            allClusters[cid].parentGroupError  = groupError;
                        }

                        for (auto& pc : parentClusters) {
                            pc.ownGroupSphere    = groupSphere;
                            pc.ownGroupError     = groupError;
                            pc.parentGroupSphere = groupSphere;
                            pc.parentGroupError  = kRootParentError;
                            pc.lodLevel          = level + 1u;
                            const uint32_t newGlobalId = static_cast<uint32_t>(allClusters.size());
                            allClusters.push_back(std::move(pc));
                            nextLevelIndices.push_back(newGlobalId);
                        }

                        result.maxDagLevel = std::max(result.maxDagLevel, level + 1u);
                        anyGroupReduced = true;
                    }

                    if (!anyGroupReduced) {
                        break;
                    }
                    levelIndices = std::move(nextLevelIndices);
                }
            }

            // 4. Pack all DAG clusters into coalesced per-cluster local vertex slices + 8-bit micro-indices
            result.clusters.reserve(allClusters.size());
            std::vector<unsigned int>  localVerts(maxV);
            std::vector<unsigned char> localTris(static_cast<size_t>(maxT) * 3u);

            for (const WorkCluster& wc : allClusters) {
                const uint32_t triCount = static_cast<uint32_t>(wc.triIndices.size() / 3u);
                if (triCount == 0u || triCount > maxT) continue;

                const size_t uniqVerts = meshopt_extractMeshletIndices(
                    localVerts.data(), localTris.data(), wc.triIndices.data(), wc.triIndices.size());
                if (uniqVerts == 0u || uniqVerts > maxV) continue;

                // Ensure 4-byte alignment on microIndices byte offset for clean GPU BDA reads
                while ((result.microIndices.size() & 3u) != 0u) {
                    result.microIndices.push_back(0u);
                }

                ClusterCpu c{};
                c.ownGroupSphere    = wc.ownGroupSphere;
                c.parentGroupSphere = wc.parentGroupSphere;
                c.ownGroupError     = wc.ownGroupError;
                c.parentGroupError  = wc.parentGroupError;
                c.vertexOffset      = static_cast<uint32_t>(result.clusterVertices.size());
                c.vertexCount       = static_cast<uint32_t>(uniqVerts);
                c.indexByteOffset   = static_cast<uint32_t>(result.microIndices.size());
                c.triangleCount     = triCount;
                c.lodLevel          = wc.lodLevel;

                for (size_t v = 0; v < uniqVerts; ++v) {
                    const uint32_t srcIdx = localVerts[v];
                    result.clusterVertices.push_back(vertices[srcIdx]);
                    result.sourceVertexMap.push_back(srcIdx);
                }
                const size_t idxBytes = static_cast<size_t>(triCount) * 3u;
                result.microIndices.insert(
                    result.microIndices.end(),
                    localTris.begin(),
                    localTris.begin() + static_cast<ptrdiff_t>(idxBytes));

                result.clusters.push_back(c);
            }

            // Pad final microIndices tail to 4-byte boundary
            while ((result.microIndices.size() & 3u) != 0u) {
                result.microIndices.push_back(0u);
            }

            return result;
        }

    } // namespace

    MeshClusterDagCpu buildMeshClusterDag(
        const std::vector<Vertex::Mesh>& vertices,
        const std::vector<uint32_t>& indices,
        bool keepSourceMesh,
        const ClusterDagBuildConfig& cfg) {
        auto built = buildGenericClusterDag<Vertex::Mesh, false>(vertices, indices, cfg);

        MeshClusterDagCpu out{};
        out.boundingSphere    = built.boundingSphere;
        out.leafClusterCount  = built.leafClusterCount;
        out.maxDagLevel       = built.maxDagLevel;
        out.clusters          = std::move(built.clusters);
        out.clusterVertices   = std::move(built.clusterVertices);
        out.microIndices      = std::move(built.microIndices);
        out.sourceVertexMap   = std::move(built.sourceVertexMap);
        out.sourceVertexCount = static_cast<uint32_t>(vertices.size());
        out.sourceIndexCount  = static_cast<uint32_t>(indices.size());
        if (keepSourceMesh) {
            out.sourceVertices = vertices;
            out.sourceIndices  = indices;
        }
        return out;
    }

    SkeletonClusterDagCpu buildSkeletonClusterDag(
        const std::vector<Vertex::Skeleton>& vertices,
        const std::vector<uint32_t>& indices,
        const ClusterDagBuildConfig& cfg) {
        auto built = buildGenericClusterDag<Vertex::Skeleton, true>(vertices, indices, cfg);

        SkeletonClusterDagCpu out{};
        out.boundingSphere    = built.boundingSphere;
        out.leafClusterCount  = built.leafClusterCount;
        out.maxDagLevel       = built.maxDagLevel;
        out.clusters          = std::move(built.clusters);
        out.clusterVertices   = std::move(built.clusterVertices);
        out.microIndices      = std::move(built.microIndices);
        out.sourceVertexCount = static_cast<uint32_t>(vertices.size());
        out.sourceIndexCount  = static_cast<uint32_t>(indices.size());
        return out;
    }

} // namespace Lynn::Shape
