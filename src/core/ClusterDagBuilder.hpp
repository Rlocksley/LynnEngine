#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Vertex.hpp"

#include <vector>
#include <cstdint>

namespace Lynn::Shape {

    struct ClusterDagBuildConfig {
        uint32_t maxVerticesPerCluster{Core::CLUSTER_MAX_VERTICES};
        uint32_t maxTrianglesPerCluster{Core::CLUSTER_MAX_TRIANGLES};
        uint32_t minTrianglesPerCluster{Core::CLUSTER_MIN_TRIANGLES};
        uint32_t targetGroupSize{Core::CLUSTER_GROUP_TARGET_SIZE};
        uint32_t maxLevels{Core::MAX_CLUSTER_DAG_LEVELS};
        float    fillWeight{0.5f};
        bool     buildHierarchy{true};
    };

    struct ClusterCpu {
        glm::vec4 ownGroupSphere{0.0f};      // xyz=center, w=radius
        glm::vec4 parentGroupSphere{0.0f};   // xyz=center, w=radius
        float     ownGroupError{0.0f};       // 0.0f for leaf clusters
        float     parentGroupError{1e30f};   // 1e30f for root clusters
        uint32_t  vertexOffset{0u};          // offset into parent ClusterDagCpu::clusterVertices
        uint32_t  vertexCount{0u};           // 1..64
        uint32_t  indexByteOffset{0u};       // 4-byte aligned byte offset into microIndices (uint8_t)
        uint32_t  triangleCount{0u};         // 1..64
        uint32_t  lodLevel{0u};              // 0 = finest leaf, maxDagLevel = coarsest root
    };

    struct MeshClusterDagCpu {
        glm::vec4 boundingSphere{0.0f};
        uint32_t  leafClusterCount{0u};
        uint32_t  maxDagLevel{0u};

        std::vector<ClusterCpu>   clusters;
        std::vector<Vertex::Mesh> clusterVertices;
        std::vector<uint8_t>      microIndices;
        std::vector<uint32_t>     sourceVertexMap;

        std::vector<Vertex::Mesh> sourceVertices;
        std::vector<uint32_t>     sourceIndices;
        uint32_t                  sourceVertexCount{0u};
        uint32_t                  sourceIndexCount{0u};
    };

    struct SkeletonClusterDagCpu {
        glm::vec4 boundingSphere{0.0f};
        uint32_t  leafClusterCount{0u};
        uint32_t  maxDagLevel{0u};

        std::vector<ClusterCpu>       clusters;
        std::vector<Vertex::Skeleton> clusterVertices;
        std::vector<uint8_t>          microIndices;
        uint32_t                      sourceVertexCount{0u};
        uint32_t                      sourceIndexCount{0u};
    };

    MeshClusterDagCpu buildMeshClusterDag(
        const std::vector<Vertex::Mesh>& vertices,
        const std::vector<uint32_t>& indices,
        bool keepSourceMesh = false,
        const ClusterDagBuildConfig& cfg = {});

    SkeletonClusterDagCpu buildSkeletonClusterDag(
        const std::vector<Vertex::Skeleton>& vertices,
        const std::vector<uint32_t>& indices,
        const ClusterDagBuildConfig& cfg = {});

} // namespace Lynn::Shape
