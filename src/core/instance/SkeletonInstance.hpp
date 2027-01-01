#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    // Local pose of one skeleton node (translation / rotation / scale).
    // Exact 48-byte std430/scalar layout shared by CPU animation sampling/blending,
    // lock-free ECS->renderer TripleBuffer, and GPU skeleton_pose.comp upload buffer.
    struct NodePose {
        glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec4 position{0.0f, 0.0f, 0.0f, 0.0f};
        glm::vec4 scale{1.0f, 1.0f, 1.0f, 0.0f};

        static NodePose fromTRS(const glm::vec3& p, const glm::quat& r, const glm::vec3& s) {
            NodePose n{};
            n.rotation = r;
            n.position = glm::vec4(p, 0.0f);
            n.scale    = glm::vec4(s, 0.0f);
            return n;
        }

        glm::mat4 toMatrix() const {
            glm::mat4 m = glm::toMat4(rotation);
            m[0] *= scale.x;
            m[1] *= scale.y;
            m[2] *= scale.z;
            m[3] = glm::vec4(position.x, position.y, position.z, 1.0f);
            return m;
        }
    };
    static_assert(sizeof(NodePose) == 48);

    // GPU record of ONE skeleton instance: two transforms per node.
    //   skin[i] = nodeGlobal[i] * inverseBind[i]   (bone nodes, identity otherwise) -> skinning compute
    //   node[i] = nodeGlobal[i]                    (every node)                     -> rigid PTLAS attachment
    struct SkeletonInstance {
        glm::mat4 skin[MAX_BONES_PER_SKELETON];
        glm::mat4 node[MAX_BONES_PER_SKELETON];
    };
    static_assert(sizeof(SkeletonInstance) == sizeof(glm::mat4) * MATS_PER_SKELETON);

    // Static per-node hierarchy record of a skeleton asset (uploaded once per asset).
    // Table index: assetId * MAX_BONES_PER_SKELETON + nodeIndex.
    struct SkeletonNodeGpu {
        glm::mat4 inverseBind{1.0f};
        int32_t   parent{-1};
        uint32_t  isBone{0u};
        uint32_t  _pad0{0u};
        uint32_t  _pad1{0u};
    };
    static_assert(sizeof(SkeletonNodeGpu) == 80);

    // One entry per skeleton whose pose is evaluated on GPU this frame.
    // The local poses live in the flat NodePose upload array at [firstPose, firstPose + nodeCount).
    struct SkeletonUpload {
        uint32_t slot{0u};      // index into SkeletonBuffer (0..MAX_SKELETONS-1)
        uint32_t assetId{0u};   // index into static SkeletonNodeGpu table
        uint32_t nodeCount{0u};
        uint32_t firstPose{0u};
    };
    static_assert(sizeof(SkeletonUpload) == 16);

    using SkeletonId      = uint32_t;
    using SkeletonAssetId = uint32_t;

} // namespace Lynn::Core
