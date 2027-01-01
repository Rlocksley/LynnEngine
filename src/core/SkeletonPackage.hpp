#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "ComputePipeline.hpp"
#include "DeferredDeletionQueue.hpp"
#include "WorldRenderBridge.hpp"
#include "AnimationLibrary.hpp"
#include "TransformPackage.hpp"
#include "MeshPackage.hpp"
#include "GeometryPackage.hpp"
#include "ClasPtlasPackage.hpp"
#include "PipelineConfig.hpp"
#include "instance/SkeletonInstance.hpp"
#include "flecs.h"

#include <array>
#include <optional>
#include <unordered_map>
#include <vector>

namespace Lynn::Core {

    // 32-byte GPU task emitted by skeleton_lod_cut.comp -> consumed by skeleton_skin_clusters.comp
    struct SkinClusterTaskGpu {
        uint32_t dagClusterId{0u};
        uint32_t skeletonSlot{0u};
        uint32_t dynVertBase{0u};
        uint32_t dynClusterSlot{0u};
        uint32_t instantiateIdx{0u};
        uint32_t updateStride{1u};
        uint32_t _pad0{0u};
        uint32_t _pad1{0u};
    };
    static_assert(sizeof(SkinClusterTaskGpu) == 32);

    // GPU Skeleton & RTX Mega Geometry Skinned Cluster-DAG Package:
    //   - Evaluates skeleton hierarchies on GPU (skeleton_pose.comp -> skin[0..127] + node[0..127])
    //   - Runs pre-skinning watertight Cluster-DAG cut + 3-tier cull + staggered update stride (1/2/4f)
    //   - Skins ONLY active clusters via vkCmdDispatchIndirect straight into ClasPtlasPackage's 5-slot dynamic ring!
    //   - Rigidly bone-attached meshes (nodeIndex != UINT32_MAX) skip skinning completely & multiply node[nodeIndex] in PTLAS!
    class SkeletonPackage {
    public:
        using SkeletonEntity     = flecs::entity_t;
        using SkeletonMeshEntity = flecs::entity_t;
        using AssetEntity        = flecs::entity_t;

        explicit SkeletonPackage(uint32_t maxMeshes);
        ~SkeletonPackage() = default;

        SkeletonPackage(const SkeletonPackage&) = delete;
        SkeletonPackage& operator=(const SkeletonPackage&) = delete;

        // Called once right after ClasPtlasPackage is constructed to bind dynamic CLAS ring buffers.
        void buildClasDescriptorSets(
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const ClasPtlasPackage& clasPtlas);

        // ---- Asset & Instance Lifecycle ----
        void registerSkeletonAsset(AssetEntity entity, const SkeletonAsset& asset);
        void unregisterSkeletonAsset(AssetEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        void createSkeleton(
            SkeletonEntity entity,
            AssetEntity assetEntity,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas);
        void destroySkeleton(
            SkeletonEntity entity,
            uint32_t frameIndex,
            DeferredDeletionQueue& deletionQueue,
            ClasPtlasPackage& clasPtlas);

        void createSkeletonMesh(
            SkeletonEntity parentSkeleton,
            SkeletonMeshEntity entity,
            uint32_t pipeId,
            TransformId transformId,
            TransformId localTransformId,
            GeometryInfoId geoInfoId,
            const Material& material,
            uint32_t boneNodeIndex,
            uint32_t flags,
            uint8_t visibilityMask,
            uint32_t lodClampAndFlags,
            float lodBias,
            float cullScreenRadius,
            float shadowCullScale,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas);

        void destroySkeletonMesh(
            SkeletonMeshEntity entity,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas);

        // ---- Per-Frame Pose Sync, Upload, Compute Pose & Pre-Skinning Cluster-DAG Cut + Skinning ----
        // Consumes latest lock-free SkeletonPoseSnapshot (+ rest-pose seeding for newly spawned skeletons).
        // Returns true if any skeleton pose was updated this frame.
        bool updatePoses(uint32_t frameIndex, TripleBuffer<SkeletonPoseSnapshot>& tripleBuffer);

        void copy(uint32_t frameIndex, const Command& cmd);

        // Stage 1B: Runs skeleton_pose.comp -> updates SkeletonBuffer[frameIndex] (skin[0..127] + node[0..127]).
        bool recordPoseCompute(uint32_t frameIndex, const Command& cmd);

        // Stage 2C: Runs skeleton_lod_cut.comp -> barrier -> vkCmdDispatchIndirect(skeleton_skin_clusters.comp)
        // appending active skinned clusters straight into ClasPtlasPackage's shared dynamic ring!
        // Returns true if any skinned SkeletonMeshes exist (so ClasPtlasPackage runs indirect CLAS+BLAS build).
        bool recordLodCutAndSkin(
            uint32_t frameIndex,
            uint32_t meshHighWater,
            const glm::vec3& camPos,
            float fovRadians,
            const RayTracingConfig& rtCfg,
            ClasPtlasPackage& clasPtlas,
            const Command& cmd);

        const SlotBuffer<SkeletonInstance>& getSkeletonMatrixBuffer() const { return skeletonBuffer_; }
        bool hasActiveSkinnedMeshes() const { return activeSkinnedMeshCount_ > 0u; }
        bool hasActiveSkeletons() const { return activeSkeletonCount_ > 0u; }
        uint32_t getActiveSkinnedMeshCount() const { return activeSkinnedMeshCount_; }

    private:
        struct PendingSkeletonMesh {
            SkeletonEntity     parent{0u};
            SkeletonMeshEntity entity{0u};
            uint32_t           pipeId{0u};
            TransformId        transformId{0u};
            TransformId        localTransformId{0u};
            GeometryInfoId     geoInfoId{0u};
            Material           material{};
            uint32_t           boneNodeIndex{UINT32_MAX};
            uint32_t           flags{0u};
            uint8_t            visibilityMask{0xFFu};
            uint32_t           lodClampAndFlags{0x00000700u};
            float              lodBias{0.0f};
            float              cullScreenRadius{-1.0f};
            float              shadowCullScale{0.35f};
        };

        struct PendingAssetUpload {
            SkeletonAssetId              id{0u};
            std::vector<SkeletonNodeGpu> nodes;
        };

        struct RestPending {
            SkeletonId slot{0u};
            uint32_t   framesRemaining{0u};
        };

        void createPosePipeline();
        void emitSkeletonMeshInternal(const PendingSkeletonMesh& pm, SkeletonId skelSlot,
                                      MeshPackage& meshes, ClasPtlasPackage& clasPtlas);

        uint32_t maxMeshes_{0u};

        // ---- GPU Buffers ----
        SlotBuffer<SkeletonInstance>      skeletonBuffer_;           // double-buffered [MAX_SKELETONS]
        BufferGpuIndexed<SkeletonNodeGpu> nodeAssetBuffer_;          // static [MAX_SKELETON_ASSETS * 128]
        DualBuffer<SkeletonUpload>        uploadBuffer_;             // per-frame staging -> GPU
        DualBuffer<NodePose>              poseBuffer_;               // per-frame staging -> GPU
        BufferGpu<uint32_t>               lastSkinnedFrameBuffer_;   // persistent [maxMeshes]
        BufferGpu<SkinClusterTaskGpu>     skinTasksBuffer_;          // per-frame [kMaxDynClustersPerFrame]
        BufferGpu<VkDispatchIndirectCommand> skinIndirectCmdBuffer_; // per-frame [1]

        // ---- Compute Pipelines ----
        DescriptorSet   poseDescrSet_;
        ComputePipeline posePipe_;

        DescriptorSet   lodCutDescrSet_;
        ComputePipeline lodCutPipe_;

        DescriptorSet   skinClustersDescrSet_;
        ComputePipeline skinClustersPipe_;

        // ---- CPU Bookkeeping ----
        std::unordered_map<AssetEntity, SkeletonAssetId> entityToAsset_;
        std::vector<SkeletonAssetId>                     freeAssetIds_;
        uint32_t                                         nextAssetId_{0u};
        std::vector<uint32_t>                            assetNodeCount_;
        std::vector<std::vector<NodePose>>               assetRest_;
        std::array<std::vector<PendingAssetUpload>, MAX_FRAMES_IN_FLIGHT> pendingAssetUploads_;
        std::array<std::optional<BufferInterface<SkeletonNodeGpu>>, MAX_FRAMES_IN_FLIGHT> assetStaging_;

        std::unordered_map<SkeletonEntity, SkeletonId>   entityToSlot_;
        std::vector<SkeletonEntity>                      slotOwner_;
        std::vector<SkeletonAssetId>                     slotAsset_;
        std::vector<uint32_t>                            slotStamp_;
        uint32_t                                         frameStamp_{0u};
        std::vector<RestPending>                         restPending_;
        uint32_t                                         resendRemaining_{0u};

        std::vector<PendingSkeletonMesh>                 pendingMeshes_;
        std::unordered_map<SkeletonMeshEntity, bool>     trackedSkinnedMeshes_; // true = skinned, false = rigid
        uint32_t                                         activeSkeletonCount_{0u};
        uint32_t                                         activeSkinnedMeshCount_{0u};

        uint32_t frameUploadCount_{0u};
        uint32_t framePoseCount_{0u};
    };

} // namespace Lynn::Core
