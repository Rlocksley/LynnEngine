#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "ComputePipeline.hpp"
#include "DeferredDeletionQueue.hpp"
#include "CameraPackage.hpp"
#include "TexturePackage.hpp"
#include "GeometryPackage.hpp"
#include "MeshPackage.hpp"
#include "ClasPtlasPackage.hpp"
#include "PipelineConfig.hpp"
#include "DeformDesc.hpp"
#include "flecs.h"

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace Lynn::Core {

    constexpr uint32_t DEFORM_FLAG_ACTIVE       = 1u << 0;
    constexpr uint32_t DEFORM_FLAG_RECOMPUTE_N  = 1u << 1;
    constexpr uint32_t DEFORM_FLAG_HAS_AUX      = 1u << 2;
    constexpr uint32_t DEFORM_FLAG_HAS_MASK_TEX = 1u << 3;
    constexpr uint32_t DEFORM_FLAG_INIT_FRAME   = 1u << 4;

    // 208-byte naturally aligned GPU descriptor matching shader/lynn_deform_common.glsl
    struct DeformTargetGpu {
        uint64_t  restVertexAddress{0u};
        uint64_t  prevVertexAddress{0u};
        uint64_t  outVertexAddress{0u};
        uint64_t  indexAddress{0u};
        uint64_t  auxAddress{0u};
        uint32_t  vertexCount{0u};
        uint32_t  indexCount{0u};
        uint32_t  subrangeOffset{0u};
        uint32_t  subrangeCount{0u};
        uint32_t  maskTextureId{INVALID_INDEX};
        uint32_t  auxElementCount{0u};
        uint32_t  flags{0u};
        uint32_t  simStepIndex{0u};
        glm::vec2 gridDims{0.0f, 0.0f};
        glm::vec4 params[MAX_DEFORM_PARAMS]{};
    };
    static_assert(offsetof(DeformTargetGpu, params) == 80);
    static_assert(sizeof(DeformTargetGpu) == 208);

    struct DeformPushConstants {
        uint32_t targetId{0u};
        uint32_t passIndex{0u};
        uint32_t dispatchOffset{0u};
        uint32_t dispatchCount{0u};
        float    time{0.0f};
        float    deltaTime{0.016f};
        uint32_t frameIndex{0u};
        uint32_t flags{0u};
    };
    static_assert(sizeof(DeformPushConstants) == 32);

    // 100% CLAS Cluster-Template-backed GPU Compute Mesh Deformation package (zero KHR BLAS code!).
    class DeformPackage {
    public:
        using TargetEntity = flecs::entity_t;
        using PipeEntity   = flecs::entity_t;
        using VertexRange  = BufferRanges<Vertex::Mesh>::Range;

        DeformPackage(
            uint32_t maxDeformTargets,
            uint32_t maxDeformVertices,
            const CameraPackage& camera,
            const TexturePackage& textures);
        ~DeformPackage();

        DeformPackage(const DeformPackage&) = delete;
        DeformPackage& operator=(const DeformPackage&) = delete;

        void registerDeformPipe(PipeEntity entity, const DeformPipeConfig& config);
        void unregisterDeformPipe(PipeEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        void attachOrUpdateDeformer(
            TargetEntity targetEntity,
            bool isMeshInstance,
            const DeformerDesc& desc,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);

        void updateAuxData(TargetEntity targetEntity, uint32_t byteOffset, std::vector<uint8_t> bytes);

        void detachDeformer(
            TargetEntity targetEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);

        void onMeshCreated(
            flecs::entity_t meshEntity,
            GeometryInfoId assetGeoId,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);

        void onMeshDestroyed(
            flecs::entity_t meshEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);

        void onGeometryUnregistered(
            flecs::entity_t geoEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);

        void processPendingFrameInits(uint32_t frameIndex);
        void updateTextureDescriptors(uint32_t frameIndex);

        void recordStagingUploads(
            uint32_t frameIndex,
            const GeometryPackage& geometries,
            const Command& cmd);

        // Stage 2: Runs active Compute DeformPasses + optional built-in GPU Normal/Tangent recompute.
        // Returns DeformClasBuildRequests for ClasPtlasPackage::recordDeformClusterGather().
        const std::vector<DeformClasBuildRequest>& recordDeformations(
            uint32_t frameIndex,
            float elapsedTime,
            float deltaTime,
            const TexturePackage& textures,
            const ClasPtlasPackage& clasPtlas,
            const Command& cmd);

        bool hasActiveDeformers() const { return activeDeformerCount_ > 0u; }
        bool hasPendingStaging(uint32_t frameIndex) const { return !frameAuxStaging_[frameIndex].empty(); }
        bool ranDeformationThisFrame() const { return ranDeformationThisFrame_; }

    private:
        struct DeformPipeEntry {
            std::shared_ptr<ComputePipeline> pipeline{};
            bool recomputeNormals{false};
            bool alive{false};
        };

        struct DeformGroup {
            TargetEntity   targetEntity{0u};
            bool           isMeshInstance{false};
            uint32_t       meshId{INVALID_INDEX};
            GeometryInfoId geoInfoId{INVALID_INDEX};
            VertexRange    restSourceRange{};
            uint64_t       restSourceVertexAddr{0u};
            uint64_t       restSourceIndexAddr{0u};
            uint32_t       sourceVertexCount{0u};
            uint32_t       sourceIndexCount{0u};
            DeformerDesc   desc{};
            std::array<VertexRange, MAX_FRAMES_IN_FLIGHT> outRanges{};
            std::array<bool, MAX_FRAMES_IN_FLIGHT>        slotAllocated{};
            std::array<bool, MAX_FRAMES_IN_FLIGHT>        slotCopied{};
            uint32_t       gpuTargetSlot{INVALID_INDEX};
            uint32_t       simStepIndex{0u};
            uint32_t       lastWrittenFrame{0u};
            uint32_t       pausedRefreshCounter{0u};
            uint32_t       graceFrames{MAX_FRAMES_IN_FLIGHT + 2u};
            std::shared_ptr<Buffer<uint8_t>> auxBuffer{};
            uint32_t       auxSizeBytes{0u};
            bool           auxNeedsZeroInit{false};
            bool           alive{false};
        };

        struct PendingRestCopy {
            VertexRange  srcRestRange{};
            VertexRange  dstOutRange{};
            TargetEntity groupEntity{0u};
        };

        struct PendingAuxUpload {
            std::shared_ptr<Buffer<uint8_t>> dstBuffer{};
            uint32_t                         dstOffset{0u};
            std::vector<uint8_t>             bytes{};
        };

        uint32_t allocateGpuTargetSlot();
        void freeGpuTargetSlot(uint32_t slot);
        void initGroupFrameSlot(DeformGroup& group, uint32_t frameIndex);
        void createGroupInternal(
            TargetEntity targetEntity,
            bool isMeshInstance,
            GeometryInfoId assetGeoId,
            const DeformerDesc& desc,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue);
        void destroyGroupInternal(
            DeformGroup& group,
            uint32_t frameIndex,
            MeshPackage& meshes,
            ClasPtlasPackage& clasPtlas,
            DeferredDeletionQueue& deletionQueue,
            bool restoreMeshFlag);

        uint32_t maxDeformTargets_{0u};
        uint32_t nextGpuTargetSlot_{0u};
        std::vector<uint32_t> freeGpuTargetSlots_;
        uint32_t activeDeformerCount_{0u};
        bool     ranDeformationThisFrame_{false};

        uint32_t normalAccumVertexCap_{262144u};
        std::array<BufferRanges<Vertex::Mesh>, MAX_FRAMES_IN_FLIGHT> outVertexBuffers_;
        BufferHostGpu<DeformTargetGpu> targetGpuBuffer_;
        BufferGpu<int32_t>             normalAccumBuffer_;
        std::shared_ptr<Buffer<uint8_t>> dummyAuxBuffer_;

        DescriptorSet   deformDescrSet_;
        ComputePipeline normalsAccumPipe_;
        ComputePipeline normalsFinishPipe_;

        std::unordered_map<PipeEntity, DeformPipeEntry> pipes_;
        std::unordered_map<TargetEntity, DeformGroup>   groups_;
        std::unordered_map<TargetEntity, DeformerDesc>  pendingInstanceDeformers_;

        std::array<std::vector<PendingRestCopy>, MAX_FRAMES_IN_FLIGHT> pendingRestCopies_;
        std::vector<PendingAuxUpload> pendingAuxUploads_;
        std::array<std::vector<BufferInterface<uint8_t>>, MAX_FRAMES_IN_FLIGHT> frameAuxStaging_;
        std::vector<DeformClasBuildRequest> frameClasRequests_;
    };

} // namespace Lynn::Core
