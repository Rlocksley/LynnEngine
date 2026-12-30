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
#include "AccelerationStructurePackage.hpp"
#include "PipelineConfig.hpp"
#include "DeformDesc.hpp"
#include "flecs.h"

#include <array>
#include <deque>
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
        uint64_t  restVertexAddress{0u};                  // offset   0 ( 8 B)
        uint64_t  prevVertexAddress{0u};                  // offset   8 ( 8 B)
        uint64_t  outVertexAddress{0u};                   // offset  16 ( 8 B)
        uint64_t  indexAddress{0u};                       // offset  24 ( 8 B)
        uint64_t  auxAddress{0u};                         // offset  32 ( 8 B)
        uint32_t  vertexCount{0u};                        // offset  40 ( 4 B)
        uint32_t  indexCount{0u};                         // offset  44 ( 4 B)
        uint32_t  subrangeOffset{0u};                     // offset  48 ( 4 B)
        uint32_t  subrangeCount{0u};                      // offset  52 ( 4 B)
        uint32_t  maskTextureId{INVALID_INDEX};           // offset  56 ( 4 B)
        uint32_t  auxElementCount{0u};                    // offset  60 ( 4 B)
        uint32_t  flags{0u};                              // offset  64 ( 4 B)
        uint32_t  simStepIndex{0u};                       // offset  68 ( 4 B)
        glm::vec2 gridDims{0.0f, 0.0f};                   // offset  72 ( 8 B)
        glm::vec4 params[MAX_DEFORM_PARAMS]{};            // offset  80 (128 B)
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

        // DeformPipe registration (parallels RayTracingPipelinePackage::registerMeshPipe)
        void registerDeformPipe(PipeEntity entity, const DeformPipeConfig& config);
        void unregisterDeformPipe(PipeEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        // Attach / Update / Detach deformers on EITHER a GeometryEntity (shared asset) OR a Mesh entity (unique instance!)
        void attachOrUpdateDeformer(
            TargetEntity targetEntity,
            bool isMeshInstance,
            const DeformerDesc& desc,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);

        void updateAuxData(TargetEntity targetEntity, uint32_t byteOffset, std::vector<uint8_t> bytes);

        void detachDeformer(
            TargetEntity targetEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);

        // Lifecycle hooks invoked from RenderScene::processEcsRequests()
        void onMeshCreated(
            flecs::entity_t meshEntity,
            GeometryInfoId assetGeoId,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);

        void onMeshDestroyed(
            flecs::entity_t meshEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);

        void onGeometryUnregistered(
            flecs::entity_t geoEntity,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);

        // Completes deferred second-frame initialization (frameIndex slot) cleanly after fence wait!
        void processPendingFrameInits(
            uint32_t frameIndex,
            GeometryPackage& geometries,
            AccelerationStructurePackage& accelStruct);

        void updateTextureDescriptors(uint32_t frameIndex);

        // Stage 0: 1-time Rest -> Out[frameIndex] copies, Aux buffer zero-init, and Aux staging uploads.
        void recordStagingUploads(
            uint32_t frameIndex,
            const GeometryPackage& geometries,
            const Command& cmd);

        // Stage 2: Runs active Compute DeformPasses + optional built-in GPU Normal/Tangent recompute.
        // Populates refitRequests for Stage 3B dynamic BLAS updates.
        const std::vector<BlasRefitRequest>& recordDeformations(
            uint32_t frameIndex,
            float elapsedTime,
            float deltaTime,
            const TexturePackage& textures,
            const AccelerationStructurePackage& accelStruct,
            const Command& cmd);

        bool hasActiveDeformers() const { return activeDeformerCount_ > 0u; }
        bool ranDeformationThisFrame() const { return ranDeformationThisFrame_; }

    private:
        struct DeformPipeEntry {
            std::shared_ptr<ComputePipeline> pipeline{};
            bool recomputeNormals{false};
            bool alive{false};
        };

        struct TierSlot {
            GeometryInfoId baseGeoId{INVALID_INDEX};            // Asset LOD id (shared) OR forked LOD id (instance)
            VertexRange    restRange{};                         // Immutable rest-pose range in GeometryPackage
            GeometryInfo   templateInfo{};                      // Snapshot of immutable rest-pose GeometryInfo
            std::array<VertexRange, MAX_FRAMES_IN_FLIGHT>    outRanges{};
            std::array<GeometryInfoId, MAX_FRAMES_IN_FLIGHT> frameGeoIds{INVALID_INDEX, INVALID_INDEX};
            std::array<bool, MAX_FRAMES_IN_FLIGHT>           slotAllocated{};
            std::array<bool, MAX_FRAMES_IN_FLIGHT>           slotCopied{};
            std::array<bool, MAX_FRAMES_IN_FLIGHT>           blasQueued{};
            uint32_t       gpuTargetSlot{INVALID_INDEX};        // Slot in targetGpuBuffer_
            uint32_t       simStepIndex{0u};
            uint32_t       graceFrames{MAX_FRAMES_IN_FLIGHT + 2u};
        };

        struct DeformGroup {
            TargetEntity targetEntity{0u};
            bool         isMeshInstance{false};
            GeometryInfoId originalAssetGeoId{INVALID_INDEX};   // Only used when isMeshInstance == true
            DeformerDesc desc{};
            std::vector<TierSlot> tiers{};                      // 1..MAX_GEOMETRY_LODS
            std::shared_ptr<Buffer<uint8_t>> auxBuffer{};
            uint32_t     auxSizeBytes{0u};
            bool         auxNeedsZeroInit{false};
            bool         alive{false};
        };

        struct PendingRestCopy {
            VertexRange srcRestRange{};
            VertexRange dstOutRange{};
            TargetEntity groupEntity{0u};
            uint32_t     tierIndex{0u};
        };

        struct PendingAuxUpload {
            std::shared_ptr<Buffer<uint8_t>> dstBuffer{};
            uint32_t                         dstOffset{0u};
            std::vector<uint8_t>             bytes{};
        };

        uint32_t allocateGpuTargetSlot();
        void freeGpuTargetSlot(uint32_t slot);
        void ensureNormalAccumCapacity(uint32_t vertexCount, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);
        void initTierFrameSlot(
            DeformGroup& group,
            uint32_t tierIdx,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            AccelerationStructurePackage& accelStruct);
        void createGroupInternal(
            TargetEntity targetEntity,
            bool isMeshInstance,
            GeometryInfoId assetBaseGeoId,
            const DeformerDesc& desc,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue);
        void destroyGroupInternal(
            DeformGroup& group,
            uint32_t frameIndex,
            GeometryPackage& geometries,
            MeshPackage& meshes,
            AccelerationStructurePackage& accelStruct,
            DeferredDeletionQueue& deletionQueue,
            bool restoreMeshGeo);

        uint32_t maxDeformTargets_{0u};
        uint32_t nextGpuTargetSlot_{0u};
        std::vector<uint32_t> freeGpuTargetSlots_;
        uint32_t activeDeformerCount_{0u};
        bool     ranDeformationThisFrame_{false};

        // Per-frame double-buffered output vertex arena (100% SyncVal-isolated across frames!)
        uint32_t                       normalAccumVertexCap_{262144u};
        std::array<BufferRanges<Vertex::Mesh>, MAX_FRAMES_IN_FLIGHT> outVertexBuffers_;
        BufferHostGpu<DeformTargetGpu> targetGpuBuffer_;
        BufferGpu<int32_t>             normalAccumBuffer_;
        std::shared_ptr<Buffer<uint8_t>> dummyAuxBuffer_;

        // Shared DescriptorSet for EVERY DeformPipe + Built-in Auto-Normal Recompute Pipelines
        DescriptorSet   deformDescrSet_;
        ComputePipeline normalsAccumPipe_;
        ComputePipeline normalsFinishPipe_;

        std::unordered_map<PipeEntity, DeformPipeEntry> pipes_;
        std::unordered_map<TargetEntity, DeformGroup>   groups_;
        std::unordered_map<TargetEntity, DeformerDesc>  pendingInstanceDeformers_;

        std::array<std::vector<PendingRestCopy>, MAX_FRAMES_IN_FLIGHT> pendingRestCopies_;
        std::vector<PendingAuxUpload> pendingAuxUploads_;
        std::array<std::vector<BufferInterface<uint8_t>>, MAX_FRAMES_IN_FLIGHT> frameAuxStaging_;
        std::vector<BlasRefitRequest> frameRefitRequests_;
    };

} // namespace Lynn::Core
