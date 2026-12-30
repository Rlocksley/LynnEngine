#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "DeferredDeletionQueue.hpp"
#include "PipelineConfig.hpp"
#include "CameraPackage.hpp"
#include "TransformPackage.hpp"
#include "MeshPackage.hpp"
#include "GeometryPackage.hpp"
#include "LightPackage.hpp"
#include "TexturePackage.hpp"
#include "flecs.h"

namespace Lynn::Core {

    constexpr uint32_t RT_PIPE_FLAG_FORCE_OPAQUE = 1u << 0;
    constexpr uint32_t RT_PIPE_FLAG_TWO_SIDED    = 1u << 1;

    struct RtPipeInfo {
        uint32_t flags{RT_PIPE_FLAG_FORCE_OPAQUE};
        uint32_t defaultVisibilityMask{0xFFu};
        uint32_t _pad0{0u};
        uint32_t _pad1{0u};
    };
    static_assert(sizeof(RtPipeInfo) == 16);

    struct RtPushConstants {
        uint32_t frameIndex{0u};
        uint32_t maxBounces{3u};
        uint32_t samplesPerPixel{1u};
        uint32_t lightCount{0u};
        float    exposure{1.0f};
        uint32_t flags{0u};           // bit0=enableRayCones
        uint32_t skyTextureId{INVALID_INDEX};
        uint32_t skyParamsPacked{0u}; // packHalf2x16(vec2(rotationRad, intensity))
        float    lodTexBias{0.0f};    // Negative of RayTracingConfig::lodBias (sharper bias -> lower mip)
        uint32_t lodDebugMode{0u};    // 0=Off, 1=GeometryLodColor, 2=RayConeMipLevel
        uint32_t _pad0{0u};
        uint32_t _pad1{0u};
    };
    static_assert(sizeof(RtPushConstants) == 48);

    // Optional inline SBT hit-group user data appended after each opaque driver handle
    struct SbtHitRecordData {
        uint32_t pipeId{0u};
        uint32_t flags{0u};
        uint32_t _pad0{0u};
        uint32_t _pad1{0u};
    };
    static_assert(sizeof(SbtHitRecordData) == 16);

    // Matches shader/lynn_rt_common.glsl RayPayload (64 B) for VK_KHR_pipeline_library interface
    struct RayPayloadAbi {
        float data[16];
    };
    static_assert(sizeof(RayPayloadAbi) == 64);

    class RayTracingPipelinePackage {
    public:
        using MeshPipeEntity = flecs::entity_t;
        using MeshPipeId     = uint32_t;

        RayTracingPipelinePackage(uint32_t maxPipelines, const RayTracingConfig& rtConfig);
        ~RayTracingPipelinePackage();

        RayTracingPipelinePackage(const RayTracingPipelinePackage&) = delete;
        RayTracingPipelinePackage& operator=(const RayTracingPipelinePackage&) = delete;

        void buildDescriptorSet(
            const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>& tlasArray,
            const VkImageView& hdrImageView,
            const CameraPackage& camera,
            const TransformPackage& transforms,
            const MeshPackage& meshes,
            const GeometryPackage& geometries,
            const LightPackage& lights,
            const TexturePackage& textures,
            const IBufferResource& meshLodRuntimeBuffer);

        MeshPipeId registerMeshPipe(MeshPipeEntity entity, const RayTracingMeshPipelineConfig& config);
        bool unregisterMeshPipe(MeshPipeEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        void setRayGenShader(const std::string& path);
        void setMissShader(uint32_t rayType, const std::string& path);
        void setSkyTexture(uint32_t skyTextureId, float rotationRad = 0.0f, float intensity = 1.0f);
        void setRayTracingConfig(const RayTracingConfig& config);

        // Rebuilds unified RT pipeline + SBT staging buffer if dirty (batched once per frame!).
        bool rebuildIfDirty(uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        // Stage 1: Copies pipeInfoBuffer and pending SBT staging -> device-local SBT buffer.
        void copy(uint32_t frameIndex, const Command& cmd);

        // Stage 6: Binds RT pipeline, descriptor set, push constants, and dispatches vkCmdTraceRaysKHR!
        void traceRays(uint32_t frameIndex, uint32_t lightCount, const Command& cmd);

        void updateDescriptorSetWrites();
        void updateDescriptorSetWrites(uint32_t frameIndex);

        MeshPipeId getMeshPipeId(MeshPipeEntity entity) const {
            const auto it = entityToPipeId_.find(entity);
            LYNN_ASSERT(it != entityToPipeId_.end(), "RayTracingPipelinePackage", "getMeshPipeId",
                "Unknown MeshPipeEntity: " + std::to_string(entity));
            return it->second;
        }

        const DualBuffer<RtPipeInfo>& getPipeInfoBuffer() const { return pipeInfoBuffer_; }
        const RayTracingConfig& getConfig() const { return config_; }
        bool isPipeInfoChanged() { const bool c = pipeInfoDirtyFrames_ > 0u; return c; }

    private:
        struct PipeSlot {
            bool alive{false};
            RayTracingMeshPipelineConfig config{};
            VkPipeline hitLibrary{VK_NULL_HANDLE}; // Used when supportsPipelineLibrary == true
        };

        void loadOrCreatePipelineCache();
        void saveAndDestroyPipelineCache();

        VkPipeline compileBaseRayGenMissLibrary(uint32_t recursionDepth);
        VkPipeline compileHitGroupLibrary(const RayTracingMeshPipelineConfig& cfg, uint32_t recursionDepth, bool isFallback);
        VkPipeline linkPipelineFromLibraries(uint32_t recursionDepth, uint32_t effectiveHitSlots);
        VkPipeline buildMonolithicPipeline(uint32_t recursionDepth, uint32_t effectiveHitSlots);

        void buildSbtForPipeline(VkPipeline pipeline, uint32_t effectiveHitSlots,
                                 uint32_t frameIndex, DeferredDeletionQueue& deletionQueue);

        uint32_t maxPipelines_{0u};
        RayTracingConfig config_{};
        uint32_t activeRecursionDepth_{2u};

        std::string rayGenShaderPath_{"shader/raygen_default.rgen.spv"};
        std::array<std::string, NUM_RAY_TYPES> missShaderPaths_{
            "shader/miss_default.rmiss.spv",
            "shader/miss_shadow.rmiss.spv"
        };
        std::string fallbackHitShaderPath_{"shader/fallback_error.rchit.spv"};

        DescriptorSet rtDescrSet_;
        DualBuffer<RtPipeInfo> pipeInfoBuffer_;
        std::vector<RtPipeInfo> pipeInfosCpu_;
        uint32_t pipeInfoDirtyFrames_{MAX_FRAMES_IN_FLIGHT};

        std::vector<PipeSlot> pipeSlots_;
        std::vector<MeshPipeId> freePipeIds_;
        uint32_t pipeHighWater_{0u};
        std::unordered_map<MeshPipeEntity, MeshPipeId> entityToPipeId_;

        VkPipelineCache pipelineCache_{VK_NULL_HANDLE};
        VkPipeline baseRayGenMissLib_{VK_NULL_HANDLE};
        std::vector<VkPipeline> retiredLibraries_;
        bool baseLibDirty_{true};

        VkPipeline activePipeline_{VK_NULL_HANDLE};
        std::shared_ptr<Buffer<uint8_t>> activeSbtBuffer_;
        std::array<std::optional<BufferInterface<uint8_t>>, MAX_FRAMES_IN_FLIGHT> sbtStaging_;
        bool sbtCopyPending_{false};
        VkDeviceSize sbtCopyBytes_{0u};

        VkStridedDeviceAddressRegionKHR rgenRegion_{};
        VkStridedDeviceAddressRegionKHR missRegion_{};
        VkStridedDeviceAddressRegionKHR hitRegion_{};
        VkStridedDeviceAddressRegionKHR callableRegion_{};

        bool pipelineDirty_{true};
        uint32_t traceFrameCounter_{0u};
        uint32_t skyTextureId_{INVALID_INDEX};
        float    skyRotationRad_{0.0f};
        float    skyIntensity_{1.0f};
    };

} // namespace Lynn::Core
