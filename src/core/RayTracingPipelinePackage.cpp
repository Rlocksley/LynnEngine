#include "RayTracingPipelinePackage.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"
#include "Shader.hpp"
#include <glm/gtc/packing.hpp>

namespace Lynn::Core {

    RayTracingPipelinePackage::RayTracingPipelinePackage(uint32_t maxPipelines, const RayTracingConfig& rtConfig)
        : maxPipelines_(std::max(1u, maxPipelines)),
          config_(rtConfig),
          pipeInfoBuffer_(std::max(1u, maxPipelines), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
          pipeInfosCpu_(std::max(1u, maxPipelines)),
          pipeSlots_(std::max(1u, maxPipelines)) {
        activeRecursionDepth_ = std::clamp(
            config_.maxRecursionDepth, 1u, std::max(1u, rtPipelineProps.maxRayRecursionDepth));
        loadOrCreatePipelineCache();
    }

    RayTracingPipelinePackage::~RayTracingPipelinePackage() {
        for (VkPipeline lib : retiredLibraries_) {
            if (lib != VK_NULL_HANDLE) vkDestroyPipeline(vkDevice, lib, nullptr);
        }
        retiredLibraries_.clear();
        for (auto& slot : pipeSlots_) {
            if (slot.hitLibrary != VK_NULL_HANDLE) {
                vkDestroyPipeline(vkDevice, slot.hitLibrary, nullptr);
                slot.hitLibrary = VK_NULL_HANDLE;
            }
        }
        if (baseRayGenMissLib_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, baseRayGenMissLib_, nullptr);
            baseRayGenMissLib_ = VK_NULL_HANDLE;
        }
        if (activePipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(vkDevice, activePipeline_, nullptr);
            activePipeline_ = VK_NULL_HANDLE;
        }
        activeSbtBuffer_.reset();
        saveAndDestroyPipelineCache();
    }

    void RayTracingPipelinePackage::loadOrCreatePipelineCache() {
        std::vector<char> cacheData;
        std::ifstream f("pipeline_cache_clas.bin", std::ios::binary | std::ios::ate);
        if (f.is_open()) {
            const auto sz = f.tellg();
            if (sz > 0) {
                cacheData.resize(static_cast<size_t>(sz));
                f.seekg(0);
                f.read(cacheData.data(), sz);
            }
        }

        VkPipelineCacheCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        ci.initialDataSize = cacheData.size();
        ci.pInitialData = cacheData.empty() ? nullptr : cacheData.data();

        if (vkCreatePipelineCache(vkDevice, &ci, nullptr, &pipelineCache_) != VK_SUCCESS) {
            ci.initialDataSize = 0;
            ci.pInitialData = nullptr;
            LYNN_CHECK_VULKAN(
                vkCreatePipelineCache(vkDevice, &ci, nullptr, &pipelineCache_),
                "RayTracingPipelinePackage", "vkCreatePipelineCache");
        }
    }

    void RayTracingPipelinePackage::saveAndDestroyPipelineCache() {
        if (pipelineCache_ == VK_NULL_HANDLE) return;
        size_t sz = 0;
        if (vkGetPipelineCacheData(vkDevice, pipelineCache_, &sz, nullptr) == VK_SUCCESS && sz > 0) {
            std::vector<char> data(sz);
            if (vkGetPipelineCacheData(vkDevice, pipelineCache_, &sz, data.data()) == VK_SUCCESS) {
                std::ofstream out("pipeline_cache_clas.bin", std::ios::binary | std::ios::trunc);
                if (out.is_open()) out.write(data.data(), static_cast<std::streamsize>(sz));
            }
        }
        vkDestroyPipelineCache(vkDevice, pipelineCache_, nullptr);
        pipelineCache_ = VK_NULL_HANDLE;
    }

    void RayTracingPipelinePackage::buildDescriptorSet(
        const std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>& ptlasAddresses,
        const VkImageView& hdrImageView,
        const CameraPackage& camera,
        const TransformPackage& transforms,
        const MeshPackage& meshes,
        const GeometryPackage& geometries,
        const LightPackage& lights,
        const TexturePackage& textures,
        const IBufferResource& clasGlobalsUbo) {
        const VkShaderStageFlags allRtStages =
            VK_SHADER_STAGE_RAYGEN_BIT_KHR |
            VK_SHADER_STAGE_MISS_BIT_KHR |
            VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
            VK_SHADER_STAGE_ANY_HIT_BIT_KHR;

        (void)ptlasAddresses;
        rtDescrSet_
            .addUniformBuffer(0u, clasGlobalsUbo,
                VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR)
            .addStorageImage(1u, hdrImageView, VK_IMAGE_LAYOUT_GENERAL, VK_SHADER_STAGE_RAYGEN_BIT_KHR)
            .addUniformBuffer(2u, camera.getCameraBuffer(), allRtStages)
            .addStorageBuffer(3u, transforms.getTransformBuffer(), VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)
            .addStorageBuffer(4u, meshes.getMeshBuffer(),
                VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR)
            .addStorageBuffer(5u, geometries.getGeometryInfoBuffer(),
                VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR)
            .addStorageBuffer(6u, lights.getLightBuffer(),
                VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR)
            .addTextureVector(7u, textures.getTextures(), textures.getMaxTextures(), allRtStages, true)
            .addStorageBuffer(8u, geometries.getClusterNodeBuffer(),
                VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR)
            .addPushConstantRange(allRtStages, 0u, sizeof(RtPushConstants))
            .build();
    }

    RayTracingPipelinePackage::MeshPipeId RayTracingPipelinePackage::registerMeshPipe(
        MeshPipeEntity entity, const RayTracingMeshPipelineConfig& config) {
        LYNN_ASSERT(!config.closestHitShader.empty(),
            "RayTracingPipelinePackage", "registerMeshPipe", "closestHitShader must not be empty.");

        const auto existing = entityToPipeId_.find(entity);
        if (existing != entityToPipeId_.end()) {
            return existing->second;
        }

        MeshPipeId pipeId = 0u;
        if (!freePipeIds_.empty()) {
            pipeId = freePipeIds_.back();
            freePipeIds_.pop_back();
        } else {
            LYNN_ASSERT(pipeHighWater_ < maxPipelines_,
                "RayTracingPipelinePackage", "registerMeshPipe", "MAX_MESH_PIPELINES exceeded.");
            pipeId = pipeHighWater_++;
        }

        // Retire any stale fallback library sitting in this reused slot (deferred destruction in rebuildIfDirty)
        if (pipeSlots_[pipeId].hitLibrary != VK_NULL_HANDLE) {
            retiredLibraries_.push_back(pipeSlots_[pipeId].hitLibrary);
            pipeSlots_[pipeId].hitLibrary = VK_NULL_HANDLE;
        }

        pipeSlots_[pipeId].alive = true;
        pipeSlots_[pipeId].config = config;

        RtPipeInfo info{};
        info.flags = 0u;
        if (config.opaque && config.anyHitShader.empty()) {
            info.flags |= RT_PIPE_FLAG_FORCE_OPAQUE;
        }
        if (config.twoSided) {
            info.flags |= RT_PIPE_FLAG_TWO_SIDED;
        }
        info.defaultVisibilityMask = config.defaultVisibilityMask;
        pipeInfosCpu_[pipeId] = info;
        pipeInfoDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;

        entityToPipeId_[entity] = pipeId;
        pipelineDirty_ = true;
        return pipeId;
    }

    bool RayTracingPipelinePackage::unregisterMeshPipe(
        MeshPipeEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        const auto it = entityToPipeId_.find(entity);
        if (it == entityToPipeId_.end()) return false;

        const MeshPipeId pipeId = it->second;
        entityToPipeId_.erase(it);

        if (pipeSlots_[pipeId].hitLibrary != VK_NULL_HANDLE) {
            VkPipeline oldLib = pipeSlots_[pipeId].hitLibrary;
            pipeSlots_[pipeId].hitLibrary = VK_NULL_HANDLE;
            deletionQueue.enqueue(frameIndex, [oldLib]() { vkDestroyPipeline(vkDevice, oldLib, nullptr); });
        }

        pipeSlots_[pipeId].alive = false;
        pipeSlots_[pipeId].config = {};
        pipeInfosCpu_[pipeId] = RtPipeInfo{};
        pipeInfoDirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
        freePipeIds_.push_back(pipeId);
        pipelineDirty_ = true;
        return true;
    }

    void RayTracingPipelinePackage::setRayGenShader(const std::string& path) {
        if (path.empty() || path == rayGenShaderPath_) return;
        rayGenShaderPath_ = path;
        baseLibDirty_ = true;
        pipelineDirty_ = true;
    }

    void RayTracingPipelinePackage::setMissShader(uint32_t rayType, const std::string& path) {
        LYNN_ASSERT(rayType < NUM_RAY_TYPES, "RayTracingPipelinePackage", "setMissShader", "rayType out of range.");
        if (path.empty() || path == missShaderPaths_[rayType]) return;
        missShaderPaths_[rayType] = path;
        baseLibDirty_ = true;
        pipelineDirty_ = true;
    }

    void RayTracingPipelinePackage::setSkyTexture(uint32_t skyTextureId, float rotationRad, float intensity) {
        skyTextureId_   = skyTextureId;
        skyRotationRad_ = rotationRad;
        skyIntensity_   = intensity;
    }

    void RayTracingPipelinePackage::setRayTracingConfig(const RayTracingConfig& config) {
        const uint32_t clampedDepth = std::clamp(
            config.maxRecursionDepth, 1u, std::max(1u, rtPipelineProps.maxRayRecursionDepth));
        if (clampedDepth != activeRecursionDepth_) {
            activeRecursionDepth_ = clampedDepth;
            baseLibDirty_ = true;
            // Changing recursion depth invalidates cached libraries (deferred destruction in rebuildIfDirty)
            for (auto& slot : pipeSlots_) {
                if (slot.hitLibrary != VK_NULL_HANDLE) {
                    retiredLibraries_.push_back(slot.hitLibrary);
                    slot.hitLibrary = VK_NULL_HANDLE;
                }
            }
            pipelineDirty_ = true;
        }
        config_ = config;
    }

    VkPipeline RayTracingPipelinePackage::compileBaseRayGenMissLibrary(uint32_t recursionDepth) {
        std::vector<VkShaderModule> modules;
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups;

        auto addGeneralStage = [&](const std::string& path, VkShaderStageFlagBits stageBit) {
            Shader s(path);
            VkShaderModule mod = s.createShaderModule();
            modules.push_back(mod);

            const uint32_t stageIdx = static_cast<uint32_t>(stages.size());
            VkPipelineShaderStageCreateInfo st{};
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.stage = stageBit;
            st.module = mod;
            st.pName = "main";
            stages.push_back(st);

            VkRayTracingShaderGroupCreateInfoKHR g{};
            g.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            g.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
            g.generalShader = stageIdx;
            g.closestHitShader = VK_SHADER_UNUSED_KHR;
            g.anyHitShader = VK_SHADER_UNUSED_KHR;
            g.intersectionShader = VK_SHADER_UNUSED_KHR;
            groups.push_back(g);
        };

        addGeneralStage(rayGenShaderPath_, VK_SHADER_STAGE_RAYGEN_BIT_KHR);
        for (uint32_t i = 0; i < NUM_RAY_TYPES; ++i) {
            addGeneralStage(missShaderPaths_[i], VK_SHADER_STAGE_MISS_BIT_KHR);
        }

        VkRayTracingPipelineInterfaceCreateInfoKHR iface{};
        iface.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
        iface.maxPipelineRayPayloadSize = sizeof(RayPayloadAbi);
        iface.maxPipelineRayHitAttributeSize = sizeof(glm::vec2);

        VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasInfo{};
        clasInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV;
        clasInfo.allowClusterAccelerationStructure = VK_TRUE;

        VkRayTracingPipelineCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        ci.pNext = &clasInfo;
        ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        ci.stageCount = static_cast<uint32_t>(stages.size());
        ci.pStages = stages.data();
        ci.groupCount = static_cast<uint32_t>(groups.size());
        ci.pGroups = groups.data();
        ci.maxPipelineRayRecursionDepth = recursionDepth;
        ci.pLibraryInterface = &iface;
        ci.layout = rtDescrSet_.getVkPipelineLayout();

        VkPipeline lib = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            rtProcs.vkCreateRayTracingPipelinesKHR(vkDevice, VK_NULL_HANDLE, pipelineCache_, 1u, &ci, nullptr, &lib),
            "RayTracingPipelinePackage::compileBaseRayGenMissLibrary", "vkCreateRayTracingPipelinesKHR");

        for (VkShaderModule m : modules) vkDestroyShaderModule(vkDevice, m, nullptr);
        return lib;
    }

    VkPipeline RayTracingPipelinePackage::compileHitGroupLibrary(
        const RayTracingMeshPipelineConfig& cfg, uint32_t recursionDepth, bool isFallback) {
        std::vector<VkShaderModule> modules;
        std::vector<VkPipelineShaderStageCreateInfo> stages;

        auto addStage = [&](const std::string& path, VkShaderStageFlagBits stageBit) -> uint32_t {
            if (path.empty()) return VK_SHADER_UNUSED_KHR;
            Shader s(path);
            VkShaderModule mod = s.createShaderModule();
            modules.push_back(mod);
            const uint32_t idx = static_cast<uint32_t>(stages.size());
            VkPipelineShaderStageCreateInfo st{};
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.stage = stageBit;
            st.module = mod;
            st.pName = "main";
            stages.push_back(st);
            return idx;
        };

        const uint32_t radChit = addStage(isFallback ? fallbackHitShaderPath_ : cfg.closestHitShader, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
        const uint32_t radAhit = isFallback ? VK_SHADER_UNUSED_KHR : addStage(cfg.anyHitShader, VK_SHADER_STAGE_ANY_HIT_BIT_KHR);
        const uint32_t shdChit = isFallback ? VK_SHADER_UNUSED_KHR : addStage(cfg.shadowClosestHitShader, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
        const uint32_t shdAhit = isFallback ? VK_SHADER_UNUSED_KHR : addStage(
            !cfg.shadowAnyHitShader.empty() ? cfg.shadowAnyHitShader : cfg.anyHitShader,
            VK_SHADER_STAGE_ANY_HIT_BIT_KHR);

        std::array<VkRayTracingShaderGroupCreateInfoKHR, NUM_RAY_TYPES> groups{};
        // Radiance Hit Group (offset +0)
        groups[RAY_TYPE_RADIANCE].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        groups[RAY_TYPE_RADIANCE].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[RAY_TYPE_RADIANCE].generalShader = VK_SHADER_UNUSED_KHR;
        groups[RAY_TYPE_RADIANCE].closestHitShader = radChit;
        groups[RAY_TYPE_RADIANCE].anyHitShader = radAhit;
        groups[RAY_TYPE_RADIANCE].intersectionShader = VK_SHADER_UNUSED_KHR;

        // Shadow Hit Group (offset +1)
        groups[RAY_TYPE_SHADOW].sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        groups[RAY_TYPE_SHADOW].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[RAY_TYPE_SHADOW].generalShader = VK_SHADER_UNUSED_KHR;
        groups[RAY_TYPE_SHADOW].closestHitShader = shdChit;
        groups[RAY_TYPE_SHADOW].anyHitShader = shdAhit;
        groups[RAY_TYPE_SHADOW].intersectionShader = VK_SHADER_UNUSED_KHR;

        VkRayTracingPipelineInterfaceCreateInfoKHR iface{};
        iface.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
        iface.maxPipelineRayPayloadSize = sizeof(RayPayloadAbi);
        iface.maxPipelineRayHitAttributeSize = sizeof(glm::vec2);

        VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasInfo{};
        clasInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV;
        clasInfo.allowClusterAccelerationStructure = VK_TRUE;

        VkRayTracingPipelineCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        ci.pNext = &clasInfo;
        ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        ci.stageCount = static_cast<uint32_t>(stages.size());
        ci.pStages = stages.data();
        ci.groupCount = static_cast<uint32_t>(groups.size());
        ci.pGroups = groups.data();
        ci.maxPipelineRayRecursionDepth = recursionDepth;
        ci.pLibraryInterface = &iface;
        ci.layout = rtDescrSet_.getVkPipelineLayout();

        VkPipeline lib = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            rtProcs.vkCreateRayTracingPipelinesKHR(vkDevice, VK_NULL_HANDLE, pipelineCache_, 1u, &ci, nullptr, &lib),
            "RayTracingPipelinePackage::compileHitGroupLibrary", "vkCreateRayTracingPipelinesKHR");

        for (VkShaderModule m : modules) vkDestroyShaderModule(vkDevice, m, nullptr);
        return lib;
    }

    VkPipeline RayTracingPipelinePackage::linkPipelineFromLibraries(uint32_t recursionDepth, uint32_t effectiveHitSlots) {
        if (baseLibDirty_ || baseRayGenMissLib_ == VK_NULL_HANDLE) {
            if (baseRayGenMissLib_ != VK_NULL_HANDLE) {
                retiredLibraries_.push_back(baseRayGenMissLib_);
                baseRayGenMissLib_ = VK_NULL_HANDLE;
            }
            baseRayGenMissLib_ = compileBaseRayGenMissLibrary(recursionDepth);
            baseLibDirty_ = false;
        }

        std::vector<VkPipeline> libs;
        libs.reserve(1u + effectiveHitSlots);
        libs.push_back(baseRayGenMissLib_);

        for (uint32_t id = 0; id < effectiveHitSlots; ++id) {
            auto& slot = pipeSlots_[id];
            if (slot.hitLibrary == VK_NULL_HANDLE) {
                slot.hitLibrary = compileHitGroupLibrary(slot.config, recursionDepth, !slot.alive);
            }
            libs.push_back(slot.hitLibrary);
        }

        VkPipelineLibraryCreateInfoKHR libInfo{};
        libInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
        libInfo.libraryCount = static_cast<uint32_t>(libs.size());
        libInfo.pLibraries = libs.data();

        VkRayTracingPipelineInterfaceCreateInfoKHR iface{};
        iface.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR;
        iface.maxPipelineRayPayloadSize = sizeof(RayPayloadAbi);
        iface.maxPipelineRayHitAttributeSize = sizeof(glm::vec2);

        VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasInfo{};
        clasInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV;
        clasInfo.allowClusterAccelerationStructure = VK_TRUE;

        VkRayTracingPipelineCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        ci.pNext = &clasInfo;
        ci.maxPipelineRayRecursionDepth = recursionDepth;
        ci.pLibraryInfo = &libInfo;
        ci.pLibraryInterface = &iface;
        ci.layout = rtDescrSet_.getVkPipelineLayout();

        VkPipeline linked = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            rtProcs.vkCreateRayTracingPipelinesKHR(vkDevice, VK_NULL_HANDLE, pipelineCache_, 1u, &ci, nullptr, &linked),
            "RayTracingPipelinePackage::linkPipelineFromLibraries", "vkCreateRayTracingPipelinesKHR");
        return linked;
    }

    VkPipeline RayTracingPipelinePackage::buildMonolithicPipeline(uint32_t recursionDepth, uint32_t effectiveHitSlots) {
        std::vector<VkShaderModule> modules;
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups;

        auto addStage = [&](const std::string& path, VkShaderStageFlagBits stageBit) -> uint32_t {
            if (path.empty()) return VK_SHADER_UNUSED_KHR;
            Shader s(path);
            VkShaderModule mod = s.createShaderModule();
            modules.push_back(mod);
            const uint32_t idx = static_cast<uint32_t>(stages.size());
            VkPipelineShaderStageCreateInfo st{};
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.stage = stageBit;
            st.module = mod;
            st.pName = "main";
            stages.push_back(st);
            return idx;
        };

        auto addGeneralGroup = [&](uint32_t stageIdx) {
            VkRayTracingShaderGroupCreateInfoKHR g{};
            g.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            g.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
            g.generalShader = stageIdx;
            g.closestHitShader = VK_SHADER_UNUSED_KHR;
            g.anyHitShader = VK_SHADER_UNUSED_KHR;
            g.intersectionShader = VK_SHADER_UNUSED_KHR;
            groups.push_back(g);
        };

        addGeneralGroup(addStage(rayGenShaderPath_, VK_SHADER_STAGE_RAYGEN_BIT_KHR));
        for (uint32_t i = 0; i < NUM_RAY_TYPES; ++i) {
            addGeneralGroup(addStage(missShaderPaths_[i], VK_SHADER_STAGE_MISS_BIT_KHR));
        }

        const uint32_t fallbackStage = addStage(fallbackHitShaderPath_, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);

        for (uint32_t id = 0; id < effectiveHitSlots; ++id) {
            const auto& slot = pipeSlots_[id];
            const uint32_t radChit = slot.alive ? addStage(slot.config.closestHitShader, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) : fallbackStage;
            const uint32_t radAhit = slot.alive ? addStage(slot.config.anyHitShader, VK_SHADER_STAGE_ANY_HIT_BIT_KHR) : VK_SHADER_UNUSED_KHR;
            const uint32_t shdChit = slot.alive ? addStage(slot.config.shadowClosestHitShader, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR) : VK_SHADER_UNUSED_KHR;
            const uint32_t shdAhit = slot.alive ? addStage(
                !slot.config.shadowAnyHitShader.empty() ? slot.config.shadowAnyHitShader : slot.config.anyHitShader,
                VK_SHADER_STAGE_ANY_HIT_BIT_KHR) : VK_SHADER_UNUSED_KHR;

            VkRayTracingShaderGroupCreateInfoKHR radG{};
            radG.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            radG.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
            radG.generalShader = VK_SHADER_UNUSED_KHR;
            radG.closestHitShader = radChit;
            radG.anyHitShader = radAhit;
            radG.intersectionShader = VK_SHADER_UNUSED_KHR;
            groups.push_back(radG);

            VkRayTracingShaderGroupCreateInfoKHR shdG{};
            shdG.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            shdG.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
            shdG.generalShader = VK_SHADER_UNUSED_KHR;
            shdG.closestHitShader = shdChit;
            shdG.anyHitShader = shdAhit;
            shdG.intersectionShader = VK_SHADER_UNUSED_KHR;
            groups.push_back(shdG);
        }

        VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV clasInfo{};
        clasInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV;
        clasInfo.allowClusterAccelerationStructure = VK_TRUE;

        VkRayTracingPipelineCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
        ci.pNext = &clasInfo;
        ci.stageCount = static_cast<uint32_t>(stages.size());
        ci.pStages = stages.data();
        ci.groupCount = static_cast<uint32_t>(groups.size());
        ci.pGroups = groups.data();
        ci.maxPipelineRayRecursionDepth = recursionDepth;
        ci.layout = rtDescrSet_.getVkPipelineLayout();

        VkPipeline pipe = VK_NULL_HANDLE;
        LYNN_CHECK_VULKAN(
            rtProcs.vkCreateRayTracingPipelinesKHR(vkDevice, VK_NULL_HANDLE, pipelineCache_, 1u, &ci, nullptr, &pipe),
            "RayTracingPipelinePackage::buildMonolithicPipeline", "vkCreateRayTracingPipelinesKHR");

        for (VkShaderModule m : modules) vkDestroyShaderModule(vkDevice, m, nullptr);
        return pipe;
    }

    void RayTracingPipelinePackage::buildSbtForPipeline(
        VkPipeline pipeline, uint32_t effectiveHitSlots,
        uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        const VkDeviceSize handleSize      = rtPipelineProps.shaderGroupHandleSize;
        const VkDeviceSize handleAlignment = rtPipelineProps.shaderGroupHandleAlignment;
        const VkDeviceSize baseAlignment   = rtPipelineProps.shaderGroupBaseAlignment;

        const uint32_t hitGroupCount   = effectiveHitSlots * NUM_RAY_TYPES;
        const uint32_t totalGroupCount = 1u + NUM_RAY_TYPES + hitGroupCount;

        // 1. Fetch ALL group handles tightly packed at exact `handleSize` stride (NOT handleSizeAligned!)
        std::vector<uint8_t> rawHandles(static_cast<size_t>(totalGroupCount) * handleSize);
        LYNN_CHECK_VULKAN(
            rtProcs.vkGetRayTracingShaderGroupHandlesKHR(
                vkDevice, pipeline, 0u, totalGroupCount, rawHandles.size(), rawHandles.data()),
            "RayTracingPipelinePackage::buildSbtForPipeline", "vkGetRayTracingShaderGroupHandlesKHR");

        // 2. Compute exact Vulkan-spec-compliant strides and base-aligned region offsets
        const VkDeviceSize rgenStride = alignUp(handleSize, baseAlignment); // VUID: rgen.size == rgen.stride
        const VkDeviceSize rgenSize   = rgenStride;

        const VkDeviceSize missStride = alignUp(handleSize, handleAlignment);
        const VkDeviceSize missSize   = alignUp(NUM_RAY_TYPES * missStride, baseAlignment);

        const VkDeviceSize hitStride  = alignUp(handleSize + sizeof(SbtHitRecordData), handleAlignment);
        const VkDeviceSize hitSize    = alignUp(hitGroupCount * hitStride, baseAlignment);

        const VkDeviceSize rgenOffset = 0u;
        const VkDeviceSize missOffset = alignUp(rgenOffset + rgenSize, baseAlignment);
        const VkDeviceSize hitOffset  = alignUp(missOffset + missSize, baseAlignment);
        const VkDeviceSize totalBytes = hitOffset + hitSize;

        // 3. Pack staging buffer (zeroed padding)
        sbtStaging_[frameIndex].emplace(static_cast<uint32_t>(totalBytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        uint8_t* dst = sbtStaging_[frameIndex]->pMemory;
        std::memset(dst, 0, totalBytes);

        // RayGen record (group 0)
        std::memcpy(dst + rgenOffset, rawHandles.data(), handleSize);

        // Miss records (groups 1 .. NUM_RAY_TYPES)
        for (uint32_t m = 0; m < NUM_RAY_TYPES; ++m) {
            const uint32_t grpIdx = 1u + m;
            std::memcpy(dst + missOffset + m * missStride, rawHandles.data() + grpIdx * handleSize, handleSize);
        }

        // Hit Group records (groups 1 + NUM_RAY_TYPES .. totalGroupCount - 1)
        for (uint32_t h = 0; h < hitGroupCount; ++h) {
            const uint32_t grpIdx = 1u + NUM_RAY_TYPES + h;
            uint8_t* rec = dst + hitOffset + h * hitStride;
            std::memcpy(rec, rawHandles.data() + grpIdx * handleSize, handleSize);

            const uint32_t pipeId = h / NUM_RAY_TYPES;
            SbtHitRecordData recData{};
            recData.pipeId = pipeId;
            recData.flags  = pipeInfosCpu_[pipeId].flags;
            std::memcpy(rec + handleSize, &recData, sizeof(SbtHitRecordData));
        }

        // 4. Allocate fresh device-local SBT buffer aligned to `baseAlignment` and defer old SBT destruction
        if (activeSbtBuffer_) {
            auto oldSbt = std::move(activeSbtBuffer_);
            deletionQueue.enqueue(frameIndex, [b = std::move(oldSbt)]() mutable { b.reset(); });
        }
        activeSbtBuffer_ = std::make_shared<Buffer<uint8_t>>(
            static_cast<uint32_t>(totalBytes),
            VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            baseAlignment);

        const VkDeviceAddress baseAddr = activeSbtBuffer_->address;
        LYNN_ASSERT((baseAddr % baseAlignment) == 0u,
            "RayTracingPipelinePackage", "buildSbtForPipeline", "SBT base device address misaligned!");

        rgenRegion_     = {baseAddr + rgenOffset, rgenStride, rgenSize};
        missRegion_     = {baseAddr + missOffset, missStride, missSize};
        hitRegion_      = {baseAddr + hitOffset,  hitStride,  hitSize};
        callableRegion_ = {0u, 0u, 0u};

        sbtCopyPending_ = true;
        sbtCopyBytes_   = totalBytes;
    }

    bool RayTracingPipelinePackage::rebuildIfDirty(uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
        if (!pipelineDirty_) return false;

        // Always link at least 1 hit-group slot (fallback when 0 pipes registered) so hitRegion is always valid
        const uint32_t effectiveHitSlots = std::max(1u, pipeHighWater_);

        VkPipeline newPipe = supportsPipelineLibrary
            ? linkPipelineFromLibraries(activeRecursionDepth_, effectiveHitSlots)
            : buildMonolithicPipeline(activeRecursionDepth_, effectiveHitSlots);

        if (activePipeline_ != VK_NULL_HANDLE) {
            VkPipeline oldPipe = activePipeline_;
            deletionQueue.enqueue(frameIndex, [oldPipe]() { vkDestroyPipeline(vkDevice, oldPipe, nullptr); });
        }
        activePipeline_ = newPipe;

        if (!retiredLibraries_.empty()) {
            auto libsToDestroy = std::move(retiredLibraries_);
            retiredLibraries_.clear();
            deletionQueue.enqueue(frameIndex, [libs = std::move(libsToDestroy)]() {
                for (VkPipeline lib : libs) {
                    if (lib != VK_NULL_HANDLE) vkDestroyPipeline(vkDevice, lib, nullptr);
                }
            });
        }

        buildSbtForPipeline(activePipeline_, effectiveHitSlots, frameIndex, deletionQueue);
        pipelineDirty_ = false;

        #ifdef LYNN_DEBUG
        LYNN_LOGI("RayTracingPipelinePackage", "rebuilt",
            "MeshPipes=" + std::to_string(pipeHighWater_) +
            " SBT=" + std::to_string(sbtCopyBytes_) + "B" +
            " Mode=" + (supportsPipelineLibrary ? "PipelineLibrary" : "Monolithic"));
        #endif
        return true;
    }

    void RayTracingPipelinePackage::copy(uint32_t frameIndex, const Command& cmd) {
        if (pipeInfoDirtyFrames_ > 0u) {
            pipeInfoBuffer_.writeRange(frameIndex, pipeInfosCpu_.data(), maxPipelines_);
            pipeInfoBuffer_.copyToGpu(frameIndex, cmd);
            --pipeInfoDirtyFrames_;
        }

        if (sbtCopyPending_ && sbtStaging_[frameIndex].has_value() && activeSbtBuffer_) {
            sbtStaging_[frameIndex]->recordCopyTo(*activeSbtBuffer_, static_cast<uint32_t>(sbtCopyBytes_), cmd);
            sbtCopyPending_ = false;
        } else {
            // Frame fence just signaled; safe to release previous SBT staging allocation
            sbtStaging_[frameIndex].reset();
        }
    }

    void RayTracingPipelinePackage::traceRays(uint32_t frameIndex, uint32_t lightCount, const Command& cmd) {
        if (activePipeline_ == VK_NULL_HANDLE || !activeSbtBuffer_) return;

        vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, activePipeline_);

        const VkDescriptorSet ds = rtDescrSet_.getVkDescriptorSet(frameIndex);
        vkCmdBindDescriptorSets(
            cmd.vkCommandBuffer,
            VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
            rtDescrSet_.getVkPipelineLayout(),
            0u, 1u, &ds, 0u, nullptr);

        RtPushConstants pc{};
        pc.frameIndex      = traceFrameCounter_++;
        pc.maxBounces      = config_.maxBounces;
        pc.samplesPerPixel = std::max(1u, config_.samplesPerPixel);
        pc.lightCount      = lightCount;
        pc.exposure        = config_.exposure;
        pc.flags           = config_.enableLod ? 1u : 0u; // bit0=enableRayCones
        pc.skyTextureId    = skyTextureId_;
        pc.skyParamsPacked = glm::packHalf2x16(glm::vec2(skyRotationRad_, skyIntensity_));
        pc.lodTexBias      = -std::clamp(config_.lodBias, -3.0f, 3.0f); // positive lodBias -> sharper -> negative mip bias
        pc.lodDebugMode    = static_cast<uint32_t>(config_.lodDebugMode);

        const VkShaderStageFlags allRtStages =
            VK_SHADER_STAGE_RAYGEN_BIT_KHR |
            VK_SHADER_STAGE_MISS_BIT_KHR |
            VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
            VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
        vkCmdPushConstants(
            cmd.vkCommandBuffer, rtDescrSet_.getVkPipelineLayout(),
            allRtStages, 0u, sizeof(RtPushConstants), &pc);

        rtProcs.vkCmdTraceRaysKHR(
            cmd.vkCommandBuffer,
            &rgenRegion_,
            &missRegion_,
            &hitRegion_,
            &callableRegion_,
            vkExtent2D.width,
            vkExtent2D.height,
            1u);
    }

    void RayTracingPipelinePackage::updateDescriptorSetWrites() {
        rtDescrSet_.updateDescriptorSetWrites();
    }

    void RayTracingPipelinePackage::updateDescriptorSetWrites(uint32_t frameIndex) {
        rtDescrSet_.updateDescriptorSetWrites(frameIndex);
    }

} // namespace Lynn::Core
