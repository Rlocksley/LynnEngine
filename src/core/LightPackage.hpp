#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "instance/LightInstance.hpp"
#include "flecs.h"

namespace Lynn::Core {

    // Dense compacted DualBuffer<Light> with O(1) swap-remove so shaders iterate 0..pc.lightCount-1 with zero holes.
    class LightPackage {
    public:
        using LightEntity = flecs::entity_t;

        explicit LightPackage(uint32_t maxLights)
            : maxLights_(maxLights),
              lightBuffer_(maxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
            denseLights_.reserve(64);
            denseEntities_.reserve(64);
        }

        void createLight(LightEntity entity, const Component::Light& comp, uint32_t transformId) {
            const Light gpuLight(comp, transformId);
            const auto it = entityToIndex_.find(entity);
            if (it == entityToIndex_.end()) {
                LYNN_ASSERT(denseLights_.size() < maxLights_, "LightPackage", "createLight", "Light capacity exceeded.");
                const uint32_t idx = static_cast<uint32_t>(denseLights_.size());
                denseLights_.push_back(gpuLight);
                denseEntities_.push_back(entity);
                entityToIndex_.emplace(entity, idx);
            } else {
                denseLights_[it->second] = gpuLight;
            }
            dirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
        }

        void destroyLight(LightEntity entity) {
            const auto it = entityToIndex_.find(entity);
            if (it == entityToIndex_.end()) return;
            const uint32_t idx = it->second;
            const uint32_t lastIdx = static_cast<uint32_t>(denseLights_.size() - 1);
            if (idx != lastIdx) {
                denseLights_[idx] = denseLights_[lastIdx];
                denseEntities_[idx] = denseEntities_[lastIdx];
                entityToIndex_[denseEntities_[idx]] = idx;
            }
            denseLights_.pop_back();
            denseEntities_.pop_back();
            entityToIndex_.erase(it);
            dirtyFrames_ = MAX_FRAMES_IN_FLIGHT;
        }

        void copy(uint32_t frameIndex, const Command& cmd) {
            if (dirtyFrames_ == 0u) return;
            if (!denseLights_.empty()) {
                lightBuffer_.writeRange(frameIndex, denseLights_.data(), static_cast<uint32_t>(denseLights_.size()));
                lightBuffer_.copyToGpu(frameIndex, cmd);
            }
            --dirtyFrames_;
        }

        const DualBuffer<Light>& getLightBuffer() const { return lightBuffer_; }
        uint32_t getLightCount() const { return static_cast<uint32_t>(denseLights_.size()); }

    private:
        uint32_t maxLights_{0u};
        DualBuffer<Light> lightBuffer_;
        std::vector<Light> denseLights_;
        std::vector<LightEntity> denseEntities_;
        std::unordered_map<LightEntity, uint32_t> entityToIndex_;
        uint32_t dirtyFrames_{0u};
    };

} // namespace Lynn::Core
