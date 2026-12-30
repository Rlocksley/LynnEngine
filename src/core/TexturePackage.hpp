#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Texture.hpp"
#include "DeferredDeletionQueue.hpp"
#include "instance/TextureInstance.hpp"
#include "flecs.h"

namespace Lynn::Core {

    class TexturePackage {
    public:
        using TextureEntity = flecs::entity_t;
        using TextureId     = uint32_t;

        explicit TexturePackage(uint32_t maxTextures)
            : maxTextures_(maxTextures), textureVec_(maxTextures) {
            std::shared_ptr<uint8_t[]> whitePixel(new uint8_t[4]{255, 255, 255, 255});
            fallbackCpu_ = TextureCpu(1u, 1u, std::move(whitePixel), VK_FORMAT_R8G8B8A8_UNORM);
            fallbackTexture_ = std::make_shared<Texture>(
                1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            std::fill(textureVec_.begin(), textureVec_.end(), fallbackTexture_);
        }

        void createTexture(TextureEntity entity, TextureCpu&& cpuTex) {
            LYNN_ASSERT(entityToId_.find(entity) == entityToId_.end(),
                "TexturePackage", "createTexture", "Entity already registered as texture.");

            TextureId id;
            if (!freeIds_.empty()) {
                id = freeIds_.back();
                freeIds_.pop_back();
            } else {
                LYNN_ASSERT(textureCount_ < maxTextures_, "TexturePackage", "createTexture", "Texture capacity exceeded.");
                id = textureCount_++;
            }

            TextureParameters params{};
            params.generateMipmaps  = cpuTex.generateMipmaps && (cpuTex.width > 1u && cpuTex.height > 1u);
            params.addressModeU     = cpuTex.addressModeU;
            params.addressModeV     = cpuTex.addressModeV;
            params.addressModeW     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            params.anisotropyEnable = VK_TRUE;
            params.maxAnisotropy    = 16.0f;

            auto tex = std::make_shared<Texture>(
                cpuTex.width, cpuTex.height, cpuTex.vkFormat,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, params);

            textureVec_[id] = std::move(tex);
            pendingUploads_.push_back({std::move(cpuTex), id});
            entityToId_.emplace(entity, id);
        }

        bool destroyTexture(TextureEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            const auto it = entityToId_.find(entity);
            if (it == entityToId_.end()) return false;

            const TextureId id = it->second;
            entityToId_.erase(it);
            std::erase_if(pendingUploads_, [id](const TextureCpuInstance& inst) { return inst.id == id; });

            std::shared_ptr<Texture> oldTex = std::move(textureVec_[id]);
            textureVec_[id] = fallbackTexture_;
            freeIds_.push_back(id);

            if (oldTex && oldTex != fallbackTexture_) {
                deletionQueue.enqueue(frameIndex, [tex = std::move(oldTex)]() mutable { tex.reset(); });
            }
            return true;
        }

        void copy(uint32_t frameIndex, const Command& cmd) {
            frameStaging_[frameIndex].clear();

            if (fallbackCopyPending_) {
                BufferInterface<uint8_t> staging(4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
                std::memcpy(staging.pMemory, fallbackCpu_.pixels.get(), 4u);
                fallbackTexture_->recordCopy(cmd.vkCommandBuffer, staging.vkBuffer);
                frameStaging_[frameIndex].push_back(std::move(staging));
                fallbackCopyPending_ = false;
            }

            for (const auto& inst : pendingUploads_) {
                const uint32_t byteCount = static_cast<uint32_t>(inst.texture.byteSize());
                BufferInterface<uint8_t> staging(byteCount, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
                std::memcpy(staging.pMemory, inst.texture.pixels.get(), byteCount);
                textureVec_[inst.id]->recordCopy(cmd.vkCommandBuffer, staging.vkBuffer);
                frameStaging_[frameIndex].push_back(std::move(staging));
            }
            pendingUploads_.clear();
        }

        const std::vector<std::shared_ptr<Texture>>& getTextures() const { return textureVec_; }
        uint32_t getMaxTextures() const { return maxTextures_; }

        TextureId getTextureId(TextureEntity entity) const {
            const auto it = entityToId_.find(entity);
            LYNN_ASSERT(it != entityToId_.end(), "TexturePackage", "getTextureId",
                "Unknown TextureEntity: " + std::to_string(entity));
            return it->second;
        }

    private:
        uint32_t maxTextures_{0u};
        std::vector<std::shared_ptr<Texture>> textureVec_;
        std::shared_ptr<Texture> fallbackTexture_;
        TextureCpu fallbackCpu_;
        bool fallbackCopyPending_{true};
        std::vector<TextureCpuInstance> pendingUploads_;
        std::array<std::vector<BufferInterface<uint8_t>>, MAX_FRAMES_IN_FLIGHT> frameStaging_;
        uint32_t textureCount_{0u};
        std::unordered_map<TextureEntity, TextureId> entityToId_;
        std::vector<TextureId> freeIds_;
    };

} // namespace Lynn::Core
