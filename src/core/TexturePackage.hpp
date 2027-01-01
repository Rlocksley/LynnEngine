#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Texture.hpp"
#include "Allocator.hpp"
#include "DeferredDeletionQueue.hpp"
#include "instance/TextureInstance.hpp"
#include "flecs.h"

namespace Lynn::Core {

    struct TextureStreamingStats {
        uint32_t streamedCount{0u};
        uint32_t highResResidentCount{0u};
        uint32_t lowMipTailCount{0u};
        uint64_t residentHighResBytes{0u};
        uint64_t budgetBytes{0u};
        uint64_t promotions{0u};
        uint64_t demotions{0u};
        uint64_t hostImageCopyUploads{0u};
    };

    class TexturePackage {
    public:
        using TextureEntity = flecs::entity_t;
        using TextureId     = uint32_t;

        explicit TexturePackage(uint32_t maxTextures,
                                VkDeviceSize streamingBudgetBytes = 512ull * 1024ull * 1024ull)
            : maxTextures_(maxTextures),
              textureVec_(maxTextures),
              streamingBudgetBytes_(streamingBudgetBytes) {
            std::shared_ptr<uint8_t[]> whitePixel(new uint8_t[4]{255, 255, 255, 255});
            fallbackCpu_ = TextureCpu(1u, 1u, std::move(whitePixel), VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT, false);
            fallbackTexture_ = std::make_shared<Texture>(
                1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            if (fallbackTexture_->tryUploadHostImageCopy(fallbackCpu_.pixels.get(), 4u)) {
                fallbackCopyPending_ = false;
                ++streamStats_.hostImageCopyUploads;
            }
            std::fill(textureVec_.begin(), textureVec_.end(), fallbackTexture_);
        }

        void setStreamingBudgetBytes(VkDeviceSize bytes) {
            streamingBudgetBytes_ = std::max<VkDeviceSize>(1024ull * 1024ull, bytes);
            streamStats_.budgetBytes = streamingBudgetBytes_;
        }

        void createTexture(TextureEntity entity, TextureCpu&& cpuTex) {
            LYNN_ASSERT(entityToId_.find(entity) == entityToId_.end(),
                "TexturePackage", "createTexture", "Entity already registered as texture.");

            const TextureId id = allocSlot();

            TextureParameters params = makeParams(cpuTex, cpuTex.generateMipmaps && (cpuTex.width > 1u && cpuTex.height > 1u));
            auto tex = std::make_shared<Texture>(
                cpuTex.width, cpuTex.height, cpuTex.vkFormat,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, params);

            const bool hostCopied = tex->tryUploadHostImageCopy(cpuTex.pixels.get(), cpuTex.byteSize());
            textureVec_[id] = std::move(tex);
            if (hostCopied) {
                ++streamStats_.hostImageCopyUploads;
            } else {
                pendingUploads_.push_back({std::move(cpuTex), id});
            }
            entityToId_.emplace(entity, id);
        }

        // Tier 5 Dual-Tier Texture Mip Streaming:
        //   - Immediately uploads & binds a compact <= 64x64 mip tail via VK_EXT_host_image_copy (zero missing texture!)
        //   - Retains full-res CPU image for LRU-budgeted promotion/demotion with UPDATE_AFTER_BIND descriptor swaps!
        void createStreamedTexture(TextureEntity entity, TextureCpu&& fullResCpu, uint32_t lowMipMaxDim = 64u) {
            LYNN_ASSERT(entityToId_.find(entity) == entityToId_.end(),
                "TexturePackage", "createStreamedTexture", "Entity already registered as texture.");

            const TextureId id = allocSlot();
            TextureCpu tailCpu = TextureCpu::buildLowMipTail(fullResCpu, lowMipMaxDim);

            TextureParameters tailParams = makeParams(tailCpu, false);
            auto lowTex = std::make_shared<Texture>(
                tailCpu.width, tailCpu.height, tailCpu.vkFormat,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, tailParams);

            const bool hostCopied = lowTex->tryUploadHostImageCopy(tailCpu.pixels.get(), tailCpu.byteSize());
            textureVec_[id] = lowTex;
            if (hostCopied) {
                ++streamStats_.hostImageCopyUploads;
            } else {
                pendingUploads_.push_back({std::move(tailCpu), id});
            }

            StreamedSlot slot{};
            slot.entity           = entity;
            slot.id               = id;
            slot.fullResCpu       = std::move(fullResCpu);
            slot.lowMipTex        = std::move(lowTex);
            slot.highResBytes     = estimateMipChainBytes(slot.fullResCpu);
            slot.lastTouchedFrame = 0u;
            slot.wantHighRes      = false;
            slot.highResResident  = false;
            streamedSlots_[id]    = std::move(slot);
            entityToId_.emplace(entity, id);
            refreshStreamStats();
        }

        // Marks a streamed texture as wanted at full resolution (e.g. from SpatialCell proximity or GPU mip feedback)
        void touchStreamedTexture(TextureEntity entity, uint64_t frameCounter, bool wantHighRes = true) {
            const auto it = entityToId_.find(entity);
            if (it == entityToId_.end()) return;
            auto sit = streamedSlots_.find(it->second);
            if (sit == streamedSlots_.end()) return;
            sit->second.lastTouchedFrame = frameCounter;
            if (wantHighRes) sit->second.wantHighRes = true;
        }

        // Executes budgeted promotions & LRU demotions to enforce streamingBudgetBytes_ (and OS VK_EXT_memory_budget).
        // Returns true if any bindless descriptor slot changed (UPDATE_AFTER_BIND batch update needed).
        bool tickStreaming(uint32_t frameIndex, uint64_t frameCounter,
                           DeferredDeletionQueue& deletionQueue,
                           uint32_t maxPromotionsPerFrame = 4u) {
            if (streamedSlots_.empty()) return false;

            // Clamp configured budget against live OS VK_EXT_memory_budget (leave 25% headroom for OS/CLAS/PTLAS)
            VkDeviceSize effectiveBudget = streamingBudgetBytes_;
            const VramBudgetInfo osBudget = getDeviceLocalVramBudget();
            if (osBudget.exactOsBudget && osBudget.deviceLocalBudgetBytes > 0u) {
                const VkDeviceSize safeCap = (osBudget.deviceLocalBudgetBytes * 60ull) / 100ull;
                effectiveBudget = std::min(effectiveBudget, safeCap);
            }
            streamStats_.budgetBytes = effectiveBudget;

            bool descriptorsDirty = false;

            // 1. Collect promotion candidates (wanted & not yet resident, newest/most recently touched first)
            std::vector<TextureId> promoCandidates;
            for (const auto& [id, slot] : streamedSlots_) {
                if (slot.wantHighRes && !slot.highResResident) {
                    promoCandidates.push_back(id);
                }
            }
            std::sort(promoCandidates.begin(), promoCandidates.end(), [&](TextureId a, TextureId b) {
                return streamedSlots_[a].lastTouchedFrame > streamedSlots_[b].lastTouchedFrame;
            });

            // 2. Promote up to maxPromotionsPerFrame, LRU-demoting cold resident textures first if needed
            uint32_t promoted = 0u;
            for (TextureId id : promoCandidates) {
                if (promoted >= maxPromotionsPerFrame) break;
                auto& slot = streamedSlots_[id];

                // Evict coldest resident textures until this texture fits cleanly inside effectiveBudget
                while (residentHighResBytes_ + slot.highResBytes > effectiveBudget) {
                    TextureId victim = findColdestResident(id, frameCounter);
                    if (victim == INVALID_INDEX) break;
                    demoteSlot(victim, frameIndex, deletionQueue);
                    descriptorsDirty = true;
                }

                if (residentHighResBytes_ + slot.highResBytes > effectiveBudget && residentHighResBytes_ > 0u) {
                    continue; // Strictly respect VRAM budget even if a single texture exceeds budget!
                }

                TextureParameters params = makeParams(
                    slot.fullResCpu,
                    slot.fullResCpu.generateMipmaps && (slot.fullResCpu.width > 1u && slot.fullResCpu.height > 1u));
                auto hiTex = std::make_shared<Texture>(
                    slot.fullResCpu.width, slot.fullResCpu.height, slot.fullResCpu.vkFormat,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, params);

                const bool hostCopied = hiTex->tryUploadHostImageCopy(
                    slot.fullResCpu.pixels.get(), slot.fullResCpu.byteSize());
                textureVec_[id]      = hiTex;
                slot.highResTex      = std::move(hiTex);
                slot.highResResident = true;
                residentHighResBytes_ += slot.highResBytes;
                ++streamStats_.promotions;

                if (hostCopied) {
                    ++streamStats_.hostImageCopyUploads;
                } else {
                    pendingUploads_.push_back({slot.fullResCpu, id});
                }
                descriptorsDirty = true;
                ++promoted;
            }

            // 3. Enforce budget shrink (e.g. if user lowered budget dynamically at runtime!)
            while (residentHighResBytes_ > effectiveBudget) {
                TextureId victim = findColdestResident(INVALID_INDEX, frameCounter);
                if (victim == INVALID_INDEX) break;
                demoteSlot(victim, frameIndex, deletionQueue);
                descriptorsDirty = true;
            }

            refreshStreamStats();
            return descriptorsDirty;
        }

        bool destroyTexture(TextureEntity entity, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            const auto it = entityToId_.find(entity);
            if (it == entityToId_.end()) return false;

            const TextureId id = it->second;
            entityToId_.erase(it);
            std::erase_if(pendingUploads_, [id](const TextureCpuInstance& inst) { return inst.id == id; });

            auto sit = streamedSlots_.find(id);
            if (sit != streamedSlots_.end()) {
                if (sit->second.highResResident && residentHighResBytes_ >= sit->second.highResBytes) {
                    residentHighResBytes_ -= sit->second.highResBytes;
                }
                std::shared_ptr<Texture> oldLow = std::move(sit->second.lowMipTex);
                std::shared_ptr<Texture> oldHi  = std::move(sit->second.highResTex);
                streamedSlots_.erase(sit);
                if (oldLow) {
                    deletionQueue.enqueue(frameIndex, [t = std::move(oldLow)]() mutable { t.reset(); });
                }
                if (oldHi) {
                    deletionQueue.enqueue(frameIndex, [t = std::move(oldHi)]() mutable { t.reset(); });
                }
            }

            std::shared_ptr<Texture> oldTex = std::move(textureVec_[id]);
            textureVec_[id] = fallbackTexture_;
            freeIds_.push_back(id);

            if (oldTex && oldTex != fallbackTexture_) {
                deletionQueue.enqueue(frameIndex, [tex = std::move(oldTex)]() mutable { tex.reset(); });
            }
            refreshStreamStats();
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
        const TextureStreamingStats& getStreamingStats() const { return streamStats_; }

        TextureId getTextureId(TextureEntity entity) const {
            const auto it = entityToId_.find(entity);
            LYNN_ASSERT(it != entityToId_.end(), "TexturePackage", "getTextureId",
                "Unknown TextureEntity: " + std::to_string(entity));
            return it->second;
        }

    private:
        struct StreamedSlot {
            TextureEntity            entity{0u};
            TextureId                id{0u};
            TextureCpu               fullResCpu{};
            std::shared_ptr<Texture> lowMipTex{};
            std::shared_ptr<Texture> highResTex{};
            uint64_t                 highResBytes{0u};
            uint64_t                 lastTouchedFrame{0u};
            bool                     wantHighRes{false};
            bool                     highResResident{false};
        };

        static TextureParameters makeParams(const TextureCpu& cpuTex, bool genMips) {
            TextureParameters params{};
            params.generateMipmaps  = genMips;
            params.addressModeU     = cpuTex.addressModeU;
            params.addressModeV     = cpuTex.addressModeV;
            params.addressModeW     = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            params.anisotropyEnable = VK_TRUE;
            params.maxAnisotropy    = 16.0f;
            return params;
        }

        static uint64_t estimateMipChainBytes(const TextureCpu& cpu) {
            const uint64_t base = static_cast<uint64_t>(cpu.byteSize());
            return cpu.generateMipmaps ? ((base * 4ull) / 3ull) : base;
        }

        TextureId allocSlot() {
            if (!freeIds_.empty()) {
                const TextureId id = freeIds_.back();
                freeIds_.pop_back();
                return id;
            }
            LYNN_ASSERT(textureCount_ < maxTextures_, "TexturePackage", "allocSlot", "Texture capacity exceeded.");
            return textureCount_++;
        }

        TextureId findColdestResident(TextureId excludeId, uint64_t /*frameCounter*/) const {
            TextureId best = INVALID_INDEX;
            uint64_t oldestFrame = UINT64_MAX;
            for (const auto& [id, slot] : streamedSlots_) {
                if (id == excludeId || !slot.highResResident) continue;
                if (slot.lastTouchedFrame < oldestFrame) {
                    oldestFrame = slot.lastTouchedFrame;
                    best = id;
                }
            }
            return best;
        }

        void demoteSlot(TextureId id, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            auto it = streamedSlots_.find(id);
            if (it == streamedSlots_.end() || !it->second.highResResident) return;
            auto& slot = it->second;
            textureVec_[id] = slot.lowMipTex;
            std::shared_ptr<Texture> oldHi = std::move(slot.highResTex);
            slot.highResResident = false;
            slot.wantHighRes     = false;
            if (residentHighResBytes_ >= slot.highResBytes) {
                residentHighResBytes_ -= slot.highResBytes;
            }
            ++streamStats_.demotions;
            if (oldHi) {
                deletionQueue.enqueue(frameIndex, [t = std::move(oldHi)]() mutable { t.reset(); });
            }
        }

        void refreshStreamStats() {
            streamStats_.streamedCount        = static_cast<uint32_t>(streamedSlots_.size());
            streamStats_.highResResidentCount = 0u;
            streamStats_.lowMipTailCount      = 0u;
            for (const auto& [id, slot] : streamedSlots_) {
                if (slot.highResResident) ++streamStats_.highResResidentCount;
                else ++streamStats_.lowMipTailCount;
            }
            streamStats_.residentHighResBytes = residentHighResBytes_;
            streamStats_.budgetBytes          = streamingBudgetBytes_;
        }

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

        VkDeviceSize streamingBudgetBytes_{512ull * 1024ull * 1024ull};
        uint64_t     residentHighResBytes_{0u};
        std::unordered_map<TextureId, StreamedSlot> streamedSlots_;
        TextureStreamingStats streamStats_{};
    };

} // namespace Lynn::Core
