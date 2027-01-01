#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Texture.hpp"

namespace Lynn::Core {

    class DescriptorSet {
    public:
        DescriptorSet() = default;
        ~DescriptorSet();

        DescriptorSet(const DescriptorSet&) = delete;
        DescriptorSet& operator=(const DescriptorSet&) = delete;

        DescriptorSet& addUniformBuffer(uint32_t binding, const IBufferResource& buffer, VkShaderStageFlags stages);
        DescriptorSet& addStorageBuffer(uint32_t binding, const IBufferResource& buffer, VkShaderStageFlags stages);

        DescriptorSet& addAccelerationStructurePerFrame(
            uint32_t binding,
            const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>& accelStructs,
            VkShaderStageFlags stages);

        DescriptorSet& addPartitionedAccelerationStructurePerFrame(
            uint32_t binding,
            const std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>& ptlasAddresses,
            VkShaderStageFlags stages);

        DescriptorSet& addStorageImage(
            uint32_t binding,
            const VkImageView& imageView,
            VkImageLayout layout,
            VkShaderStageFlags stages);

        DescriptorSet& addSampledImage(
            uint32_t binding,
            const VkSampler& sampler,
            const VkImageView& imageView,
            VkImageLayout layout,
            VkShaderStageFlags stages);

        DescriptorSet& addTextureVector(
            uint32_t binding,
            const std::vector<std::shared_ptr<Texture>>& textures,
            uint32_t maxCount,
            VkShaderStageFlags stages,
            bool updateAfterBind = true);

        DescriptorSet& addPushConstantRange(VkShaderStageFlags stages, uint32_t offset, uint32_t size);

        void build();
        void updateDescriptorSetWrites();
        void updateDescriptorSetWrites(uint32_t frameIndex);

        VkDescriptorSet getVkDescriptorSet(uint32_t frameIndex) const { return sets_[frameIndex]; }
        VkDescriptorSetLayout getVkDescriptorSetLayout() const { return layout_; }
        VkPipelineLayout getVkPipelineLayout() const { return pipelineLayout_; }

    private:
        enum class ResourceKind : uint8_t {
            Buffer,
            AccelerationStructure,
            PartitionedAccelerationStructure,
            StorageImage,
            SampledImage,
            TextureVector
        };

        struct BindingEntry {
            uint32_t binding{0u};
            ResourceKind kind{ResourceKind::Buffer};
            VkDescriptorType type{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
            VkShaderStageFlags stages{0u};
            uint32_t count{1u};
            VkDescriptorBindingFlags bindingFlags{0u};

            const IBufferResource* buffer{nullptr};
            const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>* accelStructs{nullptr};
            const std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>* ptlasAddresses{nullptr};
            const VkSampler* sampler{nullptr};
            const VkImageView* imageView{nullptr};
            VkImageLayout imageLayout{VK_IMAGE_LAYOUT_UNDEFINED};
            const std::vector<std::shared_ptr<Texture>>* textureVec{nullptr};
        };

        void resetVulkanObjects();

        std::vector<BindingEntry> bindings_;
        std::vector<VkPushConstantRange> pushConstantRanges_;
        std::array<VkDescriptorSet, MAX_FRAMES_IN_FLIGHT> sets_{};
        VkDescriptorPool ownerPool_{VK_NULL_HANDLE};
        VkDescriptorSetLayout layout_{VK_NULL_HANDLE};
        VkPipelineLayout pipelineLayout_{VK_NULL_HANDLE};
    };

} // namespace Lynn::Core
