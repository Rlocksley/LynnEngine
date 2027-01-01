#include "DescriptorPool.hpp"
#include "Device.hpp"

namespace Lynn::Core {

    SceneDescriptorPool::SceneDescriptorPool(
        uint32_t maxSets,
        uint32_t maxUniforms,
        uint32_t maxStorages,
        uint32_t maxSamplers,
        uint32_t maxStorageImages,
        uint32_t maxAccelStructs) {
        std::array<VkDescriptorPoolSize, 6> sizes{};
        sizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,                         std::max(1u, maxUniforms)};
        sizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,                         std::max(1u, maxStorages)};
        sizes[2] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,                 std::max(1u, maxSamplers)};
        sizes[3] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,                          std::max(1u, maxStorageImages)};
        sizes[4] = {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,             std::max(1u, maxAccelStructs)};
        sizes[5] = {VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV,  std::max(1u, maxAccelStructs)};

        VkDescriptorPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT |
                   VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        ci.maxSets = std::max(1u, maxSets);
        ci.poolSizeCount = static_cast<uint32_t>(sizes.size());
        ci.pPoolSizes = sizes.data();

        LYNN_CHECK_VULKAN(
            vkCreateDescriptorPool(vkDevice, &ci, nullptr, &pool_),
            "SceneDescriptorPool", "vkCreateDescriptorPool");
    }

    SceneDescriptorPool::~SceneDescriptorPool() {
        if (pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(vkDevice, pool_, nullptr);
            pool_ = VK_NULL_HANDLE;
        }
    }

} // namespace Lynn::Core
