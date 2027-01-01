#include "DescriptorSet.hpp"
#include "DescriptorPool.hpp"
#include "Device.hpp"

namespace Lynn::Core {

    DescriptorSet::~DescriptorSet() {
        resetVulkanObjects();
    }

    void DescriptorSet::resetVulkanObjects() {
        if (pipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(vkDevice, pipelineLayout_, nullptr);
            pipelineLayout_ = VK_NULL_HANDLE;
        }
        if (ownerPool_ != VK_NULL_HANDLE && sets_[0] != VK_NULL_HANDLE) {
            vkFreeDescriptorSets(vkDevice, ownerPool_, MAX_FRAMES_IN_FLIGHT, sets_.data());
            sets_.fill(VK_NULL_HANDLE);
        }
        if (layout_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(vkDevice, layout_, nullptr);
            layout_ = VK_NULL_HANDLE;
        }
        ownerPool_ = VK_NULL_HANDLE;
    }

    DescriptorSet& DescriptorSet::addUniformBuffer(uint32_t binding, const IBufferResource& buffer, VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::Buffer;
        e.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        e.stages = stages;
        e.count = 1u;
        e.buffer = &buffer;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addStorageBuffer(uint32_t binding, const IBufferResource& buffer, VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::Buffer;
        e.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        e.stages = stages;
        e.count = 1u;
        e.buffer = &buffer;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addAccelerationStructurePerFrame(
        uint32_t binding,
        const std::array<VkAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT>& accelStructs,
        VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::AccelerationStructure;
        e.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        e.stages = stages;
        e.count = 1u;
        e.bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        e.accelStructs = &accelStructs;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addPartitionedAccelerationStructurePerFrame(
        uint32_t binding,
        const std::array<VkDeviceAddress, MAX_FRAMES_IN_FLIGHT>& ptlasAddresses,
        VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::PartitionedAccelerationStructure;
        e.type = VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV;
        e.stages = stages;
        e.count = 1u;
        e.bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        e.ptlasAddresses = &ptlasAddresses;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addStorageImage(
        uint32_t binding,
        const VkImageView& imageView,
        VkImageLayout layout,
        VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::StorageImage;
        e.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        e.stages = stages;
        e.count = 1u;
        e.bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        e.imageView = &imageView;
        e.imageLayout = layout;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addSampledImage(
        uint32_t binding,
        const VkSampler& sampler,
        const VkImageView& imageView,
        VkImageLayout layout,
        VkShaderStageFlags stages) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::SampledImage;
        e.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        e.stages = stages;
        e.count = 1u;
        e.bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        e.sampler = &sampler;
        e.imageView = &imageView;
        e.imageLayout = layout;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addTextureVector(
        uint32_t binding,
        const std::vector<std::shared_ptr<Texture>>& textures,
        uint32_t maxCount,
        VkShaderStageFlags stages,
        bool updateAfterBind) {
        BindingEntry e{};
        e.binding = binding;
        e.kind = ResourceKind::TextureVector;
        e.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        e.stages = stages;
        e.count = maxCount;
        e.bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                         (updateAfterBind ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0u);
        e.textureVec = &textures;
        bindings_.push_back(e);
        return *this;
    }

    DescriptorSet& DescriptorSet::addPushConstantRange(VkShaderStageFlags stages, uint32_t offset, uint32_t size) {
        VkPushConstantRange r{};
        r.stageFlags = stages;
        r.offset = offset;
        r.size = size;
        pushConstantRanges_.push_back(r);
        return *this;
    }

    void DescriptorSet::build() {
        resetVulkanObjects();
        LYNN_ASSERT(gActiveDescriptorPool != VK_NULL_HANDLE,
            "DescriptorSet", "build", "No active SceneDescriptorPool bound via ScopedDescriptorPool.");
        ownerPool_ = gActiveDescriptorPool;

        std::vector<VkDescriptorSetLayoutBinding> vkBindings(bindings_.size());
        std::vector<VkDescriptorBindingFlags> vkFlags(bindings_.size());
        bool hasUpdateAfterBind = false;

        for (size_t i = 0; i < bindings_.size(); ++i) {
            vkBindings[i].binding = bindings_[i].binding;
            vkBindings[i].descriptorType = bindings_[i].type;
            vkBindings[i].descriptorCount = bindings_[i].count;
            vkBindings[i].stageFlags = bindings_[i].stages;
            vkFlags[i] = bindings_[i].bindingFlags;
            if ((vkFlags[i] & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) != 0u) {
                hasUpdateAfterBind = true;
            }
        }

        VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
        flagsInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        flagsInfo.bindingCount = static_cast<uint32_t>(vkFlags.size());
        flagsInfo.pBindingFlags = vkFlags.data();

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.pNext = &flagsInfo;
        layoutInfo.flags = hasUpdateAfterBind ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0u;
        layoutInfo.bindingCount = static_cast<uint32_t>(vkBindings.size());
        layoutInfo.pBindings = vkBindings.data();

        LYNN_CHECK_VULKAN(
            vkCreateDescriptorSetLayout(vkDevice, &layoutInfo, nullptr, &layout_),
            "DescriptorSet::build", "vkCreateDescriptorSetLayout");

        std::array<VkDescriptorSetLayout, MAX_FRAMES_IN_FLIGHT> layouts{};
        layouts.fill(layout_);

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = ownerPool_;
        allocInfo.descriptorSetCount = MAX_FRAMES_IN_FLIGHT;
        allocInfo.pSetLayouts = layouts.data();

        LYNN_CHECK_VULKAN(
            vkAllocateDescriptorSets(vkDevice, &allocInfo, sets_.data()),
            "DescriptorSet::build", "vkAllocateDescriptorSets");

        VkPipelineLayoutCreateInfo plInfo{};
        plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plInfo.setLayoutCount = 1u;
        plInfo.pSetLayouts = &layout_;
        plInfo.pushConstantRangeCount = static_cast<uint32_t>(pushConstantRanges_.size());
        plInfo.pPushConstantRanges = pushConstantRanges_.data();

        LYNN_CHECK_VULKAN(
            vkCreatePipelineLayout(vkDevice, &plInfo, nullptr, &pipelineLayout_),
            "DescriptorSet::build", "vkCreatePipelineLayout");

        updateDescriptorSetWrites();
    }

    void DescriptorSet::updateDescriptorSetWrites() {
        for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
            updateDescriptorSetWrites(f);
        }
    }

    void DescriptorSet::updateDescriptorSetWrites(uint32_t frameIndex) {
        if (sets_[frameIndex] == VK_NULL_HANDLE) return;

        std::vector<VkWriteDescriptorSet> writes;
        std::deque<VkDescriptorBufferInfo> bufInfos;
        std::deque<VkDescriptorImageInfo> imgInfos;
        std::deque<std::vector<VkDescriptorImageInfo>> imgVecInfos;
        std::deque<VkWriteDescriptorSetAccelerationStructureKHR> asInfos;
        std::deque<VkWriteDescriptorSetPartitionedAccelerationStructureNV> ptlasInfos;

        for (const auto& e : bindings_) {
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = sets_[frameIndex];
            w.dstBinding = e.binding;
            w.descriptorType = e.type;
            w.descriptorCount = e.count;

            switch (e.kind) {
                case ResourceKind::Buffer: {
                    VkDescriptorBufferInfo bi{};
                    bi.buffer = e.buffer->getVkBuffer(frameIndex);
                    bi.offset = 0u;
                    bi.range = VK_WHOLE_SIZE;
                    bufInfos.push_back(bi);
                    w.pBufferInfo = &bufInfos.back();
                    writes.push_back(w);
                    break;
                }
                case ResourceKind::AccelerationStructure: {
                    if ((*e.accelStructs)[frameIndex] == VK_NULL_HANDLE) break;
                    VkWriteDescriptorSetAccelerationStructureKHR asi{};
                    asi.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                    asi.accelerationStructureCount = 1u;
                    asi.pAccelerationStructures = &(*e.accelStructs)[frameIndex];
                    asInfos.push_back(asi);
                    w.pNext = &asInfos.back();
                    writes.push_back(w);
                    break;
                }
                case ResourceKind::PartitionedAccelerationStructure: {
                    if ((*e.ptlasAddresses)[frameIndex] == 0u) break;
                    VkWriteDescriptorSetPartitionedAccelerationStructureNV pt{};
                    pt.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_PARTITIONED_ACCELERATION_STRUCTURE_NV;
                    pt.accelerationStructureCount = 1u;
                    pt.pAccelerationStructures = &(*e.ptlasAddresses)[frameIndex];
                    ptlasInfos.push_back(pt);
                    w.pNext = &ptlasInfos.back();
                    writes.push_back(w);
                    break;
                }
                case ResourceKind::StorageImage: {
                    if (*e.imageView == VK_NULL_HANDLE) break;
                    VkDescriptorImageInfo ii{};
                    ii.imageView = *e.imageView;
                    ii.imageLayout = e.imageLayout;
                    imgInfos.push_back(ii);
                    w.pImageInfo = &imgInfos.back();
                    writes.push_back(w);
                    break;
                }
                case ResourceKind::SampledImage: {
                    if (*e.imageView == VK_NULL_HANDLE || *e.sampler == VK_NULL_HANDLE) break;
                    VkDescriptorImageInfo ii{};
                    ii.sampler = *e.sampler;
                    ii.imageView = *e.imageView;
                    ii.imageLayout = e.imageLayout;
                    imgInfos.push_back(ii);
                    w.pImageInfo = &imgInfos.back();
                    writes.push_back(w);
                    break;
                }
                case ResourceKind::TextureVector: {
                    const auto& vec = *e.textureVec;
                    const uint32_t n = std::min(e.count, static_cast<uint32_t>(vec.size()));
                    if (n == 0u) break;
                    imgVecInfos.emplace_back();
                    auto& arr = imgVecInfos.back();
                    arr.resize(n);
                    for (uint32_t i = 0; i < n; ++i) {
                        LYNN_ASSERT(vec[i] != nullptr, "DescriptorSet", "updateDescriptorSetWrites", "Null texture slot.");
                        arr[i].sampler = vec[i]->vkSampler;
                        arr[i].imageView = vec[i]->vkImageView;
                        arr[i].imageLayout = vec[i]->parameters.sampledLayout;
                    }
                    w.descriptorCount = n;
                    w.pImageInfo = arr.data();
                    writes.push_back(w);
                    break;
                }
            }
        }

        if (!writes.empty()) {
            vkUpdateDescriptorSets(vkDevice, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
        }
    }

} // namespace Lynn::Core
