#pragma once

#include "Global.hpp"
#include "Allocator.hpp"
#include "Device.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    template<typename T>
    struct Buffer {
        uint32_t size{0u};
        VkDeviceSize byteSize{0u};
        VkBufferUsageFlags usage{0u};
        VkBuffer vkBuffer{VK_NULL_HANDLE};
        VmaAllocation vmaAllocation{VK_NULL_HANDLE};
        VmaAllocationInfo vmaAllocationInfo{};
        VkDeviceAddress address{0u};

        Buffer() = default;

        explicit Buffer(uint32_t elementCount, VkBufferUsageFlags bufferUsage, VkDeviceSize minAlignment = 0u)
            : size(elementCount),
              byteSize(static_cast<VkDeviceSize>(sizeof(T)) * std::max(1u, elementCount)),
              usage(bufferUsage) {
            VkBufferCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            ci.size = byteSize;
            ci.usage = usage;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            if ((usage & VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR) != 0u) {
                // Dedicated allocation for the SBT so it never shares GPU pages with BLAS/TLAS/SSBO buffers
                allocInfo.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
            } else if ((usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) != 0u &&
                       vmaAsStoragePool != VK_NULL_HANDLE) {
                // Isolated VMA pool for BLAS/TLAS storage (scales to thousands of BLASes with zero page aliasing)
                allocInfo.pool = vmaAsStoragePool;
            }

            if (minAlignment > 1u) {
                LYNN_CHECK_VULKAN(
                    vmaCreateBufferWithAlignment(
                        vmaAllocator, &ci, &allocInfo, minAlignment,
                        &vkBuffer, &vmaAllocation, &vmaAllocationInfo),
                    "Buffer::Buffer", "vmaCreateBufferWithAlignment");
            } else {
                LYNN_CHECK_VULKAN(
                    vmaCreateBuffer(
                        vmaAllocator, &ci, &allocInfo,
                        &vkBuffer, &vmaAllocation, &vmaAllocationInfo),
                    "Buffer::Buffer", "vmaCreateBuffer");
            }

            if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
                VkBufferDeviceAddressInfo addrInfo{};
                addrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                addrInfo.buffer = vkBuffer;
                address = vkGetBufferDeviceAddress(vkDevice, &addrInfo);
                LYNN_ASSERT(address != 0u, "Buffer", "Buffer", "vkGetBufferDeviceAddress returned 0.");
            }
        }

        ~Buffer() { destroy(); }

        void destroy() {
            if (vkBuffer != VK_NULL_HANDLE && vmaAllocation != VK_NULL_HANDLE) {
                vmaDestroyBuffer(vmaAllocator, vkBuffer, vmaAllocation);
            }
            vkBuffer = VK_NULL_HANDLE;
            vmaAllocation = VK_NULL_HANDLE;
            address = 0u;
            size = 0u;
            byteSize = 0u;
        }

        Buffer(const Buffer&) = delete;
        Buffer& operator=(const Buffer&) = delete;

        Buffer(Buffer&& other) noexcept
            : size(other.size), byteSize(other.byteSize), usage(other.usage),
              vkBuffer(other.vkBuffer), vmaAllocation(other.vmaAllocation),
              vmaAllocationInfo(other.vmaAllocationInfo), address(other.address) {
            other.vkBuffer = VK_NULL_HANDLE;
            other.vmaAllocation = VK_NULL_HANDLE;
            other.address = 0u;
            other.size = 0u;
            other.byteSize = 0u;
        }

        Buffer& operator=(Buffer&& other) noexcept {
            if (this != &other) {
                destroy();
                size = other.size;
                byteSize = other.byteSize;
                usage = other.usage;
                vkBuffer = other.vkBuffer;
                vmaAllocation = other.vmaAllocation;
                vmaAllocationInfo = other.vmaAllocationInfo;
                address = other.address;
                other.vkBuffer = VK_NULL_HANDLE;
                other.vmaAllocation = VK_NULL_HANDLE;
                other.address = 0u;
                other.size = 0u;
                other.byteSize = 0u;
            }
            return *this;
        }
    };

    template<typename T>
    struct BufferRanges : public Buffer<T> {
        struct Range {
            uint32_t offset{0u};
            uint32_t size{0u};
        };

        uint32_t currentTop{0u};
        std::vector<Range> freeRanges;

        explicit BufferRanges(uint32_t count, VkBufferUsageFlags usage)
            : Buffer<T>(count, usage) {}

        Range allocate(uint32_t count) {
            LYNN_ASSERT(count > 0u, "BufferRanges", "allocate", "Range size must be > 0.");
            for (size_t i = 0; i < freeRanges.size(); ++i) {
                if (freeRanges[i].size < count) continue;
                const Range res{freeRanges[i].offset, count};
                if (freeRanges[i].size == count) {
                    freeRanges.erase(freeRanges.begin() + static_cast<ptrdiff_t>(i));
                } else {
                    freeRanges[i].offset += count;
                    freeRanges[i].size -= count;
                }
                return res;
            }
            LYNN_ASSERT(currentTop <= this->size && count <= this->size - currentTop,
                "BufferRanges", "allocate", "BufferRanges capacity exceeded.");
            const Range res{currentTop, count};
            currentTop += count;
            return res;
        }

        void free(Range range) {
            LYNN_ASSERT(range.size > 0u && range.offset <= this->size && range.size <= this->size - range.offset,
                "BufferRanges", "free", "Invalid BufferRanges range.");
            freeRanges.push_back(range);
            std::sort(freeRanges.begin(), freeRanges.end(),
                [](const Range& a, const Range& b) { return a.offset < b.offset; });

            std::vector<Range> merged;
            merged.reserve(freeRanges.size());
            for (const Range r : freeRanges) {
                if (!merged.empty() && merged.back().offset + merged.back().size == r.offset) {
                    merged.back().size += r.size;
                } else {
                    merged.push_back(r);
                }
            }
            if (!merged.empty() && merged.back().offset + merged.back().size == currentTop) {
                currentTop = merged.back().offset;
                merged.pop_back();
            }
            freeRanges = std::move(merged);
        }
    };

    template<typename T>
    struct BufferInterface {
        uint32_t size{0u};
        VkBufferUsageFlags usage{0u};
        VkBuffer vkBuffer{VK_NULL_HANDLE};
        VmaAllocation vmaAllocation{VK_NULL_HANDLE};
        VmaAllocationInfo vmaAllocationInfo{};
        T* pMemory{nullptr};
        VkDeviceAddress address{0u};

        BufferInterface() = default;

        explicit BufferInterface(uint32_t elementCount, VkBufferUsageFlags bufferUsage, VkDeviceSize minAlignment = 0u)
            : size(elementCount), usage(bufferUsage) {
            VkBufferCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            ci.size = static_cast<VkDeviceSize>(sizeof(T)) * std::max(1u, elementCount);
            ci.usage = usage;
            ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo allocInfo{};
            allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
            allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                              VMA_ALLOCATION_CREATE_MAPPED_BIT;
            allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            if (minAlignment > 1u) {
                LYNN_CHECK_VULKAN(
                    vmaCreateBufferWithAlignment(
                        vmaAllocator, &ci, &allocInfo, minAlignment,
                        &vkBuffer, &vmaAllocation, &vmaAllocationInfo),
                    "BufferInterface::BufferInterface", "vmaCreateBufferWithAlignment");
            } else {
                LYNN_CHECK_VULKAN(
                    vmaCreateBuffer(
                        vmaAllocator, &ci, &allocInfo,
                        &vkBuffer, &vmaAllocation, &vmaAllocationInfo),
                    "BufferInterface::BufferInterface", "vmaCreateBuffer");
            }

            pMemory = static_cast<T*>(vmaAllocationInfo.pMappedData);
            if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
                VkBufferDeviceAddressInfo addrInfo{};
                addrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                addrInfo.buffer = vkBuffer;
                address = vkGetBufferDeviceAddress(vkDevice, &addrInfo);
            }
        }

        ~BufferInterface() { destroy(); }

        void destroy() {
            if (vkBuffer != VK_NULL_HANDLE && vmaAllocation != VK_NULL_HANDLE) {
                vmaDestroyBuffer(vmaAllocator, vkBuffer, vmaAllocation);
            }
            vkBuffer = VK_NULL_HANDLE;
            vmaAllocation = VK_NULL_HANDLE;
            pMemory = nullptr;
            address = 0u;
            size = 0u;
        }

        BufferInterface(const BufferInterface&) = delete;
        BufferInterface& operator=(const BufferInterface&) = delete;

        BufferInterface(BufferInterface&& other) noexcept
            : size(other.size), usage(other.usage), vkBuffer(other.vkBuffer),
              vmaAllocation(other.vmaAllocation), vmaAllocationInfo(other.vmaAllocationInfo),
              pMemory(other.pMemory), address(other.address) {
            other.vkBuffer = VK_NULL_HANDLE;
            other.vmaAllocation = VK_NULL_HANDLE;
            other.pMemory = nullptr;
            other.address = 0u;
            other.size = 0u;
        }

        BufferInterface& operator=(BufferInterface&& other) noexcept {
            if (this != &other) {
                destroy();
                size = other.size;
                usage = other.usage;
                vkBuffer = other.vkBuffer;
                vmaAllocation = other.vmaAllocation;
                vmaAllocationInfo = other.vmaAllocationInfo;
                pMemory = other.pMemory;
                address = other.address;
                other.vkBuffer = VK_NULL_HANDLE;
                other.vmaAllocation = VK_NULL_HANDLE;
                other.pMemory = nullptr;
                other.address = 0u;
                other.size = 0u;
            }
            return *this;
        }

        template<typename Cmd>
        void recordCopyTo(const Buffer<T>& dst, uint32_t copyCount, const Cmd& cmd,
                          uint32_t srcOffset = 0u, uint32_t dstOffset = 0u) const {
            if (copyCount == 0u) return;
            VkBufferCopy region{};
            region.srcOffset = static_cast<VkDeviceSize>(sizeof(T)) * srcOffset;
            region.dstOffset = static_cast<VkDeviceSize>(sizeof(T)) * dstOffset;
            region.size = static_cast<VkDeviceSize>(sizeof(T)) * copyCount;
            vkCmdCopyBuffer(cmd.vkCommandBuffer, vkBuffer, dst.vkBuffer, 1u, &region);
        }
    };

    class IBufferResource {
    public:
        virtual ~IBufferResource() = default;
        virtual VkBuffer getVkBuffer(uint32_t frameIndex) const = 0;
        virtual VkBufferUsageFlags getVkBufferUsage() const = 0;
    };

    template<typename T>
    class BufferGpu final : public IBufferResource {
    public:
        explicit BufferGpu(uint32_t count, VkBufferUsageFlags usage,
                           VkDeviceSize minAlignment = 0u,
                           uint32_t bufferCount = MAX_FRAMES_IN_FLIGHT) {
            const uint32_t n = std::max(1u, bufferCount);
            buffers_.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                buffers_.emplace_back(count, usage, minAlignment);
            }
        }

        VkBuffer getVkBuffer(uint32_t frameIndex) const override {
            return buffers_[frameIndex % buffers_.size()].vkBuffer;
        }
        VkBufferUsageFlags getVkBufferUsage() const override { return buffers_[0].usage; }
        VkDeviceAddress getVkDeviceAddress(uint32_t frameIndex) const {
            return buffers_[frameIndex % buffers_.size()].address;
        }
        const Buffer<T>& getBuffer(uint32_t frameIndex) const {
            return buffers_[frameIndex % buffers_.size()];
        }
        uint32_t getSize() const { return buffers_[0].size; }

    private:
        std::vector<Buffer<T>> buffers_;
    };

    // Per-frame host-visible mapped storage buffer (for zero-stall GPU->CPU atomic telemetry readback!)
    template<typename T>
    class BufferHostGpu final : public IBufferResource {
    public:
        explicit BufferHostGpu(uint32_t count, VkBufferUsageFlags usage,
                               VkDeviceSize minAlignment = 0u)
            : buffers_(makeHost(count, usage, minAlignment, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})) {}

        VkBuffer getVkBuffer(uint32_t frameIndex) const override {
            return buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].vkBuffer;
        }
        VkBufferUsageFlags getVkBufferUsage() const override { return buffers_[0].usage; }
        T* data(uint32_t frameIndex) { return buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].pMemory; }
        const T* data(uint32_t frameIndex) const { return buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].pMemory; }
        uint32_t getSize() const { return buffers_[0].size; }

    private:
        template<size_t... I>
        static std::array<BufferInterface<T>, MAX_FRAMES_IN_FLIGHT> makeHost(
            uint32_t n, VkBufferUsageFlags u, VkDeviceSize align, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), BufferInterface<T>(n, u, align))...}};
        }

        std::array<BufferInterface<T>, MAX_FRAMES_IN_FLIGHT> buffers_;
    };

    template<typename T>
    class BufferGpuIndexed final : public IBufferResource {
    public:
        explicit BufferGpuIndexed(uint32_t count, VkBufferUsageFlags usage)
            : buffers_(makeGpu(count, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})),
              capacity_(count) {}

        VkBuffer getVkBuffer(uint32_t frameIndex) const override { return buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].vkBuffer; }
        VkBufferUsageFlags getVkBufferUsage() const override { return buffers_[0].usage; }
        VkDeviceAddress getVkDeviceAddress(uint32_t frameIndex = 0u) const { return buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].address; }
        uint32_t capacity() const { return capacity_; }

        uint32_t allocate() {
            if (!freeIndices_.empty()) {
                const uint32_t id = freeIndices_.back();
                freeIndices_.pop_back();
                return id;
            }
            LYNN_ASSERT(nextIndex_ < capacity_, "BufferGpuIndexed", "allocate", "Capacity exceeded.");
            return nextIndex_++;
        }

        void free(uint32_t index) {
            LYNN_ASSERT(index < nextIndex_, "BufferGpuIndexed", "free", "Index out of range.");
            freeIndices_.push_back(index);
        }

        template<typename Cmd>
        void recordCopyFrom(uint32_t frameIndex, const BufferInterface<T>& src, uint32_t srcOffset,
                            uint32_t dstIndex, uint32_t count, const Cmd& cmd) const {
            if (count == 0u) return;
            LYNN_ASSERT(dstIndex + count <= capacity_, "BufferGpuIndexed", "recordCopyFrom", "Out of bounds.");
            VkBufferCopy copy{};
            copy.srcOffset = static_cast<VkDeviceSize>(srcOffset) * sizeof(T);
            copy.dstOffset = static_cast<VkDeviceSize>(dstIndex) * sizeof(T);
            copy.size = static_cast<VkDeviceSize>(count) * sizeof(T);
            vkCmdCopyBuffer(cmd.vkCommandBuffer, src.vkBuffer, buffers_[frameIndex % MAX_FRAMES_IN_FLIGHT].vkBuffer, 1u, &copy);
        }

    private:
        template<size_t... I>
        static std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> makeGpu(uint32_t n, VkBufferUsageFlags u, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), Buffer<T>(n, u))...}};
        }

        std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> buffers_;
        uint32_t capacity_{0u};
        uint32_t nextIndex_{0u};
        std::vector<uint32_t> freeIndices_;
    };

    template<typename T>
    struct DualBuffer final : public IBufferResource {
        std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> sizeCpuCount{};
        std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> sizeGpuCount{};
        std::array<std::vector<T>, MAX_FRAMES_IN_FLIGHT> bufferCpu;
        std::array<BufferInterface<T>, MAX_FRAMES_IN_FLIGHT> staging;
        std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> gpu;
        uint32_t capacity{0u};

        explicit DualBuffer(uint32_t count, VkBufferUsageFlags usage)
            : bufferCpu(makeCpu(count, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})),
              staging(makeStaging(count, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})),
              gpu(makeGpu(count, usage, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})),
              capacity(count) {}

        VkBuffer getVkBuffer(uint32_t frameIndex) const override { return gpu[frameIndex].vkBuffer; }
        VkBufferUsageFlags getVkBufferUsage() const override { return gpu[0].usage; }

        uint32_t sizeCpu(uint32_t frameIndex) const { return sizeCpuCount[frameIndex]; }
        uint32_t sizeGpu(uint32_t frameIndex) const { return sizeGpuCount[frameIndex]; }
        void clearCpu(uint32_t frameIndex) { sizeCpuCount[frameIndex] = 0u; }

        void push_back(uint32_t frameIndex, const T& elem) {
            LYNN_ASSERT(sizeCpuCount[frameIndex] < capacity, "DualBuffer", "push_back", "Capacity overflow.");
            bufferCpu[frameIndex][sizeCpuCount[frameIndex]++] = elem;
        }

        void writeRange(uint32_t frameIndex, const T* data, uint32_t count) {
            LYNN_ASSERT(count <= capacity, "DualBuffer", "writeRange", "Capacity overflow.");
            if (count > 0u) {
                std::memcpy(bufferCpu[frameIndex].data(), data, sizeof(T) * count);
            }
            sizeCpuCount[frameIndex] = count;
        }

        template<typename Cmd>
        void copyToGpu(uint32_t frameIndex, const Cmd& cmd) {
            const uint32_t count = sizeCpuCount[frameIndex];
            sizeGpuCount[frameIndex] = count;
            if (count > 0u) {
                std::memcpy(staging[frameIndex].pMemory, bufferCpu[frameIndex].data(), sizeof(T) * count);
                staging[frameIndex].recordCopyTo(gpu[frameIndex], count, cmd);
            }
            sizeCpuCount[frameIndex] = 0u;
        }

    private:
        template<size_t... I>
        static std::array<std::vector<T>, MAX_FRAMES_IN_FLIGHT> makeCpu(uint32_t n, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), std::vector<T>(n))...}};
        }
        template<size_t... I>
        static std::array<BufferInterface<T>, MAX_FRAMES_IN_FLIGHT> makeStaging(uint32_t n, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), BufferInterface<T>(n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))...}};
        }
        template<size_t... I>
        static std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> makeGpu(uint32_t n, VkBufferUsageFlags u, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), Buffer<T>(n, u | VK_BUFFER_USAGE_TRANSFER_DST_BIT))...}};
        }
    };

    template<typename T>
    struct SlotBuffer final : public IBufferResource {
        uint32_t highWater{0u};
        uint32_t capacity{0u};
        std::vector<uint32_t> freeSlots;
        std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> gpu;

        explicit SlotBuffer(uint32_t count, VkBufferUsageFlags usage)
            : capacity(count),
              gpu(makeGpu(count, usage, std::make_index_sequence<MAX_FRAMES_IN_FLIGHT>{})) {}

        VkBuffer getVkBuffer(uint32_t frameIndex) const override { return gpu[frameIndex].vkBuffer; }
        VkBufferUsageFlags getVkBufferUsage() const override { return gpu[0].usage; }

        uint32_t allocate() {
            if (!freeSlots.empty()) {
                const uint32_t id = freeSlots.back();
                freeSlots.pop_back();
                return id;
            }
            LYNN_ASSERT(highWater < capacity, "SlotBuffer", "allocate", "SlotBuffer capacity exceeded.");
            return highWater++;
        }

        void free(uint32_t id) {
            LYNN_ASSERT(id < highWater, "SlotBuffer", "free", "Slot id out of range.");
            freeSlots.push_back(id);
        }

        uint32_t size() const { return highWater; }

    private:
        template<size_t... I>
        static std::array<Buffer<T>, MAX_FRAMES_IN_FLIGHT> makeGpu(uint32_t n, VkBufferUsageFlags u, std::index_sequence<I...>) {
            return {{(static_cast<void>(I), Buffer<T>(n, u))...}};
        }
    };

} // namespace Lynn::Core
