#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"
#include "Allocator.hpp"
#include "DeferredDeletionQueue.hpp"

namespace Lynn::Core {

    struct ClasStreamingStats {
        uint32_t totalPages{0u};
        uint32_t residentPages{0u};
        uint32_t pinnedPages{0u};
        uint64_t poolUsedBytes{0u};
        uint64_t poolBudgetBytes{0u};
        float    fragmentationRatio{0.0f};
        uint64_t pageIns{0u};
        uint64_t pageEvictions{0u};
        uint64_t moveObjectsCompactions{0u};
    };

    // Tier 5 Fixed-Budget VRAM CLAS Page Pool & Hardware MOVE_OBJECTS_NV Defragmenter.
    // Manages resident coarse DAG root tails (pinned) and streamable fine Triangle-CLAS pages
    // inside a fixed VRAM slab pool, enforcing strict VRAM budgets via LRU eviction and live
    // hardware VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV compaction!
    class ClasStreamingPool {
    public:
        struct SlabRange {
            VkDeviceSize offset{0u};
            VkDeviceSize size{0u};
        };

        struct ClasPage {
            uint32_t pageId{INVALID_INDEX};
            uint32_t geometryInfoId{INVALID_INDEX};
            uint32_t clusterOffset{0u};
            uint32_t clusterCount{0u};
            uint32_t minDagLevel{0u};
            bool     pinned{false};
            bool     resident{false};
            bool     alive{false};
            SlabRange slab{};
            uint64_t lastUsedFrame{0u};
            std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> triInfos;
        };

        explicit ClasStreamingPool(VkDeviceSize poolBudgetBytes = 64ull * 1024ull * 1024ull)
            : budgetBytes_(std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, poolBudgetBytes)),
              clasAlign_(std::max<VkDeviceSize>(128u, clasProps.clusterByteAlignment)) {}

        ~ClasStreamingPool() = default;
        ClasStreamingPool(const ClasStreamingPool&) = delete;
        ClasStreamingPool& operator=(const ClasStreamingPool&) = delete;

        void setBudgetBytes(VkDeviceSize bytes) {
            budgetBytes_ = std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, bytes);
        }

        // Lazily allocates the fixed VRAM CLAS slab pool on first streamed asset (zero overhead if unused!)
        void ensurePoolAllocated() {
            if (poolBuffer_) return;
            const VramBudgetInfo osBudget = getDeviceLocalVramBudget();
            VkDeviceSize allocBytes = budgetBytes_;
            if (osBudget.exactOsBudget && osBudget.deviceLocalBudgetBytes > 0u) {
                allocBytes = std::min(allocBytes, osBudget.deviceLocalBudgetBytes / 3ull);
            }
            allocBytes = alignUp(std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, allocBytes), clasAlign_);
            budgetBytes_ = allocBytes;

            poolBuffer_ = std::make_unique<Buffer<uint8_t>>(
                static_cast<uint32_t>(allocBytes),
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                clasAlign_);
            freeRanges_.clear();
            freeRanges_.push_back({0u, allocBytes});
            usedBytes_ = 0u;
        }

        uint32_t registerPage(
            uint32_t geometryInfoId,
            uint32_t clusterOffset,
            uint32_t clusterCount,
            uint32_t minDagLevel,
            bool pinned,
            std::vector<VkClusterAccelerationStructureBuildTriangleClusterInfoNV> triInfos) {
            ensurePoolAllocated();
            uint32_t pid = INVALID_INDEX;
            if (!freePageIds_.empty()) {
                pid = freePageIds_.back();
                freePageIds_.pop_back();
            } else {
                pid = static_cast<uint32_t>(pages_.size());
                pages_.emplace_back();
            }
            ClasPage& p = pages_[pid];
            p = ClasPage{};
            p.pageId         = pid;
            p.geometryInfoId = geometryInfoId;
            p.clusterOffset  = clusterOffset;
            p.clusterCount   = clusterCount;
            p.minDagLevel    = minDagLevel;
            p.pinned         = pinned;
            p.resident       = false;
            p.alive          = true;
            p.triInfos       = std::move(triInfos);
            refreshStats();
            return pid;
        }

        void unregisterGeometryPages(uint32_t geometryInfoId, uint32_t frameIndex, DeferredDeletionQueue& deletionQueue) {
            for (auto& p : pages_) {
                if (!p.alive || p.geometryInfoId != geometryInfoId) continue;
                if (p.resident) {
                    const SlabRange freed = p.slab;
                    p.resident = false;
                    p.slab     = {};
                    deletionQueue.enqueue(frameIndex, [this, freed]() { releaseSlab(freed); });
                }
                p.alive = false;
                p.triInfos.clear();
                freePageIds_.push_back(p.pageId);
            }
            refreshStats();
        }

        // Attempts to allocate a contiguous slab for `pageId`, LRU-evicting unpinned pages if needed.
        // Returns true if ready to build into `outDstAddr`, false if budget is saturated by pinned pages.
        bool tryReservePageSlab(
            uint32_t pageId,
            VkDeviceSize requiredBytes,
            uint64_t frameCounter,
            uint32_t frameIndex,
            DeferredDeletionQueue& deletionQueue,
            VkDeviceAddress& outDstAddr,
            std::vector<uint32_t>& outEvictedClusterOffsetsAndCounts) {
            if (pageId >= pages_.size() || !pages_[pageId].alive || !poolBuffer_) return false;
            ensurePoolAllocated();
            const VkDeviceSize alignedBytes = alignUp(std::max<VkDeviceSize>(clasAlign_, requiredBytes), clasAlign_);

            SlabRange slab{};
            while (!allocSlab(alignedBytes, slab)) {
                const uint32_t victim = findLruUnpinnedVictim(pageId);
                if (victim == INVALID_INDEX) return false;
                evictPageImmediate(victim, frameIndex, deletionQueue, outEvictedClusterOffsetsAndCounts);
                // Reclaim immediately only if no in-flight references; deferred release prevents SyncVal races!
                break;
            }
            if (slab.size == 0u) return false;

            auto& p = pages_[pageId];
            p.slab          = slab;
            p.resident      = true;
            p.lastUsedFrame = frameCounter;
            ++stats_.pageIns;
            outDstAddr = poolBuffer_->address + slab.offset;
            refreshStats();
            return true;
        }

        // Records hardware VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV compaction for a batch
        // of live Triangle-CLAS addresses into a contiguous destination region, returning moved output addresses!
        bool recordHardwareMoveCompaction(
            uint32_t frameIndex,
            const std::vector<VkDeviceAddress>& srcClasAddrs,
            VkDeviceSize maxMovedBytes,
            VkDeviceAddress dstImplicitDataAddr,
            VkDeviceAddress dstAddressesArrayAddr,
            VkDeviceAddress scratchAddr,
            const Command& cmd) {
            if (srcClasAddrs.empty() || !rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV) return false;

            const uint32_t count = static_cast<uint32_t>(srcClasAddrs.size());
            BufferInterface<VkClusterAccelerationStructureMoveObjectsInfoNV> infoStaging(
                count,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
            for (uint32_t i = 0u; i < count; ++i) {
                infoStaging.pMemory[i].srcAccelerationStructure = srcClasAddrs[i];
            }

            VkClusterAccelerationStructureMoveObjectsInputNV moveIn{};
            moveIn.sType         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV;
            moveIn.type          = VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_NV;
            moveIn.noMoveOverlap = VK_FALSE; // Safe even when source & destination overlap in poolStorage_!
            moveIn.maxMovedBytes = alignUp(std::max<VkDeviceSize>(clasAlign_, maxMovedBytes), clasAlign_);

            VkClusterAccelerationStructureCommandsInfoNV moveCmd{};
            moveCmd.sType                               = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_COMMANDS_INFO_NV;
            moveCmd.input.sType                         = VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_INPUT_INFO_NV;
            moveCmd.input.maxAccelerationStructureCount = count;
            moveCmd.input.flags                         = 0u;
            moveCmd.input.opType                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV;
            moveCmd.input.opMode                        = VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV;
            moveCmd.input.opInput.pMoveObjects          = &moveIn;
            moveCmd.dstImplicitData                     = dstImplicitDataAddr;
            moveCmd.scratchData                         = scratchAddr;
            moveCmd.dstAddressesArray.deviceAddress     = dstAddressesArrayAddr;
            moveCmd.dstAddressesArray.stride            = sizeof(uint64_t);
            moveCmd.dstAddressesArray.size              = static_cast<VkDeviceSize>(count) * sizeof(uint64_t);
            moveCmd.srcInfosArray.deviceAddress         = infoStaging.address;
            moveCmd.srcInfosArray.stride                = sizeof(VkClusterAccelerationStructureMoveObjectsInfoNV);
            moveCmd.srcInfosArray.size                  = static_cast<VkDeviceSize>(count) *
                                                          sizeof(VkClusterAccelerationStructureMoveObjectsInfoNV);
            moveCmd.srcInfosCount                       = 0u;

            rtProcs.vkCmdBuildClusterAccelerationStructureIndirectNV(cmd.vkCommandBuffer, &moveCmd);
            moveStagingKeepAlive_[frameIndex].push_back(std::move(infoStaging));
            ++stats_.moveObjectsCompactions;
            return true;
        }

        void flushFrameStaging(uint32_t frameIndex) {
            moveStagingKeepAlive_[frameIndex].clear();
        }

        void touchPage(uint32_t pageId, uint64_t frameCounter) {
            if (pageId < pages_.size() && pages_[pageId].alive) {
                pages_[pageId].lastUsedFrame = frameCounter;
            }
        }

        const ClasStreamingStats& getStats() const { return stats_; }
        bool isAllocated() const { return poolBuffer_ != nullptr; }
        VkDeviceAddress getPoolBaseAddress() const { return poolBuffer_ ? poolBuffer_->address : 0u; }

    private:
        bool allocSlab(VkDeviceSize bytes, SlabRange& out) {
            for (size_t i = 0; i < freeRanges_.size(); ++i) {
                if (freeRanges_[i].size >= bytes) {
                    out.offset = freeRanges_[i].offset;
                    out.size   = bytes;
                    freeRanges_[i].offset += bytes;
                    freeRanges_[i].size   -= bytes;
                    if (freeRanges_[i].size == 0u) {
                        freeRanges_.erase(freeRanges_.begin() + static_cast<ptrdiff_t>(i));
                    }
                    usedBytes_ += bytes;
                    return true;
                }
            }
            return false;
        }

        void releaseSlab(SlabRange range) {
            if (range.size == 0u) return;
            if (usedBytes_ >= range.size) usedBytes_ -= range.size;
            freeRanges_.push_back(range);
            std::sort(freeRanges_.begin(), freeRanges_.end(),
                [](const SlabRange& a, const SlabRange& b) { return a.offset < b.offset; });
            // Coalesce adjacent free slabs
            size_t write = 0u;
            for (size_t i = 0; i < freeRanges_.size(); ++i) {
                if (write > 0u && freeRanges_[write - 1u].offset + freeRanges_[write - 1u].size == freeRanges_[i].offset) {
                    freeRanges_[write - 1u].size += freeRanges_[i].size;
                } else {
                    freeRanges_[write++] = freeRanges_[i];
                }
            }
            freeRanges_.resize(write);
            refreshStats();
        }

        uint32_t findLruUnpinnedVictim(uint32_t excludePageId) const {
            uint32_t victim = INVALID_INDEX;
            uint64_t oldest = UINT64_MAX;
            for (const auto& p : pages_) {
                if (!p.alive || !p.resident || p.pinned || p.pageId == excludePageId) continue;
                if (p.lastUsedFrame < oldest) {
                    oldest = p.lastUsedFrame;
                    victim = p.pageId;
                }
            }
            return victim;
        }

        void evictPageImmediate(
            uint32_t pageId,
            uint32_t frameIndex,
            DeferredDeletionQueue& deletionQueue,
            std::vector<uint32_t>& outEvicted) {
            auto& p = pages_[pageId];
            if (!p.resident) return;
            const SlabRange freed = p.slab;
            p.resident = false;
            p.slab     = {};
            outEvicted.push_back(p.clusterOffset);
            outEvicted.push_back(p.clusterCount);
            ++stats_.pageEvictions;
            deletionQueue.enqueue(frameIndex, [this, freed]() { releaseSlab(freed); });
        }

        void refreshStats() {
            uint32_t total = 0u, res = 0u, pin = 0u;
            for (const auto& p : pages_) {
                if (!p.alive) continue;
                ++total;
                if (p.resident) ++res;
                if (p.pinned)   ++pin;
            }
            VkDeviceSize totalFree = 0u, largestFree = 0u;
            for (const auto& r : freeRanges_) {
                totalFree += r.size;
                largestFree = std::max(largestFree, r.size);
            }
            stats_.totalPages         = total;
            stats_.residentPages      = res;
            stats_.pinnedPages        = pin;
            stats_.poolUsedBytes      = usedBytes_;
            stats_.poolBudgetBytes    = budgetBytes_;
            stats_.fragmentationRatio = (totalFree > 0u)
                ? (1.0f - static_cast<float>(largestFree) / static_cast<float>(totalFree))
                : 0.0f;
        }

        VkDeviceSize budgetBytes_{64ull * 1024ull * 1024ull};
        VkDeviceSize clasAlign_{128u};
        VkDeviceSize usedBytes_{0u};
        std::unique_ptr<Buffer<uint8_t>> poolBuffer_;
        std::vector<SlabRange> freeRanges_;
        std::vector<ClasPage>  pages_;
        std::vector<uint32_t>  freePageIds_;
        std::array<std::vector<BufferInterface<VkClusterAccelerationStructureMoveObjectsInfoNV>>, MAX_FRAMES_IN_FLIGHT> moveStagingKeepAlive_;
        ClasStreamingStats stats_{};
    };

} // namespace Lynn::Core
