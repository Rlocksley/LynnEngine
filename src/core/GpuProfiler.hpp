#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Device.hpp"
#include "PhysicalDevice.hpp"

namespace Lynn::Core {

    // GPU timestamp profiler using Vulkan 1.3 vkCmdWriteTimestamp2.
    // Records 7 timestamps per frame: [0]=Start, [1]=PostUploads, [2]=PostDeform, [3]=PostBLAS, [4]=PostTLAS, [5]=PostTraceRays, [6]=PostToneMap.
    class GpuProfiler {
    public:
        static constexpr uint32_t kQueriesPerFrame = 7u;

        struct TimingsMs {
            double uploadMs{0.0};
            double deformMs{0.0};
            double blasMs{0.0};
            double tlasMs{0.0};
            double traceRaysMs{0.0};
            double toneMapMs{0.0};
            double totalMs{0.0};
        };

        GpuProfiler() {
            VkQueryPoolCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount = kQueriesPerFrame * MAX_FRAMES_IN_FLIGHT;
            LYNN_CHECK_VULKAN(
                vkCreateQueryPool(vkDevice, &ci, nullptr, &pool_),
                "GpuProfiler", "vkCreateQueryPool");
            timestampPeriodNs_ = static_cast<double>(vkPhysicalDeviceProperties.limits.timestampPeriod);
        }

        ~GpuProfiler() {
            if (pool_ != VK_NULL_HANDLE) {
                vkDestroyQueryPool(vkDevice, pool_, nullptr);
                pool_ = VK_NULL_HANDLE;
            }
        }

        GpuProfiler(const GpuProfiler&) = delete;
        GpuProfiler& operator=(const GpuProfiler&) = delete;

        void beginFrame(uint32_t frameIndex, VkCommandBuffer cmd) {
            if (hasRecorded_[frameIndex]) {
                uint64_t ts[kQueriesPerFrame]{};
                const VkResult res = vkGetQueryPoolResults(
                    vkDevice, pool_,
                    frameIndex * kQueriesPerFrame, kQueriesPerFrame,
                    sizeof(ts), ts, sizeof(uint64_t),
                    VK_QUERY_RESULT_64_BIT);
                if (res == VK_SUCCESS && timestampPeriodNs_ > 0.0) {
                    const double toMs = timestampPeriodNs_ * 1e-6;
                    auto delta = [&](uint32_t a, uint32_t b) {
                        return (ts[b] >= ts[a]) ? static_cast<double>(ts[b] - ts[a]) * toMs : 0.0;
                    };
                    TimingsMs sample{};
                    sample.uploadMs    = delta(0, 1);
                    sample.deformMs    = delta(1, 2);
                    sample.blasMs      = delta(2, 3);
                    sample.tlasMs      = delta(3, 4);
                    sample.traceRaysMs = delta(4, 5);
                    sample.toneMapMs   = delta(5, 6);
                    sample.totalMs     = delta(0, 6);
                    constexpr double alpha = 0.1;
                    if (!hasSample_) {
                        smoothed_ = sample;
                        hasSample_ = true;
                    } else {
                        smoothed_.uploadMs    = smoothed_.uploadMs    * (1.0 - alpha) + sample.uploadMs    * alpha;
                        smoothed_.deformMs    = smoothed_.deformMs    * (1.0 - alpha) + sample.deformMs    * alpha;
                        smoothed_.blasMs      = smoothed_.blasMs      * (1.0 - alpha) + sample.blasMs      * alpha;
                        smoothed_.tlasMs      = smoothed_.tlasMs      * (1.0 - alpha) + sample.tlasMs      * alpha;
                        smoothed_.traceRaysMs = smoothed_.traceRaysMs * (1.0 - alpha) + sample.traceRaysMs * alpha;
                        smoothed_.toneMapMs   = smoothed_.toneMapMs   * (1.0 - alpha) + sample.toneMapMs   * alpha;
                        smoothed_.totalMs     = smoothed_.totalMs     * (1.0 - alpha) + sample.totalMs     * alpha;
                    }
                }
            }
            vkCmdResetQueryPool(cmd, pool_, frameIndex * kQueriesPerFrame, kQueriesPerFrame);
            mark(frameIndex, cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            hasRecorded_[frameIndex] = true;
        }

        void mark(uint32_t frameIndex, VkCommandBuffer cmd, uint32_t slot, VkPipelineStageFlags2 stage) const {
            vkCmdWriteTimestamp2(cmd, stage, pool_, frameIndex * kQueriesPerFrame + slot);
        }

        TimingsMs getTimings() const { return smoothed_; }

        std::string formatSummary() const {
            if (!hasSample_) return "";
            char buf[192];
            if (smoothed_.deformMs >= 0.005) {
                std::snprintf(buf, sizeof(buf),
                    "GPU: %.2fms (Up:%.2f Def:%.2f CLAS:%.2f PTLAS:%.2f RT:%.2f Tone:%.2f)",
                    smoothed_.totalMs, smoothed_.uploadMs, smoothed_.deformMs, smoothed_.blasMs,
                    smoothed_.tlasMs, smoothed_.traceRaysMs, smoothed_.toneMapMs);
            } else {
                std::snprintf(buf, sizeof(buf),
                    "GPU: %.2fms (Up:%.2f CLAS:%.2f PTLAS:%.2f RT:%.2f Tone:%.2f)",
                    smoothed_.totalMs, smoothed_.uploadMs, smoothed_.blasMs,
                    smoothed_.tlasMs, smoothed_.traceRaysMs, smoothed_.toneMapMs);
            }
            return std::string(buf);
        }

    private:
        VkQueryPool pool_{VK_NULL_HANDLE};
        double timestampPeriodNs_{1.0};
        std::array<bool, MAX_FRAMES_IN_FLIGHT> hasRecorded_{};
        bool hasSample_{false};
        TimingsMs smoothed_{};
    };

} // namespace Lynn::Core
