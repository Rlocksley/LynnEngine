#pragma once

#include "Global.hpp"
#include <atomic>

namespace Lynn::Core {

    class FramerateMonitor {
    public:
        void recordEcsFrame() {
            ++ecsFrameCount_;
            const auto now = std::chrono::steady_clock::now();
            const std::chrono::duration<double> elapsed = now - ecsSampleStart_;
            if (elapsed.count() >= sampleIntervalSeconds_) {
                ecsFramesPerSecond_.store(
                    static_cast<double>(ecsFrameCount_) / elapsed.count(),
                    std::memory_order_relaxed);
                ecsFrameCount_ = 0;
                ecsSampleStart_ = now;
            }
        }

        void recordRendererFrameAndPrint(const std::string& extraTelemetry = {}) {
            ++rendererFrameCount_;
            const auto now = std::chrono::steady_clock::now();
            const std::chrono::duration<double> elapsed = now - rendererSampleStart_;
            if (elapsed.count() >= sampleIntervalSeconds_) {
                const double rendererFps = static_cast<double>(rendererFrameCount_) / elapsed.count();
                const double ecsFps = ecsFramesPerSecond_.load(std::memory_order_relaxed);
                lastRendererFps_ = rendererFps;
                if (printEnabled_) {
                    std::cout << "FPS | ECS: " << static_cast<int>(ecsFps)
                              << " | Renderer: " << static_cast<int>(rendererFps);
                    if (!extraTelemetry.empty()) {
                        std::cout << " | " << extraTelemetry;
                    }
                    std::cout << std::endl;
                }
                rendererFrameCount_ = 0;
                rendererSampleStart_ = now;
            }
        }

        void setPrintEnabled(bool enabled) { printEnabled_ = enabled; }
        double getLastRendererFps() const { return lastRendererFps_; }
        double getLastEcsFps() const { return ecsFramesPerSecond_.load(std::memory_order_relaxed); }

    private:
        static constexpr double sampleIntervalSeconds_ = 1.0;
        bool printEnabled_{true};
        double lastRendererFps_{0.0};
        std::atomic<double> ecsFramesPerSecond_{0.0};
        uint64_t ecsFrameCount_{0};
        std::chrono::steady_clock::time_point ecsSampleStart_{std::chrono::steady_clock::now()};
        uint64_t rendererFrameCount_{0};
        std::chrono::steady_clock::time_point rendererSampleStart_{std::chrono::steady_clock::now()};
    };

} // namespace Lynn::Core
