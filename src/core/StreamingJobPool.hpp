#pragma once

#include "Global.hpp"
#include <future>

namespace Lynn::Core {

    enum class JobPriority : uint8_t {
        Critical = 0, // Level Switch / blocking frame-0 assets
        High     = 1, // Near Spatial Cell prefetch / visible Tier-5 page-in
        Normal   = 2, // Standard background Cluster-DAG / texture decode / physics shape bake
        Low      = 3  // Distant horizon / opportunistic prefetch
    };

    // Priority-scheduled async CPU worker pool for heavy off-thread asset & streaming tasks
    // (Assimp parsing, meshoptimizer Cluster-DAG building, stbi decoding, Jolt shape baking).
    class StreamingJobPool {
    public:
        explicit StreamingJobPool(uint32_t threadCount = 0u) {
            if (threadCount == 0u) {
                const uint32_t hw = std::max(2u, std::thread::hardware_concurrency());
                threadCount = std::clamp(hw / 2u, 2u, 4u);
            }
            start(threadCount);
        }

        ~StreamingJobPool() {
            shutdown();
        }

        StreamingJobPool(const StreamingJobPool&) = delete;
        StreamingJobPool& operator=(const StreamingJobPool&) = delete;

        void start(uint32_t threadCount) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!workers_.empty()) return;
            stop_ = false;
            workers_.reserve(threadCount);
            for (uint32_t i = 0u; i < threadCount; ++i) {
                workers_.emplace_back([this]() { workerLoop(); });
            }
        }

        void shutdown() {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (workers_.empty()) return;
                stop_ = true;
            }
            cv_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto& q : queues_) q.clear();
                pendingCount_.store(0u, std::memory_order_release);
            }
        }

        void enqueue(JobPriority priority, std::function<void()> task) {
            if (!task) return;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (stop_) return;
                if (workers_.empty()) {
                    // Fallback if shut down or 0 threads
                    task();
                    completedCount_.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
                const uint32_t idx = std::min<uint32_t>(static_cast<uint32_t>(priority), 3u);
                queues_[idx].push_back(std::move(task));
                pendingCount_.fetch_add(1u, std::memory_order_relaxed);
            }
            cv_.notify_one();
        }

        template<typename Fn>
        auto submit(JobPriority priority, Fn&& fn) -> std::future<std::invoke_result_t<Fn>> {
            using ReturnT = std::invoke_result_t<Fn>;
            auto pkg = std::make_shared<std::packaged_task<ReturnT()>>(std::forward<Fn>(fn));
            std::future<ReturnT> fut = pkg->get_future();
            enqueue(priority, [pkg = std::move(pkg)]() { (*pkg)(); });
            return fut;
        }

        uint32_t workerCount() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return static_cast<uint32_t>(workers_.size());
        }
        uint64_t pendingCount() const { return pendingCount_.load(std::memory_order_acquire); }
        uint64_t completedCount() const { return completedCount_.load(std::memory_order_acquire); }

    private:
        void workerLoop() {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_.wait(lock, [this]() {
                        if (stop_) return true;
                        for (const auto& q : queues_) {
                            if (!q.empty()) return true;
                        }
                        return false;
                    });
                    if (stop_) {
                        bool anyLeft = false;
                        for (const auto& q : queues_) {
                            if (!q.empty()) { anyLeft = true; break; }
                        }
                        if (!anyLeft) return;
                    }
                    for (auto& q : queues_) {
                        if (!q.empty()) {
                            task = std::move(q.front());
                            q.pop_front();
                            break;
                        }
                    }
                }
                if (task) {
                    task();
                    pendingCount_.fetch_sub(1u, std::memory_order_relaxed);
                    completedCount_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }

        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::array<std::deque<std::function<void()>>, 4u> queues_;
        std::vector<std::thread> workers_;
        bool stop_{false};
        std::atomic<uint64_t> pendingCount_{0u};
        std::atomic<uint64_t> completedCount_{0u};
    };

    inline StreamingJobPool& GetStreamingJobPool() {
        static StreamingJobPool pool{};
        return pool;
    }

} // namespace Lynn::Core
