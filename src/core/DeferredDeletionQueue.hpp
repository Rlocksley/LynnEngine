#pragma once

#include "Global.hpp"
#include "Constant.hpp"

namespace Lynn::Core {

    class DeferredDeletionQueue {
    public:
        DeferredDeletionQueue() = default;
        ~DeferredDeletionQueue() { flushAll(); }

        DeferredDeletionQueue(const DeferredDeletionQueue&) = delete;
        DeferredDeletionQueue& operator=(const DeferredDeletionQueue&) = delete;

        void enqueue(uint32_t frameIndex, std::function<void()> fn) {
            LYNN_ASSERT(frameIndex < MAX_FRAMES_IN_FLIGHT, "DeferredDeletionQueue", "enqueue", "frameIndex out of range.");
            if (fn) {
                queues_[frameIndex].push_back(std::move(fn));
            }
        }

        void flush(uint32_t frameIndex) {
            LYNN_ASSERT(frameIndex < MAX_FRAMES_IN_FLIGHT, "DeferredDeletionQueue", "flush", "frameIndex out of range.");
            auto& q = queues_[frameIndex];
            if (q.empty()) return;
            std::vector<std::function<void()>> batch;
            batch.swap(q);
            for (auto& fn : batch) {
                if (fn) fn();
            }
        }

        void flushAll() {
            for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
                flush(i);
            }
        }

    private:
        std::array<std::vector<std::function<void()>>, MAX_FRAMES_IN_FLIGHT> queues_;
    };

} // namespace Lynn::Core
