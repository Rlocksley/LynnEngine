#pragma once

#include "Global.hpp"

namespace Lynn {

    // Thread-safe loading telemetry written by Game/Transition lambdas & StreamingJobPool,
    // and readable by the 3D Ray-Traced Loading World (e.g. driving animated 3D progress visuals).
    class LoadingProgress {
    public:
        void reset(const std::string& initialStatus = "Loading...") {
            std::lock_guard<std::mutex> lock(mutex_);
            progress01_ = 0.0f;
            statusText_ = initialStatus;
            isReady_    = false;
            startTime_  = std::chrono::steady_clock::now();
        }

        void set(float progress01, const std::string& status = {}) {
            std::lock_guard<std::mutex> lock(mutex_);
            progress01_ = std::clamp(progress01, 0.0f, 1.0f);
            if (!status.empty()) statusText_ = status;
        }

        void setReady(bool ready = true) {
            std::lock_guard<std::mutex> lock(mutex_);
            isReady_ = ready;
            if (ready) {
                progress01_ = 1.0f;
                statusText_ = "Ready";
            }
        }

        float getProgress() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return progress01_;
        }

        std::string getStatus() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return statusText_;
        }

        bool isReady() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return isReady_;
        }

        float getElapsedSeconds() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return std::chrono::duration<float>(std::chrono::steady_clock::now() - startTime_).count();
        }

    private:
        mutable std::mutex mutex_;
        float progress01_{0.0f};
        std::string statusText_{"Idle"};
        bool isReady_{false};
        std::chrono::steady_clock::time_point startTime_{std::chrono::steady_clock::now()};
    };

    inline LoadingProgress& GetLoadingProgress() {
        static LoadingProgress progress{};
        return progress;
    }

} // namespace Lynn
