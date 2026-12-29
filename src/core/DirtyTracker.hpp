#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace Lynn::Core {

    template <std::unsigned_integral Id>
    class DirtyTracker {
    public:
        explicit DirtyTracker(std::uint8_t framesInFlight) : frames_(framesInFlight) {}

        void mark(Id id) {
            if (id >= state_.size()) [[unlikely]] state_.resize(std::size_t{id} + 1);
            State& s = state_[id];
            s.frames = frames_;
            if (!s.listed) {
                s.listed = 1;
                list_.push_back(id);
            }
        }

        void cancel(Id id) noexcept {
            if (id < state_.size()) state_[id].frames = 0;
        }

        template <std::invocable<Id> F>
        void collect(F&& emit) {
            std::size_t keep = 0;
            for (std::size_t i = 0, n = list_.size(); i < n; ++i) {
                const Id id = list_[i];
                State& s = state_[id];
                if (s.frames == 0) { s.listed = 0; continue; }
                emit(id);
                if (--s.frames == 0) { s.listed = 0; continue; }
                list_[keep++] = id;
            }
            list_.erase(list_.begin() + static_cast<std::ptrdiff_t>(keep), list_.end());
        }

        [[nodiscard]] std::size_t size() const noexcept { return list_.size(); }

    private:
        struct State { std::uint8_t frames = 0; std::uint8_t listed = 0; };
        std::uint8_t frames_;
        std::vector<State> state_;
        std::vector<Id> list_;
    };

} // namespace Lynn::Core
