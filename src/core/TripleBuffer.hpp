#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace Lynn::Core {

    inline constexpr std::size_t kCacheLine = 64;

    template <typename T>
    class TripleBuffer {
    public:
        using value_type = T;

        TripleBuffer() requires std::default_initializable<T>
            : TripleBuffer(std::in_place) {}

        explicit TripleBuffer(const T& initial) requires std::copy_constructible<T>
            : TripleBuffer(std::in_place, initial) {}

        template <typename... Args>
        explicit TripleBuffer(std::in_place_t, const Args&... args)
            : slots_{{Slot(std::in_place, args...),
                      Slot(std::in_place, args...),
                      Slot(std::in_place, args...)}} {}

        TripleBuffer(const TripleBuffer&) = delete;
        TripleBuffer& operator=(const TripleBuffer&) = delete;
        TripleBuffer(TripleBuffer&&) = delete;
        TripleBuffer& operator=(TripleBuffer&&) = delete;

        [[nodiscard]] T& write_slot() noexcept { return slots_[write_idx_].value; }

        void publish() noexcept {
            const std::uint8_t old = middle_.exchange(
                static_cast<std::uint8_t>(write_idx_ | kDirty), std::memory_order_acq_rel);
            write_idx_ = static_cast<std::uint8_t>(old & kIndexMask);
        }

        template <std::invocable<T&> F>
        void write(F&& fn) noexcept(std::is_nothrow_invocable_v<F, T&>) {
            std::forward<F>(fn)(write_slot());
            publish();
        }

        template <typename U> requires std::assignable_from<T&, U>
        void push(U&& value) {
            write_slot() = std::forward<U>(value);
            publish();
        }

        [[nodiscard]] bool update() noexcept {
            if (!(middle_.load(std::memory_order_relaxed) & kDirty)) return false;
            const std::uint8_t old = middle_.exchange(read_idx_, std::memory_order_acq_rel);
            read_idx_ = static_cast<std::uint8_t>(old & kIndexMask);
            return true;
        }

        [[nodiscard]] const T& read_slot() const noexcept { return slots_[read_idx_].value; }

        template <std::invocable<const T&> F>
        bool read_if_new(F&& fn) {
            if (!update()) return false;
            std::forward<F>(fn)(read_slot());
            return true;
        }

    private:
        static constexpr std::uint8_t kDirty     = 0x80;
        static constexpr std::uint8_t kIndexMask = 0x03;

        struct alignas(kCacheLine) Slot {
            template <typename... Args>
            explicit Slot(std::in_place_t, const Args&... args) : value(args...) {}
            T value;
        };

        static_assert(std::atomic<std::uint8_t>::is_always_lock_free);

        std::array<Slot, 3> slots_;
        alignas(kCacheLine) std::uint8_t write_idx_ = 0;
        alignas(kCacheLine) std::uint8_t read_idx_  = 2;
        alignas(kCacheLine) std::atomic<std::uint8_t> middle_{1};
    };

} // namespace Lynn::Core
