#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    enum class InputEventType : uint8_t {
        Key,
        MouseButton,
        Cursor,
        Scroll,
        Char,
        ResetAll
    };

    enum class InputAction : uint8_t {
        Press,
        Release,
        Repeat
    };

    struct InputEvent {
        InputEventType type{};
        InputAction action{};
        int code{};
        double x{};
        double y{};
        double timestamp{};
    };

    class InputChannel {
    public:
        void pushKeyEvent(int key, InputAction action, double ts) {
            pushEvent({InputEventType::Key, action, key, 0.0, 0.0, ts});
        }
        void pushMouseButtonEvent(int button, InputAction action, double ts) {
            pushEvent({InputEventType::MouseButton, action, button, 0.0, 0.0, ts});
        }
        void pushCursorEvent(double x, double y, double ts) {
            pushEvent({InputEventType::Cursor, {}, 0, x, y, ts});
        }
        void pushScrollEvent(double xOff, double yOff, double ts) {
            pushEvent({InputEventType::Scroll, {}, 0, xOff, yOff, ts});
        }
        void pushCharEvent(unsigned int cp, double ts) {
            pushEvent({InputEventType::Char, {}, static_cast<int>(cp), 0.0, 0.0, ts});
        }
        void pushResetAllEvent(double ts = 0.0) {
            pushEvent({InputEventType::ResetAll, {}, 0, 0.0, 0.0, ts});
        }

        std::vector<InputEvent> drainEvents() {
            std::vector<InputEvent> events;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                events.swap(pending_);
            }
            return events;
        }

    private:
        void pushEvent(const InputEvent& ev) {
            std::lock_guard<std::mutex> lock(mutex_);
            pending_.push_back(ev);
        }

        std::mutex mutex_;
        std::vector<InputEvent> pending_;
    };

    inline thread_local InputChannel* gThreadInputChannel{nullptr};
    inline std::atomic<InputChannel*> gDefaultInputChannel{nullptr};

} // namespace Lynn::Core
