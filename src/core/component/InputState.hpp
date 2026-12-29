#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "WorldRenderBridge.hpp"

namespace Lynn {

    enum class KeyCode : int {
        keyA = GLFW_KEY_A, keyB = GLFW_KEY_B, keyC = GLFW_KEY_C, keyD = GLFW_KEY_D,
        keyE = GLFW_KEY_E, keyF = GLFW_KEY_F, keyG = GLFW_KEY_G, keyH = GLFW_KEY_H,
        keyI = GLFW_KEY_I, keyJ = GLFW_KEY_J, keyK = GLFW_KEY_K, keyL = GLFW_KEY_L,
        keyM = GLFW_KEY_M, keyN = GLFW_KEY_N, keyO = GLFW_KEY_O, keyP = GLFW_KEY_P,
        keyQ = GLFW_KEY_Q, keyR = GLFW_KEY_R, keyS = GLFW_KEY_S, keyT = GLFW_KEY_T,
        keyU = GLFW_KEY_U, keyV = GLFW_KEY_V, keyW = GLFW_KEY_W, keyX = GLFW_KEY_X,
        keyY = GLFW_KEY_Y, keyZ = GLFW_KEY_Z,
        key0 = GLFW_KEY_0, key1 = GLFW_KEY_1, key2 = GLFW_KEY_2, key3 = GLFW_KEY_3,
        key4 = GLFW_KEY_4, key5 = GLFW_KEY_5, key6 = GLFW_KEY_6, key7 = GLFW_KEY_7,
        key8 = GLFW_KEY_8, key9 = GLFW_KEY_9,
        keyLeft = GLFW_KEY_LEFT, keyRight = GLFW_KEY_RIGHT,
        keyUp = GLFW_KEY_UP, keyDown = GLFW_KEY_DOWN,
        keySpace = GLFW_KEY_SPACE, keyEsc = GLFW_KEY_ESCAPE,
        keyShift = GLFW_KEY_LEFT_SHIFT, keyCtrl = GLFW_KEY_LEFT_CONTROL,
        keyEnter = GLFW_KEY_ENTER, keyBackspace = GLFW_KEY_BACKSPACE,
        keyTab = GLFW_KEY_TAB
    };

    enum class MouseButton : int {
        mouseLeft   = GLFW_MOUSE_BUTTON_LEFT,
        mouseRight  = GLFW_MOUSE_BUTTON_RIGHT,
        mouseMiddle = GLFW_MOUSE_BUTTON_MIDDLE
    };

    namespace Component {
        struct Key {
            bool down{false};
            bool pressedThisFrame{false};
            bool releasedThisFrame{false};
            bool repeatedThisFrame{false};
            double pressStartedAt{0.0};
            double lastHoldDuration{0.0};
        };

        struct Button {
            bool down{false};
            bool pressedThisFrame{false};
            bool releasedThisFrame{false};
            double pressStartedAt{0.0};
            double lastHoldDuration{0.0};
        };

        struct Cursor {
            glm::vec2 position{0.0f};
            glm::vec2 deltaPosition{0.0f};
            bool initialized{false};
        };

        struct Scroll {
            glm::vec2 scroll{0.0f};
            glm::vec2 deltaScroll{0.0f};
        };

        struct InputState {
            std::array<Key, GLFW_KEY_LAST + 1> keys{};
            std::array<Button, GLFW_MOUSE_BUTTON_LAST + 1> mouseButtons{};
            Cursor cursor{};
            Scroll scroll{};
            std::string typedText{};

            bool isKeyDown(KeyCode key) const { return keys[static_cast<size_t>(key)].down; }
            bool wasKeyPressedThisFrame(KeyCode key) const { return keys[static_cast<size_t>(key)].pressedThisFrame; }
            bool wasKeyReleasedThisFrame(KeyCode key) const { return keys[static_cast<size_t>(key)].releasedThisFrame; }
            bool isMouseButtonDown(MouseButton btn) const { return mouseButtons[static_cast<size_t>(btn)].down; }
            bool wasMouseButtonPressedThisFrame(MouseButton btn) const { return mouseButtons[static_cast<size_t>(btn)].pressedThisFrame; }
            glm::vec2 getCursorPosition() const { return cursor.position; }
            glm::vec2 getCursorDeltaPosition() const { return cursor.deltaPosition; }
        };
    }

    namespace Module {
        struct InputState {
            explicit InputState(flecs::world& world) {
                world.component<Component::InputState>().add(flecs::Singleton);
                world.set<Component::InputState>({});

                world.system<Component::InputState>("InputState Drain")
                    .kind(flecs::OnLoad)
                    .each([](flecs::iter& it, size_t, Component::InputState& input) {
                        for (auto& k : input.keys) {
                            k.pressedThisFrame = false;
                            k.releasedThisFrame = false;
                            k.repeatedThisFrame = false;
                        }
                        input.typedText.clear();
                        for (auto& b : input.mouseButtons) {
                            b.pressedThisFrame = false;
                            b.releasedThisFrame = false;
                        }
                        input.cursor.deltaPosition = glm::vec2(0.0f);
                        input.scroll.deltaScroll = glm::vec2(0.0f);

                        for (const auto& ev : Core::GetInputChannel(it.world()).drainEvents()) {
                            switch (ev.type) {
                                case Core::InputEventType::Key:
                                    if (ev.code < 0 || ev.code > GLFW_KEY_LAST) break;
                                    if (ev.action == Core::InputAction::Press) {
                                        auto& k = input.keys[static_cast<size_t>(ev.code)];
                                        if (!k.down) {
                                            k.down = true;
                                            k.pressedThisFrame = true;
                                            k.pressStartedAt = ev.timestamp;
                                        }
                                    } else if (ev.action == Core::InputAction::Repeat) {
                                        input.keys[static_cast<size_t>(ev.code)].repeatedThisFrame = true;
                                    } else if (ev.action == Core::InputAction::Release) {
                                        auto& k = input.keys[static_cast<size_t>(ev.code)];
                                        if (k.down) {
                                            k.down = false;
                                            k.releasedThisFrame = true;
                                            k.lastHoldDuration = std::max(0.0, ev.timestamp - k.pressStartedAt);
                                        }
                                    }
                                    break;
                                case Core::InputEventType::MouseButton:
                                    if (ev.code < 0 || ev.code > GLFW_MOUSE_BUTTON_LAST) break;
                                    if (ev.action == Core::InputAction::Press) {
                                        auto& b = input.mouseButtons[static_cast<size_t>(ev.code)];
                                        if (!b.down) {
                                            b.down = true;
                                            b.pressedThisFrame = true;
                                            b.pressStartedAt = ev.timestamp;
                                        }
                                    } else if (ev.action == Core::InputAction::Release) {
                                        auto& b = input.mouseButtons[static_cast<size_t>(ev.code)];
                                        if (b.down) {
                                            b.down = false;
                                            b.releasedThisFrame = true;
                                            b.lastHoldDuration = std::max(0.0, ev.timestamp - b.pressStartedAt);
                                        }
                                    }
                                    break;
                                case Core::InputEventType::Cursor: {
                                    const glm::vec2 pos(static_cast<float>(ev.x), static_cast<float>(ev.y));
                                    if (input.cursor.initialized) {
                                        input.cursor.deltaPosition += pos - input.cursor.position;
                                    } else {
                                        input.cursor.initialized = true;
                                    }
                                    input.cursor.position = pos;
                                    break;
                                }
                                case Core::InputEventType::Scroll: {
                                    const glm::vec2 d(static_cast<float>(ev.x), static_cast<float>(ev.y));
                                    input.scroll.scroll += d;
                                    input.scroll.deltaScroll += d;
                                    break;
                                }
                                case Core::InputEventType::Char: {
                                    const uint32_t c = static_cast<uint32_t>(ev.code);
                                    if (c < 0x80u) input.typedText += static_cast<char>(c);
                                    break;
                                }
                                case Core::InputEventType::ResetAll:
                                    for (auto& k : input.keys) {
                                        if (k.down) { k.down = false; k.releasedThisFrame = true; }
                                    }
                                    for (auto& b : input.mouseButtons) {
                                        if (b.down) { b.down = false; b.releasedThisFrame = true; }
                                    }
                                    input.cursor.deltaPosition = glm::vec2(0.0f);
                                    input.scroll.deltaScroll = glm::vec2(0.0f);
                                    break;
                            }
                        }
                    });
            }
        };
    }

} // namespace Lynn
