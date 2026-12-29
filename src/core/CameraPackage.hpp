#pragma once

#include "Global.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "Channel.hpp"
#include "Time.hpp"

namespace Lynn::Core {

    struct Camera {
        glm::mat4 view{1.0f};
        glm::mat4 projection{1.0f};
        glm::mat4 invView{1.0f};
        glm::mat4 invProjection{1.0f};
        glm::vec4 camPos{0.0f, 0.0f, 5.0f, glm::radians(70.0f)};      // xyz=pos, w=fovRadians
        glm::vec4 camForward{0.0f, 0.0f, -1.0f, 0.1f};                // xyz=forward, w=nearClip
        glm::vec4 camRight{1.0f, 0.0f, 0.0f, 1000.0f};                // xyz=right, w=farClip
        glm::vec4 camUp{0.0f, 1.0f, 0.0f, 16.0f / 10.0f};             // xyz=up, w=aspect
        glm::vec2 screenSize{1280.0f, 800.0f};
        float     deltaTime{0.0f};
        float     time{0.0f};
        uint32_t  frameIndex{0u};
        uint32_t  _pad0{0u};
        uint32_t  _pad1{0u};
        uint32_t  _pad2{0u};
    };

    static_assert(sizeof(Camera) == 352);

    class CameraPackage {
    public:
        CameraPackage();

        void update(const EcsRequest::UpdateCamera& req);
        void onSwapchainRecreated();
        void copy(uint32_t frameIndex, const Command& cmd);

        const DualBuffer<Camera>& getCameraBuffer() const { return cameraBuffer_; }
        const Camera& getLatestCamera() const { return latestCamera_; }

    private:
        void rebuildCamera();

        CameraData latestData_{};
        Camera latestCamera_{};
        DualBuffer<Camera> cameraBuffer_;
        uint32_t frameCounter_{0u};
    };

} // namespace Lynn::Core
