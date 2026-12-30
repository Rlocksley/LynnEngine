#include "CameraPackage.hpp"
#include "PhysicalDevice.hpp"
#include "Command.hpp"

namespace Lynn::Core {

    CameraPackage::CameraPackage()
        : cameraBuffer_(1u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) {
        rebuildCamera();
    }

    void CameraPackage::update(const EcsRequest::UpdateCamera& req) {
        latestData_ = req.cameraData;
        rebuildCamera();
    }

    void CameraPackage::onSwapchainRecreated() {
        rebuildCamera();
    }

    void CameraPackage::rebuildCamera() {
        const float w = static_cast<float>(std::max(1u, vkExtent2D.width));
        const float h = static_cast<float>(std::max(1u, vkExtent2D.height));
        const float aspect = w / h;

        glm::vec3 forward = latestData_.direction;
        if (glm::length(forward) < 1e-5f) forward = glm::vec3(0.0f, 0.0f, -1.0f);
        forward = glm::normalize(forward);

        glm::vec3 desiredUp = latestData_.up;
        if (glm::length(desiredUp) < 1e-5f) desiredUp = glm::vec3(0.0f, 1.0f, 0.0f);
        desiredUp = glm::normalize(desiredUp);
        if (std::abs(glm::dot(forward, desiredUp)) > 0.998f) {
            desiredUp = (std::abs(forward.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
        }
        const glm::vec3 right = glm::normalize(glm::cross(forward, desiredUp));
        const glm::vec3 up    = glm::normalize(glm::cross(right, forward));

        const glm::mat4 view = glm::lookAtRH(latestData_.position, latestData_.position + forward, up);
        glm::mat4 proj = glm::perspectiveRH_ZO(latestData_.fov, aspect, latestData_.nearClip, latestData_.farClip);
        proj[1][1] *= -1.0f; // Vulkan clip space Y down

        latestCamera_.view          = view;
        latestCamera_.projection    = proj;
        latestCamera_.invView       = glm::inverse(view);
        latestCamera_.invProjection = glm::inverse(proj);
        latestCamera_.camPos        = glm::vec4(latestData_.position, latestData_.fov);
        latestCamera_.camForward    = glm::vec4(forward, latestData_.nearClip);
        latestCamera_.camRight      = glm::vec4(right, latestData_.farClip);
        latestCamera_.camUp         = glm::vec4(up, aspect);
        latestCamera_.screenSize    = glm::vec2(w, h);
    }

    void CameraPackage::copy(uint32_t frameIndex, const Command& cmd) {
        latestCamera_.deltaTime  = Time::deltaTime;
        latestCamera_.time       = Time::time;
        latestCamera_.frameIndex = frameCounter_++;
        cameraBuffer_.clearCpu(frameIndex);
        cameraBuffer_.push_back(frameIndex, latestCamera_);
        cameraBuffer_.copyToGpu(frameIndex, cmd);
    }

} // namespace Lynn::Core
