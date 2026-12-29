#pragma once

#include "Global.hpp"
#include "Window.hpp"
#include "Time.hpp"
#include "Input.hpp"
#include "Instance.hpp"
#include "Surface.hpp"
#include "PhysicalDevice.hpp"
#include "Device.hpp"
#include "Queue.hpp"
#include "Allocator.hpp"
#include "Swapchain.hpp"

namespace Lynn::Core {
    void createCore();
    void destroyCore();
    bool updateCore();
    void recreateSwapchain();
}
