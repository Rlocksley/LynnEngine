#pragma once

#include <atomic>

namespace Lynn::Core {
    inline std::atomic<bool> isRunning{true};
}
