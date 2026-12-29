#pragma once

#include "Global.hpp"

namespace Lynn::Time {
    inline float deltaTime{0.0f};
    inline float time{0.0f};
    inline double lastFrameTime{0.0};

    void createTime();
    void updateTime();
}
