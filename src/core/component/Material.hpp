#pragma once

#include "Global.hpp"
#include "flecs.h"

namespace Lynn {
    namespace Component {
        struct Material {
            flecs::entity textures[5]{}; // 0=albedo, 1=normal, 2=roughness, 3=metallic, 4=emission
            glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ambient{0.0f, 0.0f, 0.0f, 1.0f};
            glm::vec4 emission{0.0f, 0.0f, 0.0f, 1.0f};
            float roughness{0.5f};
            float metallic{0.0f};
            float ior{1.5f};
            float reflectivity{0.0f};
        };
    }

    namespace Module {
        struct Material {
            explicit Material(flecs::world& world) {
                world.component<Component::Material>();
            }
        };
    }
}
