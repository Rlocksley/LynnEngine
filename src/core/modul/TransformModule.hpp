#pragma once

#include "flecs.h"
#include "component/Transform.hpp"
#include "TransformHierarchy.hpp"

namespace Lynn::Module {
    struct Transform {
        explicit Transform(flecs::world& world) {
            world.component<Component::MeshTransform>();
            Component::Detail::TransformHierarchy<Component::Transform, Component::WorldTransform>::install(
                world, world.lookup("Lynn::Module::EcsRequestPhases::EcsWorldTransform3D").id());
        }
    };
}
