#pragma once

#include "PhysicsCore.hpp"
#include "PhysicsRigidBodyModule.hpp"
#include "PhysicsSensorModule.hpp"
#include "PhysicsConstraintModule.hpp"
#include "PhysicsCharacterModule.hpp"
#include "PhysicsStreamingModule.hpp"
#include "PhysicsQueryModule.hpp"

namespace Lynn::Module {

    // Convenience umbrella module importing the complete AAA JoltPhysics <-> Flecs 4.1 suite.
    // Games may also import individual feature modules selectively (e.g., PhysicsCore + PhysicsRigidBody only)
    // and register custom future Jolt extensions (Vehicles, Ragdolls, SoftBodies, Buoyancy) via IPhysicsSubstepHook.
    struct Physics {
        explicit Physics(flecs::world& world) {
            world.import<PhysicsCore>();
            world.import<PhysicsRigidBody>();
            world.import<PhysicsSensorModule>();
            world.import<PhysicsConstraintModule>();
            world.import<PhysicsCharacterModule>();
            world.import<PhysicsStreamingModule>();
            world.import<PhysicsQueryModule>();
        }
    };

} // namespace Lynn::Module

namespace Lynn::Physics {

    // Complete level-transition cleanup preserving surviving persistent entities/bodies
    inline void pruneAllDeadState(flecs::world& world, bool optimizeBroadPhaseAfter = true) {
        pruneDeadStreamingState(world);
        pruneDeadState(world, optimizeBroadPhaseAfter);
    }

} // namespace Lynn::Physics
