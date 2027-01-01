#pragma once

#include "flecs.h"

namespace Lynn::Module {

    struct EcsRequestPhases {
        explicit EcsRequestPhases(flecs::world& world) {
            auto worldTransform3D = world.entity("EcsWorldTransform3D")
                .add(flecs::Phase)
                .depends_on(flecs::PostFrame);
            auto updateTransform3D = world.entity("EcsUpdateTransform3D")
                .add(flecs::Phase)
                .depends_on(worldTransform3D);
            auto requestTransform3D = world.entity("EcsRequestTransform3D")
                .add(flecs::Phase)
                .depends_on(updateTransform3D);
            auto requestMeshTransform3D = world.entity("EcsRequestMeshTransform3D")
                .add(flecs::Phase)
                .depends_on(requestTransform3D);
            auto updateMeshTransform3D = world.entity("EcsUpdateMeshTransform3D")
                .add(flecs::Phase)
                .depends_on(requestMeshTransform3D);
            auto requestSkeleton3D = world.entity("EcsRequestSkeleton3D")
                .add(flecs::Phase)
                .depends_on(updateMeshTransform3D);
            auto requestObjects3D = world.entity("EcsRequestObjects3D")
                .add(flecs::Phase)
                .depends_on(requestSkeleton3D);

            world.entity("EcsRequestTransfer")
                .add(flecs::Phase)
                .depends_on(requestObjects3D);
        }
    };

} // namespace Lynn::Module
