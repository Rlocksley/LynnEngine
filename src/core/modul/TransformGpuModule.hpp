#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "WorldRenderBridge.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Static.hpp"

namespace Lynn::Module {

    struct TransformGpu {
        explicit TransformGpu(flecs::world& world) {
            world.component<Component::TransformGpu>();

            world.observer<const Component::WorldTransform>()
                .with<Component::TransformGpu>()
                .event(flecs::OnAdd)
                .event(flecs::OnSet)
                .each([](flecs::entity entity, const Component::WorldTransform&) {
                    entity.add<Component::TransformGpuDirty>();
                });

            world.system<const Component::WorldTransform>("EcsRequest::CreateTransform System")
                .with<Component::TransformGpuDirty>()
                .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestTransform3D"))
                .run([](flecs::iter& it) {
                    std::vector<EcsRequest::EcsRequest> batch;
                    while (it.next()) {
                        auto transforms = it.field<const Component::WorldTransform>(0);
                        for (int i = 0; i < it.count(); ++i) {
                            auto e = it.entity(i);
                            batch.push_back(EcsRequest::CreateTransform{e.id(), transforms[i]});
                            e.remove<Component::TransformGpuDirty>();
                        }
                    }
                    if (!batch.empty()) GetChannel(it.world()).send(std::move(batch));
                });

            world.observer<const Component::WorldTransform>()
                .with<Component::TransformGpu>()
                .event(flecs::OnRemove)
                .each([](flecs::entity entity, const Component::WorldTransform&) {
                    GetChannel(entity.world()).send(EcsRequest::DestroyTransform{entity.id()});
                });

            // ---- Optional MeshTransform ----
            world.observer<const Component::MeshTransform>()
                .with<Component::TransformGpu>()
                .event(flecs::OnAdd)
                .event(flecs::OnSet)
                .each([](flecs::entity entity, const Component::MeshTransform&) {
                    entity.add<Component::MeshTransformGpuDirty>();
                });

            world.system<const Component::MeshTransform>("EcsRequest::CreateMeshTransform System")
                .with<Component::MeshTransformGpuDirty>()
                .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestMeshTransform3D"))
                .run([](flecs::iter& it) {
                    std::vector<EcsRequest::EcsRequest> batch;
                    while (it.next()) {
                        auto meshTransforms = it.field<const Component::MeshTransform>(0);
                        for (int i = 0; i < it.count(); ++i) {
                            auto e = it.entity(i);
                            batch.push_back(EcsRequest::CreateMeshTransform{e.id(), meshTransforms[i]});
                            e.remove<Component::MeshTransformGpuDirty>();
                        }
                    }
                    if (!batch.empty()) GetChannel(it.world()).send(std::move(batch));
                });

            world.observer<const Component::MeshTransform>()
                .with<Component::TransformGpu>()
                .event(flecs::OnRemove)
                .each([](flecs::entity entity, const Component::MeshTransform&) {
                    GetChannel(entity.world()).send(EcsRequest::DestroyMeshTransform{entity.id()});
                });

            world.system<const Component::MeshTransform>("TripleBuffer::UpdateMeshTransform")
                .with<Component::TransformGpu>()
                .without<Component::Static>()
                .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsUpdateMeshTransform3D"))
                .run([](flecs::iter& it) {
                    Core::GetBridge(it.world()).meshTransformTripleBuffer.write(
                        [&](std::vector<EcsRequest::UpdateMeshTransform>& buf) {
                            buf.clear();
                            while (it.next()) {
                                auto meshTransforms = it.field<const Component::MeshTransform>(0);
                                for (int i = 0; i < it.count(); ++i) {
                                    buf.push_back(EcsRequest::UpdateMeshTransform{it.entity(i).id(), meshTransforms[i]});
                                }
                            }
                        });
                });

            world.system<const Component::WorldTransform>("TripleBuffer::UpdateTransform")
                .with<Component::TransformGpu>()
                .without<Component::Static>()
                .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsUpdateTransform3D"))
                .run([](flecs::iter& it) {
                    Core::GetBridge(it.world()).transformTripleBuffer.write(
                        [&](std::vector<EcsRequest::UpdateTransform>& buf) {
                            buf.clear();
                            while (it.next()) {
                                auto transforms = it.field<const Component::WorldTransform>(0);
                                for (int i = 0; i < it.count(); ++i) {
                                    buf.push_back(EcsRequest::UpdateTransform{it.entity(i).id(), transforms[i]});
                                }
                            }
                        });
                });
        }
    };

} // namespace Lynn::Module
