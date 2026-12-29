#pragma once

#include "WorldRenderBridge.hpp"
#include "flecs.h"
#include "component/Material.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Static.hpp"

namespace Lynn {
    namespace Component {
        struct Mesh {
            flecs::entity mesh{};
            flecs::entity pipeline{};
            bool    castShadows{true};
            bool    alphaTested{false};
            bool    twoSided{false};
            uint8_t visibilityMask{0xFFu};
        };

        struct MeshGpuDirty {};
    }

    namespace Module {
        struct Mesh {
            explicit Mesh(flecs::world& world) {
                world.component<Component::Mesh>();

                // Order-independent dirty-tag observer pair (Flecs 4.1 safe!)
                world.observer<const Component::Mesh, const Component::Material>()
                    .with<Component::Transform>().filter()
                    .with<Component::TransformGpu>().filter()
                    .term_at(2).up()
                    .term_at(3).up()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .each([](flecs::entity e, const Component::Mesh&, const Component::Material&) {
                        e.add<Component::MeshGpuDirty>();
                    });

                world.observer()
                    .with<Component::Mesh>().filter()
                    .with<Component::Material>().filter()
                    .with<Component::Transform>()
                    .with<Component::TransformGpu>()
                    .term_at(2).up()
                    .term_at(3).up()
                    .event(flecs::OnAdd)
                    .each([](flecs::entity e) {
                        e.add<Component::MeshGpuDirty>();
                    });

                world.observer<const Component::MeshTransform>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity parent, const Component::MeshTransform&) {
                        parent.children([](flecs::entity child) {
                            if (child.has<Component::Mesh>()) child.add<Component::MeshGpuDirty>();
                        });
                    });

                world.observer()
                    .with<Component::Static>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity parent) {
                        parent.children([](flecs::entity child) {
                            if (child.has<Component::Mesh>()) child.add<Component::MeshGpuDirty>();
                        });
                    });

                world.system<const Component::Mesh, const Component::Material>("EcsRequest::CreateMesh System")
                    .with<Component::MeshGpuDirty>()
                    .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestObjects3D"))
                    .run([](flecs::iter& it) {
                        std::vector<EcsRequest::EcsRequest> batch;
                        while (it.next()) {
                            auto meshes = it.field<const Component::Mesh>(0);
                            auto materials = it.field<const Component::Material>(1);
                            for (int i = 0; i < it.count(); ++i) {
                                auto entity = it.entity(i);
                                flecs::entity transformOwner = entity;
                                while (transformOwner.is_valid() && !transformOwner.has<Component::TransformGpu>()) {
                                    transformOwner = transformOwner.parent();
                                }
                                uint32_t flags = 0u;
                                if (meshes[i].castShadows) flags |= 1u << 0;
                                if (transformOwner.is_valid() && transformOwner.has<Component::Static>()) flags |= 1u << 1;
                                if (meshes[i].alphaTested) flags |= 1u << 2;
                                if (meshes[i].twoSided) flags |= 1u << 3;

                                batch.push_back(EcsRequest::CreateMesh{
                                    transformOwner.id(),
                                    entity.id(),
                                    meshes[i].mesh.id(),
                                    meshes[i].pipeline.id(),
                                    EcsRequest::MaterialData{materials[i]},
                                    flags,
                                    meshes[i].visibilityMask
                                });
                                entity.remove<Component::MeshGpuDirty>();
                            }
                        }
                        if (!batch.empty()) {
                            GetChannel(it.world()).send(std::move(batch));
                        }
                    });

                world.observer<const Component::Mesh>()
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::Mesh&) {
                        GetChannel(e.world()).send(EcsRequest::DestroyMesh{e.id()});
                    });
            }
        };
    }
} // namespace Lynn
