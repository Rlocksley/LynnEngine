#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "WorldRenderBridge.hpp"
#include "component/Light.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"

namespace Lynn::Module {

    struct Light {
        explicit Light(flecs::world& world) {
            world.component<Component::Light>();

            world.observer<const Component::Light>()
                .with<Component::Transform>().filter()
                .with<Component::TransformGpu>().filter()
                .term_at(1).up()
                .term_at(2).up()
                .event(flecs::OnAdd)
                .event(flecs::OnSet)
                .each([](flecs::entity e, const Component::Light&) {
                    e.add<Component::LightGpuDirty>();
                });

            world.observer()
                .with<Component::Light>().filter()
                .with<Component::Transform>()
                .with<Component::TransformGpu>()
                .term_at(1).up()
                .term_at(2).up()
                .event(flecs::OnAdd)
                .each([](flecs::entity e) {
                    e.add<Component::LightGpuDirty>();
                });

            world.system<const Component::Light>("EcsRequest::CreateLight System")
                .with<Component::LightGpuDirty>()
                .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestObjects3D"))
                .run([](flecs::iter& it) {
                    std::vector<EcsRequest::EcsRequest> batch;
                    while (it.next()) {
                        auto lights = it.field<const Component::Light>(0);
                        for (int i = 0; i < it.count(); ++i) {
                            auto e = it.entity(i);
                            flecs::entity transformOwner = e;
                            while (transformOwner.is_valid() && !transformOwner.has<Component::TransformGpu>()) {
                                transformOwner = transformOwner.parent();
                            }
                            batch.push_back(EcsRequest::CreateLight{transformOwner.id(), e.id(), lights[i]});
                            e.remove<Component::LightGpuDirty>();
                        }
                    }
                    if (!batch.empty()) GetChannel(it.world()).send(std::move(batch));
                });

            world.observer<const Component::Light>()
                .event(flecs::OnRemove)
                .each([](flecs::entity e, const Component::Light&) {
                    GetChannel(e.world()).send(EcsRequest::DestroyLight{e.id()});
                });
        }
    };

} // namespace Lynn::Module
