#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "WorldRenderBridge.hpp"
#include "component/StreamVisibilityTypes.hpp"
#include "component/Mesh.hpp"
#include "component/Skeleton.hpp"
#include "flecs.h"

namespace Lynn {
    namespace Module {

        struct StreamVisibility {
            explicit StreamVisibility(flecs::world& world) {
                world.component<Component::MeshHidden>();
                world.component<Component::StreamVisibility>();
                world.component<Component::SpatialPartitionHint>();
                world.component<Component::StreamVisibilityDirty>();

                auto emitVisibilityForHierarchy = [](flecs::entity e, bool vis, uint8_t maskOverride) {
                    std::vector<EcsRequest::EcsRequest> batch;
                    if (e.has<Component::Mesh>() || e.has<Component::SkeletonMesh>()) {
                        batch.push_back(EcsRequest::SetMeshVisibility{
                            e.id(), static_cast<uint8_t>(vis ? 1u : 0u), maskOverride
                        });
                    }
                    e.children([&](flecs::entity child) {
                        if (child.has<Component::Mesh>() || child.has<Component::SkeletonMesh>()) {
                            const bool childHidden = child.has<Component::MeshHidden>();
                            const auto* childVis   = child.try_get<Component::StreamVisibility>();
                            const bool effective   = vis && !childHidden && (!childVis || childVis->visible);
                            const uint8_t mask     = (childVis && childVis->maskOverride != 0u)
                                ? childVis->maskOverride : maskOverride;
                            batch.push_back(EcsRequest::SetMeshVisibility{
                                child.id(), static_cast<uint8_t>(effective ? 1u : 0u), mask
                            });
                        }
                    });
                    if (!batch.empty()) {
                        GetChannel(e.world()).send(std::move(batch));
                    }
                };

                world.observer()
                    .with<Component::MeshHidden>()
                    .event(flecs::OnAdd)
                    .each([emitVisibilityForHierarchy](flecs::entity e) {
                        emitVisibilityForHierarchy(e, false, 0u);
                    });

                world.observer()
                    .with<Component::MeshHidden>()
                    .event(flecs::OnRemove)
                    .each([emitVisibilityForHierarchy](flecs::entity e) {
                        const auto* sv = e.try_get<Component::StreamVisibility>();
                        const bool vis = !sv || sv->visible;
                        const uint8_t mask = sv ? sv->maskOverride : 0u;
                        emitVisibilityForHierarchy(e, vis, mask);
                    });

                world.observer<const Component::StreamVisibility>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .each([](flecs::entity e, const Component::StreamVisibility&) {
                        e.add<Component::StreamVisibilityDirty>();
                    });

                world.observer<const Component::StreamVisibility>()
                    .event(flecs::OnRemove)
                    .each([emitVisibilityForHierarchy](flecs::entity e, const Component::StreamVisibility&) {
                        const bool vis = !e.has<Component::MeshHidden>();
                        emitVisibilityForHierarchy(e, vis, 0u);
                    });

                world.system<const Component::StreamVisibility>("EcsRequest::StreamVisibility System")
                    .with<Component::StreamVisibilityDirty>()
                    .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestObjects3D"))
                    .run([](flecs::iter& it) {
                        std::vector<EcsRequest::EcsRequest> batch;
                        while (it.next()) {
                            auto visArr = it.field<const Component::StreamVisibility>(0);
                            for (int i = 0; i < it.count(); ++i) {
                                flecs::entity e = it.entity(i);
                                const bool effectiveParent = visArr[i].visible && !e.has<Component::MeshHidden>();
                                const uint8_t maskOverride = visArr[i].maskOverride;
                                if (e.has<Component::Mesh>() || e.has<Component::SkeletonMesh>()) {
                                    batch.push_back(EcsRequest::SetMeshVisibility{
                                        e.id(), static_cast<uint8_t>(effectiveParent ? 1u : 0u), maskOverride
                                    });
                                }
                                e.children([&](flecs::entity child) {
                                    if (child.has<Component::Mesh>() || child.has<Component::SkeletonMesh>()) {
                                        const bool childHidden = child.has<Component::MeshHidden>();
                                        const auto* childSv = child.try_get<Component::StreamVisibility>();
                                        const bool eff = effectiveParent && !childHidden && (!childSv || childSv->visible);
                                        const uint8_t m = (childSv && childSv->maskOverride != 0u)
                                            ? childSv->maskOverride : maskOverride;
                                        batch.push_back(EcsRequest::SetMeshVisibility{
                                            child.id(), static_cast<uint8_t>(eff ? 1u : 0u), m
                                        });
                                    }
                                });
                                e.remove<Component::StreamVisibilityDirty>();
                            }
                        }
                        if (!batch.empty()) {
                            GetChannel(it.world()).send(std::move(batch));
                        }
                    });
            }
        };

    } // namespace Module
} // namespace Lynn
