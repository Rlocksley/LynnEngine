#pragma once

#include "WorldRenderBridge.hpp"
#include "flecs.h"
#include "component/Material.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Static.hpp"
#include "component/LodSettings.hpp"
#include "component/Deformer.hpp"
#include "component/StreamVisibilityTypes.hpp"
#include "instance/MeshInstance.hpp"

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
        struct DeformerGpuDirty {};
    }

    namespace Module {
        struct Mesh {
            explicit Mesh(flecs::world& world) {
                world.component<Component::Mesh>();
                world.component<Component::LodSettings>();
                world.component<Component::Deformer>();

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

                // Observe Component::LodSettings on either the mesh child entity OR its TransformGpu parent
                world.observer<const Component::LodSettings>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::LodSettings&) {
                        if (e.has<Component::Mesh>()) {
                            e.add<Component::MeshGpuDirty>();
                        }
                        e.children([](flecs::entity child) {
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

                                // Resolve optional per-entity Component::LodSettings (child overrides parent)
                                Component::LodSettings lodCfg{};
                                if (const auto* childLod = entity.try_get<Component::LodSettings>()) {
                                    lodCfg = *childLod;
                                } else if (transformOwner.is_valid()) {
                                    if (const auto* parentLod = transformOwner.try_get<Component::LodSettings>()) {
                                        lodCfg = *parentLod;
                                    }
                                }
                                const uint8_t lodFlags =
                                    (lodCfg.disableLod ? static_cast<uint8_t>(Core::MESH_LOD_FLAG_DISABLE_LOD) : 0u) |
                                    (lodCfg.neverCull  ? static_cast<uint8_t>(Core::MESH_LOD_FLAG_NEVER_CULL)  : 0u);
                                const uint32_t lodClamp = Core::packMeshLodClampAndFlags(lodCfg.minLod, lodCfg.maxLod, lodFlags);

                                uint32_t spatialPart = UINT32_MAX;
                                if (const auto* childHint = entity.try_get<Component::SpatialPartitionHint>()) {
                                    spatialPart = childHint->partition;
                                    if (childHint->isHlod) flags |= Core::MESH_FLAG_HLOD;
                                } else if (transformOwner.is_valid()) {
                                    if (const auto* parentHint = transformOwner.try_get<Component::SpatialPartitionHint>()) {
                                        spatialPart = parentHint->partition;
                                        if (parentHint->isHlod) flags |= Core::MESH_FLAG_HLOD;
                                    }
                                }

                                bool visible = !entity.has<Component::MeshHidden>() &&
                                               (!transformOwner.is_valid() || !transformOwner.has<Component::MeshHidden>());
                                uint8_t visMask = meshes[i].visibilityMask;
                                if (const auto* sv = entity.try_get<Component::StreamVisibility>()) {
                                    visible = visible && sv->visible;
                                    if (sv->maskOverride != 0u) visMask = sv->maskOverride;
                                } else if (transformOwner.is_valid()) {
                                    if (const auto* psv = transformOwner.try_get<Component::StreamVisibility>()) {
                                        visible = visible && psv->visible;
                                        if (psv->maskOverride != 0u) visMask = psv->maskOverride;
                                    }
                                }

                                batch.push_back(EcsRequest::CreateMesh{
                                    transformOwner.id(),
                                    entity.id(),
                                    meshes[i].mesh.id(),
                                    meshes[i].pipeline.id(),
                                    EcsRequest::MaterialData{materials[i]},
                                    flags,
                                    visMask,
                                    lodClamp,
                                    lodCfg.lodBias,
                                    lodCfg.cullScreenRadius,
                                    lodCfg.shadowCullScale,
                                    spatialPart,
                                    static_cast<uint8_t>(visible ? 1u : 0u)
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

                // Order-independent observer + system for Component::Deformer (supports BOTH GeometryEntity & Mesh entities!)
                world.observer<const Component::Deformer>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .each([](flecs::entity e, const Component::Deformer&) {
                        e.add<Component::DeformerGpuDirty>();
                    });

                world.observer<const Component::Deformer>()
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::Deformer&) {
                        if (e.has<Component::Mesh>()) {
                            GetChannel(e.world()).send(EcsRequest::DetachDeformer{e.id()});
                        } else {
                            bool hadMeshChild = false;
                            e.children([&](flecs::entity child) {
                                if (child.has<Component::Mesh>()) {
                                    hadMeshChild = true;
                                    GetChannel(e.world()).send(EcsRequest::DetachDeformer{child.id()});
                                }
                            });
                            if (!hadMeshChild) {
                                GetChannel(e.world()).send(EcsRequest::DetachDeformer{e.id()});
                            }
                        }
                    });

                world.system<const Component::Deformer>("EcsRequest::Deformer System")
                    .with<Component::DeformerGpuDirty>()
                    .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestObjects3D"))
                    .run([](flecs::iter& it) {
                        std::vector<EcsRequest::EcsRequest> batch;
                        while (it.next()) {
                            auto deformers = it.field<const Component::Deformer>(0);
                            for (int i = 0; i < it.count(); ++i) {
                                auto entity = it.entity(i);
                                const Component::Deformer& d = deformers[i];

                                Core::DeformerDesc desc{};
                                desc.auxSizeBytes    = d.auxSizeBytes;
                                desc.gridDims        = d.gridDims;
                                desc.rebuildInterval = d.rebuildInterval;
                                desc.paused          = d.paused;
                                desc.enabled         = d.enabled;
                                desc.passes.reserve(d.passes.size());
                                for (const auto& p : d.passes) {
                                    Core::DeformPassDesc pd{};
                                    pd.pipe             = p.pipe.id();
                                    pd.subrangeOffset   = p.subrangeOffset;
                                    pd.subrangeCount    = p.subrangeCount;
                                    pd.maskTexture      = p.maskTexture.id();
                                    pd.params           = p.params;
                                    pd.recomputeNormals = p.recomputeNormals;
                                    desc.passes.push_back(pd);
                                }

                                if (entity.has<Component::Mesh>()) {
                                    batch.push_back(EcsRequest::AttachDeformer{entity.id(), true, std::move(desc)});
                                } else {
                                    bool sentToChild = false;
                                    entity.children([&](flecs::entity child) {
                                        if (child.has<Component::Mesh>()) {
                                            sentToChild = true;
                                            batch.push_back(EcsRequest::AttachDeformer{child.id(), true, desc});
                                        }
                                    });
                                    if (!sentToChild) {
                                        // Shared Asset Mode: attached directly to a registered GeometryEntity!
                                        batch.push_back(EcsRequest::AttachDeformer{entity.id(), false, std::move(desc)});
                                    }
                                }
                                entity.remove<Component::DeformerGpuDirty>();
                            }
                        }
                        if (!batch.empty()) {
                            GetChannel(it.world()).send(std::move(batch));
                        }
                    });
            }
        };
    }
} // namespace Lynn
