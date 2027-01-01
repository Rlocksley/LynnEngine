#pragma once

#include "WorldRenderBridge.hpp"
#include "flecs.h"
#include "component/Material.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Static.hpp"
#include "component/LodSettings.hpp"
#include "component/StreamVisibilityTypes.hpp"
#include "instance/MeshInstance.hpp"

// ============================================================================
//  Skeleton / SkeletonMesh (1:1 LuEngine Parity + Hardware RT CLAS/PTLAS)
//
//  parent entity   : Transform + TransformGpu + Skeleton (+ AnimationStateMachine)
//  child entities  : SkeletonMesh + Material -> skinned via GPU CLAS or rigidly attached to a bone node
//
//  Optional MeshTransform on parent:
//    world = Transform * MeshTransform * (skinning OR skeleton.node[nodeIndex]) * vertex
//
//  Rigidly attach ANY static prop (sword/shield/helmet) to a bone with ZERO skinning cost:
//    world.entity().child_of(character)
//         .set<Lynn::Component::SkeletonMesh>({
//             .mesh      = swordGeometry,
//             .pipeline  = pipe,
//             .nodeIndex = Lynn::Assets::skeletonNode(world, "Hero", "RightHand")
//         })
//         .set<Lynn::Component::Material>(...);
// ============================================================================

namespace Lynn {
    namespace Component {
        struct Skeleton {
            flecs::entity asset{};     // skeleton asset entity ("SkeletonAsset::<name>")
        };

        struct SkeletonMesh {
            flecs::entity mesh{};                  // geometry entity (Vertex::Skeleton DAG or static Vertex::Mesh DAG if rigid)
            flecs::entity pipeline{};              // skeleton pipeline (App::registerSkeletonPipe)
            uint32_t      nodeIndex{UINT32_MAX};   // UINT32_MAX = skinned by bone weights, else rigidly attached to node
            bool          castShadows{true};
            bool          alphaTested{false};
            bool          twoSided{false};
            uint8_t       visibilityMask{0xFFu};
        };

        struct SkeletonGpuDirty {};
        struct SkeletonMeshGpuDirty {};
    }

    namespace Module {
        struct Skeleton {
            explicit Skeleton(flecs::world& world) {
                world.component<Component::Skeleton>();
                world.component<Component::SkeletonMesh>();

                // ---- Skeleton instance: create / update / destroy (order-independent Flecs 4.1 safe) ----
                world.observer<const Component::Skeleton>()
                    .with<Component::Transform>().filter()
                    .with<Component::TransformGpu>().filter()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .each([](flecs::entity e, const Component::Skeleton&) {
                        e.add<Component::SkeletonGpuDirty>();
                    });

                world.observer()
                    .with<Component::Skeleton>().filter()
                    .with<Component::Transform>()
                    .with<Component::TransformGpu>()
                    .event(flecs::OnAdd)
                    .each([](flecs::entity e) {
                        e.add<Component::SkeletonGpuDirty>();
                    });

                world.system<const Component::Skeleton>("EcsRequest::CreateSkeleton System")
                    .with<Component::SkeletonGpuDirty>()
                    .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestSkeleton3D"))
                    .run([](flecs::iter& it) {
                        std::vector<EcsRequest::EcsRequest> requests;
                        while (it.next()) {
                            auto skeletons = it.field<const Component::Skeleton>(0);
                            for (int i = 0; i < it.count(); ++i) {
                                auto entity = it.entity(i);
                                if (skeletons[i].asset.is_valid()) {
                                    requests.push_back(EcsRequest::CreateSkeleton{
                                        entity.id(), skeletons[i].asset.id()
                                    });
                                }
                                entity.remove<Component::SkeletonGpuDirty>();
                            }
                        }
                        if (!requests.empty()) {
                            GetChannel(it.world()).send(std::move(requests));
                        }
                    });

                world.observer<const Component::Skeleton>()
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::Skeleton&) {
                        GetChannel(e.world()).send(EcsRequest::DestroySkeleton{e.id()});
                    });

                // ---- SkeletonMesh: create / update / destroy ----
                // term order: 0 SkeletonMesh, 1 Material, 2 Transform (up), 3 TransformGpu (up), 4 Skeleton (up)
                world.observer<const Component::SkeletonMesh, const Component::Material>()
                    .with<Component::Transform>().filter()
                    .with<Component::TransformGpu>().filter()
                    .with<Component::Skeleton>().filter()
                    .term_at(2).up()
                    .term_at(3).up()
                    .term_at(4).up()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .each([](flecs::entity e, const Component::SkeletonMesh&, const Component::Material&) {
                        e.add<Component::SkeletonMeshGpuDirty>();
                    });

                world.observer()
                    .with<Component::SkeletonMesh>().filter()
                    .with<Component::Material>().filter()
                    .with<Component::Transform>()
                    .with<Component::TransformGpu>()
                    .with<Component::Skeleton>()
                    .term_at(2).up()
                    .term_at(3).up()
                    .term_at(4).up()
                    .event(flecs::OnAdd)
                    .each([](flecs::entity e) {
                        e.add<Component::SkeletonMeshGpuDirty>();
                    });

                world.observer<const Component::MeshTransform>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity parent, const Component::MeshTransform&) {
                        parent.children([](flecs::entity child) {
                            if (child.has<Component::SkeletonMesh>()) child.add<Component::SkeletonMeshGpuDirty>();
                        });
                    });

                world.observer()
                    .with<Component::Static>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity parent) {
                        parent.children([](flecs::entity child) {
                            if (child.has<Component::SkeletonMesh>()) child.add<Component::SkeletonMeshGpuDirty>();
                        });
                    });

                world.observer<const Component::LodSettings>()
                    .event(flecs::OnAdd)
                    .event(flecs::OnSet)
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::LodSettings&) {
                        if (e.has<Component::SkeletonMesh>()) {
                            e.add<Component::SkeletonMeshGpuDirty>();
                        }
                        e.children([](flecs::entity child) {
                            if (child.has<Component::SkeletonMesh>()) child.add<Component::SkeletonMeshGpuDirty>();
                        });
                    });

                world.system<const Component::SkeletonMesh, const Component::Material>("EcsRequest::CreateSkeletonMesh System")
                    .with<Component::SkeletonMeshGpuDirty>()
                    .kind(world.lookup("Lynn::Module::EcsRequestPhases::EcsRequestObjects3D"))
                    .run([](flecs::iter& it) {
                        std::vector<EcsRequest::EcsRequest> requests;
                        while (it.next()) {
                            auto meshes    = it.field<const Component::SkeletonMesh>(0);
                            auto materials = it.field<const Component::Material>(1);
                            for (int i = 0; i < it.count(); ++i) {
                                auto entity = it.entity(i);
                                flecs::entity skelOwner = entity.parent();
                                while (skelOwner.is_valid() && !skelOwner.has<Component::Skeleton>()) {
                                    skelOwner = skelOwner.parent();
                                }
                                if (!skelOwner.is_valid()) {
                                    entity.remove<Component::SkeletonMeshGpuDirty>();
                                    continue;
                                }

                                uint32_t flags = Core::MESH_FLAG_IS_SKELETON;
                                if (meshes[i].castShadows) flags |= Core::MESH_FLAG_CAST_SHADOW;
                                if (skelOwner.has<Component::Static>()) flags |= Core::MESH_FLAG_IS_STATIC;
                                if (meshes[i].alphaTested) flags |= Core::MESH_FLAG_ALPHA_TESTED;
                                if (meshes[i].twoSided) flags |= Core::MESH_FLAG_TWO_SIDED;

                                Component::LodSettings lodCfg{};
                                if (const auto* childLod = entity.try_get<Component::LodSettings>()) {
                                    lodCfg = *childLod;
                                } else if (const auto* parentLod = skelOwner.try_get<Component::LodSettings>()) {
                                    lodCfg = *parentLod;
                                }
                                const uint8_t lodFlags =
                                    (lodCfg.disableLod ? static_cast<uint8_t>(Core::MESH_LOD_FLAG_DISABLE_LOD) : 0u) |
                                    (lodCfg.neverCull  ? static_cast<uint8_t>(Core::MESH_LOD_FLAG_NEVER_CULL)  : 0u);
                                const uint32_t lodClamp = Core::packMeshLodClampAndFlags(lodCfg.minLod, lodCfg.maxLod, lodFlags);

                                bool visible = !entity.has<Component::MeshHidden>() && !skelOwner.has<Component::MeshHidden>();
                                uint8_t visMask = meshes[i].visibilityMask;
                                if (const auto* sv = entity.try_get<Component::StreamVisibility>()) {
                                    visible = visible && sv->visible;
                                    if (sv->maskOverride != 0u) visMask = sv->maskOverride;
                                } else if (const auto* psv = skelOwner.try_get<Component::StreamVisibility>()) {
                                    visible = visible && psv->visible;
                                    if (psv->maskOverride != 0u) visMask = psv->maskOverride;
                                }

                                requests.push_back(EcsRequest::CreateSkeletonMesh{
                                    skelOwner.id(),
                                    entity.id(),
                                    meshes[i].mesh.id(),
                                    meshes[i].pipeline.id(),
                                    EcsRequest::MaterialData{materials[i]},
                                    meshes[i].nodeIndex,
                                    flags,
                                    visMask,
                                    lodClamp,
                                    lodCfg.lodBias,
                                    lodCfg.cullScreenRadius,
                                    lodCfg.shadowCullScale,
                                    static_cast<uint8_t>(visible ? 1u : 0u)
                                });
                                entity.remove<Component::SkeletonMeshGpuDirty>();
                            }
                        }
                        if (!requests.empty()) {
                            GetChannel(it.world()).send(std::move(requests));
                        }
                    });

                world.observer<const Component::SkeletonMesh>()
                    .event(flecs::OnRemove)
                    .each([](flecs::entity e, const Component::SkeletonMesh&) {
                        GetChannel(e.world()).send(EcsRequest::DestroySkeletonMesh{e.id()});
                    });
            }
        };
    }
} // namespace Lynn
