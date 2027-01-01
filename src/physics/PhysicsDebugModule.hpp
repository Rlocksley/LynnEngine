#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "ResourceHelpers.hpp"
#include "PhysicsModule.hpp"
#include "component/Transform.hpp"
#include "component/TransformGpu.hpp"
#include "component/Mesh.hpp"
#include "component/Material.hpp"
#include "component/StreamVisibilityTypes.hpp"
#include "shape/Shape.hpp"

namespace Lynn {

    namespace Component {

        struct PhysicsDebugConfig {
            bool      enabled{true};
            glm::vec4 staticColor{0.25f, 0.55f, 1.00f, 1.0f};
            glm::vec4 kinematicColor{1.00f, 0.85f, 0.20f, 1.0f};
            glm::vec4 dynamicColor{0.25f, 1.00f, 0.35f, 1.0f};
            glm::vec4 sleepingColor{0.10f, 0.45f, 0.18f, 1.0f};
            glm::vec4 frozenColor{0.15f, 0.90f, 1.00f, 1.0f};
            glm::vec4 sensorColor{0.95f, 0.30f, 1.00f, 1.0f};
            glm::vec4 sensorActiveColor{1.00f, 0.75f, 1.00f, 1.0f};
            glm::vec4 characterColor{1.00f, 0.50f, 0.15f, 1.0f};
            glm::vec4 terrainActiveColor{0.20f, 0.90f, 0.45f, 1.0f};
            glm::vec4 terrainInactiveColor{0.35f, 0.38f, 0.42f, 1.0f};
        };

        struct PhysicsDebugProxy {
            flecs::entity proxyRoot{};
            flecs::entity proxyMesh{};
            glm::vec4     lastColor{0.0f};
            glm::vec3     localOffset{0.0f};
            glm::quat     localRotation{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec3     scale{1.0f};
        };

    } // namespace Component

    namespace Module {

        // Pure Ray-Traced Physics & Streaming Debug Visualization Module!
        // Uses MeshPipe::PhysicsDebug (barycentric wireframe .rchit/.rahit) with MASK_PRIMARY-only and
        // castShadows=false so debug cages NEVER cast shadows or pollute mirror/water reflections,
        // and toggles instantaneously via Tier 3 Component::MeshHidden!
        struct PhysicsDebug {
            explicit PhysicsDebug(flecs::world& world) {
                using namespace Component;
                using Transform    = Component::Transform;
                using TransformGpu = Component::TransformGpu;
                using Mesh         = Component::Mesh;
                using Material     = Component::Material;
                world.import<PhysicsCore>();
                world.component<PhysicsDebugConfig>();
                world.component<PhysicsDebugProxy>();
                world.ensure<PhysicsDebugConfig>();

                // Register pure RT wireframe debug pipeline & unit proxy geometries
                const flecs::entity_t dbgPipeId = Assets::registerMeshPipe(world, "::MeshPipe::PhysicsDebug", RayTracingMeshPipelineConfig{
                    .name                  = "MeshPipe::PhysicsDebug",
                    .closestHitShader      = "shader/physics_debug.rchit.spv",
                    .anyHitShader          = "shader/physics_debug.rahit.spv",
                    .opaque                = false,
                    .twoSided              = true,
                    .defaultVisibilityMask = Core::MASK_PRIMARY
                }).id();
                const flecs::entity_t boxGeoId    = Assets::registerShape<Shape::Cube>(world, "::Mesh::PhysDbgBox").id();
                const flecs::entity_t sphereGeoId = Assets::registerShape<Shape::Sphere>(world, "::Mesh::PhysDbgSphere").id();

                const flecs::entity pQueries = world.lookup("::Lynn::PhysicsPhase::Queries");

                // Clean proxy teardown when physics entity is destroyed
                world.observer<const PhysicsDebugProxy>()
                    .event(flecs::OnRemove)
                    .each([](flecs::entity, const PhysicsDebugProxy& p) {
                        if (p.proxyRoot.is_valid() && p.proxyRoot.is_alive()) {
                            p.proxyRoot.destruct();
                        }
                    });

                // Sync & create RT debug proxies for RigidBodies, Sensors, and Characters
                world.system("Lynn::PhysicsDebug::Sync")
                    .kind(pQueries)
                    .immediate()
                    .run([dbgPipeId, boxGeoId, sphereGeoId](flecs::iter& it) {
                        while (it.next()) {}
                        flecs::world w = it.world();
                        const auto& cfg = w.ensure<PhysicsDebugConfig>();

                        const flecs::entity dbgPipe(w, dbgPipeId);
                        const flecs::entity boxGeo(w, boxGeoId);
                        const flecs::entity sphereGeo(w, sphereGeoId);
                        if (!dbgPipe.is_alive() || !boxGeo.is_alive() || !sphereGeo.is_alive()) return;

                        auto resolveColor = [&](flecs::entity e) -> glm::vec4 {
                            if (e.has<PhysicsFrozenByTerrain>() || e.has<PhysicsInactive>()) return cfg.frozenColor;
                            if (e.has<PhysicsSensor>()) {
                                bool anyOverlap = false;
                                e.each<Overlapping>([&](flecs::entity) { anyOverlap = true; });
                                return anyOverlap ? cfg.sensorActiveColor : cfg.sensorColor;
                            }
                            if (e.has<CharacterRigidBody>() || e.has<CharacterVirtual>()) return cfg.characterColor;
                            if (const auto* rb = e.try_get<RigidBodyDesc>()) {
                                if (rb->kind == BodyKind::Static) return cfg.staticColor;
                                if (rb->kind == BodyKind::Kinematic) return cfg.kinematicColor;
                                return e.has<PhysicsSleeping>() ? cfg.sleepingColor : cfg.dynamicColor;
                            }
                            return cfg.dynamicColor;
                        };

                        auto ensureProxy = [&](flecs::entity owner, ShapeKind kind, glm::vec3 he,
                                               glm::vec3 offset, glm::quat rot) {
                            if (owner.has<PhysicsDebugProxy>()) return;
                            const flecs::entity geo = (kind == ShapeKind::Sphere || kind == ShapeKind::Capsule)
                                ? sphereGeo : boxGeo;
                            glm::vec3 sc = he * 2.0f;
                            if (kind == ShapeKind::Sphere) sc = glm::vec3(he.x * 2.0f);
                            else if (kind == ShapeKind::Capsule || kind == ShapeKind::Cylinder) {
                                sc = glm::vec3(he.x * 2.0f, (he.y + he.x) * 2.0f, he.x * 2.0f);
                            }

                            const glm::vec4 col = resolveColor(owner);
                            const auto* tf = owner.try_get<Transform>();
                            const glm::vec3 pos = tf ? (tf->position + tf->rotation * offset) : offset;
                            const glm::quat q   = tf ? (tf->rotation * rot) : rot;

                            flecs::entity root = w.entity()
                                .set<Transform>({pos, q, sc})
                                .add<TransformGpu>();
                            if (!cfg.enabled) root.add<MeshHidden>();

                            flecs::entity mesh = w.entity()
                                .child_of(root)
                                .set<Mesh>({
                                    .mesh           = geo,
                                    .pipeline       = dbgPipe,
                                    .castShadows    = false,
                                    .alphaTested    = true,
                                    .twoSided       = true,
                                    .visibilityMask = Core::MASK_PRIMARY
                                })
                                .set<Material>({.albedo = col, .emission = col * 0.5f});

                            owner.set<PhysicsDebugProxy>({root, mesh, col, offset, rot, sc});
                        };

                        // Create missing proxies
                        std::vector<flecs::entity_t> needRb, needSens, needChar;
                        w.query_builder<const RigidBodyDesc, const Transform>().without<PhysicsDebugProxy>().build()
                            .each([&](flecs::entity e, const RigidBodyDesc&, const Transform&) { needRb.push_back(e.id()); });
                        w.query_builder<const PhysicsSensor, const Transform>().without<PhysicsDebugProxy>().build()
                            .each([&](flecs::entity e, const PhysicsSensor&, const Transform&) { needSens.push_back(e.id()); });
                        w.query_builder<const CharacterVirtualDesc, const Transform>().without<PhysicsDebugProxy>().build()
                            .each([&](flecs::entity e, const CharacterVirtualDesc&, const Transform&) { needChar.push_back(e.id()); });
                        w.query_builder<const CharacterRigidBodyDesc, const Transform>().without<PhysicsDebugProxy>().build()
                            .each([&](flecs::entity e, const CharacterRigidBodyDesc&, const Transform&) { needChar.push_back(e.id()); });

                        for (auto id : needRb) {
                            flecs::entity e(w, id);
                            if (const auto* d = e.try_get<RigidBodyDesc>()) {
                                ensureProxy(e, d->shape, d->halfExtents, d->localOffset, d->localRotation);
                            }
                        }
                        for (auto id : needSens) {
                            flecs::entity e(w, id);
                            if (const auto* s = e.try_get<PhysicsSensor>()) {
                                ensureProxy(e, s->shape, s->halfExtents, s->localOffset, s->localRotation);
                            }
                        }
                        for (auto id : needChar) {
                            flecs::entity e(w, id);
                            if (const auto* d = e.try_get<CharacterVirtualDesc>()) {
                                ensureProxy(e, ShapeKind::Capsule, {d->standingRadius, d->standingHalfHeight, d->standingRadius},
                                            {0.0f, d->standingHalfHeight + d->standingRadius, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
                            } else if (const auto* rd = e.try_get<CharacterRigidBodyDesc>()) {
                                ensureProxy(e, ShapeKind::Capsule, {rd->standingRadius, rd->standingHalfHeight, rd->standingRadius},
                                            {0.0f, rd->standingHalfHeight + rd->standingRadius, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f});
                            }
                        }

                        // Follow transforms, toggle visibility via O(1) MeshHidden, and update state color!
                        struct PendingVis { flecs::entity root; bool hide; };
                        struct PendingMat { flecs::entity mesh; glm::vec4 col; };
                        std::vector<PendingVis> visUpdates;
                        std::vector<PendingMat> matUpdates;

                        w.each([&](flecs::entity e, const Transform& tf, PhysicsDebugProxy& p) {
                            if (!p.proxyRoot.is_valid() || !p.proxyRoot.is_alive()) return;
                            const bool hiddenNow = p.proxyRoot.has<MeshHidden>();
                            if (cfg.enabled && hiddenNow) visUpdates.push_back({p.proxyRoot, false});
                            else if (!cfg.enabled && !hiddenNow) visUpdates.push_back({p.proxyRoot, true});

                            if (!cfg.enabled) return;

                            if (auto* ptf = p.proxyRoot.try_get_mut<Transform>()) {
                                ptf->position = tf.position + tf.rotation * p.localOffset;
                                ptf->rotation = tf.rotation * p.localRotation;
                                ptf->scale    = p.scale;
                            }
                            const glm::vec4 col = resolveColor(e);
                            if (glm::dot(col - p.lastColor, col - p.lastColor) > 1e-4f) {
                                p.lastColor = col;
                                if (p.proxyMesh.is_valid() && p.proxyMesh.is_alive()) {
                                    matUpdates.push_back({p.proxyMesh, col});
                                }
                            }
                        });

                        for (auto& u : visUpdates) {
                            if (!u.root.is_alive()) continue;
                            if (u.hide) u.root.add<MeshHidden>();
                            else u.root.remove<MeshHidden>();
                        }
                        for (auto& m : matUpdates) {
                            if (m.mesh.is_alive()) {
                                m.mesh.set<Material>({.albedo = m.col, .emission = m.col * 0.5f});
                            }
                        }
                    });
            }
        };

    } // namespace Module

} // namespace Lynn
