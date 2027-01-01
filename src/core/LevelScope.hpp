#pragma once

#include "Global.hpp"
#include "ResourceHelpers.hpp"
#include "ModelLoader.hpp"
#include "flecs.h"

namespace Lynn {

    // Explicit entity scope for a level or encounter: all level entities are created as children
    // of `root()`. Calling `unload()` destructs the hierarchy cleanly, firing all OnRemove observers
    // (DestroyMesh, DestroyTransform, DestroySkeleton, DestroyLight, Physics body removal, etc.).
    class LevelScope {
    public:
        LevelScope() = default;

        static LevelScope create(flecs::world& world, const std::string& name) {
            Assets::ScopedRootScope root(world);
            LevelScope s;
            s.root_ = world.entity(name.c_str());
            return s;
        }

        flecs::entity root() const { return root_; }
        bool isValid() const { return root_.is_valid() && root_.is_alive(); }

        void unload() {
            if (root_.is_valid() && root_.is_alive()) {
                root_.destruct();
            }
            root_ = flecs::entity();
        }

    private:
        flecs::entity root_{};
    };

    // Disables and destructs systems/observers owned by a Flecs module entity while leaving
    // persistent modules and entities completely untouched.
    inline void UnloadModuleScope(flecs::world& world, flecs::entity moduleEntity) {
        if (!moduleEntity.is_valid() || !moduleEntity.is_alive()) return;
        std::vector<flecs::entity> toDestroy;
        moduleEntity.children([&](flecs::entity child) {
            if (child.has(flecs::System) || child.has(flecs::Observer)) {
                toDestroy.push_back(child);
            }
        });
        for (auto& e : toDestroy) {
            if (e.is_alive()) e.destruct();
        }
    }

    template<typename ModuleT>
    inline void UnloadModule(flecs::world& world) {
        flecs::entity mod = world.component<ModuleT>();
        UnloadModuleScope(world, mod);
    }

    namespace Assets {

        // Explicit asset manifest scope for a level or spatial cell.
        // Tracks registered geometries, textures, pipelines, and models so `unloadAll(world)`
        // emits the exact matching Unregister* requests without touching persistent assets.
        class AssetScope {
        public:
            void trackGeometry(const std::string& name)         { geometries_.push_back(name); }
            void trackSkeletonGeometry(const std::string& name) { skeletonGeometries_.push_back(name); }
            void trackTexture(const std::string& name)          { textures_.push_back(name); }
            void trackMeshPipe(const std::string& name)         { meshPipes_.push_back(name); }
            void trackDeformPipe(const std::string& name)       { deformPipes_.push_back(name); }
            void trackModel(const std::string& prefabName)      { models_.push_back(prefabName); }

            void unloadAll(flecs::world& world) {
                for (const auto& m : models_) {
                    unloadModel(world, m);
                }
                for (const auto& g : skeletonGeometries_) {
                    ScopedRootScope root(world);
                    flecs::entity e = world.lookup(g.c_str());
                    if (e.is_valid()) {
                        GetChannel(world).send(EcsRequest::UnregisterSkeletonGeometry{e.id()});
                        e.destruct();
                    }
                }
                for (const auto& g : geometries_) {
                    unregisterMeshGeometry(world, g);
                }
                for (const auto& t : textures_) {
                    unregisterTexture(world, t);
                }
                for (const auto& d : deformPipes_) {
                    unregisterDeformPipe(world, d);
                }
                for (const auto& p : meshPipes_) {
                    unregisterMeshPipe(world, p);
                }
                clear();
            }

            void clear() {
                models_.clear();
                skeletonGeometries_.clear();
                geometries_.clear();
                textures_.clear();
                deformPipes_.clear();
                meshPipes_.clear();
            }

            size_t totalTracked() const {
                return models_.size() + skeletonGeometries_.size() + geometries_.size()
                     + textures_.size() + deformPipes_.size() + meshPipes_.size();
            }

        private:
            std::vector<std::string> models_;
            std::vector<std::string> skeletonGeometries_;
            std::vector<std::string> geometries_;
            std::vector<std::string> textures_;
            std::vector<std::string> deformPipes_;
            std::vector<std::string> meshPipes_;
        };

    } // namespace Assets

} // namespace Lynn
