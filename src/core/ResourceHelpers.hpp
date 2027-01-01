#pragma once

#include "Global.hpp"
#include "WorldRenderBridge.hpp"
#include "PipelineConfig.hpp"
#include "Texture.hpp"
#include "Vertex.hpp"
#include "component/CpuMeshGeometry.hpp"
#include "flecs.h"

namespace Lynn::Assets {

    // Saves and restores flecs::world scope so named assets ("MeshPipe::Basic", "SkeletonPipe::Simple", etc.)
    // always resolve from root scope even when called inside a Flecs module constructor!
    struct ScopedRootScope {
        flecs::world& world;
        flecs::entity prev;
        explicit ScopedRootScope(flecs::world& w) : world(w), prev(w.set_scope(0)) {}
        ~ScopedRootScope() { world.set_scope(prev); }
        ScopedRootScope(const ScopedRootScope&) = delete;
        ScopedRootScope& operator=(const ScopedRootScope&) = delete;
    };

    // ---- MeshPipe & SkeletonPipe (unified RT pipeline/SBT, 1:1 LuEngine Parity) ----
    inline flecs::entity registerMeshPipe(
        flecs::world& world,
        const std::string& name,
        const RayTracingMeshPipelineConfig& config = {.closestHitShader = "shader/mesh_basic.rchit.spv"}) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterMeshPipe{e.id(), config});
        return e;
    }

    inline void unregisterMeshPipe(flecs::world& world, const std::string& name) {
        ScopedRootScope root(world);
        flecs::entity e = world.lookup(name.c_str());
        if (e.is_valid()) {
            GetChannel(world).send(EcsRequest::UnregisterMeshPipe{e.id()});
            e.destruct();
        }
    }

    // Because GPU compute skinning writes standard 64-byte Vertex::Mesh into the CLAS ring,
    // SkeletonPipe shares the exact unified RayTracingMeshPipelineConfig & SBT with MeshPipe!
    inline flecs::entity registerSkeletonPipe(
        flecs::world& world,
        const std::string& name,
        const RayTracingMeshPipelineConfig& config = {.closestHitShader = "shader/mesh_basic.rchit.spv"}) {
        return registerMeshPipe(world, name, config);
    }

    inline void unregisterSkeletonPipe(flecs::world& world, const std::string& name) {
        unregisterMeshPipe(world, name);
    }

    // Look up a skeleton node index by name (for rigid bone attachments via Component::SkeletonMesh::nodeIndex).
    inline uint32_t skeletonNode(
        const flecs::world& world,
        const std::string& skeletonName,
        const std::string& nodeName) {
        const Core::SkeletonAsset* sk = Core::GetAnimationLibrary(world).findSkeleton(skeletonName);
        LYNN_ASSERT(sk != nullptr, "Assets", "skeletonNode", "Unknown skeleton: " + skeletonName);
        const uint32_t idx = sk->findNode(nodeName);
        LYNN_ASSERT(idx != UINT32_MAX, "Assets", "skeletonNode",
            "Unknown node '" + nodeName + "' in skeleton '" + skeletonName + "'.");
        return idx;
    }

    inline uint32_t skeletonNode(
        const std::string& skeletonName,
        const std::string& nodeName) {
        const Core::SkeletonAsset* sk = Core::GetAnimationLibrary().findSkeleton(skeletonName);
        LYNN_ASSERT(sk != nullptr, "Assets", "skeletonNode", "Unknown skeleton: " + skeletonName);
        const uint32_t idx = sk->findNode(nodeName);
        LYNN_ASSERT(idx != UINT32_MAX, "Assets", "skeletonNode",
            "Unknown node '" + nodeName + "' in skeleton '" + skeletonName + "'.");
        return idx;
    }

    inline flecs::entity registerDeformPipe(
        flecs::world& world,
        const std::string& name,
        const DeformPipeConfig& config) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        DeformPipeConfig cfg = config;
        if (cfg.name.empty()) cfg.name = name;
        GetChannel(world).send(EcsRequest::RegisterDeformPipe{e.id(), std::move(cfg)});
        return e;
    }

    inline void unregisterDeformPipe(flecs::world& world, const std::string& name) {
        ScopedRootScope root(world);
        flecs::entity e = world.lookup(name.c_str());
        if (e.is_valid()) {
            GetChannel(world).send(EcsRequest::UnregisterDeformPipe{e.id()});
            e.destruct();
        }
    }

    inline void updateDeformAuxData(
        const flecs::world& world,
        flecs::entity targetEntity,
        std::vector<uint8_t> bytes,
        uint32_t byteOffset = 0u) {
        if (!targetEntity.is_valid() || bytes.empty()) return;
        GetChannel(world).send(EcsRequest::UpdateDeformAuxData{
            targetEntity.id(), byteOffset, std::move(bytes)
        });
    }

    inline flecs::entity registerMeshGeometry(
        flecs::world& world,
        const std::string& name,
        std::vector<Vertex::Mesh> vertices,
        std::vector<uint32_t> indices,
        bool allowBlasUpdate = false,
        float cullScreenRadius = 0.0f,
        bool keepCpuCopy = false) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        if (keepCpuCopy) {
            e.set<Component::CpuMeshGeometry>(Component::CpuMeshGeometry::fromVertices(vertices, indices));
        }
        // Build watertight Cluster-DAG on the calling ECS/Worker thread (0.00 ms Render Thread CPU work!)
        Shape::MeshClusterDagCpu dag = Shape::buildMeshClusterDag(vertices, indices, allowBlasUpdate);
        GetChannel(world).send(EcsRequest::RegisterMeshClusterDag{
            e.id(), std::move(dag), allowBlasUpdate, cullScreenRadius
        });
        return e;
    }

    // Registers a Cluster-DAG pre-built off the Render Thread (zero Render Thread CPU hitch!)
    inline flecs::entity registerMeshClusterDag(
        flecs::world& world,
        const std::string& name,
        Shape::MeshClusterDagCpu&& dag,
        bool allowBlasUpdate = false,
        float cullScreenRadius = 0.0f) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterMeshClusterDag{
            e.id(), std::move(dag), allowBlasUpdate, cullScreenRadius
        });
        return e;
    }

    // Registers a 1..4 tier LOD geometry chain atomically under ONE named Flecs entity!
    inline flecs::entity registerMeshGeometryLod(
        flecs::world& world,
        const std::string& name,
        std::vector<std::pair<std::vector<Vertex::Mesh>, std::vector<uint32_t>>> lodLevels,
        const glm::vec4& screenThresholds = {0.18f, 0.08f, 0.03f, 0.004f},
        bool allowBlasUpdate = false) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterMeshGeometryLod{
            e.id(), std::move(lodLevels), screenThresholds, allowBlasUpdate
        });
        return e;
    }

    template<typename ShapeT>
    inline flecs::entity registerShape(
        flecs::world& world,
        const std::string& name,
        bool allowBlasUpdate = false) {
        return registerMeshGeometry(world, name, ShapeT::vertices, ShapeT::indices, allowBlasUpdate);
    }

    inline void unregisterMeshGeometry(flecs::world& world, const std::string& name) {
        ScopedRootScope root(world);
        flecs::entity e = world.lookup(name.c_str());
        if (e.is_valid()) {
            GetChannel(world).send(EcsRequest::UnregisterMeshGeometry{e.id()});
            e.destruct();
        }
    }

    inline flecs::entity registerTexture(
        flecs::world& world,
        const std::string& name,
        const std::string& filePath,
        VkFormat format = VK_FORMAT_R8G8B8A8_SRGB) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterTexture{
            e.id(), Core::TextureCpu(filePath, format)
        });
        return e;
    }

    inline flecs::entity registerTexture(
        flecs::world& world,
        const std::string& name,
        Core::TextureCpu&& cpuTexture) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterTexture{
            e.id(), std::move(cpuTexture)
        });
        return e;
    }

    // Tier 5 Dual-Tier Streamed Texture: uploads <= lowMipMaxDim tail immediately via VK_EXT_host_image_copy,
    // streams full high-res mips on demand within TexturePackage's VRAM budget!
    inline flecs::entity registerStreamedTexture(
        flecs::world& world,
        const std::string& name,
        Core::TextureCpu&& cpuTexture,
        uint32_t lowMipMaxDim = 64u) {
        ScopedRootScope root(world);
        flecs::entity e = world.entity(name.c_str());
        GetChannel(world).send(EcsRequest::RegisterStreamedTexture{
            e.id(), std::move(cpuTexture), lowMipMaxDim
        });
        return e;
    }

    inline flecs::entity registerStreamedTexture(
        flecs::world& world,
        const std::string& name,
        const std::string& filePath,
        VkFormat format = VK_FORMAT_R8G8B8A8_SRGB,
        uint32_t lowMipMaxDim = 64u) {
        return registerStreamedTexture(world, name, Core::TextureCpu(filePath, format), lowMipMaxDim);
    }

    inline void touchStreamedTexture(const flecs::world& world, flecs::entity texEntity, bool wantHighRes = true) {
        if (!texEntity.is_valid()) return;
        GetChannel(world).send(EcsRequest::TouchStreamedTexture{
            texEntity.id(), static_cast<uint8_t>(wantHighRes ? 1u : 0u)
        });
    }

    inline void setStreamingVramBudgets(const flecs::world& world,
                                        uint64_t textureBudgetBytes,
                                        uint64_t clasBudgetBytes = 0u) {
        GetChannel(world).send(EcsRequest::SetStreamingVramBudgets{textureBudgetBytes, clasBudgetBytes});
    }

    inline void unregisterTexture(flecs::world& world, const std::string& name) {
        ScopedRootScope root(world);
        flecs::entity e = world.lookup(name.c_str());
        if (e.is_valid()) {
            GetChannel(world).send(EcsRequest::UnregisterTexture{e.id()});
            e.destruct();
        }
    }

    inline void setRayGenShader(flecs::world& world, const std::string& path) {
        GetChannel(world).send(EcsRequest::SetRayGenShader{path});
    }

    inline void setMissShader(flecs::world& world, uint32_t rayType, const std::string& path) {
        GetChannel(world).send(EcsRequest::SetMissShader{rayType, path});
    }

    inline void setSkyTexture(const flecs::world& world, flecs::entity skyTex,
                              float rotationRad = 0.0f, float intensity = 1.0f) {
        GetChannel(world).send(EcsRequest::SetSkyTexture{skyTex.id(), rotationRad, intensity});
    }

    inline void clearSkyTexture(const flecs::world& world) {
        GetChannel(world).send(EcsRequest::SetSkyTexture{0u, 0.0f, 1.0f});
    }

    inline void updateRayTracingConfig(const flecs::world& world, const RayTracingConfig& cfg) {
        GetChannel(world).send(EcsRequest::UpdateRayTracingConfig{cfg});
    }

} // namespace Lynn::Assets
