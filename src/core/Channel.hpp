#pragma once

#include "Global.hpp"
#include "flecs.h"
#include "component/Transform.hpp"
#include "component/Material.hpp"
#include "component/Light.hpp"
#include "CameraData.hpp"
#include "Vertex.hpp"
#include "Texture.hpp"
#include "PipelineConfig.hpp"
#include "DeformDesc.hpp"
#include "AnimationLibrary.hpp"
#include "ClusterDagBuilder.hpp"

namespace Lynn {

    namespace EcsRequest {

        struct CreateTransform      { flecs::entity_t entity; Component::WorldTransform transform; };
        struct UpdateTransform      { flecs::entity_t entity; Component::WorldTransform transform; };
        struct DestroyTransform     { flecs::entity_t entity; };

        struct CreateMeshTransform  { flecs::entity_t entity; Component::MeshTransform transform; };
        struct UpdateMeshTransform  { flecs::entity_t entity; Component::MeshTransform transform; };
        struct DestroyMeshTransform { flecs::entity_t entity; };

        struct MaterialData {
            flecs::entity_t textures[Component::Material::MAX_TEXTURES]{};
            glm::vec4 albedo{1.0f, 1.0f, 1.0f, 1.0f};
            glm::vec4 ambient{0.0f, 0.0f, 0.0f, 1.0f};
            glm::vec4 emission{0.0f, 0.0f, 0.0f, 1.0f};
            glm::vec4 specularColor{1.0f, 1.0f, 1.0f, 0.5f};
            float roughness{0.5f};
            float metallic{0.0f};
            float ior{1.5f};
            float reflectivity{0.0f};
            float clearcoat{0.0f};
            float clearcoatRoughness{0.1f};
            float anisotropy{0.0f};
            float subsurface{0.0f};
            glm::vec2 uvScale{1.0f, 1.0f};
            float detailUvScale{4.0f};
            float normalStrength{1.0f};

            MaterialData() = default;
            explicit MaterialData(const Component::Material& m)
                : albedo(m.albedo),
                  ambient(m.ambient),
                  emission(m.emission),
                  specularColor(m.specularColor),
                  roughness(m.roughness),
                  metallic(m.metallic),
                  ior(m.ior),
                  reflectivity(m.reflectivity),
                  clearcoat(m.clearcoat),
                  clearcoatRoughness(m.clearcoatRoughness),
                  anisotropy(m.anisotropy),
                  subsurface(m.subsurface),
                  uvScale(m.uvScale),
                  detailUvScale(m.detailUvScale),
                  normalStrength(m.normalStrength) {
                for (uint32_t i = 0; i < Component::Material::MAX_TEXTURES; ++i) {
                    textures[i] = m.textures[i].id();
                }
            }
        };

        struct CreateMesh {
            flecs::entity_t parent{0u};
            flecs::entity_t entity{0u};
            flecs::entity_t mesh{0u};
            flecs::entity_t pipe{0u};
            MaterialData    material{};
            uint32_t        flags{1u};
            uint8_t         visibilityMask{0xFFu};
            uint32_t        lodClampAndFlags{0x00000700u};
            float           lodBias{0.0f};
            float           cullScreenRadius{-1.0f};
            float           shadowCullScale{0.35f};
            uint32_t        spatialPartition{UINT32_MAX}; // UINT32_MAX = auto spatial/dynamic assignment
            uint8_t         visible{1u};                  // 1 = visible, 0 = MeshHidden warm slot
        };
        struct DestroyMesh { flecs::entity_t entity{0u}; };

        // Compact 16-byte warm-slot visibility toggle (O(1) PTLAS + skinning/deform skip, zero VMA churn)
        struct SetMeshVisibility {
            flecs::entity_t entity{0u};
            uint8_t         visible{1u};
            uint8_t         visibilityMaskOverride{0u}; // 0 = keep current mask
        };

        // ---- Skeleton & Skinned/Rigid-Attached SkeletonMesh Requests (1:1 LuEngine Parity) ----
        struct UpdateSkeletonPose {
            flecs::entity_t entity{0u};
            uint32_t        firstPose{0u};
            uint32_t        nodeCount{0u};
        };
        struct RegisterSkeletonAsset {
            flecs::entity_t     entity{0u};
            Core::SkeletonAsset asset{};
        };
        struct UnregisterSkeletonAsset { flecs::entity_t entity{0u}; };

        struct RegisterSkeletonGeometry {
            flecs::entity_t              entity{0u};
            Shape::SkeletonClusterDagCpu dag{};
            float                        cullScreenRadius{0.0f};
        };
        struct UnregisterSkeletonGeometry { flecs::entity_t entity{0u}; };

        struct CreateSkeleton {
            flecs::entity_t entity{0u};
            flecs::entity_t asset{0u};
        };
        struct DestroySkeleton { flecs::entity_t entity{0u}; };

        struct CreateSkeletonMesh {
            flecs::entity_t parent{0u};
            flecs::entity_t entity{0u};
            flecs::entity_t mesh{0u};
            flecs::entity_t pipe{0u};
            MaterialData    material{};
            uint32_t        nodeIndex{UINT32_MAX}; // UINT32_MAX = skinned, else rigid bone attachment
            uint32_t        flags{1u};
            uint8_t         visibilityMask{0xFFu};
            uint32_t        lodClampAndFlags{0x00000700u};
            float           lodBias{0.0f};
            float           cullScreenRadius{-1.0f};
            float           shadowCullScale{0.35f};
            uint8_t         visible{1u};
        };
        struct DestroySkeletonMesh { flecs::entity_t entity{0u}; };

        struct CreateLight  { flecs::entity_t parent{0u}; flecs::entity_t entity{0u}; Component::Light light{}; };
        struct DestroyLight { flecs::entity_t entity{0u}; };
        struct UpdateCamera { CameraData cameraData{}; };

        struct RegisterMeshGeometry {
            flecs::entity_t entity{0u};
            std::vector<Vertex::Mesh> vertices;
            std::vector<uint32_t> indices;
            bool allowBlasUpdate{false};
        };
        struct RegisterMeshGeometryLod {
            flecs::entity_t entity{0u};
            std::vector<std::pair<std::vector<Vertex::Mesh>, std::vector<uint32_t>>> lodLevels;
            glm::vec4 screenThresholds{0.18f, 0.08f, 0.03f, 0.004f};
            bool allowBlasUpdate{false};
        };
        // Pre-built Cluster-DAG constructed off the Render Thread (on StreamingJobPool or ECS thread)
        struct RegisterMeshClusterDag {
            flecs::entity_t          entity{0u};
            Shape::MeshClusterDagCpu dag{};
            bool                     allowBlasUpdate{false};
            float                    cullScreenRadius{0.0f};
        };
        struct UnregisterMeshGeometry { flecs::entity_t entity{0u}; };

        struct RegisterTexture {
            flecs::entity_t entity{0u};
            Core::TextureCpu texture{};
        };
        struct RegisterStreamedTexture {
            flecs::entity_t  entity{0u};
            Core::TextureCpu texture{};
            uint32_t         lowMipMaxDim{64u};
        };
        struct TouchStreamedTexture {
            flecs::entity_t entity{0u};
            uint8_t         wantHighRes{1u};
        };
        struct SetStreamingVramBudgets {
            uint64_t textureBudgetBytes{0u}; // 0 = unchanged
            uint64_t clasBudgetBytes{0u};    // 0 = unchanged
        };
        struct UnregisterTexture { flecs::entity_t entity{0u}; };

        struct RegisterMeshPipe {
            flecs::entity_t entity{0u};
            RayTracingMeshPipelineConfig config{};
        };
        struct UnregisterMeshPipe { flecs::entity_t entity{0u}; };

        struct RegisterDeformPipe {
            flecs::entity_t entity{0u};
            DeformPipeConfig config{};
        };
        struct UnregisterDeformPipe { flecs::entity_t entity{0u}; };

        struct AttachDeformer {
            flecs::entity_t    targetEntity{0u};
            bool               isMeshInstance{false};
            Core::DeformerDesc desc{};
        };
        struct UpdateDeformAuxData {
            flecs::entity_t      targetEntity{0u};
            uint32_t             byteOffset{0u};
            std::vector<uint8_t> bytes{};
        };
        struct DetachDeformer { flecs::entity_t targetEntity{0u}; };

        struct SetRayGenShader        { std::string shaderPath; };
        struct SetMissShader          { uint32_t rayType{0u}; std::string shaderPath; };
        struct SetSkyTexture          { flecs::entity_t entity{0u}; float rotationRad{0.0f}; float intensity{1.0f}; };
        struct UpdateRayTracingConfig { RayTracingConfig config{}; };

        struct LoadingBarrier { uint64_t token{0u}; };

        using EcsRequest = std::variant<
            CreateTransform, DestroyTransform,
            CreateMeshTransform, DestroyMeshTransform,
            CreateMesh, DestroyMesh, SetMeshVisibility,
            RegisterSkeletonAsset, UnregisterSkeletonAsset,
            RegisterSkeletonGeometry, UnregisterSkeletonGeometry,
            CreateSkeleton, DestroySkeleton,
            CreateSkeletonMesh, DestroySkeletonMesh,
            CreateLight, DestroyLight,
            UpdateCamera,
            RegisterMeshGeometry, RegisterMeshGeometryLod, RegisterMeshClusterDag, UnregisterMeshGeometry,
            RegisterTexture, RegisterStreamedTexture, TouchStreamedTexture, SetStreamingVramBudgets, UnregisterTexture,
            RegisterMeshPipe, UnregisterMeshPipe,
            RegisterDeformPipe, UnregisterDeformPipe,
            AttachDeformer, UpdateDeformAuxData, DetachDeformer,
            SetRayGenShader, SetMissShader, SetSkyTexture,
            UpdateRayTracingConfig,
            LoadingBarrier>;

    } // namespace EcsRequest

    class Channel {
    public:
        void send(const EcsRequest::EcsRequest& req) {
            std::lock_guard<std::mutex> lock(mutex_);
            requestQueue_.push_back(req);
        }

        void send(EcsRequest::EcsRequest&& req) {
            std::lock_guard<std::mutex> lock(mutex_);
            requestQueue_.push_back(std::move(req));
        }

        void send(std::vector<EcsRequest::EcsRequest>&& reqs) {
            if (reqs.empty()) return;
            std::lock_guard<std::mutex> lock(mutex_);
            requestQueue_.reserve(requestQueue_.size() + reqs.size());
            requestQueue_.insert(requestQueue_.end(),
                std::make_move_iterator(reqs.begin()),
                std::make_move_iterator(reqs.end()));
        }

        void transfer() {
            std::lock_guard<std::mutex> lock(mutex_);
            if (requestQueue_.empty()) return;
            transferred_.reserve(transferred_.size() + requestQueue_.size());
            transferred_.insert(transferred_.end(),
                std::make_move_iterator(requestQueue_.begin()),
                std::make_move_iterator(requestQueue_.end()));
            requestQueue_.clear();
        }

        std::vector<EcsRequest::EcsRequest> drain(uint32_t maxRequests) {
            std::lock_guard<std::mutex> lock(mutex_);
            const size_t n = std::min<size_t>(transferred_.size(), maxRequests);
            std::vector<EcsRequest::EcsRequest> out;
            out.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                out.push_back(std::move(transferred_[i]));
            }
            transferred_.erase(transferred_.begin(), transferred_.begin() + static_cast<ptrdiff_t>(n));
            return out;
        }

    private:
        std::vector<EcsRequest::EcsRequest> requestQueue_;
        std::vector<EcsRequest::EcsRequest> transferred_;
        std::mutex mutex_;
    };

    inline thread_local Channel* gThreadChannel{nullptr};
    inline std::atomic<Channel*> gDefaultChannel{nullptr};

    inline Channel& GetChannel() {
        if (gThreadChannel) return *gThreadChannel;
        if (Channel* def = gDefaultChannel.load(std::memory_order_acquire)) return *def;
        static Channel fallback;
        return fallback;
    }

} // namespace Lynn
