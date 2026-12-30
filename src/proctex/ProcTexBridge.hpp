#pragma once

#include "ProcTexTypes.hpp"
#include "ProcTexCache.hpp"
#include "ResourceHelpers.hpp"
#include "Texture.hpp"
#include "component/Material.hpp"
#include "flecs.h"

#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace Lynn::ProcTex {

    // Pure-ECS handle bundle for a registered 8-slot AAA PBR material set.
    struct RegisteredMaterialSet {
        std::array<flecs::entity, Component::Material::MAX_TEXTURES> slots{};
        bool hasAlphaCutout{false};
        bool hasHdrEmission{false};
        bool hasAnisotropy{false};
        bool hasSurfaceParams{false};

        flecs::entity slot(MaterialTextureSlot s) const {
            return slots[static_cast<uint32_t>(s)];
        }

        // Builds a ready-to-set Lynn::Component::Material referencing all active GPU texture slots.
        Component::Material toComponentMaterial(
            const glm::vec4& albedoTint = glm::vec4(1.0f),
            float roughnessScale = 1.0f,
            float metallicScale = 1.0f,
            float reflectivity = 0.0f,
            const glm::vec4& emissionTint = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f),
            glm::vec2 uvScale = {1.0f, 1.0f},
            float normalStrength = 1.0f) const {
            Component::Material m{};
            for (uint32_t i = 0u; i < Component::Material::MAX_TEXTURES; ++i) {
                m.textures[i] = slots[i];
            }
            m.albedo         = albedoTint;
            m.roughness      = roughnessScale;
            m.metallic       = metallicScale;
            m.reflectivity   = reflectivity;
            m.uvScale        = uvScale;
            m.normalStrength = normalStrength;
            m.emission       = slots[static_cast<uint32_t>(MaterialTextureSlot::Emission)].is_valid()
                               ? emissionTint
                               : glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            if (hasAnisotropy) m.anisotropy = 0.75f;
            if (hasSurfaceParams) {
                m.clearcoat          = 1.0f;
                m.clearcoatRoughness = 1.0f;
                m.subsurface         = 1.0f;
            }
            return m;
        }
    };

    namespace Detail {
        inline Core::TextureCpu makeTextureCpuFromBytes(uint32_t w, uint32_t h,
                                                        const std::vector<uint8_t>& bytes,
                                                        VkFormat fmt,
                                                        VkSamplerAddressMode addrU,
                                                        VkSamplerAddressMode addrV,
                                                        bool genMips = true) {
            std::shared_ptr<uint8_t[]> buf(new uint8_t[bytes.size()]);
            std::memcpy(buf.get(), bytes.data(), bytes.size());
            return Core::TextureCpu(w, h, std::move(buf), fmt, addrU, addrV, genMips);
        }

        struct PackedMaterialPayload {
            std::string namePrefix{};
            std::array<std::optional<Core::TextureCpu>, Component::Material::MAX_TEXTURES> textures{};
            bool hasAlphaCutout{false};
            bool hasHdrEmission{false};
            bool hasAnisotropy{false};
            bool hasSurfaceParams{false};
            bool isHdrSky{false};
        };

        inline PackedMaterialPayload packMapsToPayload(const std::string& namePrefix, const MaterialMaps& maps) {
            PackedMaterialPayload p{};
            p.namePrefix       = namePrefix;
            p.hasAlphaCutout   = maps.hasAlphaCutout;
            p.hasHdrEmission   = maps.hasHdrEmission;
            p.hasAnisotropy    = maps.hasAnisotropy;
            p.hasSurfaceParams = maps.hasSurfaceParams;
            p.isHdrSky         = maps.isHdrSky;

            const VkSamplerAddressMode addrU = (maps.tileable || maps.isEquirectangular)
                ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            const VkSamplerAddressMode addrV = (maps.tileable && !maps.isEquirectangular)
                ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

            if (maps.isHdrSky) {
                p.textures[static_cast<uint32_t>(MaterialTextureSlot::Emission)] =
                    makeTextureCpuFromBytes(maps.width, maps.height, maps.packEmissionRgbaFp16(),
                                            VK_FORMAT_R16G16B16A16_SFLOAT, addrU, addrV, true);
                return p;
            }

            p.textures[0] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packAlbedoRgbaSrgb(),
                                                    VK_FORMAT_R8G8B8A8_SRGB, addrU, addrV, true);
            p.textures[1] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packNormalRgbaUnorm(),
                                                    VK_FORMAT_R8G8B8A8_UNORM, addrU, addrV, true);
            p.textures[2] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packOrmRgbaUnorm(),
                                                    VK_FORMAT_R8G8B8A8_UNORM, addrU, addrV, true);
            if (maps.hasSpecular) {
                p.textures[3] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packSpecularRgbaSrgb(),
                                                        VK_FORMAT_R8G8B8A8_SRGB, addrU, addrV, true);
            }
            if (maps.hasAnisotropy) {
                p.textures[4] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packAnisotropyRgbaUnorm(),
                                                        VK_FORMAT_R8G8B8A8_UNORM, addrU, addrV, true);
            }
            if (maps.hasSurfaceParams) {
                p.textures[5] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packSurfaceParamsRgbaUnorm(),
                                                        VK_FORMAT_R8G8B8A8_UNORM, addrU, addrV, true);
            }
            if (maps.hasEmission) {
                if (maps.hasHdrEmission) {
                    p.textures[6] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packEmissionRgbaFp16(),
                                                            VK_FORMAT_R16G16B16A16_SFLOAT, addrU, addrV, true);
                } else {
                    p.textures[6] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packEmissionRgbaSrgb(),
                                                            VK_FORMAT_R8G8B8A8_SRGB, addrU, addrV, true);
                }
            }
            if (maps.hasDetail) {
                p.textures[7] = makeTextureCpuFromBytes(maps.width, maps.height, maps.packDetailRgbaUnorm(),
                                                        VK_FORMAT_R8G8B8A8_UNORM, addrU, addrV, true);
            }
            return p;
        }

        inline bool tryLoadPayloadFromCache(const std::string& namePrefix,
                                            const std::filesystem::path& entryDir,
                                            PackedMaterialPayload& out) {
            Io::CacheManifest m{};
            if (!Io::readCacheManifest(entryDir, m)) return false;

            const VkSamplerAddressMode addrU = (m.isTileable() || m.isEquirectangular())
                ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            const VkSamplerAddressMode addrV = (m.isTileable() && !m.isEquirectangular())
                ? VK_SAMPLER_ADDRESS_MODE_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;

            auto loadPng = [&](const char* fname, VkFormat fmt, uint32_t slotIdx) -> bool {
                const auto p = entryDir / fname;
                if (!std::filesystem::exists(p)) return false;
                Core::TextureCpu tex(p.string(), fmt);
                tex.addressModeU = addrU;
                tex.addressModeV = addrV;
                out.textures[slotIdx] = std::move(tex);
                return true;
            };

            out.namePrefix       = namePrefix;
            out.hasAlphaCutout   = m.hasAlphaCutout();
            out.hasHdrEmission   = m.hasHdrEmission();
            out.isHdrSky         = m.isHdrSky();

            if (m.isHdrSky()) {
                uint32_t w = 0u, h = 0u;
                std::shared_ptr<uint8_t[]> raw;
                if (!Io::readFp16Image(entryDir / "sky.lynn_fp16", w, h, raw)) return false;
                out.textures[6] = Core::TextureCpu(w, h, std::move(raw), VK_FORMAT_R16G16B16A16_SFLOAT, addrU, addrV, true);
                return true;
            }

            if ((m.slotBitmask & (1u << 0)) && !loadPng("albedo.png", VK_FORMAT_R8G8B8A8_SRGB, 0u)) return false;
            if ((m.slotBitmask & (1u << 1)) && !loadPng("normal.png", VK_FORMAT_R8G8B8A8_UNORM, 1u)) return false;
            if ((m.slotBitmask & (1u << 2)) && !loadPng("orm.png",    VK_FORMAT_R8G8B8A8_UNORM, 2u)) return false;
            if ((m.slotBitmask & (1u << 3)) && !loadPng("specular.png", VK_FORMAT_R8G8B8A8_SRGB, 3u)) return false;
            if (m.slotBitmask & (1u << 4)) {
                if (!loadPng("anisotropy.png", VK_FORMAT_R8G8B8A8_UNORM, 4u)) return false;
                out.hasAnisotropy = true;
            }
            if (m.slotBitmask & (1u << 5)) {
                if (!loadPng("surface.png", VK_FORMAT_R8G8B8A8_UNORM, 5u)) return false;
                out.hasSurfaceParams = true;
            }
            if (m.slotBitmask & (1u << 6)) {
                if (m.hasHdrEmission()) {
                    uint32_t w = 0u, h = 0u;
                    std::shared_ptr<uint8_t[]> raw;
                    if (!Io::readFp16Image(entryDir / "emission.lynn_fp16", w, h, raw)) return false;
                    out.textures[6] = Core::TextureCpu(w, h, std::move(raw), VK_FORMAT_R16G16B16A16_SFLOAT, addrU, addrV, true);
                } else if (!loadPng("emission.png", VK_FORMAT_R8G8B8A8_SRGB, 6u)) {
                    return false;
                }
            }
            if ((m.slotBitmask & (1u << 7)) && !loadPng("detail.png", VK_FORMAT_R8G8B8A8_UNORM, 7u)) return false;
            return true;
        }

        inline RegisteredMaterialSet commitPayloadToWorld(flecs::world& world, PackedMaterialPayload&& payload) {
            static constexpr const char* kSlotSuffix[8] = {
                "::Albedo", "::Normal", "::ORM", "::Specular",
                "::Anisotropy", "::SurfaceParams", "::Emission", "::Detail"
            };
            RegisteredMaterialSet set{};
            set.hasAlphaCutout   = payload.hasAlphaCutout;
            set.hasHdrEmission   = payload.hasHdrEmission;
            set.hasAnisotropy    = payload.hasAnisotropy;
            set.hasSurfaceParams = payload.hasSurfaceParams;

            for (uint32_t i = 0u; i < Component::Material::MAX_TEXTURES; ++i) {
                if (payload.textures[i].has_value()) {
                    set.slots[i] = Assets::registerTexture(
                        world, payload.namePrefix + kSlotSuffix[i], std::move(*payload.textures[i]));
                }
            }
            return set;
        }
    } // namespace Detail

    // Directly registers an already-synthesized MaterialMaps into LynnEngine GPU textures (zero disk I/O).
    inline RegisteredMaterialSet registerMaterialSet(flecs::world& world,
                                                     const std::string& namePrefix,
                                                     const MaterialMaps& maps) {
        return Detail::commitPayloadToWorld(world, Detail::packMapsToPayload(namePrefix, maps));
    }

    // Registers an FP16 HDR equirectangular sky dome texture and returns its Flecs entity (pass to Assets::setSkyTexture!).
    inline flecs::entity registerSkyTexture(flecs::world& world,
                                            const std::string& textureName,
                                            const MaterialMaps& skyMaps) {
        Core::TextureCpu tex = Detail::makeTextureCpuFromBytes(
            skyMaps.width, skyMaps.height, skyMaps.packEmissionRgbaFp16(),
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_SAMPLER_ADDRESS_MODE_REPEAT,
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            true);
        return Assets::registerTexture(world, textureName, std::move(tex));
    }

    // Cleanly releases every GPU texture in a RegisteredMaterialSet (deferred via DeferredDeletionQueue).
    inline void unregisterMaterialSet(flecs::world& world, RegisteredMaterialSet& set) {
        Assets::ScopedRootScope root(world);
        auto& ch = GetChannel(world);
        for (auto& e : set.slots) {
            if (e.is_valid()) {
                ch.send(EcsRequest::UnregisterTexture{e.id()});
                e.destruct();
                e = {};
            }
        }
    }

    // Batch synthesis + parameter-hashed cache request for parallel startup/loading!
    struct MaterialBatchRequest {
        std::string namePrefix{};
        std::string cacheKey{};
        std::function<MaterialMaps()> synthesize{};
    };

    // Synthesizes or loads an entire batch of procedural materials in parallel across CPU workers,
    // then commits all GPU textures to the Flecs world on the calling ECS thread (100% thread-safe!).
    inline std::vector<RegisteredMaterialSet> registerMaterialBatch(
        flecs::world& world,
        const std::vector<MaterialBatchRequest>& requests,
        const CacheConfig& cache = CacheConfig::Default()) {
        std::vector<Detail::PackedMaterialPayload> payloads(requests.size());
        if (requests.empty()) return {};

        const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
        const uint32_t workers = std::min<uint32_t>(hw, static_cast<uint32_t>(requests.size()));
        std::atomic<size_t> nextIdx{0u};

        auto workerFn = [&]() {
            if (workers > 1u) setThreadInBatchWorker(true);
            while (true) {
                const size_t i = nextIdx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= requests.size()) break;
                const auto& req = requests[i];
                const auto entryDir = cache.cacheDir / req.cacheKey;

                bool loaded = false;
                if (cache.policy == CachePolicy::DiskCache && !req.cacheKey.empty()) {
                    loaded = Detail::tryLoadPayloadFromCache(req.namePrefix, entryDir, payloads[i]);
                }
                if (!loaded) {
                    MaterialMaps maps = req.synthesize();
                    maps.detectFeatureFlags();
                    if (cache.policy != CachePolicy::MemoryOnly && !req.cacheKey.empty()) {
                        Io::saveMaterialToCache(entryDir, maps);
                    }
                    payloads[i] = Detail::packMapsToPayload(req.namePrefix, maps);
                }
            }
            if (workers > 1u) setThreadInBatchWorker(false);
        };

        if (workers <= 1u) {
            workerFn();
        } else {
            std::vector<std::thread> threads;
            threads.reserve(workers - 1u);
            for (uint32_t w = 0u; w + 1u < workers; ++w) threads.emplace_back(workerFn);
            workerFn();
            for (auto& t : threads) if (t.joinable()) t.join();
        }

        std::vector<RegisteredMaterialSet> results;
        results.reserve(payloads.size());
        for (auto& p : payloads) {
            results.push_back(Detail::commitPayloadToWorld(world, std::move(p)));
        }
        return results;
    }

} // namespace Lynn::ProcTex
