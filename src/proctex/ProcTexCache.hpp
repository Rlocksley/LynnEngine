#pragma once

#include "ProcTexTypes.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace Lynn::ProcTex {

    constexpr uint32_t    kCacheSchemaVersion = 2u;
    constexpr const char* kDefaultCacheDir    = "asset/texture/proctex";

    enum class CachePolicy : uint8_t {
        DiskCache = 0, // Load from parameter-hashed disk cache if present, else synthesize & save
        MemoryOnly,    // Synthesize purely in memory (zero disk I/O)
        ForceRebuild   // Always synthesize fresh and overwrite disk cache
    };

    struct CacheConfig {
        CachePolicy           policy{CachePolicy::DiskCache};
        std::filesystem::path cacheDir{kDefaultCacheDir};

        static CacheConfig Default()      { return CacheConfig{CachePolicy::DiskCache,  kDefaultCacheDir}; }
        static CacheConfig MemoryOnly()   { return CacheConfig{CachePolicy::MemoryOnly, kDefaultCacheDir}; }
        static CacheConfig ForceRebuild() { return CacheConfig{CachePolicy::ForceRebuild, kDefaultCacheDir}; }
    };

    // Deterministic FNV-1a 64-bit parameter hasher (automatically invalidates cache when ANY param/seed/size changes!)
    struct ParamHasher {
        uint64_t state{14695981039346656037ull};

        void mixBytes(const void* data, size_t len) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < len; ++i) {
                state ^= static_cast<uint64_t>(p[i]);
                state *= 1099511628211ull;
            }
        }

        void mixString(const std::string& s) {
            const uint64_t n = static_cast<uint64_t>(s.size());
            mixBytes(&n, sizeof(n));
            if (!s.empty()) mixBytes(s.data(), s.size());
        }

        template<typename T>
        void mixPod(const T& val) {
            static_assert(std::is_trivially_copyable_v<T>, "mixPod requires trivially copyable type");
            mixBytes(&val, sizeof(T));
        }

        std::string hex16() const {
            std::ostringstream oss;
            oss << std::hex << std::setfill('0') << std::setw(16) << state;
            return oss.str();
        }
    };

    // Builds a readable + parameter-hashed cache directory key (auto-invalidates on ANY schema/size/seed/param change!)
    template<typename... Pods>
    inline std::string makeCacheKey(const std::string& baseName,
                                    uint32_t width, uint32_t height, uint32_t seed,
                                    const Pods&... extraPods) {
        ParamHasher h{};
        h.mixPod(kCacheSchemaVersion);
        h.mixString(baseName);
        h.mixPod(width);
        h.mixPod(height);
        h.mixPod(seed);
        (h.mixPod(extraPods), ...);
        return baseName + "_" + h.hex16();
    }

    namespace Io {

        struct Fp16FileHeader {
            static constexpr uint32_t MAGIC = 0x3631464Cu; // "LF16"
            uint32_t magic{MAGIC};
            uint32_t width{0u};
            uint32_t height{0u};
            uint32_t reserved{0u};
        };
        static_assert(sizeof(Fp16FileHeader) == 16);

        // Implemented in ProcTex.cpp
        bool writePngRgba(const std::filesystem::path& path,
                          uint32_t width, uint32_t height,
                          const std::vector<uint8_t>& rgba);

        bool writeFp16Image(const std::filesystem::path& path,
                            uint32_t width, uint32_t height,
                            const std::vector<uint8_t>& fp16Bytes);

        bool readFp16Image(const std::filesystem::path& path,
                           uint32_t& outWidth, uint32_t& outHeight,
                           std::shared_ptr<uint8_t[]>& outBytes);

        struct CacheManifest {
            uint32_t schemaVersion{kCacheSchemaVersion};
            uint32_t width{0u};
            uint32_t height{0u};
            uint32_t slotBitmask{0u}; // bit i -> slot i saved on disk
            uint32_t flags{0u};       // bit0=tileable, bit1=equirect, bit2=alphaCutout, bit3=hdrEmission, bit4=hdrSky

            bool isTileable()        const { return (flags & (1u << 0)) != 0u; }
            bool isEquirectangular() const { return (flags & (1u << 1)) != 0u; }
            bool hasAlphaCutout()    const { return (flags & (1u << 2)) != 0u; }
            bool hasHdrEmission()    const { return (flags & (1u << 3)) != 0u; }
            bool isHdrSky()          const { return (flags & (1u << 4)) != 0u; }
        };

        inline bool saveMaterialToCache(const std::filesystem::path& entryDir, const MaterialMaps& maps) {
            std::error_code ec;
            std::filesystem::create_directories(entryDir, ec);
            if (ec) return false;

            CacheManifest m{};
            m.width  = maps.width;
            m.height = maps.height;
            if (maps.tileable)          m.flags |= (1u << 0);
            if (maps.isEquirectangular) m.flags |= (1u << 1);
            if (maps.hasAlphaCutout)    m.flags |= (1u << 2);
            if (maps.hasHdrEmission)    m.flags |= (1u << 3);
            if (maps.isHdrSky)          m.flags |= (1u << 4);

            bool ok = true;
            if (maps.isHdrSky) {
                ok = writeFp16Image(entryDir / "sky.lynn_fp16", maps.width, maps.height, maps.packEmissionRgbaFp16());
                m.slotBitmask |= (1u << 6);
            } else {
                ok = ok && writePngRgba(entryDir / "albedo.png", maps.width, maps.height, maps.packAlbedoRgbaSrgb());
                m.slotBitmask |= (1u << 0);
                ok = ok && writePngRgba(entryDir / "normal.png", maps.width, maps.height, maps.packNormalRgbaUnorm());
                m.slotBitmask |= (1u << 1);
                ok = ok && writePngRgba(entryDir / "orm.png",    maps.width, maps.height, maps.packOrmRgbaUnorm());
                m.slotBitmask |= (1u << 2);

                if (maps.hasSpecular) {
                    ok = ok && writePngRgba(entryDir / "specular.png", maps.width, maps.height, maps.packSpecularRgbaSrgb());
                    m.slotBitmask |= (1u << 3);
                }
                if (maps.hasAnisotropy) {
                    ok = ok && writePngRgba(entryDir / "anisotropy.png", maps.width, maps.height, maps.packAnisotropyRgbaUnorm());
                    m.slotBitmask |= (1u << 4);
                }
                if (maps.hasSurfaceParams) {
                    ok = ok && writePngRgba(entryDir / "surface.png", maps.width, maps.height, maps.packSurfaceParamsRgbaUnorm());
                    m.slotBitmask |= (1u << 5);
                }
                if (maps.hasEmission) {
                    if (maps.hasHdrEmission) {
                        ok = ok && writeFp16Image(entryDir / "emission.lynn_fp16", maps.width, maps.height, maps.packEmissionRgbaFp16());
                    } else {
                        ok = ok && writePngRgba(entryDir / "emission.png", maps.width, maps.height, maps.packEmissionRgbaSrgb());
                    }
                    m.slotBitmask |= (1u << 6);
                }
                if (maps.hasDetail) {
                    ok = ok && writePngRgba(entryDir / "detail.png", maps.width, maps.height, maps.packDetailRgbaUnorm());
                    m.slotBitmask |= (1u << 7);
                }
            }

            if (!ok) return false;
            std::ofstream ofs(entryDir / "manifest.txt", std::ios::trunc);
            if (!ofs) return false;
            ofs << m.schemaVersion << " " << m.width << " " << m.height << " "
                << m.slotBitmask << " " << m.flags << "\n";
            return ofs.good();
        }

        inline bool readCacheManifest(const std::filesystem::path& entryDir, CacheManifest& out) {
            std::ifstream ifs(entryDir / "manifest.txt");
            if (!ifs) return false;
            ifs >> out.schemaVersion >> out.width >> out.height >> out.slotBitmask >> out.flags;
            return ifs.good() && out.schemaVersion == kCacheSchemaVersion && out.width > 0u && out.height > 0u;
        }

    } // namespace Io
} // namespace Lynn::ProcTex
