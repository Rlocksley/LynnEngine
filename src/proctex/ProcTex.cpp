#include "ProcTexTypes.hpp"
#include "ProcTexCache.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

namespace Lynn::ProcTex {

    namespace {
        thread_local bool gInParallelWorker = false;
    }

    void setThreadInBatchWorker(bool active) {
        gInParallelWorker = active;
    }

    void parallelForRows(uint32_t height, const std::function<void(uint32_t yStart, uint32_t yEnd)>& fn) {
        if (height == 0u || !fn) return;
        const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
        if (gInParallelWorker || height < 64u || hw <= 1u) {
            fn(0u, height);
            return;
        }

        const uint32_t tileRows = std::max(16u, height / (hw * 4u));
        const uint32_t numTiles = (height + tileRows - 1u) / tileRows;
        const uint32_t workers  = std::min(hw, numTiles);

        std::atomic<uint32_t> nextTile{0u};
        std::vector<std::thread> threads;
        threads.reserve(workers - 1u);

        auto workerLoop = [&]() {
            gInParallelWorker = true;
            while (true) {
                const uint32_t tile = nextTile.fetch_add(1u, std::memory_order_relaxed);
                if (tile >= numTiles) break;
                const uint32_t y0 = tile * tileRows;
                const uint32_t y1 = std::min(height, y0 + tileRows);
                fn(y0, y1);
            }
            gInParallelWorker = false;
        };

        for (uint32_t i = 0u; i + 1u < workers; ++i) {
            threads.emplace_back(workerLoop);
        }
        workerLoop();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    namespace Io {

        namespace {
            uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t len) {
                static const std::array<uint32_t, 256> kTable = []() {
                    std::array<uint32_t, 256> t{};
                    for (uint32_t n = 0u; n < 256u; ++n) {
                        uint32_t c = n;
                        for (int k = 0; k < 8; ++k) {
                            c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
                        }
                        t[n] = c;
                    }
                    return t;
                }();
                uint32_t c = crc;
                for (size_t i = 0; i < len; ++i) {
                    c = kTable[(c ^ data[i]) & 0xffu] ^ (c >> 8);
                }
                return c;
            }

            void appendBE32(std::vector<uint8_t>& out, uint32_t v) {
                out.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
                out.push_back(static_cast<uint8_t>((v >>  8) & 0xffu));
                out.push_back(static_cast<uint8_t>(v & 0xffu));
            }

            void appendPngChunk(std::vector<uint8_t>& out, const char type[4],
                                const uint8_t* data, size_t len) {
                appendBE32(out, static_cast<uint32_t>(len));
                const size_t typePos = out.size();
                out.insert(out.end(), type, type + 4);
                if (len > 0u) out.insert(out.end(), data, data + len);
                const uint32_t crc = crc32Update(0xffffffffu, out.data() + typePos, 4u + len) ^ 0xffffffffu;
                appendBE32(out, crc);
            }
        } // anonymous namespace

        bool writePngRgba(const std::filesystem::path& path,
                          uint32_t width, uint32_t height,
                          const std::vector<uint8_t>& rgba) {
            if (rgba.size() != static_cast<size_t>(width) * height * 4u) return false;
            const size_t rowBytes = static_cast<size_t>(width) * 4u;
            const size_t rawSize  = static_cast<size_t>(height) * (1u + rowBytes);
            std::vector<uint8_t> raw;
            raw.reserve(rawSize);
            for (uint32_t y = 0u; y < height; ++y) {
                raw.push_back(0u);
                const uint8_t* row = rgba.data() + static_cast<size_t>(y) * rowBytes;
                raw.insert(raw.end(), row, row + rowBytes);
            }

            std::vector<uint8_t> zlib;
            zlib.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
            zlib.push_back(0x78u);
            zlib.push_back(0x01u);

            uint32_t adlerA = 1u, adlerB = 0u;
            for (uint8_t b : raw) {
                adlerA = (adlerA + b) % 65521u;
                adlerB = (adlerB + adlerA) % 65521u;
            }

            size_t pos = 0u;
            while (pos < raw.size()) {
                const size_t chunkLen = std::min<size_t>(65535u, raw.size() - pos);
                const bool isLast = (pos + chunkLen >= raw.size());
                zlib.push_back(isLast ? 0x01u : 0x00u);
                const uint16_t len16 = static_cast<uint16_t>(chunkLen);
                const uint16_t nlen16 = static_cast<uint16_t>(~len16);
                zlib.push_back(static_cast<uint8_t>(len16 & 0xffu));
                zlib.push_back(static_cast<uint8_t>((len16 >> 8) & 0xffu));
                zlib.push_back(static_cast<uint8_t>(nlen16 & 0xffu));
                zlib.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xffu));
                zlib.insert(zlib.end(), raw.begin() + static_cast<ptrdiff_t>(pos),
                            raw.begin() + static_cast<ptrdiff_t>(pos + chunkLen));
                pos += chunkLen;
            }
            appendBE32(zlib, (adlerB << 16) | adlerA);

            std::vector<uint8_t> png;
            png.reserve(zlib.size() + 64u);
            static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
            png.insert(png.end(), kSig, kSig + 8);

            std::vector<uint8_t> ihdr;
            appendBE32(ihdr, width);
            appendBE32(ihdr, height);
            ihdr.push_back(8u); // 8-bit
            ihdr.push_back(6u); // RGBA
            ihdr.push_back(0u); ihdr.push_back(0u); ihdr.push_back(0u);
            appendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
            appendPngChunk(png, "IDAT", zlib.data(), zlib.size());
            appendPngChunk(png, "IEND", nullptr, 0u);

            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
            return ofs.good();
        }

        bool writeFp16Image(const std::filesystem::path& path,
                            uint32_t width, uint32_t height,
                            const std::vector<uint8_t>& fp16Bytes) {
            if (fp16Bytes.size() != static_cast<size_t>(width) * height * 8u) return false;
            Fp16FileHeader hdr{};
            hdr.width  = width;
            hdr.height = height;
            std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
            if (!ofs) return false;
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(fp16Bytes.data()),
                      static_cast<std::streamsize>(fp16Bytes.size()));
            return ofs.good();
        }

        bool readFp16Image(const std::filesystem::path& path,
                           uint32_t& outWidth, uint32_t& outHeight,
                           std::shared_ptr<uint8_t[]>& outBytes) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs) return false;
            Fp16FileHeader hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!ifs || hdr.magic != Fp16FileHeader::MAGIC || hdr.width == 0u || hdr.height == 0u) {
                return false;
            }
            const size_t totalBytes = static_cast<size_t>(hdr.width) * hdr.height * 8u;
            std::shared_ptr<uint8_t[]> buf(new uint8_t[totalBytes]);
            ifs.read(reinterpret_cast<char*>(buf.get()), static_cast<std::streamsize>(totalBytes));
            if (!ifs) return false;
            outWidth  = hdr.width;
            outHeight = hdr.height;
            outBytes  = std::move(buf);
            return true;
        }

    } // namespace Io
} // namespace Lynn::ProcTex
