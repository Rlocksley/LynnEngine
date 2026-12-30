#pragma once

#include "ProcTexTypes.hpp"
#include "ProcTexNoise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Lynn::ProcTex::Patterns {

    // Universal geometric pattern query result: drives height, bevels, mortar/grout,
    // per-tile variation, and anisotropic tangent flow direction simultaneously!
    struct PatternSample {
        float     mask{1.0f};          // 1.0 = inside tile/solid, 0.0 = grout/mortar/cutout
        float     edgeDist{0.5f};      // Signed/unsigned distance inward from nearest edge [0, ~0.5]
        float     height{1.0f};        // Smooth beveled relief height [0, 1]
        float     cellRand{0.5f};      // Deterministic per-tile hash [0, 1]
        int       cellX{0};
        int       cellY{0};
        glm::vec2 localUv{0.5f};       // Normalized local tile UV in [0, 1]
        glm::vec2 flowDir{1.0f, 0.0f}; // Tangent-space orientation vector for anisotropy/wood grain
    };

    // -------------------------------------------------------------------------
    // 1. Masonry & Architectural Courses (Running Bond, Ashlar, Herringbone, Planks)
    // -------------------------------------------------------------------------
    inline PatternSample runningBond(float u, float v, int cols, int rows,
                                     float mortarX, float mortarY, float bevel,
                                     float rowShift = 0.5f, uint32_t seed = 101u) {
        cols = std::max(cols, 1);
        rows = std::max(rows, 1);
        const float fy = v * static_cast<float>(rows);
        const int row = static_cast<int>(std::floor(fy));
        const float ly = fy - static_cast<float>(row);

        const float shift = ((row & 1) != 0) ? rowShift : 0.0f;
        const float fx = u * static_cast<float>(cols) + shift;
        const int col = static_cast<int>(std::floor(fx));
        const float lx = fx - static_cast<float>(col);

        const float dx = std::min(lx, 1.0f - lx);
        const float dy = std::min(ly, 1.0f - ly);
        const float mx = std::clamp(mortarX * 0.5f, 0.002f, 0.25f);
        const float my = std::clamp(mortarY * 0.5f, 0.002f, 0.25f);
        const float bev = std::max(bevel, 0.005f);

        const float hx = Noise::smoothstep(mx, mx + bev, dx);
        const float hy = Noise::smoothstep(my, my + bev, dy);
        const float mask = hx * hy;

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = std::min(std::max(0.0f, dx - mx), std::max(0.0f, dy - my));
        s.height   = 0.18f + 0.82f * mask;
        s.cellX    = wrapIndex(col, cols);
        s.cellY    = wrapIndex(row, rows);
        s.cellRand = Noise::hashFloatPeriodic(s.cellX, s.cellY, cols, rows, seed);
        s.localUv  = {lx, ly};
        s.flowDir  = {1.0f, 0.0f};
        return s;
    }

    inline PatternSample herringbone(float u, float v, int cells, float mortar = 0.05f, uint32_t seed = 211u) {
        cells = std::max(cells, 2);
        const float fx = u * static_cast<float>(cells);
        const float fy = v * static_cast<float>(cells);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix);
        const float ly = fy - static_cast<float>(iy);

        const int diag = wrapIndex(ix + iy, 4);
        const bool horiz = (diag < 2);
        glm::vec2 localUv = horiz
            ? glm::vec2((static_cast<float>(diag) + lx) * 0.5f, ly)
            : glm::vec2((static_cast<float>(diag - 2) + ly) * 0.5f, lx);

        const float dx = std::min(localUv.x, 1.0f - localUv.x) * 2.0f;
        const float dy = std::min(localUv.y, 1.0f - localUv.y);
        const float edge = std::min(dx, dy);
        const float mask = Noise::smoothstep(mortar * 0.5f, mortar * 0.5f + 0.05f, edge);

        const int bx = horiz ? (ix - diag) : ix;
        const int by = horiz ? iy : (iy - (diag - 2));

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = std::max(0.0f, edge - mortar * 0.5f);
        s.height   = 0.20f + 0.80f * mask;
        s.cellX    = wrapIndex(bx, cells);
        s.cellY    = wrapIndex(by, cells);
        s.cellRand = Noise::hashFloatPeriodic(s.cellX, s.cellY, cells, cells, seed + (horiz ? 0u : 97u));
        s.localUv  = localUv;
        s.flowDir  = horiz ? glm::vec2(1.0f, 0.0f) : glm::vec2(0.0f, 1.0f);
        return s;
    }

    // -------------------------------------------------------------------------
    // 2. Geometric Tilings (Hex, Triangular, Octagonal Star, Truchet, Grate)
    // -------------------------------------------------------------------------
    // Strictly periodic hexagonal grid on [0,1]^2 when hexCols is even & rows = hexCols!
    inline PatternSample hexGrid(float u, float v, int cols, float seamWidth = 0.045f,
                                 float bevel = 0.055f, uint32_t seed = 307u) {
        cols = std::max(2, (cols + 1) & ~1); // force even for exact periodicity
        const float px = u * static_cast<float>(cols);
        const float py = v * static_cast<float>(cols);

        // Two offset rectangular lattices of aspect ratio (1, sqrt(3)) approximated cleanly on integer grid:
        // Use exact periodic brick-shifted hex metric (2 columns per period, 1 row per period)
        const glm::vec2 r(1.0f, 1.0f);
        const glm::vec2 h(0.5f, 0.5f);

        auto evalSub = [&](float sx, float sy, float offX, float offY) {
            const float gx = sx - offX;
            const float gy = sy - offY;
            const int cx = static_cast<int>(std::floor(gx));
            const int cy = static_cast<int>(std::floor(gy));
            const glm::vec2 local(gx - static_cast<float>(cx) - 0.5f,
                                  (gy - static_cast<float>(cy) - 0.5f) * 1.1547005f);
            return std::tuple<int, int, glm::vec2>{cx, cy, local};
        };

        auto [ax, ay, la] = evalSub(px, py, 0.0f, 0.0f);
        auto [bx, by, lb] = evalSub(px, py, 0.5f, 0.5f);
        const bool pickA = (glm::dot(la, la) <= glm::dot(lb, lb));
        const glm::vec2 gv = pickA ? la : lb;
        const int cx = pickA ? ax : bx;
        const int cy = pickA ? ay : by;
        const uint32_t subSeed = pickA ? seed : (seed + 4999u);

        const glm::vec2 av(std::abs(gv.x), std::abs(gv.y));
        const float hexMetric = std::max(av.x * 0.8660254f + av.y * 0.5f, av.y);
        const float edgeDist = std::max(0.0f, 0.50f - hexMetric);
        const float mask = Noise::smoothstep(seamWidth, seamWidth + bevel, edgeDist);

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = edgeDist;
        s.height   = 0.14f + 0.86f * mask;
        s.cellX    = wrapIndex(cx, cols);
        s.cellY    = wrapIndex(cy, cols);
        s.cellRand = Noise::hashFloatPeriodic(s.cellX, s.cellY, cols, cols, subSeed);
        s.localUv  = gv + glm::vec2(0.5f);
        const float len = glm::length(gv);
        s.flowDir  = (len > 1e-4f) ? glm::vec2(-gv.y / len, gv.x / len) : glm::vec2(1.0f, 0.0f);
        (void)r; (void)h;
        return s;
    }

    // Tileable Islamic 8-fold Octagon + 4-Point Star geometric tessellation
    inline PatternSample octagonalStarGrid(float u, float v, int cells, float seamWidth = 0.035f, uint32_t seed = 419u) {
        cells = std::max(cells, 1);
        const float fx = u * static_cast<float>(cells);
        const float fy = v * static_cast<float>(cells);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix) - 0.5f;
        const float ly = fy - static_cast<float>(iy) - 0.5f;

        const float ax = std::abs(lx);
        const float ay = std::abs(ly);
        const float octDist = std::max(std::max(ax, ay), (ax + ay) * 0.70710678f);
        const float cut = 0.385f;

        const bool inOct = (octDist < cut);
        const float distFromSeam = std::abs(octDist - cut);
        const float mask = Noise::smoothstep(seamWidth * 0.5f, seamWidth * 0.5f + 0.035f, distFromSeam);

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = distFromSeam;
        s.height   = (inOct ? 0.88f : 0.70f) * mask + 0.12f * (1.0f - mask);
        s.cellX    = wrapIndex(ix, cells);
        s.cellY    = wrapIndex(iy, cells);
        s.cellRand = Noise::hashFloatPeriodic(s.cellX, s.cellY, cells, cells, inOct ? seed : seed + 1301u);
        s.localUv  = {lx + 0.5f, ly + 0.5f};
        const float ang = std::atan2(ly, lx);
        s.flowDir  = {-std::sin(ang), std::cos(ang)};
        return s;
    }

    // Tileable Quarter-Circle Truchet Conduit / Interlocking Arcs
    inline PatternSample truchetArcs(float u, float v, int cells, float trackWidth = 0.16f, uint32_t seed = 521u) {
        cells = std::max(cells, 1);
        const float fx = u * static_cast<float>(cells);
        const float fy = v * static_cast<float>(cells);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        float lx = fx - static_cast<float>(ix);
        float ly = fy - static_cast<float>(iy);

        const uint32_t h = Noise::hashInt2Periodic(ix, iy, cells, cells, seed);
        const bool flip = ((h & 1u) != 0u);
        if (flip) lx = 1.0f - lx;

        const float d0 = std::abs(std::sqrt(lx * lx + ly * ly) - 0.5f);
        const float d1 = std::abs(std::sqrt((1.0f - lx) * (1.0f - lx) + (1.0f - ly) * (1.0f - ly)) - 0.5f);
        const bool near0 = (d0 <= d1);
        const float d = std::min(d0, d1);
        const float hw = trackWidth * 0.5f;
        const float mask = 1.0f - Noise::smoothstep(hw - 0.03f, hw + 0.02f, d);

        const glm::vec2 center = near0 ? glm::vec2(0.0f, 0.0f) : glm::vec2(1.0f, 1.0f);
        glm::vec2 rad = glm::vec2(lx, ly) - center;
        const float rLen = std::max(glm::length(rad), 1e-4f);
        rad /= rLen;
        glm::vec2 tang(-rad.y, rad.x);
        if (flip) tang.x = -tang.x;

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = std::max(0.0f, hw - d);
        s.height   = 0.25f + 0.75f * mask * std::sqrt(std::clamp(1.0f - (d / std::max(hw, 1e-4f)) * (d / std::max(hw, 1e-4f)), 0.0f, 1.0f));
        s.cellX    = wrapIndex(ix, cells);
        s.cellY    = wrapIndex(iy, cells);
        s.cellRand = static_cast<float>((h >> 8) & 0xffffu) / 65536.0f;
        s.localUv  = {lx, ly};
        s.flowDir  = tang;
        return s;
    }

    // -------------------------------------------------------------------------
    // 3. Textiles, Carbon Fiber, Industrial Metal & Wood Rings
    // -------------------------------------------------------------------------
    enum class WeaveStyle : uint8_t { Plain = 0, Twill2x2, Basket };

    inline PatternSample textileWeave(float u, float v, int warpCount, int weftCount,
                                      WeaveStyle style = WeaveStyle::Twill2x2, float threadGap = 0.08f) {
        warpCount = std::max(warpCount, 2);
        weftCount = std::max(weftCount, 2);
        const float fx = u * static_cast<float>(warpCount);
        const float fy = v * static_cast<float>(weftCount);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix);
        const float ly = fy - static_cast<float>(iy);

        bool warpOnTop = false;
        switch (style) {
            case WeaveStyle::Plain:    warpOnTop = (((ix + iy) & 1) == 0); break;
            case WeaveStyle::Twill2x2: warpOnTop = (wrapIndex(ix + iy, 4) < 2); break;
            case WeaveStyle::Basket:   warpOnTop = ((((ix / 2) + (iy / 2)) & 1) == 0); break;
        }

        const float warpProfile = std::sin(lx * kPi);
        const float weftProfile = std::sin(ly * kPi);
        const float warpArch    = 0.5f + 0.5f * std::sin(ly * kPi);
        const float weftArch    = 0.5f + 0.5f * std::sin(lx * kPi);

        const float warpMask = Noise::smoothstep(threadGap, threadGap + 0.14f, std::min(lx, 1.0f - lx));
        const float weftMask = Noise::smoothstep(threadGap, threadGap + 0.14f, std::min(ly, 1.0f - ly));

        const float hWarp = warpMask * warpProfile * (warpOnTop ? (0.68f + 0.32f * warpArch) : 0.34f);
        const float hWeft = weftMask * weftProfile * (!warpOnTop ? (0.68f + 0.32f * weftArch) : 0.34f);
        const bool isWarp = (hWarp >= hWeft);

        PatternSample s{};
        s.mask     = std::max(warpMask, weftMask);
        s.height   = std::clamp(std::max(hWarp, hWeft), 0.0f, 1.0f);
        s.edgeDist = isWarp ? std::min(lx, 1.0f - lx) : std::min(ly, 1.0f - ly);
        s.cellX    = wrapIndex(ix, warpCount);
        s.cellY    = wrapIndex(iy, weftCount);
        s.cellRand = isWarp ? 0.25f : 0.75f;
        s.localUv  = {lx, ly};
        s.flowDir  = isWarp ? glm::vec2(0.0f, 1.0f) : glm::vec2(1.0f, 0.0f);
        return s;
    }

    // Industrial diamond-tread plate
    inline PatternSample diamondPlate(float u, float v, int cells = 12) {
        cells = std::max(cells, 2);
        const float fx = u * static_cast<float>(cells);
        const float fy = v * static_cast<float>(cells);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix) - 0.5f;
        const float ly = fy - static_cast<float>(iy) - 0.5f;

        const bool rot90 = (((ix + iy) & 1) != 0);
        const float rx = rot90 ? ly : lx;
        const float ry = rot90 ? -lx : ly;

        // Raised lozenge lug
        const float d = std::abs(rx) * 1.45f + std::abs(ry) * 4.2f;
        const float lug = 1.0f - Noise::smoothstep(0.32f, 0.48f, d);

        PatternSample s{};
        s.mask     = lug;
        s.edgeDist = std::max(0.0f, 0.48f - d);
        s.height   = 0.32f + 0.68f * lug;
        s.cellX    = wrapIndex(ix, cells);
        s.cellY    = wrapIndex(iy, cells);
        s.cellRand = rot90 ? 0.8f : 0.2f;
        s.localUv  = {lx + 0.5f, ly + 0.5f};
        s.flowDir  = rot90 ? glm::vec2(0.0f, 1.0f) : glm::vec2(1.0f, 0.0f);
        return s;
    }

    // Industrial perforated steel grate (mask == 1 -> solid bar, mask == 0 -> alpha cutout!)
    inline PatternSample steelGrate(float u, float v, int cols = 10, int rows = 10,
                                    float barThickness = 0.22f, bool circularHoles = false) {
        cols = std::max(cols, 1);
        rows = std::max(rows, 1);
        const float fx = u * static_cast<float>(cols);
        const float fy = v * static_cast<float>(rows);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix) - 0.5f;
        const float ly = fy - static_cast<float>(iy) - 0.5f;

        float distToSolid = 0.0f;
        if (circularHoles) {
            const float holeR = std::clamp(0.5f - barThickness * 0.5f, 0.08f, 0.46f);
            distToSolid = std::sqrt(lx * lx + ly * ly) - holeR;
        } else {
            const float halfHole = std::clamp(0.5f - barThickness * 0.5f, 0.08f, 0.46f);
            distToSolid = std::max(std::abs(lx), std::abs(ly)) - halfHole;
        }
        const float mask = Noise::smoothstep(-0.015f, 0.015f, distToSolid);
        const float bevel = Noise::smoothstep(0.0f, 0.06f, distToSolid);

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = std::max(0.0f, distToSolid);
        s.height   = mask * (0.55f + 0.45f * bevel);
        s.cellX    = wrapIndex(ix, cols);
        s.cellY    = wrapIndex(iy, rows);
        s.localUv  = {lx + 0.5f, ly + 0.5f};
        s.flowDir  = (std::abs(lx) > std::abs(ly)) ? glm::vec2(0.0f, 1.0f) : glm::vec2(1.0f, 0.0f);
        return s;
    }

    // -------------------------------------------------------------------------
    // 4. Sacred Geometry Mandalas, Astronomical Dials & PCB Circuit Traces
    // -------------------------------------------------------------------------
    inline PatternSample sacredMandala(float u, float v, int petals = 6, bool includeFrame = true) {
        const float cx = u * 2.0f - 1.0f;
        const float cy = v * 2.0f - 1.0f;
        const float r  = std::sqrt(cx * cx + cy * cy);
        const float a  = std::atan2(cy, cx);
        const float pf = static_cast<float>(std::max(petals, 3));

        auto ribProfile = [](float dist, float halfW) {
            const float d = std::abs(dist);
            if (d >= halfW) return 0.0f;
            const float t = 1.0f - d / std::max(halfW, 1e-4f);
            return std::sqrt(std::clamp(t * (2.0f - t), 0.0f, 1.0f)); // rounded gold molding cross-section!
        };

        float h = 0.0f;
        if (includeFrame) {
            const float fDist = std::max(std::abs(cx), std::abs(cy));
            // Keep outer frame cleanly inset from UV border so side edges stay 100% transparent!
            if (fDist > 0.84f && fDist < 0.965f) {
                const float fEdge = std::min(fDist - 0.84f, 0.965f - fDist);
                h = std::max(h, 0.45f + 0.55f * Noise::smoothstep(0.0f, 0.040f, fEdge));
            }
            // Corner spandrel diagonal ribs (strictly inside frame)
            if (fDist < 0.955f) {
                h = std::max(h, ribProfile(std::abs(cx) + std::abs(cy) - 1.46f, 0.040f) * 0.90f);
            }
        }

        // Concentric molded rings
        h = std::max(h, ribProfile(r - 0.78f, 0.046f) * 1.00f);
        h = std::max(h, ribProfile(r - 0.50f, 0.036f) * 0.92f);
        h = std::max(h, ribProfile(r - 0.22f, 0.034f) * 0.95f);

        // Interlaced rose petals (double phase for Gothic trefoil lace!)
        if (r < 0.83f) {
            const float waveA = 0.50f + 0.24f * std::cos(a * pf);
            const float waveB = 0.50f - 0.24f * std::cos(a * pf);
            h = std::max(h, ribProfile(r - waveA, 0.032f) * 0.88f);
            h = std::max(h, ribProfile(r - waveB, 0.026f) * 0.76f);
        }

        // Radial structural spokes
        if (r > 0.19f && r < 0.85f) {
            const float spokeDist = std::abs(std::sin(a * pf)) * r;
            h = std::max(h, ribProfile(spokeDist, 0.024f) * 0.85f);
        }

        // Rotated twin star octagram
        const float d1 = std::abs(cx) + std::abs(cy);
        const float rx = (cx + cy) * 0.70710678f;
        const float ry = (cx - cy) * 0.70710678f;
        const float d2 = std::abs(rx) + std::abs(ry);
        h = std::max(h, ribProfile(d1 - 0.72f, 0.032f) * 0.90f);
        h = std::max(h, ribProfile(d2 - 0.72f, 0.032f) * 0.90f);

        PatternSample s{};
        s.mask     = Noise::smoothstep(0.05f, 0.18f, h);
        s.edgeDist = h;
        s.height   = h;
        s.cellRand = 0.5f + 0.5f * std::cos(a * pf);
        s.localUv  = {u, v};
        s.flowDir  = (r > 1e-4f) ? glm::vec2(-cy / r, cx / r) : glm::vec2(1.0f, 0.0f);
        return s;
    }

    // Concentric machined astronomical dial ticks + radial tangent flow (for turned gold rings!)
    inline PatternSample astronomicalDial(float u, float v, int majorTicks = 24, int minorTicks = 120) {
        const float gx = u * static_cast<float>(majorTicks);
        const float fx = gx - std::floor(gx);
        const float mx = u * static_cast<float>(minorTicks);
        const float fmx = mx - std::floor(mx);

        // Engraved bands along V
        const float borderGroove = (std::abs(v - 0.14f) < 0.018f || std::abs(v - 0.86f) < 0.018f) ? 1.0f : 0.0f;
        const float centerRail   = (std::abs(v - 0.50f) < 0.014f) ? 1.0f : 0.0f;
        const float majorTick    = (std::abs(fx - 0.5f) < 0.055f && v > 0.18f && v < 0.82f) ? 1.0f : 0.0f;
        const float minorTick    = (std::abs(fmx - 0.5f) < 0.10f && ((v > 0.18f && v < 0.34f) || (v > 0.66f && v < 0.82f))) ? 1.0f : 0.0f;

        const float engraved = std::max({borderGroove, centerRail * 0.7f, majorTick, minorTick * 0.65f});

        PatternSample s{};
        s.mask     = 1.0f - engraved; // 0 inside engraved groove, 1 on raised brushed gold
        s.edgeDist = 1.0f - engraved;
        s.height   = 0.82f - 0.48f * engraved;
        s.cellRand = std::floor(gx) / static_cast<float>(std::max(majorTicks, 1));
        s.localUv  = {fx, v};
        s.flowDir  = {1.0f, 0.0f}; // circumferential lathe-turned tangent direction!
        return s;
    }

    // Electronic PCB / Astral circuit board traces with orthogonal & 45-deg buses + via pads
    inline PatternSample circuitTraces(float u, float v, int grid = 12, uint32_t seed = 881u) {
        grid = std::max(grid, 4);
        const float fx = u * static_cast<float>(grid);
        const float fy = v * static_cast<float>(grid);
        const int ix = static_cast<int>(std::floor(fx));
        const int iy = static_cast<int>(std::floor(fy));
        const float lx = fx - static_cast<float>(ix) - 0.5f;
        const float ly = fy - static_cast<float>(iy) - 0.5f;

        const uint32_t h = Noise::hashInt2Periodic(ix, iy, grid, grid, seed);
        const uint32_t mode = h & 3u;
        float traceD = 1.0f;
        glm::vec2 flow(1.0f, 0.0f);

        if (mode == 0u) {
            traceD = std::abs(ly); flow = {1.0f, 0.0f};
        } else if (mode == 1u) {
            traceD = std::abs(lx); flow = {0.0f, 1.0f};
        } else if (mode == 2u) {
            traceD = std::abs(lx - ly) * 0.70710678f; flow = {0.70710678f, 0.70710678f};
        } else {
            traceD = std::abs(lx + ly) * 0.70710678f; flow = {0.70710678f, -0.70710678f};
        }

        const float padDist = std::sqrt(lx * lx + ly * ly);
        const bool hasPad = (((h >> 4) & 3u) == 0u);
        const float traceMask = 1.0f - Noise::smoothstep(0.06f, 0.11f, traceD);
        const float padRing   = hasPad ? (1.0f - Noise::smoothstep(0.16f, 0.21f, padDist)) * Noise::smoothstep(0.06f, 0.09f, padDist) : 0.0f;
        const float mask = std::max(traceMask, padRing);

        PatternSample s{};
        s.mask     = mask;
        s.edgeDist = std::max(0.0f, 0.11f - traceD);
        s.height   = 0.30f + 0.65f * mask;
        s.cellX    = wrapIndex(ix, grid);
        s.cellY    = wrapIndex(iy, grid);
        s.cellRand = static_cast<float>((h >> 8) & 0xffffu) / 65536.0f;
        s.localUv  = {lx + 0.5f, ly + 0.5f};
        s.flowDir  = flow;
        return s;
    }

} // namespace Lynn::ProcTex::Patterns
