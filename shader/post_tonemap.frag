#version 460

layout(set = 0, binding = 0) uniform sampler2D uHdrInput;
layout(set = 0, binding = 1) uniform sampler2D uBloomInput;

layout(push_constant) uniform ToneMapPushConstants {
    float exposure;
    uint  applyManualSrgb;
    float bloomIntensity;
    float vignetteStrength;
} pc;

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

// Narkowicz 2015 ACES Filmic Tone Mapping Curve
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

// Evaluates ACES tone-mapped color at uv (bloom is smoothly varying so center bloom is reused)
vec3 evalMapped(vec2 uv, vec3 bloomAdd, float expGain, float vigFactor) {
    vec3 hdr = texture(uHdrInput, uv).rgb + bloomAdd;
    hdr *= expGain * vigFactor;
    return acesFilm(max(hdr, vec3(0.0)));
}

// Perceptual luma in approximate gamma space for accurate FXAA 3.11 edge contrast
float perceptualLuma(vec3 rgb) {
    return dot(sqrt(max(rgb, vec3(0.0))), vec3(0.299, 0.587, 0.114));
}

void main() {
    vec3 bloomAdd = (pc.bloomIntensity > 0.001)
        ? (texture(uBloomInput, inUv).rgb * pc.bloomIntensity)
        : vec3(0.0);
    float expGain = max(pc.exposure, 0.001);
    float vigFactor = 1.0;
    if (pc.vignetteStrength > 0.001) {
        vec2 centered = inUv * 2.0 - 1.0;
        vigFactor = clamp(1.0 - pc.vignetteStrength * dot(centered, centered) * 0.5, 0.65, 1.0);
    }

    vec2 rcpFrame = 1.0 / vec2(textureSize(uHdrInput, 0));

    // ---- Single-Pass Tone-Mapped FXAA 3.11 Quality (edge-only, zero blur on flat/textured interiors!) ----
    vec3 rgbM = evalMapped(inUv, bloomAdd, expGain, vigFactor);
    vec3 rgbN = evalMapped(inUv + vec2( 0.0, -rcpFrame.y), bloomAdd, expGain, vigFactor);
    vec3 rgbS = evalMapped(inUv + vec2( 0.0,  rcpFrame.y), bloomAdd, expGain, vigFactor);
    vec3 rgbW = evalMapped(inUv + vec2(-rcpFrame.x,  0.0), bloomAdd, expGain, vigFactor);
    vec3 rgbE = evalMapped(inUv + vec2( rcpFrame.x,  0.0), bloomAdd, expGain, vigFactor);

    float lumaM = perceptualLuma(rgbM);
    float lumaN = perceptualLuma(rgbN);
    float lumaS = perceptualLuma(rgbS);
    float lumaW = perceptualLuma(rgbW);
    float lumaE = perceptualLuma(rgbE);

    float lumaMin   = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax   = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;

    vec3 mapped = rgbM;
    if (lumaRange >= max(0.0312, lumaMax * 0.125)) {
        float lumaNW = perceptualLuma(evalMapped(inUv + vec2(-rcpFrame.x, -rcpFrame.y), bloomAdd, expGain, vigFactor));
        float lumaNE = perceptualLuma(evalMapped(inUv + vec2( rcpFrame.x, -rcpFrame.y), bloomAdd, expGain, vigFactor));
        float lumaSW = perceptualLuma(evalMapped(inUv + vec2(-rcpFrame.x,  rcpFrame.y), bloomAdd, expGain, vigFactor));
        float lumaSE = perceptualLuma(evalMapped(inUv + vec2( rcpFrame.x,  rcpFrame.y), bloomAdd, expGain, vigFactor));

        float lumaNS = lumaN + lumaS;
        float lumaWE = lumaW + lumaE;
        float lumaNWSW = lumaNW + lumaSW;
        float lumaNENE = lumaNW + lumaNE;
        float lumaSWSW = lumaSW + lumaSE;
        float lumaNESE = lumaNE + lumaSE;

        float edgeHorz = abs(-2.0 * lumaW + lumaNWSW) + abs(-2.0 * lumaM + lumaNS) * 2.0 + abs(-2.0 * lumaE + lumaNESE);
        float edgeVert = abs(-2.0 * lumaN + lumaNENE) + abs(-2.0 * lumaM + lumaWE) * 2.0 + abs(-2.0 * lumaS + lumaSWSW);
        bool  isHorizontal = (edgeHorz >= edgeVert);

        float luma1 = isHorizontal ? lumaN : lumaW;
        float luma2 = isHorizontal ? lumaS : lumaE;
        float grad1 = abs(luma1 - lumaM);
        float grad2 = abs(luma2 - lumaM);
        bool  is1Steepest = (grad1 >= grad2);

        float gradScaled = 0.25 * max(grad1, grad2);
        float stepLen    = isHorizontal ? rcpFrame.y : rcpFrame.x;
        float lumaLocalAvg;
        vec3  rgbStep;
        if (is1Steepest) {
            stepLen      = -stepLen;
            lumaLocalAvg = 0.5 * (luma1 + lumaM);
            rgbStep      = isHorizontal ? rgbN : rgbW;
        } else {
            lumaLocalAvg = 0.5 * (luma2 + lumaM);
            rgbStep      = isHorizontal ? rgbS : rgbE;
        }

        vec2 curUv = inUv;
        if (isHorizontal) curUv.y += stepLen * 0.5;
        else              curUv.x += stepLen * 0.5;

        vec2 offset = isHorizontal ? vec2(rcpFrame.x, 0.0) : vec2(0.0, rcpFrame.y);
        vec2 uv1 = curUv - offset;
        vec2 uv2 = curUv + offset;

        float lumaEnd1 = perceptualLuma(evalMapped(uv1, bloomAdd, expGain, vigFactor)) - lumaLocalAvg;
        float lumaEnd2 = perceptualLuma(evalMapped(uv2, bloomAdd, expGain, vigFactor)) - lumaLocalAvg;
        bool  reached1 = abs(lumaEnd1) >= gradScaled;
        bool  reached2 = abs(lumaEnd2) >= gradScaled;

        const float kSteps[6] = float[6](1.0, 1.5, 2.0, 2.0, 4.0, 8.0);
        for (int i = 0; i < 6 && (!reached1 || !reached2); ++i) {
            if (!reached1) {
                uv1 -= offset * kSteps[i];
                lumaEnd1 = perceptualLuma(evalMapped(uv1, bloomAdd, expGain, vigFactor)) - lumaLocalAvg;
                reached1 = abs(lumaEnd1) >= gradScaled;
            }
            if (!reached2) {
                uv2 += offset * kSteps[i];
                lumaEnd2 = perceptualLuma(evalMapped(uv2, bloomAdd, expGain, vigFactor)) - lumaLocalAvg;
                reached2 = abs(lumaEnd2) >= gradScaled;
            }
        }

        float dist1 = isHorizontal ? (inUv.x - uv1.x) : (inUv.y - uv1.y);
        float dist2 = isHorizontal ? (uv2.x - inUv.x) : (uv2.y - inUv.y);
        bool  isDir1 = (dist1 < dist2);
        float distFinal = min(dist1, dist2);
        float edgeLen   = max(dist1 + dist2, 1e-6);

        float pixelOffset = -distFinal / edgeLen + 0.5;
        bool  isLumaMSmaller = (lumaM < lumaLocalAvg);
        bool  correctVar = (((isDir1 ? lumaEnd1 : lumaEnd2) < 0.0) != isLumaMSmaller);
        float edgeBlend  = correctVar ? max(pixelOffset, 0.0) : 0.0;

        // Crisp subpixel aliasing blend (capped at 0.55 so fine sparkles & small distant objects stay punchy!)
        float lumaAvg   = (1.0 / 12.0) * (2.0 * (lumaNS + lumaWE) + lumaNWSW + lumaNESE);
        float subpix1   = clamp(abs(lumaAvg - lumaM) / max(lumaRange, 1e-5), 0.0, 1.0);
        float subpix2   = (-2.0 * subpix1 + 3.0) * subpix1 * subpix1;
        float subpixOff = subpix2 * subpix2 * 0.55;

        float finalBlend = max(edgeBlend, subpixOff);
        // Blend in ACES tone-mapped perceptual space (prevents bright HDR ringing on high-contrast silhouettes!)
        mapped = mix(rgbM, rgbStep, finalBlend);
    }

    if (pc.applyManualSrgb != 0u) {
        mapped = linearToSrgb(mapped);
    }
    outColor = vec4(mapped, 1.0);
}
