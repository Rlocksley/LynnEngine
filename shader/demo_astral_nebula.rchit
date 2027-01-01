#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

float nebHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

vec3 nebHash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

float nebNoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = nebHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = nebHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = nebHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = nebHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = nebHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = nebHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = nebHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = nebHash31(i + vec3(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z);
}

float nebFbm(vec3 p) {
    float v = 0.0;
    float a = 0.55;
    for (int i = 0; i < 3; ++i) {
        v += a * nebNoise3(p);
        p = p * 2.05 + vec3(7.1, -3.7, 11.3);
        a *= 0.48;
    }
    return v;
}

vec3 evalStarLayer(vec3 dir, float scale, float time) {
    vec3 p = dir * scale;
    vec3 cell = floor(p);
    vec3 f = fract(p) - 0.5;
    vec3 rnd = nebHash33(cell);
    vec3 starOff = (rnd - 0.5) * 0.72;
    float d = length(f - starOff);
    float prob = step(0.84, rnd.z);
    float twinkle = 0.65 + 0.35 * sin(time * (2.5 + rnd.x * 4.0) + rnd.y * 25.0);
    float core = smoothstep(0.11, 0.012, d) * prob * twinkle;
    vec3 starCol = mix(vec3(0.55, 0.85, 1.0), vec3(1.0, 0.88, 0.65), rnd.x);
    return starCol * core * 3.8;
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 0.0, -1.0));
    vec3 V = -I;
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float t = uCamera.time;

    // View-ray parallax deep-space projection: cloak looks like an actual portal into a swirling galaxy!
    vec3 portalDir = lynnSafeNormalize(refract(I, N, 0.76), I);
    float ca = cos(t * 0.14);
    float sa = sin(t * 0.14);
    vec3 rotDir = vec3(portalDir.x * ca - portalDir.z * sa, portalDir.y, portalDir.x * sa + portalDir.z * ca);

    float n1 = nebFbm(rotDir * 3.2 + vec3(0.0, t * 0.08, 0.0));
    float n2 = nebFbm(rotDir * 5.8 - vec3(t * 0.11, 0.0, n1 * 2.2));
    float ribbon = smoothstep(0.35, 0.82, n1 * 0.6 + n2 * 0.55);
    float coreBand = pow(clamp(ribbon, 0.0, 1.0), 2.2);

    vec3 deepVoid   = vec3(0.008, 0.007, 0.028);
    vec3 cosmicCyan = vec3(0.08, 0.72, 1.35);
    vec3 astralMag  = vec3(0.95, 0.16, 1.25);
    vec3 royalIndig = vec3(0.10, 0.07, 0.45);

    vec3 nebula = mix(deepVoid, royalIndig, smoothstep(0.26, 0.68, n1));
    nebula += mix(cosmicCyan, astralMag, smoothstep(0.32, 0.78, n2)) * coreBand * 1.15;

    // Two parallax depth layers of twinkling HDR stars inside the robe!
    vec3 stars = evalStarLayer(rotDir, 16.0, t) * 1.35 + evalStarLayer(portalDir + vec3(1.7), 29.0, t * 1.3) * 0.95;

    // Delicate embroidered glowing arcane rune filaments along character folds
    vec3 objPos = vec3(gl_WorldToObjectEXT * vec4(s.worldPos, 1.0));
    float runeWave = sin(objPos.y * 11.0 - t * 2.0 + sin(objPos.x * 8.0 + objPos.z * 8.0) * 1.2);
    float runeLine = smoothstep(0.972, 0.997, abs(runeWave)) * smoothstep(0.25, 0.85, 1.0 - NdotV + 0.20);
    vec3 runeGold  = mix(vec3(0.22, 1.05, 1.65), vec3(2.10, 1.48, 0.35), 0.5 + 0.5 * sin(t + objPos.y * 4.0));

    // Velvet astral aura rim + crisp direct silk-metallic highlight
    vec3 fresnelRim = mix(vec3(0.18, 0.78, 1.48), vec3(1.15, 0.28, 1.48), 0.5 + 0.5 * sin(t * 0.8 + objPos.y * 2.0))
                    * pow(1.0 - NdotV, 3.0) * 0.88;
    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        vec3(0.05, 0.06, 0.14), 0.24, 0.45) * 0.48;

    payload.radiance = nebula + stars + runeGold * runeLine * 0.95 + fresnelRim + direct + s.emission;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Subtle glossy astral clearcoat reflection so cathedral lights & rings glide across the cosmic cloak
    if (payload.bounceDepth < pc.maxBounces) {
        float F = 0.04 + 0.48 * pow(1.0 - NdotV, 4.0);
        if (F > 0.07) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(I, N);
            payload.attenuation = vec3(F * 0.72) * mix(vec3(0.75, 0.90, 1.15), vec3(1.0), 0.5);
            lynnPropagateRayCone(payload, s, 0.08);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
