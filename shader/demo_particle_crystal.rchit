#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

float shardHash(uint n) {
    n = (n ^ 61u) ^ (n >> 16u);
    n *= 9u;
    n = n ^ (n >> 4u);
    n *= 0x27d4eb2du;
    n = n ^ (n >> 15u);
    return float(n) * (1.0 / 4294967296.0);
}

vec3 shardSpectral(float t) {
    return clamp(0.55 + 0.45 * cos(6.2831853 * (t + vec3(0.0, 0.33, 0.67))), vec3(0.08), vec3(1.25));
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 0.0, -1.0));
    vec3 V = -I;
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    float seed = shardHash(uint(gl_InstanceCustomIndexEXT) + 101u);
    bool isDiamondDust = (s.ior > 1.85);

    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        s.baseColor * 0.25, 0.04, 0.0) * 1.9;

    vec3 R = reflect(I, N);
    float flash = pow(max(dot(R, normalize(vec3(-0.24, 0.35, -0.90))), 0.0), 18.0)
                + pow(max(dot(R, normalize(vec3(0.35, 0.85, 0.35))), 0.0), 16.0);

    vec3 prism = isDiamondDust
        ? shardSpectral(fract(seed + uCamera.time * 0.55 + (1.0 - NdotV) * 1.8))
        : mix(s.baseColor, vec3(0.82, 1.15, 1.45), 0.55);

    vec3 rimGlow = prism * pow(1.0 - NdotV, 2.2) * (isDiamondDust ? 1.85 : 1.35);
    vec3 glint   = prism * flash * (isDiamondDust ? 3.2 : 2.1);

    payload.radiance = direct + rimGlow + glint + s.emission;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Single-bounce crisp reflection/refraction on primary & first-bounce views for glittering depth
    if (payload.bounceDepth < 2u && payload.bounceDepth < pc.maxBounces) {
        float F = 0.08 + 0.88 * pow(1.0 - NdotV, 4.0);
        vec3 nextDir = (F > 0.45 || !s.frontFace)
            ? reflect(I, s.geomNormal)
            : lynnSafeNormalize(refract(I, s.geomNormal, 1.0 / max(s.ior, 1.31)), I);
        vec3 nextOrig = (F > 0.45 || !s.frontFace)
            ? lynnOffsetRayOrigin(s.worldPos, s.geomNormal)
            : lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);

        payload.nextOrigin  = nextOrig;
        payload.nextDir     = nextDir;
        payload.attenuation = clamp(mix(vec3(0.95), s.baseColor, 0.35) * 0.78, vec3(0.0), vec3(0.90));
        lynnPropagateRayCone(payload, s, 0.04);
        payload.flags      |= LYNN_PAYLOAD_CONTINUE;
    }
}
