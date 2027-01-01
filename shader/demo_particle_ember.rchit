#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

float emberHash(uint n) {
    n = (n ^ 61u) ^ (n >> 16u);
    n *= 9u;
    n = n ^ (n >> 4u);
    n *= 0x27d4eb2du;
    n = n ^ (n >> 15u);
    return float(n) * (1.0 / 4294967296.0);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    // Unique per-particle sparkle/flicker rhythm from instance custom index
    float seed = emberHash(uint(gl_InstanceCustomIndexEXT) + 17u);
    float flicker = 0.72 + 0.38 * sin(uCamera.time * (5.5 + seed * 7.0) + seed * 42.0)
                  + 0.22 * sin(uCamera.time * (13.0 + seed * 9.0) + seed * 19.0);
    flicker = max(flicker, 0.35);

    vec3 baseEmit = (max(s.emission.r, max(s.emission.g, s.emission.b)) > 0.01)
        ? s.emission
        : s.baseColor * 3.2;

    // Hot white-tinted incandescent center transitioning to vivid saturated HDR plasma rim
    float core = pow(NdotV, 1.6);
    float luma = max(baseEmit.r, max(baseEmit.g, baseEmit.b));
    vec3 hotCore = mix(baseEmit, vec3(luma * 1.15), core * 0.42);
    vec3 haloRim = baseEmit * (0.65 + 0.75 * pow(1.0 - NdotV, 1.8));

    payload.radiance = mix(haloRim, hotCore, core) * flicker;
    payload.flags    = LYNN_PAYLOAD_DID_HIT; // Fast zero-bounce emissive spark for high FPS!
}
