#version 460
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
    vec3 dir = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    if (pc.skyTextureId != LYNN_INVALID_INDEX) {
        vec2 cone = unpackHalf2x16(payload.rayConePacked);
        float skyLod = max(float(payload.bounceDepth) * 1.1, clamp(log2(max(cone.y * 512.0, 1.0)), 0.0, 5.0));
        payload.radiance = lynnSampleSkyTexture(dir, skyLod);
        payload.flags    = 0u;
        return;
    }
    float t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);

    // Physical-inspired studio sky gradient
    vec3 groundColor  = vec3(0.07, 0.08, 0.10);
    vec3 horizonColor = vec3(0.26, 0.34, 0.46);
    vec3 zenithColor  = vec3(0.07, 0.14, 0.32);

    vec3 sky = (dir.y < 0.0)
        ? mix(horizonColor, groundColor, clamp(-dir.y * 3.0, 0.0, 1.0))
        : mix(horizonColor, zenithColor, pow(clamp(dir.y, 0.0, 1.0), 0.65));

    // Subtle warm sun halo
    vec3 sunDir = normalize(vec3(0.55, 0.85, 0.45));
    float sunDot = max(dot(dir, sunDir), 0.0);
    sky += vec3(1.0, 0.92, 0.80) * (pow(sunDot, 256.0) * 3.0 + pow(sunDot, 16.0) * 0.18);

    payload.radiance = sky;
    payload.flags    = 0u;
}
