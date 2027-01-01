#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Pure Ray-Traced Physics & Streaming Debug Wireframe / X-Ray Closest-Hit Shader!
// Renders crisp barycentric triangle edges in bright color-coded emissive glow,
// strictly on PRIMARY rays (never casts shadows or pollutes mirror reflections).
void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    vec3 bary = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);
    float edgeDist = min(bary.x, min(bary.y, bary.z));

    float edgeWidth = clamp(0.035 + 0.002 * gl_HitTEXT, 0.025, 0.12);
    float wire = 1.0 - smoothstep(0.0, edgeWidth, edgeDist);

    payload.radiance = s.baseColor * mix(0.35, 2.2, wire) + s.emission * 0.25;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;
}
