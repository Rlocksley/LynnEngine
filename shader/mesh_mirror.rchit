#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 V = normalize(-gl_WorldRayDirectionEXT);

    // Subtle tinted base contribution + strong crisp mirror reflection bounce
    float refl = max(s.reflectivity, 0.88);
    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, s.shadingNormal, V,
        s.baseColor, min(s.roughness, 0.15), max(s.metallic, 0.85));

    payload.radiance = direct * (1.0 - refl) + s.emission;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    if (payload.bounceDepth < pc.maxBounces) {
        vec3 F0 = mix(vec3(0.04), s.baseColor, max(s.metallic, 0.85));
        vec3 F  = lynnFresnelSchlick(max(dot(s.shadingNormal, V), 0.0), F0);
        payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
        payload.nextDir     = reflect(gl_WorldRayDirectionEXT, s.shadingNormal);
        payload.attenuation = mix(vec3(refl), F, 0.35) * mix(vec3(1.0), s.baseColor, 0.25);
        lynnPropagateRayCone(payload, s, s.roughness * s.roughness * 0.15);
        payload.flags      |= LYNN_PAYLOAD_CONTINUE;
    }
}
