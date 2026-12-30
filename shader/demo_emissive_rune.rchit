#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    // Traveling HDR energy pulse along UV.y and world elevation (preserves vivid saturation!)
    float travel = s.uv.y * 6.2831853 - uCamera.time * 3.8 + s.worldPos.y * 0.35;
    float pulse  = 0.5 + 0.5 * sin(travel);
    float surge  = pow(clamp(0.5 + 0.5 * sin(travel * 0.5 + 1.2), 0.0, 1.0), 4.0);

    // Keep hue saturated along edges while subtle core brightens at high surge crests
    vec3 baseEmit = (max(s.emission.r, max(s.emission.g, s.emission.b)) > 0.01)
        ? s.emission
        : s.baseColor * 2.2;
    vec3 hotCore = mix(baseEmit, vec3(length(baseEmit) * 0.72), pow(NdotV, 3.5) * 0.24 * surge);
    vec3 hdrGlow = hotCore * (0.48 + 0.44 * pulse + 0.55 * surge);

    // Subtle dark metallic housing contribution so conduits look grounded
    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        s.baseColor * 0.25, 0.22, 0.80);

    payload.radiance = direct * 0.35 + hdrGlow;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Optional faint specular glaze on bright energy conduits
    if (payload.bounceDepth < pc.maxBounces && s.reflectivity > 0.25) {
        float F = 0.06 + 0.28 * pow(1.0 - NdotV, 4.0);
        payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
        payload.nextDir     = reflect(gl_WorldRayDirectionEXT, N);
        payload.attenuation = vec3(F * s.reflectivity);
        lynnPropagateRayCone(payload, s, 0.08);
        payload.flags      |= LYNN_PAYLOAD_CONTINUE;
    }
}
