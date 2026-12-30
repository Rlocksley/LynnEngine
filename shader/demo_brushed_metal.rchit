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

    // Full AAA PBR lighting (uses ProcTex Normal, ORM, Anisotropic GGX Tangent Flow, Clearcoat, Detail & AO!)
    vec3 direct = lynnEvalDirectLightingPbr(s, V, payload.bounceDepth);

    // Subtle rim sheen for dramatic silhouette separation against dark cosmic sky
    float NdotV = max(dot(N, V), 0.0);
    vec3 rimTint = mix(vec3(0.16, 0.55, 0.85), vec3(1.0, 0.72, 0.35), 0.5 + 0.5 * N.y);
    vec3 rim = rimTint * pow(1.0 - NdotV, 4.0) * 0.12 * s.baseColor * s.ao;

    payload.radiance = direct + s.emission + rim;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Crisp metallic / clearcoat Fresnel reflection bounce (coherent macro-normal preserves BVH speed & clean reflections)
    if (payload.bounceDepth < pc.maxBounces && s.roughness < 0.50) {
        vec3 dielectricF0 = min(0.08 * s.specularLevel * s.specularColor, vec3(1.0));
        vec3 F0 = mix(dielectricF0, s.baseColor, max(s.metallic, 0.75));
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        vec3 reflAtten = F * max(s.reflectivity, 1.0 - s.roughness * 0.78) * s.ao * s.cavity;

        float minRefl = (payload.bounceDepth >= 3u) ? 0.08 : 0.03;
        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > minRefl) {
            vec3 Nrefl = lynnSafeNormalize(mix(s.geomNormal, N, 0.05), s.geomNormal);
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, Nrefl);
            payload.attenuation = min(reflAtten, vec3(0.95));
            lynnPropagateRayCone(payload, s, s.roughness * s.roughness * 0.30);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
