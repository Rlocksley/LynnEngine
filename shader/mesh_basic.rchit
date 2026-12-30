#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));

    vec3 direct = lynnEvalDirectLightingPbr(s, V, payload.bounceDepth);

    payload.radiance = direct + s.emission + s.ambient * s.baseColor * s.ao;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Specular / Metallic / Clearcoat reflection bounce (grazing- & mip-damped Nrefl keeps floor reflections crisp!)
    float NdotVGeom = max(dot(s.geomNormal, V), 0.0);
    float NdotV     = max(dot(s.shadingNormal, V), 0.0);
    float coatRefl  = s.clearcoat * (0.04 + 0.96 * pow(clamp(1.0 - NdotVGeom, 0.0, 1.0), 5.0)) * (1.0 - s.clearcoatRoughness);
    float reflStrength = max(max(s.reflectivity, s.metallic * (1.0 - s.roughness)), coatRefl);
    float effRough = (coatRefl > s.metallic * (1.0 - s.roughness)) ? s.clearcoatRoughness : s.roughness;

    if (payload.bounceDepth < pc.maxBounces && reflStrength > 0.06 && effRough < 0.48) {
        float baseNormBlend = (coatRefl > 0.05) ? 0.025 : 0.12;
        float grazingDamp   = smoothstep(0.08, 0.45, NdotVGeom) * (1.0 - smoothstep(1.2, 3.2, s.computedMipLod));
        vec3 Nrefl = lynnSafeNormalize(mix(s.geomNormal, s.shadingNormal, baseNormBlend * grazingDamp), s.geomNormal);
        float NdotVRefl = max(dot(Nrefl, V), 0.0);

        vec3 dielectricF0 = min(0.08 * s.specularLevel * s.specularColor, vec3(1.0));
        vec3 F0 = mix(dielectricF0, s.baseColor, s.metallic);
        vec3 F  = lynnFresnelSchlick(NdotVRefl, F0);
        vec3 baseAtten = F * max(s.reflectivity, 1.0 - s.roughness) * s.ao;
        vec3 reflAtten = max(baseAtten, vec3(coatRefl));

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.02) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, Nrefl);
            payload.attenuation = min(reflAtten, vec3(0.95));
            lynnPropagateRayCone(payload, s, effRough * effRough * 0.35);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
