#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

vec3 evalThinFilmIridescence(float cosTheta, float filmThicknessNm, float phaseShift) {
    float opd = 2.0 * 1.42 * filmThicknessNm * sqrt(max(1.0 - (1.0 - cosTheta * cosTheta) / (1.42 * 1.42), 0.01));
    vec3 lambda = vec3(650.0, 515.0, 445.0);
    vec3 phase  = (2.0 * LYNN_PI * opd) / lambda + vec3(phaseShift);
    return 0.5 + 0.5 * cos(phase);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    float filmNm = 460.0 + 180.0 * sin(s.worldPos.y * 0.45 + s.worldPos.x * 0.25 + uCamera.time * 0.45);
    vec3 irid = evalThinFilmIridescence(NdotV, filmNm, uCamera.time * 0.35);

    s.baseColor = mix(s.baseColor, irid * 1.15, 0.58);
    s.roughness = clamp(s.roughness, 0.05, 0.28);
    s.metallic  = max(s.metallic, 0.92);

    vec3 direct = lynnEvalDirectLightingPbr(s, V, payload.bounceDepth);
    vec3 rimGlow = irid * pow(1.0 - NdotV, 3.0) * 0.40;

    payload.radiance = direct + s.emission + rimGlow;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    if (payload.bounceDepth < pc.maxBounces) {
        vec3 F0 = mix(vec3(0.08), s.baseColor, 0.92);
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        vec3 reflAtten = F * mix(vec3(1.0), irid * 1.25, 0.45) * max(s.reflectivity, 0.82) * s.ao;

        float minRefl = (payload.bounceDepth >= 3u) ? 0.08 : 0.03;
        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > minRefl) {
            vec3 Nrefl = lynnSafeNormalize(mix(s.geomNormal, N, 0.05), s.geomNormal);
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, Nrefl);
            payload.attenuation = clamp(reflAtten, vec3(0.0), vec3(0.95));
            lynnPropagateRayCone(payload, s, s.roughness * s.roughness * 0.25);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
