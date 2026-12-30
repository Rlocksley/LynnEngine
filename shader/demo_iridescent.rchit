#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Thin-film spectral interference approximation (Airy phase shift across RGB wavelengths)
vec3 evalThinFilmIridescence(float cosTheta, float filmThicknessNm, float phaseShift) {
    float opd = 2.0 * 1.42 * filmThicknessNm * sqrt(max(1.0 - (1.0 - cosTheta * cosTheta) / (1.42 * 1.42), 0.01));
    vec3 lambda = vec3(650.0, 515.0, 445.0);
    vec3 phase  = (2.0 * LYNN_PI * opd) / lambda + vec3(phaseShift);
    return 0.5 + 0.5 * cos(phase);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs);
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    // Subtle spatial + temporal optical path thickness modulation
    float filmNm = 460.0 + 180.0 * sin(s.worldPos.y * 0.45 + s.worldPos.x * 0.25 + uCamera.time * 0.45);
    vec3 irid = evalThinFilmIridescence(NdotV, filmNm, uCamera.time * 0.35);

    // Blend dichroic rainbow sheen with material's base metallic color
    vec3 dichroicColor = mix(s.baseColor, irid * 1.15, 0.62);
    float rough = clamp(s.roughness, 0.05, 0.28);

    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        dichroicColor, rough, max(s.metallic, 0.90));

    // Luminous grazing dichroic rim
    vec3 rimGlow = irid * pow(1.0 - NdotV, 3.0) * 0.42;

    payload.radiance = direct + s.emission + rimGlow;
    payload.hitT     = gl_HitTEXT;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    if (payload.bounceDepth < pc.maxBounces) {
        vec3 F0 = mix(vec3(0.08), dichroicColor, 0.92);
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        vec3 reflAtten = F * mix(vec3(1.0), irid * 1.25, 0.45) * max(s.reflectivity, 0.82);

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.025) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, N);
            payload.attenuation = clamp(reflAtten, vec3(0.0), vec3(0.95));
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
