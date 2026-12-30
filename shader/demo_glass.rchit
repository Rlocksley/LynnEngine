#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

float dielectricFresnel(float cosTheta, float ior) {
    float r0 = (1.0 - ior) / (1.0 + ior);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 0.0, -1.0));
    vec3 V = -I;
    vec3 N = s.shadingNormal; // already oriented opposing I (into incident medium)
    vec3 Nopt = lynnSafeNormalize(mix(s.geomNormal, N, 0.08), s.geomNormal);

    float ior   = max(s.ior, 1.48);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float F     = dielectricFresnel(NdotV, ior);

    payload.flags = LYNN_PAYLOAD_DID_HIT;

    // Beer-Lambert absorption coefficient derived from crystal tint color
    vec3 tint = clamp(s.baseColor, vec3(0.06), vec3(0.99));
    vec3 sigmaA = -log(tint) * 0.42;

    if (s.frontFace) {
        // --- ENTERING CRYSTAL (Air -> Crystal) ---
        // Add crisp direct specular glints + subtle Fresnel sky sheen right on the front facet (zero noise!)
        vec3 directSpec = lynnEvalDirectLighting(
            s.worldPos, s.geomNormal, N, V,
            vec3(0.02), 0.05, 0.0) * 1.65;

        // Analytic celestial rim reflection so glass edges sparkle even when primary ray refracts
        vec3 R = reflect(I, N);
        vec3 envRefl = mix(vec3(0.04, 0.14, 0.24), vec3(0.95, 0.72, 0.38),
                           pow(max(dot(R, normalize(vec3(-0.24, 0.30, -0.92))), 0.0), 12.0));
        payload.radiance = directSpec + s.emission + envRefl * F * 1.15;

        if (payload.bounceDepth < pc.maxBounces) {
            float eta = 1.0 / ior;
            vec3 T = refract(I, Nopt, eta);

            if (F > 0.68 || dot(T, T) < 1e-4) {
                // Grazing angle -> crisp external mirror reflection
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = reflect(I, Nopt);
                payload.attenuation = vec3(clamp(F * 1.1, 0.25, 0.96)) * mix(vec3(1.0), s.baseColor, 0.25);
            } else {
                // Transmit into crystal interior via Snell's law
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(T, I);
                payload.attenuation = vec3(1.0 - F * 0.65) * mix(vec3(1.0), s.baseColor, 0.15);
            }
            lynnPropagateRayCone(payload, s, 0.02);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    } else {
        // --- EXITING CRYSTAL (Crystal -> Air) ---
        // Volumetric Beer-Lambert absorption over internal travel distance gl_HitTEXT
        vec3 absorb = exp(-sigmaA * clamp(gl_HitTEXT, 0.02, 8.0));
        payload.radiance = s.emission * absorb * 0.5;

        if (payload.bounceDepth < pc.maxBounces) {
            float eta = ior; // n1 / n2 = ior / 1.0
            vec3 T = refract(I, Nopt, eta);

            if (dot(T, T) < 1e-4) {
                // Total Internal Reflection (TIR): diamond-like internal bounce!
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = reflect(I, Nopt);
                payload.attenuation = absorb * 0.95;
            } else {
                // Refracted exit into the world + subtle prismatic dispersion tint near critical angle
                float dispersion = pow(1.0 - NdotV, 3.0);
                vec3 prismTint = mix(vec3(1.0), vec3(0.86, 1.02, 1.16), dispersion * 0.45);
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(T, I);
                payload.attenuation = absorb * prismTint * clamp(1.0 - F * 0.35, 0.55, 0.98);
            }
            lynnPropagateRayCone(payload, s, 0.02);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
