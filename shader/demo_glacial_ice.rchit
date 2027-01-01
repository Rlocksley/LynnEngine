#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

vec3 iceHash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// 3D Voronoi distance-to-border for crisp internal glacial fracture planes & ice cracks!
float iceVoronoiCrack(vec3 p) {
    vec3 n = floor(p);
    vec3 f = fract(p);
    float d1 = 8.0;
    float d2 = 8.0;
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                vec3 g = vec3(float(x), float(y), float(z));
                vec3 o = iceHash33(n + g);
                vec3 r = g + o - f;
                float d = dot(r, r);
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
    }
    float edge = sqrt(d2) - sqrt(d1);
    return 1.0 - smoothstep(0.0, 0.11, edge);
}

float iceFresnel(float cosTheta, float ior) {
    float r0 = (1.0 - ior) / (1.0 + ior);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 0.0, -1.0));
    vec3 V = -I;
    vec3 N = s.shadingNormal;
    vec3 Nopt = lynnSafeNormalize(mix(s.geomNormal, N, 0.14), s.geomNormal);

    float ior   = clamp(s.ior, 1.28, 1.38); // True water-ice IOR = 1.31
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float F     = iceFresnel(NdotV, ior);

    vec3 objPos = vec3(gl_WorldToObjectEXT * vec4(s.worldPos, 1.0));
    // Parallax sample inside the ice volume for internal 3D fracture depth!
    vec3 interiorP = objPos * 3.8 + vec3(gl_WorldToObjectEXT * vec4(I * 0.16, 0.0)) * 3.8;
    float crackMask = iceVoronoiCrack(interiorP);
    float frostSparkle = pow(iceHash33(floor(objPos * 26.0 + V * 2.5)).x, 14.0);

    vec3 iceTint = clamp(s.baseColor, vec3(0.18, 0.55, 0.72), vec3(0.95, 0.99, 1.00));
    vec3 sigmaIce = vec3(0.95, 0.24, 0.08) * 1.15; // Deep glacier turquoise-sapphire absorption

    payload.flags = LYNN_PAYLOAD_DID_HIT;

    if (s.frontFace) {
        // --- ENTERING GLACIAL ICE ---
        vec3 directSpec = lynnEvalDirectLighting(
            s.worldPos, s.geomNormal, N, V,
            iceTint * 0.22, 0.09, 0.0) * 1.45;

        // Soft subsurface glacial glow + glowing internal frost fractures + glittering hoarfrost rim!
        vec3 frostVeins = vec3(0.72, 1.45, 2.05) * crackMask * (0.45 + 0.55 * (1.0 - NdotV));
        vec3 rimeRim    = vec3(0.65, 1.15, 1.65) * pow(1.0 - NdotV, 2.6) * 0.95;
        vec3 glints     = vec3(1.85, 2.30, 2.80) * frostSparkle * (0.35 + 0.65 * (1.0 - NdotV));

        payload.radiance = directSpec + frostVeins + rimeRim + glints + s.emission;

        if (payload.bounceDepth < pc.maxBounces) {
            float eta = 1.0 / ior;
            vec3 T = refract(I, Nopt, eta);

            if (F > 0.58 || dot(T, T) < 1e-4) {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(reflect(I, Nopt), reflect(I, N));
                payload.attenuation = clamp(mix(vec3(0.85, 0.96, 1.0), iceTint, 0.35) * clamp(F * 1.35, 0.32, 0.92), vec3(0.0), vec3(0.94));
            } else {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(T, I);
                // Slightly frosted transmission attenuated by internal crack density
                payload.attenuation = clamp(mix(vec3(0.78, 0.95, 1.0), iceTint, 0.45) * (1.0 - crackMask * 0.25) * (1.0 - F * 0.45), vec3(0.0), vec3(0.92));
            }
            lynnPropagateRayCone(payload, s, 0.045);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    } else {
        // --- EXITING GLACIAL ICE ---
        vec3 absorb = exp(-sigmaIce * clamp(gl_HitTEXT, 0.02, 5.0));
        vec3 innerFrostGlow = vec3(0.28, 0.82, 1.15) * crackMask * 0.55;
        payload.radiance = (innerFrostGlow + s.emission * 0.5) * absorb;

        if (payload.bounceDepth < pc.maxBounces) {
            vec3 T = refract(I, Nopt, ior);
            if (dot(T, T) < 1e-4) {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(reflect(I, Nopt), -I);
                payload.attenuation = clamp(absorb * 0.90, vec3(0.0), vec3(0.92));
            } else {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(T, I);
                payload.attenuation = clamp(absorb * mix(vec3(0.82, 0.97, 1.0), iceTint, 0.35), vec3(0.0), vec3(0.94));
            }
            lynnPropagateRayCone(payload, s, 0.05);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
