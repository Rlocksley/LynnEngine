#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Fast 3D hash for brilliant-cut micro-facet normals & sparkle glints
vec3 diamondHash33(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// Smooth spectral rainbow ramp for Cauchy wavelength dispersion ("diamond fire")
vec3 spectralFire(float t) {
    vec3 c = 0.55 + 0.45 * cos(6.2831853 * (t + vec3(0.00, 0.33, 0.67)));
    return clamp(c * 1.25, vec3(0.05), vec3(1.45));
}

float diamondFresnel(float cosTheta, float ior) {
    float r0 = (1.0 - ior) / (1.0 + ior);
    r0 = r0 * r0;
    return r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Evaluates crisp polygonal crystal facet perturbation in object-stable local/world space
vec3 computeBrilliantFacetNormal(vec3 p, vec3 baseN, out float facetId) {
    vec3 q = p * 7.5;
    vec3 cell = floor(q);
    vec3 f = fract(q);
    float bestD = 8.0;
    vec3 bestVec = vec3(0.0, 1.0, 0.0);
    float bestHash = 0.5;
    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                vec3 g = vec3(float(x), float(y), float(z));
                vec3 h = diamondHash33(cell + g);
                vec3 d = g + h - f;
                float dist2 = dot(d, d);
                if (dist2 < bestD) {
                    bestD = dist2;
                    bestVec = h * 2.0 - 1.0;
                    bestHash = fract(h.x * 13.7 + h.y * 7.3 + h.z * 19.1);
                }
            }
        }
    }
    facetId = bestHash;
    vec3 facetPerturb = lynnSafeNormalize(bestVec, baseN);
    vec3 faceted = lynnSafeNormalize(mix(baseN, facetPerturb, 0.24), baseN);
    if (dot(faceted, baseN) < 0.25) faceted = baseN;
    return faceted;
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 0.0, -1.0));
    vec3 V = -I;

    // Object-space position keeps diamond facets locked cleanly to animated character motion!
    vec3 objPos = vec3(gl_WorldToObjectEXT * vec4(s.worldPos, 1.0));
    float facetId = 0.5;
    vec3 Nfacet = computeBrilliantFacetNormal(objPos, s.shadingNormal, facetId);
    vec3 N = Nfacet;
    vec3 Nopt = lynnSafeNormalize(mix(s.geomNormal, N, 0.22), s.geomNormal);

    float ior   = max(s.ior, 2.38); // True diamond IOR ~2.417
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float F     = diamondFresnel(NdotV, ior);

    payload.flags = LYNN_PAYLOAD_DID_HIT;

    // Subtle gem tint (clear brilliant diamond -> icy white; sapphire/ruby/emerald -> tinted crystal)
    vec3 gemTint = clamp(s.baseColor, vec3(0.18), vec3(1.0));
    vec3 sigmaA  = -log(max(gemTint, vec3(0.20))) * 0.55;

    if (s.frontFace) {
        // --- ENTERING BRILLIANT DIAMOND ---
        // Razor-sharp white specular highlights from all scene lights
        vec3 directSpec = lynnEvalDirectLighting(
            s.worldPos, s.geomNormal, N, V,
            vec3(0.03), 0.035, 0.0) * 2.1;

        // Chromatic spectral fire flashes from brilliant-cut micro-facets!
        vec3 R = reflect(I, N);
        float glintPhase = fract(facetId + dot(R, vec3(0.73, 0.41, 0.55)) * 1.65 + uCamera.time * 0.12);
        vec3 fireHue = spectralFire(glintPhase);

        // Star glint bursts when facet aligns with key lights or sky eclipse
        float starAlign = max(
            pow(max(dot(R, normalize(vec3(-0.24, 0.30, -0.92))), 0.0), 28.0),
            pow(max(dot(R, normalize(vec3(0.35, 0.85, 0.38))), 0.0), 24.0)
        );
        float facetSparkle = pow(clamp(1.0 - abs(fract(facetId * 9.0 + NdotV * 2.2) - 0.5) * 2.0, 0.0, 1.0), 8.0);
        vec3 fireFlash = fireHue * (starAlign * 3.4 + facetSparkle * (1.0 - NdotV) * 1.35);

        // Crisp high-IOR diamond Fresnel rim
        vec3 rimFire = mix(gemTint, fireHue, 0.62) * pow(1.0 - NdotV, 3.2) * 1.25;

        payload.radiance = directSpec + fireFlash + rimFire + s.emission;

        if (payload.bounceDepth < pc.maxBounces) {
            float eta = 1.0 / ior;
            vec3 T = refract(I, Nopt, eta);

            // High-IOR diamonds reflect strongly at oblique angles and transmit into internal fire at steeper angles
            if (F > 0.44 || dot(T, T) < 1e-4) {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(reflect(I, Nopt), R);
                payload.attenuation = clamp(mix(vec3(1.0), fireHue, 0.25) * clamp(F * 1.25, 0.35, 0.96), vec3(0.0), vec3(0.96));
            } else {
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(T, I);
                payload.attenuation = clamp((1.0 - F * 0.45) * mix(vec3(1.0), gemTint, 0.20), vec3(0.0), vec3(0.96));
            }
            lynnPropagateRayCone(payload, s, 0.015);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    } else {
        // --- EXITING BRILLIANT DIAMOND (Internal TIR + Cauchy Chromatic Dispersion!) ---
        vec3 absorb = exp(-sigmaA * clamp(gl_HitTEXT, 0.01, 4.0));
        float dispPhase = fract(facetId * 1.7 + (1.0 - NdotV) * 2.4 + dot(I, vec3(0.5, 0.8, 0.3)));
        vec3 rainbowDisp = spectralFire(dispPhase);

        // Internal diamond brilliance flash on back facets
        payload.radiance = (s.emission + rainbowDisp * pow(1.0 - NdotV, 2.5) * 0.85) * absorb;

        if (payload.bounceDepth < pc.maxBounces) {
            // Slight wavelength-dependent IOR spread per facet for unmistakable prismatic dispersion!
            float iorDisp = ior + (facetId - 0.5) * 0.14;
            vec3 T = refract(I, Nopt, iorDisp);

            if (dot(T, T) < 1e-4 && payload.bounceDepth + 1u < pc.maxBounces) {
                // Total Internal Reflection (critical angle ~24.4 deg in diamond -> rich internal brilliance!)
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
                payload.nextDir     = lynnSafeNormalize(reflect(I, Nopt), -I);
                payload.attenuation = clamp(absorb * mix(vec3(1.0), rainbowDisp, 0.35) * 0.94, vec3(0.0), vec3(0.95));
            } else {
                // Chromatic dispersive exit into the Astral Tesseract
                vec3 exitDir = (dot(T, T) >= 1e-4) ? lynnSafeNormalize(T, I) : lynnSafeNormalize(I + Nopt * 0.15, I);
                float prismStrength = pow(1.0 - NdotV, 1.8) * 0.58;
                vec3 prismTint = mix(vec3(1.0), rainbowDisp, prismStrength);
                payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, -s.geomNormal);
                payload.nextDir     = exitDir;
                payload.attenuation = clamp(absorb * prismTint * 0.92, vec3(0.0), vec3(0.96));
            }
            lynnPropagateRayCone(payload, s, 0.02);
            payload.flags |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
