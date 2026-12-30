#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Exact world-space hexagonal tiling distance & cell ID in XZ plane
vec3 hexGrid(vec2 p) {
    const vec2 r = vec2(1.0, 1.7320508);
    const vec2 h = r * 0.5;
    vec2 a = mod(p, r) - h;
    vec2 b = mod(p - h, r) - h;
    vec2 gv = (dot(a, a) < dot(b, b)) ? a : b;
    vec2 id = p - gv;
    vec2 av = abs(gv);
    float edgeDist = 0.5 - max(dot(av, normalize(vec2(1.0, 1.7320508))), av.x);
    return vec3(id, max(edgeDist, 0.0));
}

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));

    float upMask = smoothstep(0.65, 0.92, abs(s.geomNormal.y));
    vec2 xz = s.worldPos.xz;
    vec3 hx = hexGrid(xz * 0.42);
    float cellRand = hash21(hx.xy);
    float edgeDist = hx.z;

    float seamMask = (1.0 - smoothstep(0.012, 0.032, edgeDist)) * upMask;

    // Animated radial energy waves expanding from the Astral Sanctuary center
    float radialDist = length(xz);
    float waveCyan = pow(0.5 + 0.5 * sin(radialDist * 0.48 - uCamera.time * 2.4), 5.0);
    float waveGold = pow(0.5 + 0.5 * sin(radialDist * 0.24 - uCamera.time * 1.1 + 1.5), 7.0);

    // Concentric sanctuary inlay rings + causeway guide rails
    float ring1 = exp(-pow(abs(radialDist - 7.8)  * 5.5, 2.0));
    float ring2 = exp(-pow(abs(radialDist - 14.5) * 5.0, 2.0));
    float ring3 = exp(-pow(abs(radialDist - 21.5) * 4.5, 2.0));
    float causeway = exp(-pow(abs(abs(xz.x) - 4.4) * 6.5, 2.0)) * smoothstep(14.0, 18.0, xz.y);
    float inlayMask = clamp(ring1 + ring2 + ring3 + causeway, 0.0, 1.0) * upMask;

    // Blend ProcTex volcanic basalt normals/detail subtly with mirror-flat obsidian polish
    vec3 N = lynnSafeNormalize(mix(s.geomNormal, s.shadingNormal, 0.28), s.geomNormal);
    vec3 Nrefl = lynnSafeNormalize(mix(s.geomNormal, s.shadingNormal, 0.015), s.geomNormal);
    s.shadingNormal = N;
    s.baseColor *= (0.82 + 0.32 * cellRand);
    s.roughness = mix(clamp(s.roughness, 0.04, 0.16), 0.42, seamMask);
    s.clearcoat = max(s.clearcoat, 0.85 * (1.0 - seamMask));

    vec3 direct = lynnEvalDirectLightingPbr(s, V, payload.bounceDepth);

    // Combine ProcTex recessed seam glow + live animated sanctuary hex waves & inlay rings
    vec3 seamGlow = mix(vec3(0.06, 0.76, 1.0), vec3(1.0, 0.62, 0.18), waveGold * 0.65)
                  * (0.28 + 1.55 * waveCyan + 0.95 * waveGold) * seamMask;
    vec3 ringGlow = mix(vec3(1.0, 0.70, 0.22), vec3(0.16, 0.88, 1.0), ring2)
                  * (1.15 + 0.95 * waveCyan) * inlayMask;

    payload.radiance = direct + s.emission * (0.35 + 0.55 * waveCyan) + seamGlow + ringGlow;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Deep glossy volcanic-glass mirror reflection bounce (coherent clearcoat normal + ProcTex specular tint!)
    if (payload.bounceDepth < pc.maxBounces && seamMask < 0.75) {
        float NdotV = max(dot(Nrefl, V), 0.0);
        vec3 F0 = vec3(0.14, 0.17, 0.22) * s.specularColor;
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        float reflStrength = mix(0.55, 0.94, max(s.reflectivity, s.clearcoat * 0.88)) * (1.0 - seamMask * 0.85);
        vec3 reflAtten = mix(vec3(0.32, 0.36, 0.42), vec3(0.95), F) * reflStrength * s.ao;

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.03) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, Nrefl);
            payload.attenuation = min(reflAtten, vec3(0.95));
            lynnPropagateRayCone(payload, s, s.roughness * s.roughness * 0.12);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
