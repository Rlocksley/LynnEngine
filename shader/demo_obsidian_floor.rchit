#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Exact hexagonal tiling distance & cell ID in XZ plane
// Returns: xy = cell id, z = distance to nearest hex edge (0 on border, ~0.5 at center)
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
    HitSurface s = lynnFetchHitSurface(attribs);
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));

    // Only apply hexagonal circuit floor pattern on upward-facing surfaces
    float upMask = smoothstep(0.65, 0.92, abs(s.geomNormal.y));

    vec2 xz = s.worldPos.xz;
    vec3 hx = hexGrid(xz * 0.42);
    float cellRand = hash21(hx.xy);
    float edgeDist = hx.z;

    // Sharp beveled grout seam between hex tiles
    float seamMask = (1.0 - smoothstep(0.012, 0.032, edgeDist)) * upMask;

    // Animated radial energy waves expanding from the Astral Sanctuary center (0, 0)
    float radialDist = length(xz);
    float waveCyan = pow(0.5 + 0.5 * sin(radialDist * 0.48 - uCamera.time * 2.4), 5.0);
    float waveGold = pow(0.5 + 0.5 * sin(radialDist * 0.24 - uCamera.time * 1.1 + 1.5), 7.0);

    // Concentric sanctuary inlay rings + causeway guide rails
    float ring1 = exp(-pow(abs(radialDist - 7.8)  * 5.5, 2.0));
    float ring2 = exp(-pow(abs(radialDist - 14.5) * 5.0, 2.0));
    float ring3 = exp(-pow(abs(radialDist - 21.5) * 4.5, 2.0));
    float causeway = exp(-pow(abs(abs(xz.x) - 4.4) * 6.5, 2.0)) * smoothstep(14.0, 18.0, xz.y);
    float inlayMask = clamp(ring1 + ring2 + ring3 + causeway, 0.0, 1.0) * upMask;

    // Per-tile subtle obsidian shading + razor-clean mirror polish
    vec3 obsidianBase = s.baseColor * (0.76 + 0.34 * cellRand);
    float tileRough   = clamp(mix(0.04, 0.10, cellRand), 0.04, 0.18);
    float finalRough  = mix(tileRough, 0.42, seamMask);

    // Ultra-subtle architectural tile normal variance (keeps mirror reflections crisp & undistorted!)
    vec3 N = s.shadingNormal;
    if (upMask > 0.5) {
        float tiltX = (cellRand - 0.5) * 0.0025;
        float tiltZ = (fract(cellRand * 17.3) - 0.5) * 0.0025;
        N = lynnSafeNormalize(N + vec3(tiltX, 0.0, tiltZ), s.geomNormal);
    }

    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        obsidianBase, finalRough, mix(0.25, 0.05, seamMask));

    // Glowing HDR seams + sacred floor circuit rings (crisp cyan & warm gold without washing out reflections)
    vec3 seamGlow = mix(vec3(0.06, 0.76, 1.0), vec3(1.0, 0.62, 0.18), waveGold * 0.65)
                  * (0.28 + 1.55 * waveCyan + 0.95 * waveGold) * seamMask;
    vec3 ringGlow = mix(vec3(1.0, 0.70, 0.22), vec3(0.16, 0.88, 1.0), ring2)
                  * (1.15 + 0.95 * waveCyan) * inlayMask;

    payload.radiance = direct + s.emission + seamGlow + ringGlow;
    payload.hitT     = gl_HitTEXT;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Deep glossy obsidian mirror reflection bounce
    if (payload.bounceDepth < pc.maxBounces && seamMask < 0.75) {
        float NdotV = max(dot(N, V), 0.0);
        vec3 F0 = vec3(0.14, 0.17, 0.22); // dark polished volcanic glass
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        float reflStrength = mix(0.52, 0.94, s.reflectivity) * (1.0 - seamMask * 0.85);
        vec3 reflAtten = mix(vec3(0.32, 0.36, 0.42), vec3(0.95), F) * reflStrength;

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.03) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, N);
            payload.attenuation = reflAtten;
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
