#version 460
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

float hash31(vec3 p) {
    p = fract(p * vec3(443.8975, 397.2973, 491.1871));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

// Smooth trigonometric cosmic nebula band
vec3 evalNebula(vec3 d, float time) {
    vec3 p = d * 2.8 + vec3(0.0, time * 0.012, -time * 0.008);
    float n1 = sin(p.x * 1.7 + cos(p.y * 2.1 + p.z * 1.4));
    float n2 = cos(p.z * 2.4 - sin(p.x * 1.9 + p.y * 1.3));
    float n3 = sin((p.x + p.z) * 3.1 + cos(p.y * 3.7));
    float band = pow(clamp(0.5 + 0.5 * (n1 * 0.5 + n2 * 0.35 + n3 * 0.15), 0.0, 1.0), 3.0);

    // Concentrate galactic veil along a tilted celestial plane
    float planeMask = exp(-abs(dot(d, normalize(vec3(0.35, 0.78, -0.52)))) * 3.4);
    vec3 tealNebula   = vec3(0.06, 0.38, 0.58);
    vec3 violetNebula = vec3(0.34, 0.10, 0.56);
    vec3 col = mix(tealNebula, violetNebula, clamp(0.5 + 0.5 * n2, 0.0, 1.0));
    return col * band * planeMask * 0.65;
}

void main() {
    vec3 dir = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    if (pc.skyTextureId != LYNN_INVALID_INDEX) {
        vec2 cone = unpackHalf2x16(payload.rayConePacked);
        float skyLod = max(float(payload.bounceDepth) * 1.1, clamp(log2(max(cone.y * 512.0, 1.0)), 0.0, 5.0));
        payload.radiance = lynnSampleSkyTexture(dir, skyLod);
        payload.flags    = 0u;
        return;
    }
    float t  = uCamera.time;

    // Deep high-contrast cosmic obsidian-indigo twilight gradient
    vec3 abyssColor   = vec3(0.006, 0.009, 0.020);
    vec3 horizonColor = vec3(0.032, 0.072, 0.135);
    vec3 midSkyColor  = vec3(0.012, 0.024, 0.068);
    vec3 zenithColor  = vec3(0.004, 0.006, 0.022);

    vec3 sky;
    if (dir.y < 0.0) {
        sky = mix(horizonColor * 0.58, abyssColor, clamp(pow(-dir.y, 0.55) * 1.7, 0.0, 1.0));
    } else {
        vec3 lower = mix(horizonColor, midSkyColor, smoothstep(0.0, 0.25, dir.y));
        sky = mix(lower, zenithColor, smoothstep(0.20, 0.82, dir.y));
    }

    // Subtle luminous horizon mist band along the distant celestial equator
    float horizonGlow = exp(-abs(dir.y) * 11.0);
    sky += vec3(0.06, 0.18, 0.30) * horizonGlow * 0.45;

    // Galactic nebula veil
    sky += evalNebula(dir, t) * 1.25 * smoothstep(-0.12, 0.12, dir.y);

    // Subtle geometric orbital ring arcs etched across the sky dome
    if (dir.y > -0.05) {
        vec3 nA = normalize(vec3(0.28, 0.86, 0.42));
        vec3 nB = normalize(vec3(-0.48, 0.80, -0.36));
        float ringA = exp(-pow(abs(dot(dir, nA)) * 160.0, 2.0));
        float ringB = exp(-pow(abs(dot(dir, nB)) * 195.0, 2.0));
        float fade = smoothstep(-0.02, 0.18, dir.y);
        sky += vec3(0.16, 0.70, 1.00) * ringA * 0.28 * fade;
        sky += vec3(0.95, 0.62, 0.22) * ringB * 0.22 * fade;
    }

    // Crisp procedural starfield in upper hemisphere
    if (dir.y > 0.02) {
        vec3 cell = floor(dir * 280.0);
        float h = hash31(cell);
        if (h > 0.9915) {
            vec3 local = fract(dir * 280.0) - 0.5;
            float starDist = length(local);
            float twinkle = 0.72 + 0.28 * sin(t * 2.5 + h * 400.0);
            float star = smoothstep(0.22, 0.02, starDist) * twinkle;
            vec3 starTint = mix(vec3(0.68, 0.85, 1.0), vec3(1.0, 0.88, 0.68), fract(h * 73.1));
            sky += starTint * star * 1.65 * smoothstep(0.02, 0.18, dir.y);
        }
    }

    // Hero Celestial Landmark: Total Astral Eclipse behind the Sanctuary & Spire
    vec3 sunDir = normalize(vec3(-0.24, 0.25, -0.94));
    float cosAng = clamp(dot(dir, sunDir), -1.0, 1.0);
    float ang = acos(cosAng);

    // Local polar coordinates around the eclipse for coronal streamers
    vec3 sRight = normalize(cross(vec3(0.0, 1.0, 0.0), sunDir));
    vec3 sUp    = cross(sunDir, sRight);
    float phi   = atan(dot(dir, sUp), dot(dir, sRight));
    float rays  = 0.72 + 0.28 * sin(phi * 6.0 + t * 0.25) * cos(phi * 10.0 - t * 0.18);

    const float discR = 0.052;
    if (ang < discR) {
        // Pitch-black occulting obsidian moon with fiery amber eclipse rim
        float rim = smoothstep(discR * 0.74, discR, ang);
        sky = mix(vec3(0.003, 0.004, 0.010), vec3(0.24, 0.10, 0.03), rim * rim);
    } else {
        float distOutside = ang - discR;
        // Blazing HDR diamond-ring corona (triggers silky Kawase bloom)
        float tightCorona = exp(-distOutside * 68.0) * (6.2 + 3.0 * rays);
        float midCorona   = exp(-distOutside * 15.0) * (1.05 * rays);
        float wideHalo    = exp(-distOutside * 4.2)  * 0.22;

        // Diamond flare bead on upper-right limb of eclipse
        float diamondAng = abs(phi - 0.72);
        diamondAng = min(diamondAng, 6.2831853 - diamondAng);
        float diamond = exp(-distOutside * 98.0) * exp(-diamondAng * 6.8) * 7.5;

        vec3 coronaColor = vec3(1.0, 0.66, 0.24) * tightCorona
                         + vec3(0.95, 0.40, 0.14) * midCorona
                         + vec3(0.24, 0.48, 0.85) * wideHalo
                         + vec3(1.0, 0.94, 0.82)  * diamond;
        sky += coronaColor;
    }

    payload.radiance = sky;
    payload.flags    = 0u;
}
