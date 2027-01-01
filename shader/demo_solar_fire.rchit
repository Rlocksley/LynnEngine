#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

float fireHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float fireNoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = fireHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = fireHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = fireHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = fireHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = fireHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = fireHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = fireHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = fireHash31(i + vec3(1.0, 1.0, 1.0));

    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

float fireFbm3(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 3; ++i) {
        v += a * fireNoise3(p);
        p = p * 2.07 + vec3(13.1, -7.4, 5.2);
        a *= 0.48;
    }
    return v;
}

// Physically-inspired blackbody fire ramp (charred obsidian -> deep ruby -> molten orange -> blazing gold -> HDR core)
vec3 blackbodyFire(float heat) {
    heat = clamp(heat, 0.0, 1.0);
    vec3 c0 = vec3(0.03, 0.006, 0.004);
    vec3 c1 = vec3(0.85, 0.05, 0.008);
    vec3 c2 = vec3(2.15, 0.38, 0.025);
    vec3 c3 = vec3(3.40, 1.45, 0.18);
    vec3 c4 = vec3(4.50, 3.25, 1.45);
    if (heat < 0.28) return mix(c0, c1, heat / 0.28);
    if (heat < 0.58) return mix(c1, c2, (heat - 0.28) / 0.30);
    if (heat < 0.84) return mix(c2, c3, (heat - 0.58) / 0.26);
    return mix(c3, c4, (heat - 0.84) / 0.16);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    vec3 N = s.shadingNormal;
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    // Object-anchored rising plasma coordinates so flames lick upward cleanly as characters stride!
    vec3 objPos = vec3(gl_WorldToObjectEXT * vec4(s.worldPos, 1.0));
    float t = uCamera.time;

    vec3 flowP = objPos * 2.6 + vec3(0.0, -t * 1.95, 0.0);
    vec3 warp = vec3(
        fireFbm3(flowP + vec3(1.7, 9.2, 3.4)),
        fireFbm3(flowP + vec3(8.3, 2.8, 6.1)),
        fireFbm3(flowP + vec3(4.2, 5.5, 9.7))
    );
    float flame = fireFbm3(flowP + (warp - 0.5) * 2.35);
    float cracks = 1.0 - abs(fireFbm3(objPos * 4.2 + vec3(0.0, -t * 0.75, 0.0)) * 2.0 - 1.0);
    cracks = pow(clamp(cracks, 0.0, 1.0), 4.5);

    // Dual mode via material metallic:
    //   metallic >= 0.45 -> Molten Obsidian Armor (charred specular metal crust split by blazing lava rivers!)
    //   metallic <  0.45 -> Living Solar Inferno Robe (intense licking flame tongues over dark ember folds!)
    bool isMagmaArmor = (s.metallic >= 0.45);

    float rimFlame = pow(1.0 - NdotV, 2.5) * (0.55 + 0.65 * flame);
    float heatMask;
    if (isMagmaArmor) {
        heatMask = clamp(cracks * 1.05 + smoothstep(0.60, 0.90, flame) * 0.48 + rimFlame * 0.48, 0.0, 1.0);
    } else {
        float tongue = smoothstep(0.32, 0.88, flame + cracks * 0.28);
        heatMask = clamp(tongue * 0.82 + rimFlame * 0.62, 0.0, 1.0);
    }

    vec3 fireColor = blackbodyFire(heatMask);
    // Optional color tinting from material baseColor (allows crimson-inferno vs gold-solar variation)
    vec3 tint = (max(s.baseColor.r, max(s.baseColor.g, s.baseColor.b)) > 0.05)
        ? mix(vec3(1.0), s.baseColor * 1.15, 0.25)
        : vec3(1.0);
    vec3 hdrFire = fireColor * tint * (isMagmaArmor ? 0.90 : 0.92);

    // Dark volcanic obsidian / scorched metal base between molten rivers
    vec3 crustColor = isMagmaArmor ? vec3(0.045, 0.038, 0.036) : vec3(0.09, 0.02, 0.01);
    float crustRough = isMagmaArmor ? 0.16 : 0.38;
    float crustMetal = isMagmaArmor ? 0.90 : 0.35;
    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        crustColor, crustRough, crustMetal);

    float crustWeight = 1.0 - smoothstep(0.30, 0.72, heatMask);
    payload.radiance = direct * crustWeight + hdrFire * smoothstep(0.18, 0.95, heatMask) + s.emission;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Specular reflection on cooled obsidian armor islands so flames & architecture glint off the dark steel!
    if (isMagmaArmor && crustWeight > 0.20 && payload.bounceDepth < pc.maxBounces) {
        vec3 F = lynnFresnelSchlick(NdotV, vec3(0.12, 0.09, 0.08));
        vec3 atten = F * crustWeight * 0.72;
        if (max(atten.r, max(atten.g, atten.b)) > 0.04) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, N);
            payload.attenuation = clamp(atten, vec3(0.0), vec3(0.85));
            lynnPropagateRayCone(payload, s, 0.06);
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
