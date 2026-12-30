#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    HitSurface s = lynnFetchHitSurface(attribs);
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));

    // Subtle brushed-metal sheen & machined panel grooves (preserves crisp undistorted reflections!)
    float grain = 0.5 + 0.5 * sin(s.uv.x * 220.0 + s.worldPos.y * 24.0);

    vec2 panelUv = abs(fract(s.uv * 4.0) - 0.5);
    float seam = 1.0 - smoothstep(0.465, 0.492, max(panelUv.x, panelUv.y));

    float rough = clamp(s.roughness * (0.86 + 0.24 * grain) + (1.0 - seam) * 0.14, 0.05, 0.65);
    vec3 metalAlbedo = s.baseColor * mix(0.68, 1.03, seam) * (0.95 + 0.08 * grain);

    // Very fine anisotropic polish perturbation (no wavy reflection distortion)
    vec3 refAxis = (abs(s.shadingNormal.y) < 0.95) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = lynnSafeNormalize(cross(refAxis, s.shadingNormal), vec3(1.0, 0.0, 0.0));
    vec3 N = lynnSafeNormalize(s.shadingNormal + T * ((grain - 0.5) * 0.0045), s.geomNormal);

    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, N, V,
        metalAlbedo, rough, max(s.metallic, 0.85));

    // Subtle rim sheen for dramatic silhouette separation against dark sky
    float NdotV = max(dot(N, V), 0.0);
    vec3 rimTint = mix(vec3(0.16, 0.55, 0.85), vec3(1.0, 0.72, 0.35), 0.5 + 0.5 * N.y);
    vec3 rim = rimTint * pow(1.0 - NdotV, 4.0) * 0.14 * metalAlbedo;

    payload.radiance = direct + s.emission + rim;
    payload.hitT     = gl_HitTEXT;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Crisp metallic Fresnel reflection bounce
    if (payload.bounceDepth < pc.maxBounces && rough < 0.48) {
        vec3 F0 = mix(vec3(0.04), metalAlbedo, max(s.metallic, 0.85));
        vec3 F  = lynnFresnelSchlick(NdotV, F0);
        vec3 reflAtten = F * max(s.reflectivity, 1.0 - rough * 0.75) * seam;

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.025) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, N);
            payload.attenuation = reflAtten;
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
