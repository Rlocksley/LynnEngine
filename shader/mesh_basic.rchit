#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    HitSurface s = lynnFetchHitSurface(attribs);
    vec3 V = normalize(-gl_WorldRayDirectionEXT);

    vec3 direct = lynnEvalDirectLighting(
        s.worldPos, s.geomNormal, s.shadingNormal, V,
        s.baseColor, s.roughness, s.metallic);

    payload.radiance = direct + s.emission + s.mesh.material.ambient.rgb * s.baseColor;
    payload.hitT     = gl_HitTEXT;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Optional specular/metallic reflection bounce for smooth/reflective materials
    float reflStrength = max(s.reflectivity, s.metallic * (1.0 - s.roughness));
    if (payload.bounceDepth < pc.maxBounces && reflStrength > 0.08 && s.roughness < 0.45) {
        vec3 F0 = mix(vec3(0.04), s.baseColor, s.metallic);
        vec3 F  = lynnFresnelSchlick(max(dot(s.shadingNormal, V), 0.0), F0);
        vec3 reflAtten = mix(F, F * s.baseColor, s.metallic) * max(s.reflectivity, 1.0 - s.roughness);

        if (max(reflAtten.r, max(reflAtten.g, reflAtten.b)) > 0.02) {
            payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
            payload.nextDir     = reflect(gl_WorldRayDirectionEXT, s.shadingNormal);
            payload.attenuation = reflAtten;
            payload.flags      |= LYNN_PAYLOAD_CONTINUE;
        }
    }
}
