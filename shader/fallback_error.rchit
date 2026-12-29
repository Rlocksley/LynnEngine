#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

void main() {
    // High-visibility magenta/black diagnostic checkerboard for unregistered/fallback MeshPipe slots
    vec3 worldPos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    ivec3 cell = ivec3(floor(worldPos * 4.0));
    bool parity = ((cell.x + cell.y + cell.z) & 1) == 0;
    payload.radiance = parity ? vec3(1.0, 0.0, 0.85) : vec3(0.05, 0.05, 0.05);
    payload.hitT     = gl_HitTEXT;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;
}
