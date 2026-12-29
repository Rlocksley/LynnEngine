#version 460
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;

void main() {
    // Unoccluded shadow ray
    payload.radiance = vec3(1.0);
    payload.hitT     = -1.0;
    payload.flags    = 0u;
}
