#version 460

layout(set = 0, binding = 0) uniform sampler2D uHdrInput;

layout(push_constant) uniform ToneMapPushConstants {
    float exposure;
    uint  applyManualSrgb;
} pc;

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

// Narkowicz 2015 ACES Filmic Tone Mapping Curve
vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

void main() {
    vec3 hdr = texture(uHdrInput, inUv).rgb * max(pc.exposure, 0.001);
    vec3 mapped = acesFilm(hdr);
    if (pc.applyManualSrgb != 0u) {
        mapped = linearToSrgb(mapped);
    }
    outColor = vec4(mapped, 1.0);
}
