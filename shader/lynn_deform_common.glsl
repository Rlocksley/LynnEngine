#ifndef LYNN_DEFORM_COMMON_GLSL
#define LYNN_DEFORM_COMMON_GLSL

#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const uint LYNN_INVALID_INDEX       = 0xFFFFFFFFu;
const uint DEFORM_FLAG_ACTIVE       = 1u << 0;
const uint DEFORM_FLAG_RECOMPUTE_N  = 1u << 1;
const uint DEFORM_FLAG_HAS_AUX      = 1u << 2;
const uint DEFORM_FLAG_HAS_MASK_TEX = 1u << 3;
const uint DEFORM_FLAG_INIT_FRAME   = 1u << 4;

const float LYNN_PI     = 3.14159265359;
const float LYNN_TWO_PI = 6.28318530718;

// 64-byte Vertex::Mesh layout matching C++ Lynn::Vertex::Mesh & shader/lynn_rt_common.glsl
struct Vertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec4 color;
    vec2 texCoord;
};

layout(buffer_reference, scalar) readonly buffer VertexReadRef {
    Vertex vertices[];
};

layout(buffer_reference, scalar) buffer VertexRWRef {
    Vertex vertices[];
};

layout(buffer_reference, scalar) readonly buffer IndexReadRef {
    uint indices[];
};

layout(buffer_reference, scalar) buffer AuxVec4Ref {
    vec4 data[];
};

// 208-byte DeformTargetGpu matching C++ Lynn::Core::DeformTargetGpu
struct DeformTarget {
    uint64_t restVertexAddress;
    uint64_t prevVertexAddress;
    uint64_t outVertexAddress;
    uint64_t indexAddress;
    uint64_t auxAddress;
    uint     vertexCount;
    uint     indexCount;
    uint     subrangeOffset;
    uint     subrangeCount;
    uint     maskTextureId;
    uint     auxElementCount;
    uint     flags;
    uint     simStepIndex;
    vec2     gridDims;
    vec4     params[8];
};

layout(set = 0, binding = 0, scalar) readonly buffer DeformTargetBuffer {
    DeformTarget targets[];
} uDeformTargets;

layout(set = 0, binding = 1, scalar) uniform CameraUbo {
    mat4  view;
    mat4  projection;
    mat4  invView;
    mat4  invProjection;
    vec4  camPos;
    vec4  camForward;
    vec4  camRight;
    vec4  camUp;
    vec2  screenSize;
    float deltaTime;
    float time;
    uint  frameIndex;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
} uCamera;

layout(set = 0, binding = 2) uniform sampler2D uTextures[];

layout(set = 0, binding = 3, scalar) buffer NormalAccumBuffer {
    int accum[]; // 3 ints per vertex: fixed-point scaled by 65536.0
} uNormalAccum;

layout(push_constant) uniform DeformPushConstants {
    uint  targetId;
    uint  passIndex;
    uint  dispatchOffset;
    uint  dispatchCount;
    float time;
    float deltaTime;
    uint  frameIndex;
    uint  flags;
} pc;

vec3 lynnDeformSafeNormalize(vec3 v, vec3 fallback) {
    float len2 = dot(v, v);
    if (!(len2 > 1e-12) || isinf(len2)) return fallback;
    return v * inversesqrt(len2);
}

// Resolves vertex index inside the active dispatch subrange [dispatchOffset, dispatchOffset + dispatchCount)
bool lynnDeformVertexIndex(out uint vIdx, out uint localIdx) {
    localIdx = gl_GlobalInvocationID.x;
    if (localIdx >= pc.dispatchCount) {
        vIdx = 0u;
        return false;
    }
    vIdx = pc.dispatchOffset + localIdx;
    return true;
}

Vertex lynnReadRestVertex(DeformTarget t, uint vIdx) {
    return VertexReadRef(t.restVertexAddress).vertices[vIdx];
}

Vertex lynnReadPrevVertex(DeformTarget t, uint vIdx) {
    return VertexReadRef(t.prevVertexAddress).vertices[vIdx];
}

Vertex lynnReadOutVertex(DeformTarget t, uint vIdx) {
    return VertexRWRef(t.outVertexAddress).vertices[vIdx];
}

void lynnWriteOutVertex(DeformTarget t, uint vIdx, Vertex v) {
    VertexRWRef(t.outVertexAddress).vertices[vIdx] = v;
}

vec4 lynnSampleDeformMask(DeformTarget t, vec2 uv, vec4 fallback) {
    if (t.maskTextureId == LYNN_INVALID_INDEX) return fallback;
    return textureLod(uTextures[nonuniformEXT(t.maskTextureId)], uv, 0.0);
}

#endif // LYNN_DEFORM_COMMON_GLSL
