#ifndef LYNN_RT_COMMON_GLSL
#define LYNN_RT_COMMON_GLSL

#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_NV_cluster_acceleration_structure : require
#extension GL_EXT_ray_tracing_position_fetch : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// ---- Constants matching C++ Lynn::Constant.hpp ----
const uint LYNN_INVALID_INDEX       = 0xFFFFFFFFu;
const uint LYNN_RAY_TYPE_RADIANCE   = 0u;
const uint LYNN_RAY_TYPE_SHADOW     = 1u;
const uint LYNN_NUM_RAY_TYPES       = 2u;

const uint LYNN_PAYLOAD_CONTINUE    = 1u << 0;
const uint LYNN_PAYLOAD_DID_HIT     = 1u << 1;

const uint LYNN_MESH_CAST_SHADOWS   = 1u << 0;
const uint LYNN_MESH_STATIC         = 1u << 1;
const uint LYNN_MESH_ALPHA_TESTED   = 1u << 2;
const uint LYNN_MESH_TWO_SIDED      = 1u << 3;
const uint LYNN_MESH_IS_SKELETON    = 1u << 4;
const uint LYNN_MESH_DEFORMABLE     = 1u << 5;

// Semantic 8-bit TLAS visibility mask bits (matches C++ Lynn::Core::MASK_*)
const uint LYNN_VIS_PRIMARY         = 0x01u;
const uint LYNN_VIS_REFLECTION      = 0x02u;
const uint LYNN_VIS_SHADOW          = 0x04u;

const float LYNN_PI                 = 3.14159265359;
const float LYNN_TWO_PI             = 6.28318530718;

// ---- Standardized 64-byte RayPayload ABI (matches C++ RayPayloadAbi, zero growth!) ----
struct RayPayload {
    vec3  radiance;      // offset 0
    uint  rayConePacked; // offset 12: packHalf2x16(vec2(coneWidth, coneSpread))
    vec3  nextOrigin;    // offset 16
    uint  flags;         // offset 28
    vec3  nextDir;       // offset 32
    uint  rngState;      // offset 44
    vec3  attenuation;   // offset 48
    uint  bounceDepth;   // offset 60 -> total 64 B
};

// ---- GPU Structs matching C++ static_assert layouts (scalar) ----
struct Vertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec4 color;
    vec2 texCoord;
}; // 64 B

layout(buffer_reference, scalar) readonly buffer VertexBufferRef {
    Vertex vertices[];
};

layout(buffer_reference, scalar) readonly buffer MicroIndexBufferRef {
    uint8_t indices[];
};

struct DynamicClusterHeader {
    uint64_t vertexAddress; // offset  0 (8 B)
    uint64_t indexAddress;  // offset  8 (8 B)
    uint     lodLevel;      // offset 16 (4 B)
    uint     packedMeta;    // offset 20 (4 B): bits[0..3]=updateStride, bits[4..31]=dagClusterId
}; // 24 B

layout(buffer_reference, scalar) readonly buffer DynamicClusterHeaderRef {
    DynamicClusterHeader headers[];
};

struct ClusterDagNode {
    vec4     ownGroupSphere;       // offset  0
    vec4     parentGroupSphere;    // offset 16
    float    ownGroupError;        // offset 32
    float    parentGroupError;     // offset 36
    uint64_t vertexAddress;        // offset 40
    uint64_t indexAddress;         // offset 48
    uint64_t sourceVertMapAddress; // offset 56
    uint     vertexCount;          // offset 64
    uint     triangleCount;        // offset 68
    uint     lodLevel;             // offset 72
    uint     flags;                // offset 76
}; // 80 B (matches C++ Lynn::Core::ClusterDagNodeGpu)

struct GeometryInfo {
    vec4     boundingSphere;      // offset  0: xyz=local center, w=local radius
    uint     clusterOffset;       // offset 16
    uint     clusterCount;        // offset 20
    uint     leafClusterCount;    // offset 24
    uint     maxDagLevel;         // offset 28
    uint64_t sourceVertexAddress; // offset 32
    uint64_t sourceIndexAddress;  // offset 40
    uint     sourceVertexCount;   // offset 48
    uint     sourceIndexCount;    // offset 52
    uint     flags;               // offset 56
    float    cullScreenRadius;    // offset 60
}; // 64 B (matches C++ Lynn::Core::GeometryInfo)

struct Transform {
    mat4 model;
    mat4 normal;
    vec4 scale;
    vec4 rotation;
    vec4 position;
}; // 176 B (matches C++ Lynn::Core::Transform)

// 144-byte 8-slot AAA PBR + RT Material (matches C++ Lynn::Core::Material)
struct Material {
    uvec4 texIds0;          // offset   0: x=Albedo, y=Normal, z=ORM, w=Specular
    uvec4 texIds1;          // offset  16: x=Anisotropy, y=SurfaceParams, z=Emission, w=Detail
    vec4  albedo;           // offset  32: rgb=tint, a=opacity
    vec4  ambient;          // offset  48: rgb=ambient, a=aoStrength
    vec4  emission;         // offset  64: rgb=emissionTint, a=emissionIntensity
    vec4  specularColor;    // offset  80: rgb=F0 tint, a=specularLevel (0.5 = 4% dielectric)
    vec4  pbrParams;        // offset  96: x=roughness, y=metallic, z=ior, w=reflectivity
    vec4  coatAnisoSubsurf; // offset 112: x=clearcoat, y=clearcoatRoughness, z=anisotropy, w=subsurface
    vec4  uvDetailParams;   // offset 128: xy=uvScale, z=detailUvScale, w=normalStrength
}; // 144 B

struct Mesh {
    Material material;
    uint     transformId;      // offset 144
    uint     pipeId;           // offset 148
    uint     geometryInfoId;   // offset 152
    uint     valid;            // offset 156
    uint     localTransformId; // offset 160
    uint     flags;            // offset 164
    uint     visibilityMask;   // offset 168
    uint     lodClampAndFlags; // offset 172
    float    lodBias;          // offset 176
    float    cullScreenRadius; // offset 180
    float    shadowCullScale;  // offset 184
    uint     skeletonSlot;     // offset 188
    uint     boneNodeIndex;    // offset 192
    uint     ptlasPartition;   // offset 196
    uint     _pad0;            // offset 200
    uint     _pad1;            // offset 204
}; // 208 B (matches C++ Lynn::Core::Mesh)

struct Light {
    vec4 colorIntensity; // rgb=color, a=intensity
    vec4 params;         // x=range, y=cosInner, z=cosOuter, w=sourceRadius
    uint type;           // 0=Point, 1=Spot, 2=Directional
    uint transformId;
    uint flags;          // BIT0=castShadows
    uint _pad0;
}; // 48 B

// ---- Unified Global Ray Tracing Descriptor Set (Set 0) ----
layout(set = 0, binding = 0, scalar) uniform ClasRingGlobalsUbo {
    uint64_t dynHeaderAddrs[5];
    uint64_t ptlasAddress;
    uint64_t _pad1;
    uint64_t _pad2;
} uClasGlobals;
#define uTlas accelerationStructureEXT(uClasGlobals.ptlasAddress)

layout(set = 0, binding = 1, rgba16f) uniform image2D uHdrOutput;

layout(set = 0, binding = 2, scalar) uniform CameraUbo {
    mat4  view;
    mat4  projection;
    mat4  invView;
    mat4  invProjection;
    vec4  camPos;      // xyz=pos, w=fovRadians
    vec4  camForward;  // xyz=forward, w=nearClip
    vec4  camRight;    // xyz=right, w=farClip
    vec4  camUp;       // xyz=up, w=aspect
    vec2  screenSize;
    float deltaTime;
    float time;
    uint  frameIndex;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
} uCamera;

layout(set = 0, binding = 3, scalar) readonly buffer TransformBuffer {
    Transform transforms[];
} uTransforms;

layout(set = 0, binding = 4, scalar) readonly buffer MeshBuffer {
    Mesh meshes[];
} uMeshes;

layout(set = 0, binding = 5, scalar) readonly buffer GeometryInfoBuffer {
    GeometryInfo infos[];
} uGeometries;

layout(set = 0, binding = 6, scalar) readonly buffer LightBuffer {
    Light lights[];
} uLights;

layout(set = 0, binding = 7) uniform sampler2D uTextures[];

layout(set = 0, binding = 8, scalar) readonly buffer ClusterDagNodeBuffer {
    ClusterDagNode nodes[];
} uClusterNodes;

layout(push_constant) uniform RtPushConstants {
    uint  frameIndex;
    uint  maxBounces;
    uint  samplesPerPixel;
    uint  lightCount;
    float exposure;
    uint  flags;           // bit0=enableRayCones
    uint  skyTextureId;
    uint  skyParamsPacked; // unpackHalf2x16 -> (rotationRad, intensity)
    float lodTexBias;      // texture mip bias (-RayTracingConfig.lodBias)
    uint  lodDebugMode;    // 0=Off, 1=GeometryLodColor, 2=RayConeMipLevel
    uint  _pad0;
    uint  _pad1;
} pc;

// ---- PCG Hash RNG ----
uint lynnNextRand(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float lynnRand01(inout uint state) {
    return float(lynnNextRand(state)) * (1.0 / 4294967296.0);
}

// ---- Safe vector math ----
vec3 lynnSafeNormalize(vec3 v, vec3 fallback) {
    float len2 = dot(v, v);
    if (!(len2 > 1e-12) || isinf(len2)) return fallback;
    return v * inversesqrt(len2);
}

bool lynnIsValidRay(vec3 o, vec3 d) {
    return !any(isnan(o)) && !any(isinf(o))
        && !any(isnan(d)) && !any(isinf(d))
        && dot(d, d) > 1e-6;
}

// ---- Self-intersection-free ray origin offset (Ray Tracing Gems Ch. 6) ----
vec3 lynnOffsetRayOrigin(vec3 p, vec3 n) {
    const float origin     = 1.0 / 32.0;
    const float floatScale = 1.0 / 65536.0;
    const float intScale   = 256.0;

    ivec3 of_i = ivec3(intScale * n.x, intScale * n.y, intScale * n.z);
    vec3 p_i = vec3(
        intBitsToFloat(floatBitsToInt(p.x) + ((p.x < 0.0) ? -of_i.x : of_i.x)),
        intBitsToFloat(floatBitsToInt(p.y) + ((p.y < 0.0) ? -of_i.y : of_i.y)),
        intBitsToFloat(floatBitsToInt(p.z) + ((p.z < 0.0) ? -of_i.z : of_i.z)));

    return vec3(
        abs(p.x) < origin ? p.x + floatScale * n.x : p_i.x,
        abs(p.y) < origin ? p.y + floatScale * n.y : p_i.y,
        abs(p.z) < origin ? p.z + floatScale * n.z : p_i.z);
}

// ---- Bindless Texture, 16x Anisotropic Ray-Cone Grad & HDR Equirectangular Sky Helpers ----
vec4 lynnSampleTextureLod(uint texId, vec2 uv, float lod, vec4 fallbackColor) {
    if (texId == LYNN_INVALID_INDEX) return fallbackColor;
    return textureLod(uTextures[nonuniformEXT(texId)], uv, lod);
}

vec4 lynnSampleTextureGrad(uint texId, vec2 uv, vec2 ddx, vec2 ddy, float fallbackLod, bool useGrad, vec4 fallbackColor) {
    if (texId == LYNN_INVALID_INDEX) return fallbackColor;
    if (useGrad) {
        return textureGrad(uTextures[nonuniformEXT(texId)], uv, ddx, ddy);
    }
    return textureLod(uTextures[nonuniformEXT(texId)], uv, fallbackLod);
}

vec4 lynnSampleTexture(uint texId, vec2 uv, vec4 fallbackColor) {
    return lynnSampleTextureLod(texId, uv, 0.0, fallbackColor);
}

// Resolves ANY CLAS cluster hit (static Cluster-DAG, deformed DeformPackage, or skinned SkeletonMesh)
// in O(1) via gl_ClusterIDNV / rayQueryGetIntersectionClusterIdNV + 8-bit micro-indices!
void lynnResolveClusterBuffers(
    uint rawClusterId,
    out uint64_t outVertexAddr,
    out uint64_t outIndexAddr,
    out uint outLodLevel,
    out uint outStableClusterId,
    out uint outUpdateStride) {
    if ((rawClusterId & 0x80000000u) == 0u) {
        ClusterDagNode cn  = uClusterNodes.nodes[rawClusterId];
        outVertexAddr      = cn.vertexAddress;
        outIndexAddr       = cn.indexAddress;
        outLodLevel        = cn.lodLevel;
        outStableClusterId = rawClusterId;
        outUpdateStride    = 0u;
    } else {
        uint ringIdx = (rawClusterId >> 28u) & 7u;
        uint dynSlot = rawClusterId & 0x0FFFFFFFu;
        DynamicClusterHeaderRef href = DynamicClusterHeaderRef(uClasGlobals.dynHeaderAddrs[ringIdx]);
        DynamicClusterHeader dh = href.headers[dynSlot];
        outVertexAddr      = dh.vertexAddress;
        outIndexAddr       = dh.indexAddress;
        outLodLevel        = dh.lodLevel;
        outUpdateStride    = dh.packedMeta & 0xFu;
        outStableClusterId = dh.packedMeta >> 4u;
    }
}

void lynnFetchClusterTriangle(
    uint rawClusterId, uint primId,
    out Vertex v0, out Vertex v1, out Vertex v2,
    out uint outLodLevel, out uint outStableClusterId, out uint outUpdateStride) {
    uint64_t vAddr, iAddr;
    lynnResolveClusterBuffers(rawClusterId, vAddr, iAddr, outLodLevel, outStableClusterId, outUpdateStride);
    VertexBufferRef     vBuf = VertexBufferRef(vAddr);
    MicroIndexBufferRef iBuf = MicroIndexBufferRef(iAddr);
    uint i0 = uint(iBuf.indices[primId * 3u + 0u]);
    uint i1 = uint(iBuf.indices[primId * 3u + 1u]);
    uint i2 = uint(iBuf.indices[primId * 3u + 2u]);
    v0 = vBuf.vertices[i0];
    v1 = vBuf.vertices[i1];
    v2 = vBuf.vertices[i2];
}

// Reoriented Normal Mapping (RNM) in tangent space
vec3 lynnBlendNormalsRNM(vec3 baseN, vec3 detailN) {
    vec3 t = baseN + vec3(0.0, 0.0, 1.0);
    vec3 u = detailN * vec3(-1.0, -1.0, 1.0);
    vec3 r = t * (dot(t, u) / max(t.z, 1e-4)) - u;
    return lynnSafeNormalize(vec3(r.xy, max(r.z, 0.05)), baseN);
}

vec3 lynnSampleSkyTexture(vec3 worldDir, float lod) {
    vec3 d = lynnSafeNormalize(worldDir, vec3(0.0, 1.0, 0.0));
    vec2 skyParams = unpackHalf2x16(pc.skyParamsPacked);
    float rot = skyParams.x;
    float intensity = max(skyParams.y, 0.01);

    float theta = atan(d.z, d.x) + rot;
    float u = fract(theta / LYNN_TWO_PI + 0.5);
    float v = clamp(acos(clamp(d.y, -1.0, 1.0)) / LYNN_PI, 0.001, 0.999);
    vec3 col = textureLod(uTextures[nonuniformEXT(pc.skyTextureId)], vec2(u, v), lod).rgb;
    return max(col, vec3(0.0)) * intensity;
}

vec3 lynnSampleSkyTexture(vec3 worldDir) {
    return lynnSampleSkyTexture(worldDir, 0.0);
}

// ---- Inline Shadow Ray Query (handles both opaque and alpha-tested meshes cleanly, using active LOD!) ----
float lynnTraceShadowVisibility(vec3 origin, vec3 dir, float maxDist) {
    if (!lynnIsValidRay(origin, dir) || !(maxDist > 0.001) || isinf(maxDist)) return 1.0;
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        uTlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
        LYNN_VIS_SHADOW,
        origin,
        0.0005,
        dir,
        maxDist);

    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint meshId = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false));
            uint mFlags = uMeshes.meshes[meshId].flags;
            if ((mFlags & LYNN_MESH_CAST_SHADOWS) == 0u) {
                continue;
            }
            if ((mFlags & LYNN_MESH_ALPHA_TESTED) != 0u) {
                uint rawCid = uint(rayQueryGetIntersectionClusterIdNV(rq, false));
                uint prim   = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
                Vertex v0, v1, v2;
                uint _lod, _scid, _ustride;
                lynnFetchClusterTriangle(rawCid, prim, v0, v1, v2, _lod, _scid, _ustride);
                vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                vec3 bary = vec3(1.0 - b.x - b.y, b.x, b.y);
                vec2 uvScale = uMeshes.meshes[meshId].material.uvDetailParams.xy;
                vec2 uv = (v0.texCoord * bary.x
                         + v1.texCoord * bary.y
                         + v2.texCoord * bary.z) * uvScale;
                uint albedoTex = uMeshes.meshes[meshId].material.texIds0.x;
                float alpha = uMeshes.meshes[meshId].material.albedo.a
                            * lynnSampleTextureLod(albedoTex, uv, 0.5, vec4(1.0)).a;
                if (alpha < 0.5) {
                    continue;
                }
            }
            rayQueryConfirmIntersectionEXT(rq);
        }
    }

    return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}

// ---- Compact AAA Hit Surface Extraction (no embedded 192B Mesh -> zero Turing register spill!) ----
struct HitSurface {
    vec3     worldPos;
    vec3     geomNormal;
    vec3     shadingNormal;
    vec3     worldTangent;
    vec3     worldBitangent;
    vec2     uv;
    vec3     baseColor;
    float    alpha;
    float    roughness;
    float    metallic;
    float    ao;
    float    cavity;
    float    ior;
    float    reflectivity;
    vec3     specularColor;
    float    specularLevel;
    float    anisotropy;
    float    clearcoat;
    float    clearcoatRoughness;
    float    subsurface;
    float    height;
    vec3     emission;
    vec3     ambient;
    uint     rayConeHitPacked; // packHalf2x16(vec2(hitConeWidth, coneSpread)) -> 1 live register!
    float    computedMipLod;
    uint     lodLevel;
    uint     stableClusterId;
    uint     updateStride;     // 0=static/deform, 1/2/4=skinned skeleton stride, 15=rigid bone attach
    bool     frontFace;
};

#if defined(LYNN_STAGE_CLOSEST_HIT)
HitSurface lynnFetchHitSurface(vec2 attribs, uint bounceDepth, uint rayConePacked) {
    HitSurface s;
    uint meshId = uint(gl_InstanceCustomIndexEXT);
    Material mat = uMeshes.meshes[meshId].material;
    uint mFlags  = uMeshes.meshes[meshId].flags;
    uint boneIdx = uMeshes.meshes[meshId].boneNodeIndex;

    uint rawCid = uint(gl_ClusterIDNV);
    uint prim   = uint(gl_PrimitiveID);
    Vertex v0, v1, v2;
    lynnFetchClusterTriangle(rawCid, prim, v0, v1, v2, s.lodLevel, s.stableClusterId, s.updateStride);
    if ((mFlags & LYNN_MESH_IS_SKELETON) != 0u && boneIdx != LYNN_INVALID_INDEX) {
        s.updateStride = 15u; // Rigid bone-attached prop (zero skinning!)
    }

    vec3 bary = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

    // Hardware RT-core Position Fetch (VK_KHR_ray_tracing_position_fetch) — zero vertex position bandwidth!
    vec3 p0 = gl_HitTriangleVertexPositionsEXT[0];
    vec3 p1 = gl_HitTriangleVertexPositionsEXT[1];
    vec3 p2 = gl_HitTriangleVertexPositionsEXT[2];

    vec3 localPos    = p0 * bary.x + p1 * bary.y + p2 * bary.z;
    vec3 localNorm   = lynnSafeNormalize(v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z, vec3(0.0, 1.0, 0.0));
    vec3 localTan    = lynnSafeNormalize(v0.tangent.xyz * bary.x + v1.tangent.xyz * bary.y + v2.tangent.xyz * bary.z, vec3(1.0, 0.0, 0.0));
    float tanSign    = (v0.tangent.w < 0.0) ? -1.0 : 1.0;

    vec2 rawUv       = v0.texCoord * bary.x + v1.texCoord * bary.y + v2.texCoord * bary.z;
    s.uv             = rawUv * mat.uvDetailParams.xy;
    vec4 vertexColor = v0.color * bary.x + v1.color * bary.y + v2.color * bary.z;
    s.worldPos       = vec3(gl_ObjectToWorldEXT * vec4(localPos, 1.0));
    s.ambient        = mat.ambient.rgb;

    // Geometric triangle normal & world-space triangle area for Ray-Cone Texture LOD (Ray Tracing Gems Ch. 20)
    vec3 e1 = p1 - p0;
    vec3 e2 = p2 - p0;
    vec3 localGeoN = lynnSafeNormalize(cross(e1, e2), localNorm);

    mat3 objToWorld3 = mat3(gl_ObjectToWorldEXT);
    mat3 normalMat   = transpose(mat3(gl_WorldToObjectEXT));
    vec3 Ngeo = lynnSafeNormalize(normalMat * localGeoN, vec3(0.0, 1.0, 0.0));
    vec3 N    = lynnSafeNormalize(normalMat * localNorm, Ngeo);
    vec3 T    = lynnSafeNormalize(objToWorld3 * localTan, vec3(1.0, 0.0, 0.0));
    T = lynnSafeNormalize(T - N * dot(N, T),
        (abs(N.y) < 0.99) ? normalize(cross(vec3(0.0, 1.0, 0.0), N)) : normalize(cross(vec3(1.0, 0.0, 0.0), N)));
    vec3 B    = cross(N, T) * tanSign;

    // Track front/back face for optical refraction before flipping normals toward incoming ray
    s.frontFace = (dot(Ngeo, gl_WorldRayDirectionEXT) < 0.0);
    if (!s.frontFace) {
        Ngeo = -Ngeo;
        N    = -N;
    }
    s.geomNormal = Ngeo;

    // True 16x Anisotropic Ray-Cone UV Gradients (Ray Tracing Gems II Ch. 7 — ZERO textureSize waterfalls!)
    vec2  coneIn       = unpackHalf2x16(rayConePacked);
    float hitConeW     = min(max(coneIn.x + coneIn.y * gl_HitTEXT, 1e-5), 65000.0);
    s.rayConeHitPacked = packHalf2x16(vec2(hitConeW, coneIn.y));

    bool  useRayCones  = ((pc.flags & 1u) != 0u) && (coneIn.y > 1e-7);
    vec2  dUVdx        = vec2(0.0);
    vec2  dUVdy        = vec2(0.0);
    float sampleLod    = clamp(float(bounceDepth) * 1.65 + clamp(log2(max(gl_HitTEXT * 0.075, 1.0)), 0.0, 4.0) + pc.lodTexBias, 0.0, 10.0);

    if (useRayCones) {
        vec3  we1     = objToWorld3 * e1;
        vec3  we2     = objToWorld3 * e2;
        vec3  triNraw = cross(we1, we2);
        float area2Sq = dot(triNraw, triNraw);
        if (area2Sq > 1e-12) {
            float invArea2 = 1.0 / area2Sq;
            vec3  g1       = cross(we2, triNraw) * invArea2;
            vec3  g2       = cross(triNraw, we1) * invArea2;

            vec3  D        = gl_WorldRayDirectionEXT;
            vec3  tMajor   = D - s.geomNormal * dot(D, s.geomNormal);
            float tLen2    = dot(tMajor, tMajor);
            tMajor = (tLen2 > 1e-6) ? (tMajor * inversesqrt(tLen2)) : T;
            vec3  tMinor   = lynnSafeNormalize(cross(s.geomNormal, tMajor), B);

            // Standard AAA -0.75 Nyquist sharpness bias + user lodTexBias; project ray-cone ellipse onto triangle plane
            float coneSpan = hitConeW * exp2(pc.lodTexBias - 0.75);
            float cosHit   = max(abs(dot(s.geomNormal, D)), 0.08);
            vec3  aMinor   = tMinor * coneSpan;
            vec3  aMajor   = tMajor * min(coneSpan / cosHit, coneSpan * 12.0);

            vec2 duv1 = (v1.texCoord - v0.texCoord) * mat.uvDetailParams.xy;
            vec2 duv2 = (v2.texCoord - v0.texCoord) * mat.uvDetailParams.xy;

            dUVdx = dot(aMinor, g1) * duv1 + dot(aMinor, g2) * duv2;
            dUVdy = dot(aMajor, g1) * duv1 + dot(aMajor, g2) * duv2;

            // Exact Vulkan 1.3 16x anisotropic effective mip estimate (for Shading LOD & Ray-Cone Mip Heatmap)
            float lenX   = length(dUVdx);
            float lenY   = length(dUVdy);
            float effLen = max(min(lenX, lenY), max(lenX, lenY) * (1.0 / 16.0));
            sampleLod    = clamp(log2(max(effLen * 512.0, 1.0)), 0.0, 10.0);
        } else {
            sampleLod = 0.0;
        }
    }
    s.computedMipLod = sampleLod;

    // Fast short-circuit for live debug heatmaps (skips all 8 texture fetches when inspecting LODs!)
    if (pc.lodDebugMode != 0u) {
        s.shadingNormal = N;
        s.worldTangent = T;
        s.worldBitangent = B;
        s.baseColor = vec3(1.0);
        s.alpha = 1.0;
        s.roughness = 0.5;
        s.metallic = 0.0;
        s.ao = 1.0;
        s.cavity = 1.0;
        s.ior = 1.5;
        s.reflectivity = 0.0;
        s.specularColor = vec3(1.0);
        s.specularLevel = 0.5;
        s.anisotropy = 0.0;
        s.clearcoat = 0.0;
        s.clearcoatRoughness = 0.1;
        s.subsurface = 0.0;
        s.height = 0.5;
        s.emission = vec3(0.0);
        return s;
    }

    bool fullDetail    = (bounceDepth == 0u);
    bool secondaryMaps = (bounceDepth <= 1u);
    // Use 16x hardware anisotropic textureGrad on primary visible surfaces, fast Ray-Cone textureLod on bounces!
    bool useAnisoGrad  = useRayCones && fullDetail;

    // Slot 1: Tangent-space Normal map (sharpened gradients prevent box-filtered mips from flattening micro-facet glints!)
    vec3 tsNormal = vec3(0.0, 0.0, 1.0);
    bool perturbedNormal = false;
    float normalStr = max(mat.uvDetailParams.w, 0.0);
    if (secondaryMaps && mat.texIds0.y != LYNN_INVALID_INDEX && normalStr > 0.001 && (fullDetail || !useRayCones || sampleLod < 5.5)) {
        float normLod = max(sampleLod - 1.35, 0.0);
        vec3 mapN = lynnSampleTextureGrad(mat.texIds0.y, s.uv, dUVdx * 0.40, dUVdy * 0.40, normLod, useAnisoGrad, vec4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        tsNormal = lynnSafeNormalize(vec3(mapN.xy * normalStr, max(mapN.z, 0.05)), vec3(0.0, 0.0, 1.0));
        perturbedNormal = true;
    }

    // Slot 7: High-frequency Detail micro-facet Normal & Roughness sparkle (unscaled by detScale so specular glints stay vivid!)
    float detailRoughDelta = 0.0;
    if (fullDetail && mat.texIds1.w != LYNN_INVALID_INDEX && (!useRayCones || sampleLod < 5.2)) {
        float detScale = max(mat.uvDetailParams.z, 0.25);
        vec2 detUv = s.uv * detScale;
        float detFade = useRayCones ? (1.0 - smoothstep(3.4, 5.2, sampleLod)) : 1.0;
        float detLod = max(sampleLod - 1.5, 0.0);
        vec4 detTex = lynnSampleTextureGrad(mat.texIds1.w, detUv, dUVdx * 0.35, dUVdy * 0.35, detLod, useAnisoGrad, vec4(0.5, 0.5, 0.0, 0.5));
        float detMask = detTex.b * detFade;
        if (detMask > 0.005) {
            vec2 dxy = (detTex.rg * 2.0 - 1.0) * detMask;
            float dz = sqrt(max(1.0 - dot(dxy, dxy), 0.02));
            tsNormal = lynnBlendNormalsRNM(tsNormal, vec3(dxy, dz));
            detailRoughDelta = (detTex.a - 0.5) * 0.45 * detMask;
            perturbedNormal = true;
        }
    }

    if (perturbedNormal) {
        N = lynnSafeNormalize(T * tsNormal.x + B * tsNormal.y + N * tsNormal.z, s.geomNormal);
        if (dot(N, s.geomNormal) < 0.0) {
            N = lynnSafeNormalize(N - s.geomNormal * dot(N, s.geomNormal) + s.geomNormal * 0.05, s.geomNormal);
        }
    }
    s.shadingNormal = N;

    // Re-orthogonalize tangent basis & apply Slot 4 (Anisotropy / Tangent Flow on primary hits)
    vec3 wT = lynnSafeNormalize(T - N * dot(N, T),
        (abs(N.y) < 0.99) ? normalize(cross(vec3(0.0, 1.0, 0.0), N)) : normalize(cross(vec3(1.0, 0.0, 0.0), N)));
    vec3 wB = lynnSafeNormalize(cross(N, wT) * tanSign, cross(N, wT));

    s.anisotropy = clamp(mat.coatAnisoSubsurf.z, -0.95, 0.95);
    if (fullDetail && mat.texIds1.x != LYNN_INVALID_INDEX && (!useRayCones || sampleLod < 4.5)) {
        vec4 anisoTex = lynnSampleTextureGrad(mat.texIds1.x, s.uv, dUVdx, dUVdy, sampleLod, useAnisoGrad, vec4(1.0, 0.5, 1.0, 1.0));
        vec2 flow = anisoTex.rg * 2.0 - 1.0;
        float fLen = length(flow);
        if (fLen > 0.05) {
            flow /= fLen;
            vec3 rotT = lynnSafeNormalize(wT * flow.x + wB * flow.y, wT);
            wT = rotT;
            wB = lynnSafeNormalize(cross(N, wT), wB);
        }
        float baseAniso = (abs(s.anisotropy) > 0.01) ? s.anisotropy : 0.75;
        s.anisotropy = clamp(baseAniso * anisoTex.b, -0.95, 0.95);
    } else if (!fullDetail) {
        s.anisotropy = 0.0;
    }
    s.worldTangent   = wT;
    s.worldBitangent = wB;

    // Slot 0: Base Color & Alpha (16x hardware anisotropic filtering on primary hits!)
    vec4 albedoTex = lynnSampleTextureGrad(mat.texIds0.x, s.uv, dUVdx, dUVdy, sampleLod, useAnisoGrad, vec4(1.0));
    vec4 combinedAlbedo = mat.albedo * albedoTex * vertexColor;
    s.baseColor = combinedAlbedo.rgb;
    s.alpha     = combinedAlbedo.a;

    // Slot 2: ORM (R=AO, G=Roughness, B=Metallic, A=Cavity)
    float aoSample    = 1.0;
    float roughSample = 1.0;
    float metalSample = 1.0;
    float cavSample   = 1.0;
    if (mat.texIds0.z != LYNN_INVALID_INDEX) {
        vec4 ormTex = lynnSampleTextureGrad(mat.texIds0.z, s.uv, dUVdx * 0.65, dUVdy * 0.65, max(sampleLod - 0.6, 0.0), useAnisoGrad, vec4(1.0));
        aoSample    = ormTex.r;
        roughSample = ormTex.g;
        metalSample = ormTex.b;
        cavSample   = ormTex.a;
    }
    s.ao        = mix(1.0, aoSample, clamp(mat.ambient.a, 0.0, 1.0));
    s.cavity    = cavSample;
    s.roughness = clamp(mat.pbrParams.x * roughSample + detailRoughDelta, 0.04, 1.0);
    s.metallic  = clamp((mat.texIds0.z != LYNN_INVALID_INDEX && mat.pbrParams.y <= 0.001)
                        ? metalSample
                        : mat.pbrParams.y * metalSample, 0.0, 1.0);
    s.ior          = max(1.0, mat.pbrParams.z);
    s.reflectivity = clamp(mat.pbrParams.w, 0.0, 1.0);

    // Slot 3: Specular Color Tint + Dielectric Level (primary hits within Shading LOD range)
    s.specularColor = mat.specularColor.rgb;
    s.specularLevel = clamp(mat.specularColor.a, 0.0, 2.0);
    if (fullDetail && mat.texIds0.w != LYNN_INVALID_INDEX && (!useRayCones || sampleLod < 5.0)) {
        vec4 specTex    = lynnSampleTextureGrad(mat.texIds0.w, s.uv, dUVdx, dUVdy, sampleLod, useAnisoGrad, vec4(1.0));
        s.specularColor *= specTex.rgb;
        s.specularLevel  = clamp(mat.specularColor.a * specTex.a * 2.0, 0.0, 2.0);
    }

    // Slot 5: SurfaceParams (R=Height, G=Clearcoat Weight, B=Clearcoat Roughness, A=Subsurface)
    s.height             = 0.5;
    s.clearcoat          = clamp(mat.coatAnisoSubsurf.x, 0.0, 1.0);
    s.clearcoatRoughness = clamp(mat.coatAnisoSubsurf.y, 0.04, 1.0);
    s.subsurface         = clamp(mat.coatAnisoSubsurf.w, 0.0, 1.0);
    if (secondaryMaps && mat.texIds1.y != LYNN_INVALID_INDEX && (!useRayCones || sampleLod < 5.0)) {
        vec4 surfTex = lynnSampleTextureGrad(mat.texIds1.y, s.uv, dUVdx, dUVdy, sampleLod, useAnisoGrad, vec4(0.5, 1.0, 1.0, 1.0));
        s.height             = surfTex.r;
        s.clearcoat          = clamp((s.clearcoat > 0.001 ? s.clearcoat : 1.0) * surfTex.g, 0.0, 1.0);
        s.clearcoatRoughness = clamp(max(s.clearcoatRoughness, 0.04) * max(surfTex.b, 0.15), 0.04, 1.0);
        s.subsurface         = clamp((s.subsurface > 0.001 ? s.subsurface : 1.0) * surfTex.a, 0.0, 1.0);
    }

    // Slot 6: Emission (sRGB or FP16 HDR)
    if (mat.texIds1.z != LYNN_INVALID_INDEX) {
        vec3 emTex = lynnSampleTextureGrad(mat.texIds1.z, s.uv, dUVdx, dUVdy, sampleLod, useAnisoGrad, vec4(0.0)).rgb;
        vec3 emTint = (max(mat.emission.r, max(mat.emission.g, mat.emission.b)) > 0.001)
            ? mat.emission.rgb : vec3(1.0);
        s.emission = emTint * max(mat.emission.a, 0.0) * emTex;
    } else {
        s.emission = mat.emission.rgb * max(mat.emission.a, 0.0);
    }

    return s;
}

HitSurface lynnFetchHitSurface(vec2 attribs, uint bounceDepth) {
    return lynnFetchHitSurface(attribs, bounceDepth, 0u);
}

HitSurface lynnFetchHitSurface(vec2 attribs) {
    return lynnFetchHitSurface(attribs, 0u, 0u);
}

// Propagates ray cone width & widens spread proportionally to surface roughness for next bounce!
void lynnPropagateRayCone(inout RayPayload payload, HitSurface s, float spreadAdd) {
    vec2 c = unpackHalf2x16(s.rayConeHitPacked);
    payload.rayConePacked = packHalf2x16(vec2(min(c.x, 65000.0), min(c.y + max(spreadAdd, 0.0), 1.5)));
}

vec3 lynnClusterHashColor(uint id) {
    uint h = id * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    float r = 0.25 + 0.75 * float(h & 0xFFu) / 255.0;
    float g = 0.25 + 0.75 * float((h >> 8u) & 0xFFu) / 255.0;
    float b = 0.25 + 0.75 * float((h >> 16u) & 0xFFu) / 255.0;
    return vec3(r, g, b);
}

// Live Visual Debug Heatmap Overlay (returns true to short-circuit shading cleanly on debug views)
bool lynnApplyLodDebug(inout RayPayload payload, HitSurface s) {
    if (pc.lodDebugMode == 0u) return false;
    vec3 V = lynnSafeNormalize(-gl_WorldRayDirectionEXT, vec3(0.0, 1.0, 0.0));
    float shade = 0.28 + 0.72 * max(dot(s.geomNormal, normalize(vec3(0.45, 0.78, 0.42))), 0.0);
    float rim   = 0.15 * pow(1.0 - max(dot(s.geomNormal, V), 0.0), 3.0);

    vec3 dbgColor = vec3(0.5);
    if (pc.lodDebugMode == 1u) {
        // Mode 1: Continuous Cluster-DAG LOD Level Heatmap (Green -> Yellow -> Orange -> Red -> Magenta)
        if (s.lodLevel == 0u)      dbgColor = vec3(0.10, 0.92, 0.30);
        else if (s.lodLevel == 1u) dbgColor = vec3(0.98, 0.88, 0.12);
        else if (s.lodLevel == 2u) dbgColor = vec3(1.00, 0.45, 0.06);
        else if (s.lodLevel == 3u) dbgColor = vec3(0.96, 0.12, 0.16);
        else                       dbgColor = vec3(0.85, 0.15, 0.95);
    } else if (pc.lodDebugMode == 2u) {
        // Mode 2: Individual RTX Mega Geometry Cluster-ID Color (stable per-DAG-cluster meshlet boundaries!)
        dbgColor = lynnClusterHashColor(s.stableClusterId + 1u);
    } else if (pc.lodDebugMode == 3u) {
        // Mode 3: Ray-Cone Mip Level Heatmap: Mip0=Blue -> Mip1.5=Cyan -> Mip3=Green -> Mip4.5=Yellow -> Mip6+=Red
        float t = clamp(s.computedMipLod / 6.0, 0.0, 1.0);
        if (t < 0.25)      dbgColor = mix(vec3(0.08, 0.28, 1.00), vec3(0.05, 0.88, 0.95), t * 4.0);
        else if (t < 0.50) dbgColor = mix(vec3(0.05, 0.88, 0.95), vec3(0.14, 0.92, 0.26), (t - 0.25) * 4.0);
        else if (t < 0.75) dbgColor = mix(vec3(0.14, 0.92, 0.26), vec3(1.00, 0.88, 0.10), (t - 0.50) * 4.0);
        else               dbgColor = mix(vec3(1.00, 0.88, 0.10), vec3(1.00, 0.14, 0.12), (t - 0.75) * 4.0);
    } else {
        // Mode 4: Skeleton Crowd Staggered Update-Rate Heatmap
        // 1f = Emerald Green, 2f = Gold Yellow, 4f = Orange, Rigid Bone-Attached = Cyan, Static/Deform = Neutral Gray
        if (s.updateStride == 1u)       dbgColor = vec3(0.10, 0.94, 0.34);
        else if (s.updateStride == 2u)  dbgColor = vec3(0.98, 0.86, 0.12);
        else if (s.updateStride == 4u)  dbgColor = vec3(1.00, 0.44, 0.06);
        else if (s.updateStride == 15u) dbgColor = vec3(0.08, 0.88, 0.96);
        else                            dbgColor = vec3(0.45, 0.48, 0.52);
    }

    payload.radiance = dbgColor * shade + vec3(rim);
    payload.flags    = LYNN_PAYLOAD_DID_HIT; // Stop bounce recursion so primary heatmap stays razor-clear!
    return true;
}
#endif

// ---- Physically-Based Isotropic + Anisotropic GGX + Clearcoat + Subsurface BRDF ----
float lynnDistributionGGX(vec3 N, vec3 H, float roughness) {
    float a  = roughness * roughness;
    float a2 = a * a;
    float NdotH  = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom  = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(LYNN_PI * denom * denom, 1e-6);
}

float lynnDistributionGGXAniso(vec3 N, vec3 T, vec3 B, vec3 H, float ax, float ay) {
    float TdotH = dot(T, H);
    float BdotH = dot(B, H);
    float NdotH = max(dot(N, H), 0.0);
    float a2    = ax * ay;
    vec3  v     = vec3(ay * TdotH, ax * BdotH, a2 * NdotH);
    float v2    = dot(v, v);
    float w2    = a2 / max(v2, 1e-7);
    return a2 * w2 * w2 * (1.0 / LYNN_PI);
}

float lynnVisibilitySmithGGXAniso(float NdotV, float NdotL, float TdotV, float BdotV,
                                  float TdotL, float BdotL, float ax, float ay) {
    float lambdaV = NdotL * length(vec3(ax * TdotV, ay * BdotV, NdotV));
    float lambdaL = NdotV * length(vec3(ax * TdotL, ay * BdotL, NdotL));
    return 0.5 / max(lambdaV + lambdaL, 1e-5);
}

float lynnGeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float lynnGeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return lynnGeometrySchlickGGX(max(dot(N, V), 0.0), roughness)
         * lynnGeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 lynnFresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Lagarde physically-grounded specular occlusion from micro-AO & roughness
float lynnSpecularOcclusion(float NdotV, float ao, float roughness) {
    return clamp(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

vec3 lynnEvalBrdf(vec3 N, vec3 V, vec3 L, vec3 baseColor, float roughness, float metallic) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) return vec3(0.0);

    vec3 H  = lynnSafeNormalize(V + L, N);
    vec3 F0 = mix(vec3(0.04), baseColor, metallic);

    float D = lynnDistributionGGX(N, H, roughness);
    float G = lynnGeometrySmith(N, V, L, roughness);
    vec3  F = lynnFresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 diffuse = kD * baseColor / LYNN_PI;

    return (diffuse + specular) * NdotL;
}

// Pre-packed compact BRDF evaluation (zero wasted registers live across rayQueryEXT!)
vec3 lynnEvalBrdfCompact(vec3 N, vec3 T, vec3 V, vec3 L, float NdotV,
                         vec3 baseColor, vec3 F0, float roughness, float metallic,
                         float specOcc, float anisotropy, float clearcoat,
                         float clearcoatRoughness, float subsurface) {
    float NdotL = dot(N, L);
    vec3 total = vec3(0.0);

    if (NdotL > 0.0) {
        vec3 H = lynnSafeNormalize(V + L, N);
        float HdotV = max(dot(H, V), 0.0);
        vec3 F = lynnFresnelSchlick(HdotV, F0);

        vec3 baseSpec;
        if (abs(anisotropy) > 0.015) {
            vec3 B = cross(N, T);
            float a = roughness * roughness;
            float ax = max(a * (1.0 + anisotropy), 0.0025);
            float ay = max(a * (1.0 - anisotropy), 0.0025);
            float D = lynnDistributionGGXAniso(N, T, B, H, ax, ay);
            float Vis = lynnVisibilitySmithGGXAniso(
                NdotV, NdotL,
                dot(T, V), dot(B, V),
                dot(T, L), dot(B, L),
                ax, ay);
            baseSpec = D * Vis * F;
        } else {
            float D = lynnDistributionGGX(N, H, roughness);
            float G = lynnGeometrySmith(N, V, L, roughness);
            baseSpec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
        }

        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        vec3 diffuse = kD * baseColor * (1.0 / LYNN_PI);
        vec3 baseLobe = (diffuse + baseSpec * specOcc) * NdotL;

        if (clearcoat > 0.005) {
            float Dc = lynnDistributionGGX(N, H, clearcoatRoughness);
            float Gc = lynnGeometrySmith(N, V, L, clearcoatRoughness);
            float Fc = (0.04 + 0.96 * pow(clamp(1.0 - HdotV, 0.0, 1.0), 5.0)) * clearcoat;
            float coatSpec = (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL, 1e-5);
            baseLobe = baseLobe * (1.0 - Fc) + vec3(coatSpec * NdotL);
        }
        total += baseLobe;
    }

    if (subsurface > 0.01) {
        vec3 backH = lynnSafeNormalize(L + N * 0.35, L);
        float backDot = pow(clamp(dot(V, -backH), 0.0, 1.0), 3.0);
        float wrap = clamp((dot(-N, L) + 0.35) / 1.35, 0.0, 1.0);
        total += baseColor * subsurface * (backDot * 0.65 + wrap * 0.22) * (1.0 - metallic);
    }

    return total;
}

vec3 lynnEvalBrdfPbr(HitSurface s, vec3 V, vec3 L) {
    float NdotV = max(dot(s.shadingNormal, V), 1e-4);
    vec3 dielectricF0 = min(0.08 * s.specularLevel * s.specularColor, vec3(1.0));
    vec3 F0 = mix(dielectricF0, s.baseColor, s.metallic);
    float specOcc = lynnSpecularOcclusion(NdotV, s.ao * s.cavity, s.roughness);
    return lynnEvalBrdfCompact(s.shadingNormal, s.worldTangent, V, L, NdotV,
                               s.baseColor, F0, s.roughness, s.metallic, specOcc,
                               s.anisotropy, s.clearcoat, s.clearcoatRoughness, s.subsurface);
}

vec3 lynnEvalDirectLightingPbr(HitSurface s, vec3 V, uint bounceDepth) {
    // Hoist all view-dependent PBR quantities OUTSIDE the light loop (massive register & transcendental savings!)
    vec3  worldPos  = s.worldPos;
    vec3  geomN     = s.geomNormal;
    vec3  N         = s.shadingNormal;
    vec3  T         = s.worldTangent;
    vec3  baseColor = s.baseColor;
    float roughness = s.roughness;
    float metallic  = s.metallic;
    float ao        = s.ao;
    float NdotV     = max(dot(N, V), 1e-4);

    bool  fullPbr      = (bounceDepth == 0u);
    bool  traceShadows = (bounceDepth <= 1u);

    vec3  dielectricF0 = min(0.08 * s.specularLevel * s.specularColor, vec3(1.0));
    vec3  F0           = mix(dielectricF0, baseColor, metallic);
    float specOcc      = fullPbr ? lynnSpecularOcclusion(NdotV, ao * s.cavity, roughness) : ao;
    float anisotropy   = fullPbr ? s.anisotropy : 0.0;
    float clearcoat    = fullPbr ? s.clearcoat : 0.0;
    float coatRough    = s.clearcoatRoughness;
    float subsurface   = fullPbr ? s.subsurface : 0.0;

    vec3 Lo = vec3(0.0);
    vec3 shadowOrigin = lynnOffsetRayOrigin(worldPos, geomN);

    if (pc.lightCount == 0u) {
        vec3 sunDir = normalize(vec3(0.55, 0.85, 0.45));
        float vis = traceShadows ? lynnTraceShadowVisibility(shadowOrigin, sunDir, 10000.0) : 1.0;
        vec3 brdf = fullPbr
            ? lynnEvalBrdfCompact(N, T, V, sunDir, NdotV, baseColor, F0, roughness, metallic,
                                  specOcc, anisotropy, clearcoat, coatRough, subsurface)
            : lynnEvalBrdf(N, V, sunDir, baseColor, roughness, metallic);
        Lo += brdf * vec3(2.4, 2.32, 2.15) * vis;

        float hemi = 0.5 + 0.5 * N.y;
        vec3 ambient = mix(vec3(0.08, 0.09, 0.11), vec3(0.24, 0.30, 0.40), hemi);
        Lo += baseColor * ambient * ao * (1.0 - 0.5 * metallic);
        return Lo;
    }

    for (uint i = 0u; i < pc.lightCount; ++i) {
        Light light = uLights.lights[i];
        Transform lt = uTransforms.transforms[light.transformId];
        vec3 lightColor = light.colorIntensity.rgb * light.colorIntensity.a;

        vec3 L = vec3(0.0, 1.0, 0.0);
        float maxDist = 10000.0;
        float attenuation = 1.0;

        if (light.type == 2u) {
            L = normalize(mat3(lt.model) * vec3(0.0, 0.0, 1.0));
        } else {
            vec3 lightPos = lt.model[3].xyz;
            vec3 toLight = lightPos - worldPos;
            float dist = length(toLight);
            if (dist < 1e-4 || dist > light.params.x) continue;
            L = toLight / dist;
            maxDist = dist;

            float ratio = dist / max(light.params.x, 1e-3);
            float window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
            attenuation = (window * window) / max(dist * dist, 0.05);

            if (light.type == 1u) {
                vec3 spotForward = normalize(mat3(lt.model) * vec3(0.0, 0.0, -1.0));
                float cosAngle = dot(-L, spotForward);
                float cone = smoothstep(light.params.z, light.params.y, cosAngle);
                attenuation *= cone;
                if (cone <= 0.0) continue;
            }
        }

        if (dot(N, L) <= 0.0 && subsurface <= 0.01) continue;

        float vis = 1.0;
        if (traceShadows && (light.flags & 1u) != 0u && dot(geomN, L) > 0.0) {
            vis = lynnTraceShadowVisibility(shadowOrigin, L, maxDist);
        }
        if (vis > 0.0) {
            vec3 brdf = fullPbr
                ? lynnEvalBrdfCompact(N, T, V, L, NdotV, baseColor, F0, roughness, metallic,
                                      specOcc, anisotropy, clearcoat, coatRough, subsurface)
                : lynnEvalBrdf(N, V, L, baseColor, roughness, metallic);
            Lo += brdf * lightColor * attenuation * vis;
        }
    }

    float hemi = 0.5 + 0.5 * N.y;
    vec3 skyFill = mix(vec3(0.04, 0.045, 0.055), vec3(0.14, 0.18, 0.24), hemi);
    Lo += baseColor * skyFill * ao * (1.0 - 0.5 * metallic);
    return Lo;
}

vec3 lynnEvalDirectLightingPbr(HitSurface s, vec3 V) {
    return lynnEvalDirectLightingPbr(s, V, 0u);
}

// Fast lean isotropic direct lighting helper (minimal register pressure for glass / emissive / legacy shaders)
vec3 lynnEvalDirectLighting(vec3 worldPos, vec3 geomNormal, vec3 N, vec3 V,
                            vec3 baseColor, float roughness, float metallic) {
    vec3 Lo = vec3(0.0);
    vec3 shadowOrigin = lynnOffsetRayOrigin(worldPos, geomNormal);

    if (pc.lightCount == 0u) {
        vec3 sunDir = normalize(vec3(0.55, 0.85, 0.45));
        float vis = lynnTraceShadowVisibility(shadowOrigin, sunDir, 10000.0);
        Lo += lynnEvalBrdf(N, V, sunDir, baseColor, roughness, metallic) * vec3(2.4, 2.32, 2.15) * vis;
        float hemi = 0.5 + 0.5 * N.y;
        Lo += baseColor * mix(vec3(0.08, 0.09, 0.11), vec3(0.24, 0.30, 0.40), hemi) * (1.0 - 0.5 * metallic);
        return Lo;
    }

    for (uint i = 0u; i < pc.lightCount; ++i) {
        Light light = uLights.lights[i];
        Transform lt = uTransforms.transforms[light.transformId];
        vec3 lightColor = light.colorIntensity.rgb * light.colorIntensity.a;

        vec3 L = vec3(0.0, 1.0, 0.0);
        float maxDist = 10000.0;
        float attenuation = 1.0;

        if (light.type == 2u) {
            L = normalize(mat3(lt.model) * vec3(0.0, 0.0, 1.0));
        } else {
            vec3 lightPos = lt.model[3].xyz;
            vec3 toLight = lightPos - worldPos;
            float dist = length(toLight);
            if (dist < 1e-4 || dist > light.params.x) continue;
            L = toLight / dist;
            maxDist = dist;

            float ratio = dist / max(light.params.x, 1e-3);
            float window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
            attenuation = (window * window) / max(dist * dist, 0.05);

            if (light.type == 1u) {
                vec3 spotForward = normalize(mat3(lt.model) * vec3(0.0, 0.0, -1.0));
                float cosAngle = dot(-L, spotForward);
                float cone = smoothstep(light.params.z, light.params.y, cosAngle);
                attenuation *= cone;
                if (cone <= 0.0) continue;
            }
        }

        if (dot(N, L) <= 0.0) continue;

        float vis = 1.0;
        if ((light.flags & 1u) != 0u && dot(geomNormal, L) > 0.0) {
            vis = lynnTraceShadowVisibility(shadowOrigin, L, maxDist);
        }
        if (vis > 0.0) {
            Lo += lynnEvalBrdf(N, V, L, baseColor, roughness, metallic) * lightColor * attenuation * vis;
        }
    }

    float hemi = 0.5 + 0.5 * N.y;
    Lo += baseColor * mix(vec3(0.04, 0.045, 0.055), vec3(0.14, 0.18, 0.24), hemi) * (1.0 - 0.5 * metallic);
    return Lo;
}

#endif // LYNN_RT_COMMON_GLSL
