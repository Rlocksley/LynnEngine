#ifndef LYNN_RT_COMMON_GLSL
#define LYNN_RT_COMMON_GLSL

#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference2 : require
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

const float LYNN_PI                 = 3.14159265359;

// ---- Standardized 64-byte RayPayload ABI (matches C++ RayPayloadAbi) ----
struct RayPayload {
    vec3  radiance;     // offset 0
    float hitT;         // offset 12
    vec3  nextOrigin;   // offset 16
    uint  flags;        // offset 28
    vec3  nextDir;      // offset 32
    uint  rngState;     // offset 44
    vec3  attenuation;  // offset 48
    uint  bounceDepth;  // offset 60 -> total 64 B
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

layout(buffer_reference, scalar) readonly buffer IndexBufferRef {
    uint indices[];
};

struct GeometryInfo {
    vec4     boundingSphere;
    uint64_t vertexAddress;
    uint64_t indexAddress;
    uint64_t blasAddress;
    uint     vertexCount;
    uint     indexCount;
    uint     flags;
    uint     _pad0;
    uint     _pad1;
    uint     _pad2;
}; // 64 B

struct Transform {
    mat4 model;
    mat4 normal;
    vec4 scale;
    vec4 rotation;
    vec4 position;
}; // 176 B (matches C++ Lynn::Core::Transform)

struct Material {
    uvec4 textureIds;       // x=albedo, y=normal, z=roughness, w=metallic
    vec4  albedo;
    vec4  ambient;
    vec4  emission;
    float roughness;
    float metallic;
    uint  emissionTextureId;
    uint  rtParamsPacked;   // unpackHalf2x16 -> (ior, reflectivity)
}; // 80 B

struct Mesh {
    Material material;
    uint     transformId;      // offset 80
    uint     pipeId;           // offset 84
    uint     geometryInfoId;   // offset 88
    uint     valid;            // offset 92
    uint     localTransformId; // offset 96
    uint     flags;            // offset 100
    uint     visibilityMask;   // offset 104
    uint     _pad0;            // offset 108
}; // 112 B (matches C++ Lynn::Core::Mesh)

struct Light {
    vec4 colorIntensity; // rgb=color, a=intensity
    vec4 params;         // x=range, y=cosInner, z=cosOuter, w=sourceRadius
    uint type;           // 0=Point, 1=Spot, 2=Directional
    uint transformId;
    uint flags;          // BIT0=castShadows
    uint _pad0;
}; // 48 B

// ---- Unified Global Ray Tracing Descriptor Set (Set 0) ----
layout(set = 0, binding = 0) uniform accelerationStructureEXT uTlas;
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

layout(push_constant) uniform RtPushConstants {
    uint  frameIndex;
    uint  maxBounces;
    uint  samplesPerPixel;
    uint  lightCount;
    float exposure;
    uint  flags;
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

// ---- Safe vector math (prevents NaN/Inf rays from hanging hardware RT cores) ----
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

// ---- Self-intersection-free ray origin offset (Ray Tracing Gems Ch. 6, Wächter & Binder) ----
vec3 lynnOffsetRayOrigin(vec3 p, vec3 n) {
    const float origin    = 1.0 / 32.0;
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

// ---- Bindless Texture Helpers ----
vec4 lynnSampleTexture(uint texId, vec2 uv, vec4 fallbackColor) {
    if (texId == LYNN_INVALID_INDEX) return fallbackColor;
    return textureLod(uTextures[nonuniformEXT(texId)], uv, 0.0);
}

// ---- Inline Shadow Ray Query (handles both opaque and alpha-tested meshes cleanly) ----
float lynnTraceShadowVisibility(vec3 origin, vec3 dir, float maxDist) {
    if (!lynnIsValidRay(origin, dir) || !(maxDist > 0.001) || isinf(maxDist)) return 1.0;
    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq,
        uTlas,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT,
        0xFFu,
        origin,
        0.0005,
        dir,
        maxDist);

    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint meshId = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false));
            Mesh m = uMeshes.meshes[meshId];
            if ((m.flags & LYNN_MESH_CAST_SHADOWS) == 0u) {
                continue;
            }
            if ((m.flags & LYNN_MESH_ALPHA_TESTED) != 0u) {
                GeometryInfo geo = uGeometries.infos[m.geometryInfoId];
                VertexBufferRef vBuf = VertexBufferRef(geo.vertexAddress);
                IndexBufferRef  iBuf = IndexBufferRef(geo.indexAddress);
                uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false));
                uint i0 = iBuf.indices[prim * 3u + 0u];
                uint i1 = iBuf.indices[prim * 3u + 1u];
                uint i2 = iBuf.indices[prim * 3u + 2u];
                vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                vec3 bary = vec3(1.0 - b.x - b.y, b.x, b.y);
                vec2 uv = vBuf.vertices[i0].texCoord * bary.x
                        + vBuf.vertices[i1].texCoord * bary.y
                        + vBuf.vertices[i2].texCoord * bary.z;
                float alpha = m.material.albedo.a * lynnSampleTexture(m.material.textureIds.x, uv, vec4(1.0)).a;
                if (alpha < 0.5) {
                    continue;
                }
            }
            rayQueryConfirmIntersectionEXT(rq);
        }
    }

    return (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) ? 1.0 : 0.0;
}

// ---- Hit Surface Extraction (for Closest-Hit shaders) ----
struct HitSurface {
    vec3     worldPos;
    vec3     geomNormal;
    vec3     shadingNormal;
    vec2     uv;
    vec4     vertexColor;
    vec3     baseColor;
    float    alpha;
    float    roughness;
    float    metallic;
    float    ior;
    float    reflectivity;
    vec3     emission;
    bool     frontFace;
    Mesh     mesh;
};

#if defined(LYNN_STAGE_CLOSEST_HIT)
HitSurface lynnFetchHitSurface(vec2 attribs) {
    HitSurface s;
    uint meshId = uint(gl_InstanceCustomIndexEXT);
    s.mesh = uMeshes.meshes[meshId];
    GeometryInfo geo = uGeometries.infos[s.mesh.geometryInfoId];

    VertexBufferRef vBuf = VertexBufferRef(geo.vertexAddress);
    IndexBufferRef  iBuf = IndexBufferRef(geo.indexAddress);

    uint prim = uint(gl_PrimitiveID);
    uint i0 = iBuf.indices[prim * 3u + 0u];
    uint i1 = iBuf.indices[prim * 3u + 1u];
    uint i2 = iBuf.indices[prim * 3u + 2u];

    Vertex v0 = vBuf.vertices[i0];
    Vertex v1 = vBuf.vertices[i1];
    Vertex v2 = vBuf.vertices[i2];

    vec3 bary = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

    vec3 localPos    = v0.position * bary.x + v1.position * bary.y + v2.position * bary.z;
    vec3 localNorm   = lynnSafeNormalize(v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z, vec3(0.0, 1.0, 0.0));
    vec3 localTan    = lynnSafeNormalize(v0.tangent.xyz * bary.x + v1.tangent.xyz * bary.y + v2.tangent.xyz * bary.z, vec3(1.0, 0.0, 0.0));
    float tanSign    = (v0.tangent.w < 0.0) ? -1.0 : 1.0;

    s.uv             = v0.texCoord * bary.x + v1.texCoord * bary.y + v2.texCoord * bary.z;
    s.vertexColor    = v0.color * bary.x + v1.color * bary.y + v2.color * bary.z;
    s.worldPos       = vec3(gl_ObjectToWorldEXT * vec4(localPos, 1.0));

    // Geometric triangle normal in world space
    vec3 e1 = v1.position - v0.position;
    vec3 e2 = v2.position - v0.position;
    vec3 localGeoN = lynnSafeNormalize(cross(e1, e2), localNorm);

    mat3 normalMat = transpose(mat3(gl_WorldToObjectEXT));
    vec3 Ngeo = lynnSafeNormalize(normalMat * localGeoN, vec3(0.0, 1.0, 0.0));
    vec3 N    = lynnSafeNormalize(normalMat * localNorm, Ngeo);
    vec3 T    = lynnSafeNormalize(mat3(gl_ObjectToWorldEXT) * localTan, vec3(1.0, 0.0, 0.0));
    T = lynnSafeNormalize(T - N * dot(N, T), (abs(N.y) < 0.99) ? normalize(cross(vec3(0.0, 1.0, 0.0), N)) : normalize(cross(vec3(1.0, 0.0, 0.0), N)));
    vec3 B    = cross(N, T) * tanSign;

    // Track front/back face for optical refraction before flipping normals toward the incoming ray
    s.frontFace = (dot(Ngeo, gl_WorldRayDirectionEXT) < 0.0);
    if (!s.frontFace) {
        Ngeo = -Ngeo;
        N    = -N;
    }
    s.geomNormal = Ngeo;

    // Optional tangent-space normal map (slot 1)
    if (s.mesh.material.textureIds.y != LYNN_INVALID_INDEX) {
        vec3 mapN = lynnSampleTexture(s.mesh.material.textureIds.y, s.uv, vec4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        N = lynnSafeNormalize(T * mapN.x + B * mapN.y + N * mapN.z, s.geomNormal);
        if (dot(N, s.geomNormal) < 0.0) {
            N = lynnSafeNormalize(N - s.geomNormal * dot(N, s.geomNormal) + s.geomNormal * 0.05, s.geomNormal);
        }
    }
    s.shadingNormal = N;

    // Base color & alpha (slot 0)
    vec4 albedoTex = lynnSampleTexture(s.mesh.material.textureIds.x, s.uv, vec4(1.0));
    vec4 combinedAlbedo = s.mesh.material.albedo * albedoTex * s.vertexColor;
    s.baseColor = combinedAlbedo.rgb;
    s.alpha     = combinedAlbedo.a;

    // Roughness (slot 2; glTF packs roughness in G and metallic in B if shared)
    float roughSample = 1.0;
    float metalSample = 1.0;
    if (s.mesh.material.textureIds.z != LYNN_INVALID_INDEX) {
        vec4 rmTex = lynnSampleTexture(s.mesh.material.textureIds.z, s.uv, vec4(1.0));
        roughSample = rmTex.g;
        if (s.mesh.material.textureIds.w == LYNN_INVALID_INDEX) {
            metalSample = rmTex.b;
        }
    }
    if (s.mesh.material.textureIds.w != LYNN_INVALID_INDEX) {
        metalSample = lynnSampleTexture(s.mesh.material.textureIds.w, s.uv, vec4(1.0)).b;
    }
    s.roughness = clamp(s.mesh.material.roughness * roughSample, 0.04, 1.0);
    s.metallic  = clamp(s.mesh.material.metallic  * metalSample, 0.0, 1.0);

    vec2 rtParams  = unpackHalf2x16(s.mesh.material.rtParamsPacked);
    s.ior          = max(1.0, rtParams.x);
    s.reflectivity = clamp(rtParams.y, 0.0, 1.0);

    vec3 emissiveTex = lynnSampleTexture(s.mesh.material.emissionTextureId, s.uv, vec4(1.0)).rgb;
    s.emission = s.mesh.material.emission.rgb * emissiveTex;

    return s;
}
#endif

// ---- Physically-Based Cook-Torrance GGX Direct Lighting ----
float lynnDistributionGGX(vec3 N, vec3 H, float roughness) {
    float a  = roughness * roughness;
    float a2 = a * a;
    float NdotH  = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom  = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(LYNN_PI * denom * denom, 1e-6);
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

vec3 lynnEvalBrdf(vec3 N, vec3 V, vec3 L, vec3 baseColor, float roughness, float metallic) {
    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 1e-4);
    if (NdotL <= 0.0) return vec3(0.0);

    vec3 H  = normalize(V + L);
    vec3 F0 = mix(vec3(0.04), baseColor, metallic);

    float D = lynnDistributionGGX(N, H, roughness);
    float G = lynnGeometrySmith(N, V, L, roughness);
    vec3  F = lynnFresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 specular = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-5);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 diffuse = kD * baseColor / LYNN_PI;

    return (diffuse + specular) * NdotL;
}

vec3 lynnEvalDirectLighting(vec3 worldPos, vec3 geomNormal, vec3 N, vec3 V,
                            vec3 baseColor, float roughness, float metallic) {
    vec3 Lo = vec3(0.0);
    vec3 shadowOrigin = lynnOffsetRayOrigin(worldPos, geomNormal);

    if (pc.lightCount == 0u) {
        // Default studio directional key light + cool sky fill so scenes without explicit lights render cleanly
        vec3 sunDir = normalize(vec3(0.55, 0.85, 0.45));
        float vis = lynnTraceShadowVisibility(shadowOrigin, sunDir, 10000.0);
        Lo += lynnEvalBrdf(N, V, sunDir, baseColor, roughness, metallic) * vec3(2.4, 2.32, 2.15) * vis;

        // Soft hemisphere ambient fill
        float hemi = 0.5 + 0.5 * N.y;
        vec3 ambient = mix(vec3(0.08, 0.09, 0.11), vec3(0.24, 0.30, 0.40), hemi);
        Lo += baseColor * ambient * (1.0 - 0.5 * metallic);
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
            // Directional light: shines along transform's -Z axis (so L points toward +Z)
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
                // Spot light cone
                vec3 spotForward = normalize(mat3(lt.model) * vec3(0.0, 0.0, -1.0));
                float cosAngle = dot(-L, spotForward);
                float cone = smoothstep(light.params.z, light.params.y, cosAngle);
                attenuation *= cone;
                if (cone <= 0.0) continue;
            }
        }

        if (dot(N, L) <= 0.0) continue;

        float vis = 1.0;
        if ((light.flags & 1u) != 0u) {
            vis = lynnTraceShadowVisibility(shadowOrigin, L, maxDist);
        }
        if (vis > 0.0) {
            Lo += lynnEvalBrdf(N, V, L, baseColor, roughness, metallic) * lightColor * attenuation * vis;
        }
    }

    // Subtle hemisphere sky fill
    float hemi = 0.5 + 0.5 * N.y;
    vec3 skyFill = mix(vec3(0.04, 0.045, 0.055), vec3(0.14, 0.18, 0.24), hemi);
    Lo += baseColor * skyFill * (1.0 - 0.5 * metallic);
    return Lo;
}

#endif // LYNN_RT_COMMON_GLSL
