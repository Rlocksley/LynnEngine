#ifndef LYNN_CLAS_COMMON_GLSL
#define LYNN_CLAS_COMMON_GLSL

#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const uint INVALID_INDEX             = 0xFFFFFFFFu;
const uint NUM_RAY_TYPES             = 2u;
const uint MAX_BONES_PER_SKELETON    = 128u;
const uint MATS_PER_SKELETON         = 256u;

const uint RT_PIPE_FLAG_FORCE_OPAQUE = 1u << 0;
const uint RT_PIPE_FLAG_TWO_SIDED    = 1u << 1;

const uint MESH_FLAG_CAST_SHADOW     = 1u << 0;
const uint MESH_FLAG_IS_STATIC       = 1u << 1;
const uint MESH_FLAG_ALPHA_TESTED    = 1u << 2;
const uint MESH_FLAG_TWO_SIDED       = 1u << 3;
const uint MESH_FLAG_IS_SKELETON     = 1u << 4;
const uint MESH_FLAG_DEFORMABLE      = 1u << 5;
const uint MESH_FLAG_HIDDEN          = 1u << 6;
const uint MESH_FLAG_HLOD            = 1u << 7;

const uint MESH_LOD_FLAG_DISABLE_LOD = 1u << 0;
const uint MESH_LOD_FLAG_NEVER_CULL  = 1u << 1;

const uint GEO_FLAG_DEFORMABLE       = 1u << 0;
const uint GEO_FLAG_HAS_TEMPLATE     = 1u << 1;
const uint GEO_FLAG_SKELETON_SKINNED = 1u << 2;

const uint LYNN_VIS_PRIMARY          = 0x01u;
const uint LYNN_VIS_REFLECTION       = 0x02u;
const uint LYNN_VIS_SHADOW           = 0x04u;

const uint PTLAS_STATIC_PARTITIONS   = 256u;
const uint PTLAS_HLOD_PARTITION      = 256u;
const uint PTLAS_DYNAMIC_PARTITION   = 257u;
const uint PTLAS_SKELETON_PARTITION  = 258u;
const uint PTLAS_TOTAL_PARTITIONS    = 259u;

// VkPartitionedAccelerationStructureInstanceFlagBitsNV
const uint VK_PTLAS_INST_CULL_DISABLE    = 0x00000001u;
const uint VK_PTLAS_INST_FORCE_OPAQUE    = 0x00000004u;
const uint VK_PTLAS_INST_FORCE_NO_OPAQUE = 0x00000008u;

struct Vertex {
    vec3 position;
    vec3 normal;
    vec4 tangent;
    vec4 color;
    vec2 texCoord;
}; // 64 B

struct Transform {
    mat4 model;
    mat4 normal;
    vec4 scale;
    vec4 rotation;
    vec4 position;
}; // 176 B

struct Material {
    uvec4 texIds0;
    uvec4 texIds1;
    vec4  albedo;
    vec4  ambient;
    vec4  emission;
    vec4  specularColor;
    vec4  pbrParams;
    vec4  coatAnisoSubsurf;
    vec4  uvDetailParams;
}; // 144 B

struct Mesh {
    Material material;
    uint     transformId;      // 144
    uint     pipeId;           // 148
    uint     geometryInfoId;   // 152
    uint     valid;            // 156
    uint     localTransformId; // 160
    uint     flags;            // 164
    uint     visibilityMask;   // 168
    uint     lodClampAndFlags; // 172
    float    lodBias;          // 176
    float    cullScreenRadius; // 180
    float    shadowCullScale;  // 184
    uint     skeletonSlot;     // 188
    uint     boneNodeIndex;    // 192
    uint     ptlasPartition;   // 196
    uint     _pad0;            // 200
    uint     _pad1;            // 204
}; // 208 B

struct GeometryInfo {
    vec4     boundingSphere;      // 0
    uint     clusterOffset;       // 16
    uint     clusterCount;        // 20
    uint     leafClusterCount;    // 24
    uint     maxDagLevel;         // 28
    uint64_t sourceVertexAddress; // 32
    uint64_t sourceIndexAddress;  // 40
    uint     sourceVertexCount;   // 48
    uint     sourceIndexCount;    // 52
    uint     flags;               // 56
    float    cullScreenRadius;    // 60
}; // 64 B

struct ClusterDagNode {
    vec4     ownGroupSphere;       // 0
    vec4     parentGroupSphere;    // 16
    float    ownGroupError;        // 32
    float    parentGroupError;     // 36
    uint64_t vertexAddress;        // 40
    uint64_t indexAddress;         // 48
    uint64_t sourceVertMapAddress; // 56
    uint     vertexCount;          // 64
    uint     triangleCount;        // 68
    uint     lodLevel;             // 72
    uint     flags;                // 76
}; // 80 B

struct DynamicClusterHeader {
    uint64_t vertexAddress; // 0
    uint64_t indexAddress;  // 8
    uint     lodLevel;      // 16
    uint     packedMeta;    // 20: bits[0..3]=updateStride, bits[4..31]=dagClusterId
}; // 24 B

struct RtPipeInfo {
    uint flags;
    uint defaultVisibilityMask;
    uint _pad0;
    uint _pad1;
}; // 16 B

// Exact Vulkan VkClusterAccelerationStructureInstantiateClusterInfoNV (32 B)
struct VkClasInstantiateInfo {
    uint     clusterIdOffset;        // 0
    uint     geometryIndexOffset;    // 4 (low 24 bits)
    uint64_t clusterTemplateAddress; // 8
    uint64_t vertexBufferAddress;    // 16
    uint64_t vertexBufferStride;     // 24
}; // 32 B

// Exact Vulkan VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV (16 B)
struct VkClasBuildBlasInfo {
    uint     clusterReferencesCount;  // 0
    uint     clusterReferencesStride; // 4
    uint64_t clusterReferences;       // 8
}; // 16 B

// Exact Vulkan VkPartitionedAccelerationStructureWriteInstanceDataNV (104 B)
struct VkPtlasWriteInstance {
    vec4     row0;                   // 0
    vec4     row1;                   // 16
    vec4     row2;                   // 32
    float    aabb0;                  // 48
    float    aabb1;                  // 52
    float    aabb2;                  // 56
    float    aabb3;                  // 60
    float    aabb4;                  // 64
    float    aabb5;                  // 68
    uint     instanceID;             // 72
    uint     instanceMask;           // 76
    uint     sbtOffset;              // 80
    uint     instanceFlags;          // 84
    uint     instanceIndex;          // 88
    uint     partitionIndex;         // 92
    uint64_t accelerationStructure;  // 96
}; // 104 B

// Exact Vulkan VkBuildPartitionedAccelerationStructureIndirectCommandNV (24 B)
struct VkPtlasIndirectCmd {
    uint     opType;        // 0: 0=WRITE_INSTANCE_NV
    uint     argCount;      // 4
    uint64_t startAddress;  // 8
    uint64_t strideInBytes; // 16
}; // 24 B

// Projects an object-space Cluster-DAG group sphere + error into omnidirectional screen pixels.
// NEVER frustum-culled behind camera (mirrors & directional shadows stay 100% accurate!).
float lynnProjectGroupErrorPx(vec4 sphere, float objError, mat4 model, float maxScale,
                              vec3 camPos, float fovTan, float screenHeight) {
    if (objError <= 0.0) return 0.0;
    if (objError > 1e20) return 1e30;
    vec3  wCenter = (model * vec4(sphere.xyz, 1.0)).xyz;
    float wRadius = sphere.w * maxScale;
    float dist    = max(length(wCenter - camPos) - wRadius, 1e-3);
    float wErr    = objError * maxScale;
    return (wErr / (dist * max(fovTan, 0.1))) * screenHeight;
}

// Evaluates watertight Cluster-DAG membership with optional per-entity minLod/maxLod/disableLod clamps.
bool lynnIsClusterInCut(ClusterDagNode c, uint maxDagLevel, mat4 model, float maxScale,
                        vec3 camPos, float fovTan, float screenHeight,
                        float errorThreshPx, uint minLod, uint maxLod, bool lodEnabled) {
    if (!lodEnabled || maxDagLevel == 0u) {
        return (c.lodLevel == 0u);
    }
    if (minLod >= maxDagLevel) {
        // Pinned to coarsest roots
        return (c.parentGroupError > 1e20);
    }
    if (maxLod == 0u) {
        return (c.lodLevel == 0u);
    }

    float ownPx    = lynnProjectGroupErrorPx(c.ownGroupSphere,    c.ownGroupError,    model, maxScale, camPos, fovTan, screenHeight);
    float parentPx = lynnProjectGroupErrorPx(c.parentGroupSphere, c.parentGroupError, model, maxScale, camPos, fovTan, screenHeight);

    // Clamp to [minLod, maxLod] while preserving watertight cuts:
    // - Clusters below minLod cannot be selected (their ownError treated as > thresh unless root)
    // - Clusters at maxLod act as roots (parentError treated as infinite)
    bool ownOk    = (c.lodLevel <= minLod) ? true : (ownPx <= errorThreshPx);
    bool parentHi = (c.lodLevel >= maxLod) ? true : (parentPx > errorThreshPx);

    if (c.lodLevel < minLod) {
        return (c.parentGroupError > 1e20); // keep un-merged local roots below minLod
    }
    if (c.lodLevel > maxLod) {
        return false;
    }
    return ownOk && parentHi;
}

// Omnidirectional 3-tier distance culling: 0 = Visible, 1 = ShadowOnly, 2 = FullyCulled
uint lynnEvaluateCullTier(vec4 localSphere, mat4 model, float maxScale, vec3 camPos, float fovTan,
                          float globalLodScale, float meshLodBias, float cullT, float shadowCullScale,
                          uint meshFlags, uint lodFlags, bool cullEnabled, out float outEffScreenFrac) {
    vec3  worldCenter = (model * vec4(localSphere.xyz, 1.0)).xyz;
    float worldRadius = max(localSphere.w * maxScale, 1e-4);
    float dist        = max(length(worldCenter - camPos), 1e-3);
    float rawScreenFrac = (2.0 * worldRadius) / (dist * max(fovTan, 0.1));
    outEffScreenFrac  = rawScreenFrac * globalLodScale * exp2(meshLodBias);

    if (!cullEnabled || (lodFlags & MESH_LOD_FLAG_NEVER_CULL) != 0u || cullT <= 1e-6) {
        return 0u;
    }
    float shadowT = cullT * clamp(shadowCullScale, 0.0, 1.0);
    if (outEffScreenFrac < shadowT) return 2u;
    if (outEffScreenFrac < cullT) {
        return ((meshFlags & MESH_FLAG_CAST_SHADOW) != 0u) ? 1u : 2u;
    }
    return 0u;
}

#endif
