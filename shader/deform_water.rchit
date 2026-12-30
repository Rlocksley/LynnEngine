#version 460
#define LYNN_STAGE_CLOSEST_HIT
#include "lynn_rt_common.glsl"

layout(location = 0) rayPayloadInEXT RayPayload payload;
hitAttributeEXT vec2 attribs;

// Dual-octave animated caustic interference pattern for sunlit underwater basin floor
float evalWaterCaustic(vec2 xz, float time) {
    vec2 p1 = xz * 0.62 + vec2(time * 0.42, -time * 0.31);
    vec2 p2 = xz * 0.88 + vec2(-time * 0.36, time * 0.48);
    float w1 = sin(p1.x * 1.9 + sin(p1.y * 2.1 + time * 0.7));
    float w2 = sin(p2.y * 2.3 + cos(p2.x * 1.7 - time * 0.9));
    float c  = 1.0 - abs(w1 + w2) * 0.5;
    return pow(clamp(c, 0.0, 1.0), 4.0);
}

// Inline single-ray Snell refraction trace using rayQueryEXT (zero recursion depth growth!)
// Computes exact underwater depth, Beer-Lambert spectral absorption, refracted surface albedo & caustics!
vec3 traceRefractedUnderwater(vec3 hitPos, vec3 geomN, vec3 refrDir, vec3 absorptionTint) {
    vec3 origin = lynnOffsetRayOrigin(hitPos, -geomN);
    vec3 sigmaA = max(-log(clamp(absorptionTint, vec3(0.05), vec3(0.99))) * 0.55, vec3(0.08, 0.03, 0.02));

    rayQueryEXT rq;
    rayQueryInitializeEXT(
        rq, uTlas,
        gl_RayFlagsOpaqueEXT,
        LYNN_VIS_PRIMARY,
        origin, 0.002, refrDir, 45.0);

    while (rayQueryProceedEXT(rq)) {}

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        float depthT = rayQueryGetIntersectionTEXT(rq, true);
        uint  uMeshId = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true));
        uint  uGeoId  = lynnResolveActiveGeometryId(uMeshId);

        VertexBufferRef vBuf = VertexBufferRef(uGeometries.infos[uGeoId].vertexAddress);
        IndexBufferRef  iBuf = IndexBufferRef(uGeometries.infos[uGeoId].indexAddress);
        uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
        uint i0 = iBuf.indices[prim * 3u + 0u];
        uint i1 = iBuf.indices[prim * 3u + 1u];
        uint i2 = iBuf.indices[prim * 3u + 2u];

        vec2 b = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        vec3 bary = vec3(1.0 - b.x - b.y, b.x, b.y);
        Material uMat = uMeshes.meshes[uMeshId].material;

        vec2 uv = (vBuf.vertices[i0].texCoord * bary.x +
                   vBuf.vertices[i1].texCoord * bary.y +
                   vBuf.vertices[i2].texCoord * bary.z) * uMat.uvDetailParams.xy;
        vec3 localN = lynnSafeNormalize(
            vBuf.vertices[i0].normal * bary.x +
            vBuf.vertices[i1].normal * bary.y +
            vBuf.vertices[i2].normal * bary.z, vec3(0.0, 1.0, 0.0));
        mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        vec3 uPos = origin + refrDir * depthT;
        vec3 uN   = lynnSafeNormalize(mat3(o2w) * localN, vec3(0.0, 1.0, 0.0));
        if (dot(uN, refrDir) > 0.0) uN = -uN;

        vec3 uAlbedo = uMat.albedo.rgb * lynnSampleTextureLod(uMat.texIds0.x, uv, 1.0, vec4(1.0)).rgb;

        // Sun lighting + animated underwater refractive caustics on submerged surfaces!
        vec3 sunDir = normalize(vec3(0.45, 0.78, 0.44));
        vec3 sunCol = vec3(1.0, 0.92, 0.78) * 2.6;
        if (pc.lightCount > 0u) {
            Light l0 = uLights.lights[0];
            if (l0.type == 2u) {
                sunDir = lynnSafeNormalize(vec3(uTransforms.transforms[l0.transformId].model * vec4(0.0, 0.0, 1.0, 0.0)), sunDir);
                sunCol = l0.colorIntensity.rgb * l0.colorIntensity.a;
            }
        }
        float NdotL = max(dot(uN, sunDir), 0.0);
        float caustic = evalWaterCaustic(uPos.xz, uCamera.time) * smoothstep(0.0, 0.4, uN.y) * exp(-depthT * 0.12);
        vec3 underwaterLit = uAlbedo * (vec3(0.14, 0.24, 0.30) + sunCol * (NdotL * 0.85 + caustic * 1.15));

        vec3 transmittance = exp(-sigmaA * depthT);
        vec3 deepScatter   = vec3(0.015, 0.085, 0.115) * (1.0 - transmittance);
        return underwaterLit * transmittance + deepScatter;
    }

    // Deep open ocean scatter fallback
    return vec3(0.012, 0.075, 0.110);
}

void main() {
    HitSurface s = lynnFetchHitSurface(attribs, payload.bounceDepth, payload.rayConePacked);
    if (lynnApplyLodDebug(payload, s)) return;

    vec3 I = lynnSafeNormalize(gl_WorldRayDirectionEXT, vec3(0.0, -1.0, 0.0));
    vec3 V = -I;

    // Combine deformed 3D mesh normal with subtle dual-scrolling micro-ripple normal detail
    vec3 N = s.shadingNormal;
    Material mat = uMeshes.meshes[uint(gl_InstanceCustomIndexEXT)].material;
    if (payload.bounceDepth == 0u && mat.texIds0.y != LYNN_INVALID_INDEX) {
        vec2 uvA = s.uv * 1.4 + vec2(uCamera.time * 0.045,  uCamera.time * 0.032);
        vec2 uvB = s.uv * 2.3 + vec2(-uCamera.time * 0.038, uCamera.time * 0.051);
        vec3 nA = lynnSampleTextureLod(mat.texIds0.y, uvA, max(s.computedMipLod, 0.5), vec4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        vec3 nB = lynnSampleTextureLod(mat.texIds0.y, uvB, max(s.computedMipLod + 0.5, 1.0), vec4(0.5, 0.5, 1.0, 1.0)).xyz * 2.0 - 1.0;
        vec3 rippleTs = lynnSafeNormalize(vec3((nA.xy + nB.xy) * 0.14, 1.0), vec3(0.0, 0.0, 1.0));
        vec3 rippleWs = lynnSafeNormalize(
            s.worldTangent * rippleTs.x + s.worldBitangent * rippleTs.y + s.geomNormal * rippleTs.z,
            s.geomNormal);
        N = lynnSafeNormalize(mix(s.shadingNormal, rippleWs, 0.42), s.shadingNormal);
    }

    // Physical water Fresnel (IOR = 1.333 -> F0 = 0.02)
    float ior   = max(s.ior, 1.333);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float r0    = (1.0 - ior) / (1.0 + ior);
    r0 *= r0;
    float F = clamp(r0 + (1.0 - r0) * pow(1.0 - NdotV, 5.0), 0.02, 0.96);

    // Direct sun GGX specular sparkle on water wave crests
    s.shadingNormal = N;
    s.roughness     = clamp(s.roughness, 0.025, 0.12);
    s.metallic      = 0.0;
    vec3 directSpec = lynnEvalDirectLighting(s.worldPos, s.geomNormal, N, V, vec3(0.02), s.roughness, 0.0) * 1.45;

    // Simultaneous real-time Snell refraction (inline rayQueryEXT!) weighted by (1 - F)
    vec3 refrCol = vec3(0.015, 0.08, 0.11);
    if (payload.bounceDepth == 0u) {
        vec3 refrDir = refract(I, N, 1.0 / ior);
        if (dot(refrDir, refrDir) > 1e-4) {
            refrCol = traceRefractedUnderwater(s.worldPos, s.geomNormal, lynnSafeNormalize(refrDir, I), s.baseColor);
        }
    }

    // Subtle crest foam froth read from deformed vertex green channel (s.baseColor modulated cleanly via material)
    float foam = smoothstep(0.68, 1.0, (1.0 - N.y) * 3.8);
    vec3 foamCol = vec3(0.86, 0.94, 0.98) * foam * 0.35;

    payload.radiance = refrCol * (1.0 - F) + directSpec + foamCol;
    payload.flags    = LYNN_PAYLOAD_DID_HIT;

    // Simultaneous crisp Hardware RT Mirror Reflection via iterative bounce weighted by Fresnel F!
    if (payload.bounceDepth < pc.maxBounces && F > 0.025) {
        vec3 reflDir = reflect(I, N);
        if (dot(reflDir, s.geomNormal) < 0.01) {
            reflDir = reflect(I, s.geomNormal);
        }
        payload.nextOrigin  = lynnOffsetRayOrigin(s.worldPos, s.geomNormal);
        payload.nextDir     = lynnSafeNormalize(reflDir, vec3(0.0, 1.0, 0.0));
        payload.attenuation = vec3(F * 0.96);
        lynnPropagateRayCone(payload, s, 0.015);
        payload.flags      |= LYNN_PAYLOAD_CONTINUE;
    }
}
