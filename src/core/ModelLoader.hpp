#pragma once

#include "Global.hpp"
#include "ResourceHelpers.hpp"
#include "Vertex.hpp"
#include "Texture.hpp"
#include "component/Mesh.hpp"
#include "component/Material.hpp"
#include "component/Transform.hpp"
#include "shape/MeshSimplifier.hpp"
#include "flecs.h"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#include <filesystem>
#include <unordered_map>

namespace Lynn::Assets {

    struct ModelAssetManifest {
        std::vector<flecs::entity> registeredGeometries;
        std::vector<flecs::entity> registeredTextures;
    };

    namespace Detail {

        inline glm::mat4 aiToGlmMat4(const aiMatrix4x4& m) {
            // Assimp is row-major; GLM is column-major
            return glm::mat4(
                m.a1, m.b1, m.c1, m.d1,
                m.a2, m.b2, m.c2, m.d2,
                m.a3, m.b3, m.c3, m.d3,
                m.a4, m.b4, m.c4, m.d4);
        }

        inline uint32_t defaultAssimpFlags() {
            return aiProcess_Triangulate
                 | aiProcess_GenSmoothNormals
                 | aiProcess_CalcTangentSpace
                 | aiProcess_JoinIdenticalVertices
                 | aiProcess_ImproveCacheLocality
                 | aiProcess_SortByPType
                 | aiProcess_FlipUVs; // Aligns UV origin to Vulkan top-left matching stbi_load
        }

        inline void extractMeshData(
            const aiMesh* mesh,
            const glm::mat4& nodeMatrix,
            std::vector<Vertex::Mesh>& outVertices,
            std::vector<uint32_t>& outIndices) {
            const uint32_t baseVertex = static_cast<uint32_t>(outVertices.size());
            const glm::mat3 upper3(nodeMatrix);
            const float det = glm::determinant(upper3);
            const bool flipWinding = (det < 0.0f);
            const glm::mat3 normalMat = (std::abs(det) > 1e-8f)
                ? glm::transpose(glm::inverse(upper3))
                : glm::mat3(1.0f);

            outVertices.reserve(outVertices.size() + mesh->mNumVertices);
            for (unsigned int v = 0; v < mesh->mNumVertices; ++v) {
                Vertex::Mesh vert{};

                const glm::vec4 pos4 = nodeMatrix * glm::vec4(
                    mesh->mVertices[v].x, mesh->mVertices[v].y, mesh->mVertices[v].z, 1.0f);
                vert.position = glm::vec3(pos4);

                if (mesh->HasNormals()) {
                    glm::vec3 n = normalMat * glm::vec3(mesh->mNormals[v].x, mesh->mNormals[v].y, mesh->mNormals[v].z);
                    const float nLen = glm::length(n);
                    vert.normal = (nLen > 1e-6f) ? (n / nLen) : glm::vec3(0.0f, 1.0f, 0.0f);
                } else {
                    vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                }

                if (mesh->HasTangentsAndBitangents()) {
                    glm::vec3 t = upper3 * glm::vec3(mesh->mTangents[v].x, mesh->mTangents[v].y, mesh->mTangents[v].z);
                    glm::vec3 b = upper3 * glm::vec3(mesh->mBitangents[v].x, mesh->mBitangents[v].y, mesh->mBitangents[v].z);
                    const float tLen = glm::length(t);
                    t = (tLen > 1e-6f) ? (t / tLen) : glm::vec3(1.0f, 0.0f, 0.0f);
                    // Gram-Schmidt orthogonalize against normal
                    t = t - vert.normal * glm::dot(vert.normal, t);
                    const float orthoLen = glm::length(t);
                    t = (orthoLen > 1e-6f) ? (t / orthoLen) : glm::vec3(1.0f, 0.0f, 0.0f);
                    float handedness = (glm::dot(glm::cross(vert.normal, t), b) < 0.0f) ? -1.0f : 1.0f;
                    if (flipWinding) handedness = -handedness;
                    vert.tangent = glm::vec4(t, handedness);
                } else {
                    // Build stable orthonormal tangent from normal
                    const glm::vec3 up = (std::abs(vert.normal.y) < 0.999f)
                        ? glm::vec3(0.0f, 1.0f, 0.0f)
                        : glm::vec3(1.0f, 0.0f, 0.0f);
                    vert.tangent = glm::vec4(glm::normalize(glm::cross(up, vert.normal)), 1.0f);
                }

                if (mesh->HasVertexColors(0)) {
                    const aiColor4D& c = mesh->mColors[0][v];
                    vert.color = glm::vec4(c.r, c.g, c.b, c.a);
                } else {
                    vert.color = glm::vec4(1.0f);
                }

                if (mesh->HasTextureCoords(0)) {
                    vert.texCoord = glm::vec2(mesh->mTextureCoords[0][v].x, mesh->mTextureCoords[0][v].y);
                } else {
                    vert.texCoord = glm::vec2(0.0f);
                }

                outVertices.push_back(vert);
            }

            outIndices.reserve(outIndices.size() + mesh->mNumFaces * 3u);
            for (unsigned int f = 0; f < mesh->mNumFaces; ++f) {
                const aiFace& face = mesh->mFaces[f];
                if (face.mNumIndices != 3u) continue;
                if (flipWinding) {
                    outIndices.push_back(baseVertex + face.mIndices[0]);
                    outIndices.push_back(baseVertex + face.mIndices[2]);
                    outIndices.push_back(baseVertex + face.mIndices[1]);
                } else {
                    outIndices.push_back(baseVertex + face.mIndices[0]);
                    outIndices.push_back(baseVertex + face.mIndices[1]);
                    outIndices.push_back(baseVertex + face.mIndices[2]);
                }
            }
        }

        inline flecs::entity loadMaterialTexture(
            flecs::world& world,
            const aiScene* scene,
            const aiMaterial* mat,
            aiTextureType type,
            VkFormat format,
            const std::filesystem::path& modelDir,
            const std::string& modelPrefix,
            std::unordered_map<std::string, flecs::entity>& texCache,
            ModelAssetManifest& manifest) {
            if (mat->GetTextureCount(type) == 0u) return {};

            aiString texPath;
            if (mat->GetTexture(type, 0u, &texPath) != AI_SUCCESS || texPath.length == 0u) {
                return {};
            }

            const std::string rawKey = std::string(texPath.C_Str()) + "#" + std::to_string(static_cast<int>(format));
            if (const auto it = texCache.find(rawKey); it != texCache.end()) {
                return it->second;
            }

            const std::string entityName = modelPrefix + "::Tex_" + std::to_string(texCache.size());
            flecs::entity texEntity{};

            if (const aiTexture* embedded = scene->GetEmbeddedTexture(texPath.C_Str())) {
                if (embedded->mHeight == 0u) {
                    // Compressed image (PNG/JPEG/etc.) stored in pcData with byte size mWidth
                    Core::TextureCpu cpu = Core::TextureCpu::fromMemory(
                        reinterpret_cast<const uint8_t*>(embedded->pcData),
                        static_cast<size_t>(embedded->mWidth),
                        format);
                    texEntity = registerTexture(world, entityName, std::move(cpu));
                } else {
                    // Uncompressed BGRA8888 texels -> convert to RGBA8888
                    const uint32_t w = embedded->mWidth;
                    const uint32_t h = embedded->mHeight;
                    std::shared_ptr<uint8_t[]> rgba(new uint8_t[static_cast<size_t>(w) * h * 4u]);
                    for (uint32_t i = 0; i < w * h; ++i) {
                        rgba[i * 4u + 0u] = embedded->pcData[i].r;
                        rgba[i * 4u + 1u] = embedded->pcData[i].g;
                        rgba[i * 4u + 2u] = embedded->pcData[i].b;
                        rgba[i * 4u + 3u] = embedded->pcData[i].a;
                    }
                    texEntity = registerTexture(world, entityName, Core::TextureCpu(w, h, std::move(rgba), format));
                }
            } else {
                std::filesystem::path resolved = std::filesystem::path(texPath.C_Str());
                if (resolved.is_relative()) {
                    resolved = modelDir / resolved;
                }
                if (!std::filesystem::exists(resolved)) {
                    // Fallback: try filename directly inside model directory
                    const auto alt = modelDir / std::filesystem::path(texPath.C_Str()).filename();
                    if (std::filesystem::exists(alt)) resolved = alt;
                }
                if (std::filesystem::exists(resolved)) {
                    texEntity = registerTexture(world, entityName, resolved.string(), format);
                } else {
                    LYNN_LOGW("ModelLoader", "loadMaterialTexture",
                        "Missing texture file: " + resolved.string());
                    return {};
                }
            }

            if (texEntity.is_valid()) {
                texCache.emplace(rawKey, texEntity);
                manifest.registeredTextures.push_back(texEntity);
            }
            return texEntity;
        }

    } // namespace Detail

    // Convenience helper: registers a Shape::MeshLodChain (analytic or QEM-generated) under one Flecs entity!
    inline flecs::entity registerMeshLodChain(
        flecs::world& world,
        const std::string& name,
        Shape::MeshLodChain&& chain,
        bool allowBlasUpdate = false) {
        std::vector<std::pair<std::vector<Vertex::Mesh>, std::vector<uint32_t>>> levels;
        levels.reserve(chain.levels.size());
        for (auto& lvl : chain.levels) {
            if (!lvl.vertices.empty() && !lvl.indices.empty()) {
                levels.emplace_back(std::move(lvl.vertices), std::move(lvl.indices));
            }
        }
        return registerMeshGeometryLod(world, name, std::move(levels), chain.screenThresholds, allowBlasUpdate);
    }

    // One-liner: auto-generates LOD0..LOD3 via built-in QEM simplifier from ANY arbitrary MeshData!
    inline flecs::entity registerMeshGeometryAutoLod(
        flecs::world& world,
        const std::string& name,
        const Shape::MeshData& lod0,
        const Shape::LodChainConfig& cfg = {},
        bool allowBlasUpdate = false) {
        return registerMeshLodChain(world, name, Shape::generateLodChain(lod0, cfg), allowBlasUpdate);
    }

    // Single-Geometry Substitution API:
    // Flattens all meshes of an Assimp file (.obj / .gltf / .glb / .fbx) into one named geometry entity
    // (optionally normalizing it and auto-generating QEM LOD0..LOD3 chains!).
    inline flecs::entity registerModelGeometry(
        flecs::world& world,
        const std::string& geometryName,
        const std::string& modelPath,
        bool normalizeToUnitSize = false,
        bool allowBlasUpdate = false,
        bool autoGenerateLods = false,
        const Shape::LodChainConfig& lodCfg = {}) {
        Assimp::Importer importer;
        const aiScene* scene = importer.ReadFile(modelPath, Detail::defaultAssimpFlags());
        LYNN_ASSERT(scene != nullptr && (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) == 0u && scene->mRootNode != nullptr,
            "ModelLoader", "registerModelGeometry",
            "Assimp failed to load '" + modelPath + "': " + importer.GetErrorString());

        std::vector<Vertex::Mesh> allVertices;
        std::vector<uint32_t> allIndices;

        std::function<void(const aiNode*, const glm::mat4&)> walkNode =
            [&](const aiNode* node, const glm::mat4& parentXf) {
                const glm::mat4 worldXf = parentXf * Detail::aiToGlmMat4(node->mTransformation);
                for (unsigned int m = 0; m < node->mNumMeshes; ++m) {
                    const aiMesh* mesh = scene->mMeshes[node->mMeshes[m]];
                    if (mesh && mesh->mNumVertices > 0u && mesh->mNumFaces > 0u) {
                        Detail::extractMeshData(mesh, worldXf, allVertices, allIndices);
                    }
                }
                for (unsigned int c = 0; c < node->mNumChildren; ++c) {
                    walkNode(node->mChildren[c], worldXf);
                }
            };

        walkNode(scene->mRootNode, glm::mat4(1.0f));
        LYNN_ASSERT(!allVertices.empty() && !allIndices.empty(),
            "ModelLoader", "registerModelGeometry", "Model contained no triangle geometry: " + modelPath);

        if (normalizeToUnitSize) {
            glm::vec3 minP = allVertices.front().position;
            glm::vec3 maxP = minP;
            for (const auto& v : allVertices) {
                minP = glm::min(minP, v.position);
                maxP = glm::max(maxP, v.position);
            }
            const glm::vec3 center = 0.5f * (minP + maxP);
            const glm::vec3 extent = maxP - minP;
            const float maxAxis = std::max({extent.x, extent.y, extent.z, 1e-6f});
            const float scale = 1.5f / maxAxis;
            for (auto& v : allVertices) {
                v.position = (v.position - center) * scale;
            }
        }

        if (autoGenerateLods) {
            return registerMeshGeometryAutoLod(
                world, geometryName, Shape::MeshData{std::move(allVertices), std::move(allIndices)}, lodCfg, allowBlasUpdate);
        }
        return registerMeshGeometry(world, geometryName, std::move(allVertices), std::move(allIndices), allowBlasUpdate);
    }

    // Full Multi-Mesh PBR Prefab API:
    // Loads an Assimp scene, registers each submesh geometry (with optional automatic QEM LOD0..LOD3 chains!)
    // + deduplicated PBR textures via EcsRequests, and returns a named Flecs Prefab entity (`prefabName`).
    inline flecs::entity loadModel(
        flecs::world& world,
        const std::string& prefabName,
        const std::string& modelPath,
        const std::string& defaultPipeName = "MeshPipe::Basic",
        bool normalizeToUnitSize = false,
        bool autoGenerateLods = false,
        const Shape::LodChainConfig& lodCfg = {}) {
        ScopedRootScope root(world);

        Assimp::Importer importer;
        const aiScene* scene = importer.ReadFile(modelPath, Detail::defaultAssimpFlags());
        LYNN_ASSERT(scene != nullptr && (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) == 0u && scene->mRootNode != nullptr,
            "ModelLoader", "loadModel",
            "Assimp failed to load '" + modelPath + "': " + importer.GetErrorString());

        const flecs::entity pipeEntity = world.lookup(defaultPipeName.c_str());
        LYNN_ASSERT(pipeEntity.is_valid(), "ModelLoader", "loadModel",
            "Default MeshPipe not found: " + defaultPipeName);

        const std::filesystem::path modelDir = std::filesystem::path(modelPath).parent_path();

        // Collect all submesh instances with baked node transforms
        struct SubMeshBuild {
            std::vector<Vertex::Mesh> vertices;
            std::vector<uint32_t> indices;
            unsigned int materialIndex{0u};
        };
        std::vector<SubMeshBuild> subMeshes;

        std::function<void(const aiNode*, const glm::mat4&)> collectNodes =
            [&](const aiNode* node, const glm::mat4& parentXf) {
                const glm::mat4 worldXf = parentXf * Detail::aiToGlmMat4(node->mTransformation);
                for (unsigned int m = 0; m < node->mNumMeshes; ++m) {
                    const aiMesh* mesh = scene->mMeshes[node->mMeshes[m]];
                    if (!mesh || mesh->mNumVertices == 0u || mesh->mNumFaces == 0u) continue;
                    SubMeshBuild sb{};
                    sb.materialIndex = mesh->mMaterialIndex;
                    Detail::extractMeshData(mesh, worldXf, sb.vertices, sb.indices);
                    if (!sb.vertices.empty() && !sb.indices.empty()) {
                        subMeshes.push_back(std::move(sb));
                    }
                }
                for (unsigned int c = 0; c < node->mNumChildren; ++c) {
                    collectNodes(node->mChildren[c], worldXf);
                }
            };

        collectNodes(scene->mRootNode, glm::mat4(1.0f));
        LYNN_ASSERT(!subMeshes.empty(), "ModelLoader", "loadModel", "Model has no triangle meshes: " + modelPath);

        if (normalizeToUnitSize) {
            glm::vec3 minP = subMeshes.front().vertices.front().position;
            glm::vec3 maxP = minP;
            for (const auto& sb : subMeshes) {
                for (const auto& v : sb.vertices) {
                    minP = glm::min(minP, v.position);
                    maxP = glm::max(maxP, v.position);
                }
            }
            const glm::vec3 center = 0.5f * (minP + maxP);
            const glm::vec3 extent = maxP - minP;
            const float maxAxis = std::max({extent.x, extent.y, extent.z, 1e-6f});
            const float scale = 1.8f / maxAxis;
            for (auto& sb : subMeshes) {
                for (auto& v : sb.vertices) {
                    v.position = (v.position - center) * scale;
                }
            }
        }

        flecs::entity prefab = world.prefab(prefabName.c_str());
        ModelAssetManifest manifest{};
        std::unordered_map<std::string, flecs::entity> texCache;

        // Pre-parse materials
        std::vector<Component::Material> parsedMaterials(scene->mNumMaterials);
        for (unsigned int i = 0; i < scene->mNumMaterials; ++i) {
            const aiMaterial* aim = scene->mMaterials[i];
            Component::Material mat{};

            aiColor4D baseColor(1.0f, 1.0f, 1.0f, 1.0f);
            if (aim->Get(AI_MATKEY_BASE_COLOR, baseColor) == AI_SUCCESS ||
                aim->Get(AI_MATKEY_COLOR_DIFFUSE, baseColor) == AI_SUCCESS) {
                mat.albedo = glm::vec4(baseColor.r, baseColor.g, baseColor.b, baseColor.a);
            }

            aiColor3D emissive(0.0f, 0.0f, 0.0f);
            if (aim->Get(AI_MATKEY_COLOR_EMISSIVE, emissive) == AI_SUCCESS) {
                mat.emission = glm::vec4(emissive.r, emissive.g, emissive.b, 1.0f);
            }

            float roughness = 0.5f;
            if (aim->Get(AI_MATKEY_ROUGHNESS_FACTOR, roughness) == AI_SUCCESS) {
                mat.roughness = std::clamp(roughness, 0.04f, 1.0f);
            }
            float metallic = 0.0f;
            if (aim->Get(AI_MATKEY_METALLIC_FACTOR, metallic) == AI_SUCCESS) {
                mat.metallic = std::clamp(metallic, 0.0f, 1.0f);
            }

            // Slot 0: BaseColor / Albedo (sRGB)
            flecs::entity albedoTex = Detail::loadMaterialTexture(
                world, scene, aim, aiTextureType_BASE_COLOR, VK_FORMAT_R8G8B8A8_SRGB, modelDir, prefabName, texCache, manifest);
            if (!albedoTex.is_valid()) {
                albedoTex = Detail::loadMaterialTexture(
                    world, scene, aim, aiTextureType_DIFFUSE, VK_FORMAT_R8G8B8A8_SRGB, modelDir, prefabName, texCache, manifest);
            }
            mat.textures[0] = albedoTex;

            // Slot 1: Normal map (Linear UNORM)
            flecs::entity normalTex = Detail::loadMaterialTexture(
                world, scene, aim, aiTextureType_NORMALS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, prefabName, texCache, manifest);
            if (!normalTex.is_valid()) {
                normalTex = Detail::loadMaterialTexture(
                    world, scene, aim, aiTextureType_NORMAL_CAMERA, VK_FORMAT_R8G8B8A8_UNORM, modelDir, prefabName, texCache, manifest);
            }
            mat.textures[1] = normalTex;

            // Slot 2: ORM / MetallicRoughness (glTF standard R=AO, G=Roughness, B=Metallic)
            flecs::entity roughTex = Detail::loadMaterialTexture(
                world, scene, aim, aiTextureType_DIFFUSE_ROUGHNESS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, prefabName, texCache, manifest);
            if (!roughTex.is_valid()) {
                roughTex = Detail::loadMaterialTexture(
                    world, scene, aim, aiTextureType_UNKNOWN, VK_FORMAT_R8G8B8A8_UNORM, modelDir, prefabName, texCache, manifest);
            }
            if (!roughTex.is_valid()) {
                roughTex = Detail::loadMaterialTexture(
                    world, scene, aim, aiTextureType_METALNESS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, prefabName, texCache, manifest);
            }
            mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Orm)] = roughTex;

            // Slot 3: Specular tint / level (sRGB)
            mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Specular)] = Detail::loadMaterialTexture(
                world, scene, aim, aiTextureType_SPECULAR, VK_FORMAT_R8G8B8A8_SRGB, modelDir, prefabName, texCache, manifest);

            // Slot 6: Emission (sRGB)
            mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Emission)] = Detail::loadMaterialTexture(
                world, scene, aim, aiTextureType_EMISSIVE, VK_FORMAT_R8G8B8A8_SRGB, modelDir, prefabName, texCache, manifest);

            parsedMaterials[i] = mat;
        }

        // Register each submesh geometry (optionally with QEM LOD0..LOD3!) and attach prefab children
        for (size_t i = 0; i < subMeshes.size(); ++i) {
            const std::string geoName = prefabName + "::SubMesh_" + std::to_string(i);
            flecs::entity geoEntity = autoGenerateLods
                ? registerMeshGeometryAutoLod(
                    world, geoName,
                    Shape::MeshData{std::move(subMeshes[i].vertices), std::move(subMeshes[i].indices)},
                    lodCfg, false)
                : registerMeshGeometry(
                    world, geoName,
                    std::move(subMeshes[i].vertices), std::move(subMeshes[i].indices), false);
            manifest.registeredGeometries.push_back(geoEntity);

            const Component::Material mat = (subMeshes[i].materialIndex < parsedMaterials.size())
                ? parsedMaterials[subMeshes[i].materialIndex]
                : Component::Material{};

            const std::string childName = "SubMesh_" + std::to_string(i);
            world.prefab(childName.c_str())
                .child_of(prefab)
                .set<Component::Mesh>({.mesh = geoEntity, .pipeline = pipeEntity})
                .set<Component::Material>(mat);
        }

        prefab.set<ModelAssetManifest>(std::move(manifest));
        #ifdef LYNN_DEBUG
        LYNN_LOGI("ModelLoader", "loadModel",
            prefabName + " submeshes=" + std::to_string(subMeshes.size()) +
            " textures=" + std::to_string(texCache.size()));
        #endif
        return prefab;
    }

    // Releases ALL GPU geometries (BLAS + vertex/index ranges) and GPU textures associated with a loaded model prefab,
    // and destroys the prefab hierarchy itself. Zero VMA leaks across repeated load/unload cycles!
    inline void unloadModel(flecs::world& world, const std::string& prefabName) {
        ScopedRootScope root(world);
        flecs::entity prefab = world.lookup(prefabName.c_str());
        if (!prefab.is_valid()) return;

        if (const auto* manifest = prefab.try_get<ModelAssetManifest>()) {
            auto& ch = GetChannel(world);
            for (const auto& geo : manifest->registeredGeometries) {
                if (geo.is_valid()) {
                    ch.send(EcsRequest::UnregisterMeshGeometry{geo.id()});
                    geo.destruct();
                }
            }
            for (const auto& tex : manifest->registeredTextures) {
                if (tex.is_valid()) {
                    ch.send(EcsRequest::UnregisterTexture{tex.id()});
                    tex.destruct();
                }
            }
        }
        prefab.destruct();
    }

} // namespace Lynn::Assets
