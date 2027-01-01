#pragma once

#include "Global.hpp"
#include "ResourceHelpers.hpp"
#include "Vertex.hpp"
#include "Texture.hpp"
#include "ClusterDagBuilder.hpp"
#include "component/Mesh.hpp"
#include "component/Skeleton.hpp"
#include "component/Material.hpp"
#include "component/Transform.hpp"
#include "shape/MeshSimplifier.hpp"
#include "flecs.h"

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>

namespace Lynn::Assets {

    struct ModelAssetManifest {
        std::vector<flecs::entity> registeredGeometries;
        std::vector<flecs::entity> registeredSkeletonGeometries;
        std::vector<flecs::entity> registeredTextures;
        flecs::entity              skeletonAsset{};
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

        inline Core::NodePose aiToNodePose(const aiMatrix4x4& m) {
            aiVector3D scaling, position;
            aiQuaternion rotation;
            m.Decompose(scaling, rotation, position);
            return Core::NodePose::fromTRS(
                glm::vec3(position.x, position.y, position.z),
                glm::normalize(glm::quat(rotation.w, rotation.x, rotation.y, rotation.z)),
                glm::vec3(scaling.x, scaling.y, scaling.z));
        }

        inline Core::NodePose sampleAnimChannel(
            const aiNodeAnim& ch, double tick, const Core::NodePose& rest) {
            Core::NodePose pose = rest;
            if (ch.mNumPositionKeys > 0u) {
                uint32_t i = 0u;
                while (i + 1u < ch.mNumPositionKeys && ch.mPositionKeys[i + 1u].mTime <= tick) ++i;
                glm::vec3 v(ch.mPositionKeys[i].mValue.x, ch.mPositionKeys[i].mValue.y, ch.mPositionKeys[i].mValue.z);
                if (i + 1u < ch.mNumPositionKeys) {
                    const double span = ch.mPositionKeys[i + 1u].mTime - ch.mPositionKeys[i].mTime;
                    const float a = (span > 1e-9)
                        ? std::clamp(static_cast<float>((tick - ch.mPositionKeys[i].mTime) / span), 0.0f, 1.0f)
                        : 0.0f;
                    const auto& n = ch.mPositionKeys[i + 1u].mValue;
                    v = glm::mix(v, glm::vec3(n.x, n.y, n.z), a);
                }
                pose.position = glm::vec4(v, 0.0f);
            }
            if (ch.mNumRotationKeys > 0u) {
                uint32_t i = 0u;
                while (i + 1u < ch.mNumRotationKeys && ch.mRotationKeys[i + 1u].mTime <= tick) ++i;
                const auto& q0 = ch.mRotationKeys[i].mValue;
                glm::quat q(q0.w, q0.x, q0.y, q0.z);
                if (i + 1u < ch.mNumRotationKeys) {
                    const double span = ch.mRotationKeys[i + 1u].mTime - ch.mRotationKeys[i].mTime;
                    const float a = (span > 1e-9)
                        ? std::clamp(static_cast<float>((tick - ch.mRotationKeys[i].mTime) / span), 0.0f, 1.0f)
                        : 0.0f;
                    const auto& q1 = ch.mRotationKeys[i + 1u].mValue;
                    q = glm::slerp(q, glm::quat(q1.w, q1.x, q1.y, q1.z), a);
                }
                pose.rotation = glm::normalize(q);
            }
            if (ch.mNumScalingKeys > 0u) {
                uint32_t i = 0u;
                while (i + 1u < ch.mNumScalingKeys && ch.mScalingKeys[i + 1u].mTime <= tick) ++i;
                glm::vec3 v(ch.mScalingKeys[i].mValue.x, ch.mScalingKeys[i].mValue.y, ch.mScalingKeys[i].mValue.z);
                if (i + 1u < ch.mNumScalingKeys) {
                    const double span = ch.mScalingKeys[i + 1u].mTime - ch.mScalingKeys[i].mTime;
                    const float a = (span > 1e-9)
                        ? std::clamp(static_cast<float>((tick - ch.mScalingKeys[i].mTime) / span), 0.0f, 1.0f)
                        : 0.0f;
                    const auto& n = ch.mScalingKeys[i + 1u].mValue;
                    v = glm::mix(v, glm::vec3(n.x, n.y, n.z), a);
                }
                pose.scale = glm::vec4(v, 0.0f);
            }
            return pose;
        }

        inline uint32_t defaultAssimpFlags() {
            return aiProcess_Triangulate
                 | aiProcess_GenSmoothNormals
                 | aiProcess_CalcTangentSpace
                 | aiProcess_JoinIdenticalVertices
                 | aiProcess_ImproveCacheLocality
                 | aiProcess_SortByPType
                 | aiProcess_FlipUVs; // Right-Handed Y-Up with Vulkan top-left UV origin
        }

        inline uint32_t skeletonAssimpFlags() {
            return defaultAssimpFlags() | aiProcess_LimitBoneWeights;
        }

        inline glm::vec4 computeTangent4(
            const aiMesh* mesh, uint32_t v, const glm::vec3& normal,
            const glm::mat3& upper3, bool flipWinding) {
            if (mesh->HasTangentsAndBitangents()) {
                glm::vec3 t = upper3 * glm::vec3(mesh->mTangents[v].x, mesh->mTangents[v].y, mesh->mTangents[v].z);
                glm::vec3 b = upper3 * glm::vec3(mesh->mBitangents[v].x, mesh->mBitangents[v].y, mesh->mBitangents[v].z);
                const float tLen = glm::length(t);
                t = (tLen > 1e-6f) ? (t / tLen) : glm::vec3(1.0f, 0.0f, 0.0f);
                t = t - normal * glm::dot(normal, t);
                const float orthoLen = glm::length(t);
                t = (orthoLen > 1e-6f) ? (t / orthoLen) : glm::vec3(1.0f, 0.0f, 0.0f);
                float handedness = (glm::dot(glm::cross(normal, t), b) < 0.0f) ? -1.0f : 1.0f;
                if (flipWinding) handedness = -handedness;
                return glm::vec4(t, handedness);
            }
            const glm::vec3 up = (std::abs(normal.y) < 0.999f)
                ? glm::vec3(0.0f, 1.0f, 0.0f)
                : glm::vec3(1.0f, 0.0f, 0.0f);
            return glm::vec4(glm::normalize(glm::cross(up, normal)), 1.0f);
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
            for (unsigned int v = 0u; v < mesh->mNumVertices; ++v) {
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

                vert.tangent = computeTangent4(mesh, v, vert.normal, upper3, flipWinding);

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
            for (unsigned int f = 0u; f < mesh->mNumFaces; ++f) {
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
                    Core::TextureCpu cpu = Core::TextureCpu::fromMemory(
                        reinterpret_cast<const uint8_t*>(embedded->pcData),
                        static_cast<size_t>(embedded->mWidth),
                        format);
                    texEntity = registerTexture(world, entityName, std::move(cpu));
                } else {
                    const uint32_t w = embedded->mWidth;
                    const uint32_t h = embedded->mHeight;
                    std::shared_ptr<uint8_t[]> rgba(new uint8_t[static_cast<size_t>(w) * h * 4u]);
                    for (uint32_t i = 0u; i < w * h; ++i) {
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

        inline std::vector<Component::Material> parseSceneMaterials(
            flecs::world& world,
            const aiScene* scene,
            const std::filesystem::path& modelDir,
            const std::string& modelPrefix,
            std::unordered_map<std::string, flecs::entity>& texCache,
            ModelAssetManifest& manifest) {
            std::vector<Component::Material> parsedMaterials(scene->mNumMaterials);
            for (unsigned int i = 0u; i < scene->mNumMaterials; ++i) {
                const aiMaterial* aim = scene->mMaterials[i];
                Component::Material mat{};

                aiColor4D baseColor(1.0f, 1.0f, 1.0f, 1.0f);
                if (aim->Get(AI_MATKEY_BASE_COLOR, baseColor) == AI_SUCCESS ||
                    aim->Get(AI_MATKEY_COLOR_DIFFUSE, baseColor) == AI_SUCCESS) {
                    mat.albedo = glm::vec4(baseColor.r, baseColor.g, baseColor.b, baseColor.a);
                }

                aiColor3D emissive(0.0f, 0.0f, 0.0f);
                if (aim->Get(AI_MATKEY_COLOR_EMISSIVE, emissive) == AI_SUCCESS) {
                    const float eMag = std::max({emissive.r, emissive.g, emissive.b});
                    mat.emission = glm::vec4(emissive.r, emissive.g, emissive.b, (eMag > 1e-4f) ? 1.0f : 0.0f);
                }

                float roughness = 0.5f;
                if (aim->Get(AI_MATKEY_ROUGHNESS_FACTOR, roughness) == AI_SUCCESS) {
                    mat.roughness = std::clamp(roughness, 0.04f, 1.0f);
                }
                float metallic = 0.0f;
                if (aim->Get(AI_MATKEY_METALLIC_FACTOR, metallic) == AI_SUCCESS) {
                    mat.metallic = std::clamp(metallic, 0.0f, 1.0f);
                }

                flecs::entity albedoTex = loadMaterialTexture(
                    world, scene, aim, aiTextureType_BASE_COLOR, VK_FORMAT_R8G8B8A8_SRGB, modelDir, modelPrefix, texCache, manifest);
                if (!albedoTex.is_valid()) {
                    albedoTex = loadMaterialTexture(
                        world, scene, aim, aiTextureType_DIFFUSE, VK_FORMAT_R8G8B8A8_SRGB, modelDir, modelPrefix, texCache, manifest);
                }
                mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Albedo)] = albedoTex;

                flecs::entity normalTex = loadMaterialTexture(
                    world, scene, aim, aiTextureType_NORMALS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, modelPrefix, texCache, manifest);
                if (!normalTex.is_valid()) {
                    normalTex = loadMaterialTexture(
                        world, scene, aim, aiTextureType_NORMAL_CAMERA, VK_FORMAT_R8G8B8A8_UNORM, modelDir, modelPrefix, texCache, manifest);
                }
                mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Normal)] = normalTex;

                flecs::entity roughTex = loadMaterialTexture(
                    world, scene, aim, aiTextureType_DIFFUSE_ROUGHNESS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, modelPrefix, texCache, manifest);
                if (!roughTex.is_valid()) {
                    roughTex = loadMaterialTexture(
                        world, scene, aim, aiTextureType_UNKNOWN, VK_FORMAT_R8G8B8A8_UNORM, modelDir, modelPrefix, texCache, manifest);
                }
                if (!roughTex.is_valid()) {
                    roughTex = loadMaterialTexture(
                        world, scene, aim, aiTextureType_METALNESS, VK_FORMAT_R8G8B8A8_UNORM, modelDir, modelPrefix, texCache, manifest);
                }
                mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Orm)] = roughTex;

                mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Specular)] = loadMaterialTexture(
                    world, scene, aim, aiTextureType_SPECULAR, VK_FORMAT_R8G8B8A8_SRGB, modelDir, modelPrefix, texCache, manifest);

                mat.textures[static_cast<uint32_t>(MaterialTextureSlot::Emission)] = loadMaterialTexture(
                    world, scene, aim, aiTextureType_EMISSIVE, VK_FORMAT_R8G8B8A8_SRGB, modelDir, modelPrefix, texCache, manifest);

                parsedMaterials[i] = mat;
            }
            return parsedMaterials;
        }

        inline std::vector<std::string> bakeSceneAnimations(
            Core::AnimationLibrary& library,
            const Core::SkeletonAsset& registered,
            const std::string& skeletonName,
            const aiScene* scene,
            float bakeFrameRate) {
            std::vector<std::string> addedClips;
            const uint32_t nodeCount = registered.nodeCount();
            for (uint32_t a = 0u; a < scene->mNumAnimations; ++a) {
                const aiAnimation& anim = *scene->mAnimations[a];
                std::string animName = (anim.mName.length > 0u)
                    ? std::string(anim.mName.C_Str())
                    : ("Animation" + std::to_string(a));
                std::string clipName = skeletonName + "::" + animName;

                const double tps = (anim.mTicksPerSecond > 0.0) ? anim.mTicksPerSecond : 25.0;
                Core::AnimationClip clip{};
                clip.name       = clipName;
                clip.skeleton   = registered.id;
                clip.duration   = static_cast<float>(anim.mDuration / tps);
                clip.frameRate  = bakeFrameRate;
                clip.nodeCount  = nodeCount;
                clip.frameCount = std::max(1u, static_cast<uint32_t>(std::ceil(clip.duration * bakeFrameRate)) + 1u);

                std::vector<const aiNodeAnim*> channels(nodeCount, nullptr);
                for (uint32_t c = 0u; c < anim.mNumChannels; ++c) {
                    const uint32_t nodeIdx = registered.findNode(anim.mChannels[c]->mNodeName.C_Str());
                    if (nodeIdx != UINT32_MAX) channels[nodeIdx] = anim.mChannels[c];
                }

                clip.frames.resize(static_cast<size_t>(clip.frameCount) * nodeCount);
                for (uint32_t f = 0u; f < clip.frameCount; ++f) {
                    const double seconds = std::min(
                        static_cast<double>(f) / static_cast<double>(bakeFrameRate),
                        static_cast<double>(clip.duration));
                    for (uint32_t n = 0u; n < nodeCount; ++n) {
                        const Core::NodePose& rest = registered.nodes[n].rest;
                        clip.frames[static_cast<size_t>(f) * nodeCount + n] =
                            channels[n] ? sampleAnimChannel(*channels[n], seconds * tps, rest) : rest;
                    }
                }
                library.addClip(std::move(clip));
                addedClips.push_back(std::move(clipName));
            }
            return addedClips;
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

    inline flecs::entity registerMeshGeometryAutoLod(
        flecs::world& world,
        const std::string& name,
        const Shape::MeshData& lod0,
        const Shape::LodChainConfig& cfg = {},
        bool allowBlasUpdate = false) {
        return registerMeshLodChain(world, name, Shape::generateLodChain(lod0, cfg), allowBlasUpdate);
    }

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
                for (unsigned int m = 0u; m < node->mNumMeshes; ++m) {
                    const aiMesh* mesh = scene->mMeshes[node->mMeshes[m]];
                    if (mesh && mesh->mNumVertices > 0u && mesh->mNumFaces > 0u) {
                        Detail::extractMeshData(mesh, worldXf, allVertices, allIndices);
                    }
                }
                for (unsigned int c = 0u; c < node->mNumChildren; ++c) {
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

        struct SubMeshBuild {
            std::vector<Vertex::Mesh> vertices;
            std::vector<uint32_t> indices;
            unsigned int materialIndex{0u};
        };
        std::vector<SubMeshBuild> subMeshes;

        std::function<void(const aiNode*, const glm::mat4&)> collectNodes =
            [&](const aiNode* node, const glm::mat4& parentXf) {
                const glm::mat4 worldXf = parentXf * Detail::aiToGlmMat4(node->mTransformation);
                for (unsigned int m = 0u; m < node->mNumMeshes; ++m) {
                    const aiMesh* mesh = scene->mMeshes[node->mMeshes[m]];
                    if (!mesh || mesh->mNumVertices == 0u || mesh->mNumFaces == 0u) continue;
                    SubMeshBuild sb{};
                    sb.materialIndex = mesh->mMaterialIndex;
                    Detail::extractMeshData(mesh, worldXf, sb.vertices, sb.indices);
                    if (!sb.vertices.empty() && !sb.indices.empty()) {
                        subMeshes.push_back(std::move(sb));
                    }
                }
                for (unsigned int c = 0u; c < node->mNumChildren; ++c) {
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
        const auto parsedMaterials = Detail::parseSceneMaterials(world, scene, modelDir, prefabName, texCache, manifest);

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

    // ============================================================================
    //  loadSkeletonModel (1:1 LuEngine API Parity + RTX Mega Geometry Cluster-DAG)
    //
    //  Loads a rigged Assimp file (.gltf / .glb / .fbx), compacts the skeleton node
    //  hierarchy, bakes all embedded animation clips into WorldRenderBridge's
    //  AnimationLibrary ("<name>::<clipName>"), builds watertight bone-preserving
    //  Cluster-DAGs on the ECS/loader thread, and returns a Flecs prefab ("Skeleton::<name>").
    // ============================================================================
    inline flecs::entity loadSkeletonModel(
        flecs::world& world,
        const std::string& name,
        const std::string& filePath,
        const std::string& prefix = "Skeleton::",
        const std::string& pipelineName = "SkeletonPipe::Simple",
        const float bakeFrameRate = 30.0f) {
        ScopedRootScope root(world);
        LYNN_ASSERT(!name.empty() && !filePath.empty() && bakeFrameRate > 0.0f,
            "ModelLoader", "loadSkeletonModel", "Invalid arguments.");

        Assimp::Importer importer;
        const aiScene* scene = importer.ReadFile(filePath, Detail::skeletonAssimpFlags());
        LYNN_ASSERT(scene != nullptr && (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) == 0u && scene->mRootNode != nullptr,
            "ModelLoader", "loadSkeletonModel",
            "Assimp failed to import skeleton model '" + filePath + "': " + importer.GetErrorString());
        LYNN_ASSERT(scene->mNumMeshes > 0u,
            "ModelLoader", "loadSkeletonModel", "Model contains no meshes: " + filePath);

        const std::string prefabName = prefix + name;
        const flecs::entity pipeline = world.lookup(pipelineName.c_str());
        LYNN_ASSERT(pipeline.is_valid(), "ModelLoader", "loadSkeletonModel",
            "Skeleton pipeline entity not found: " + pipelineName);

        // 1. Flatten node tree (parents always precede children)
        struct FlatNode { const aiNode* node; int parent; };
        std::vector<FlatNode> flat;
        std::function<void(const aiNode*, int)> flatten = [&](const aiNode* node, int parent) {
            const int index = static_cast<int>(flat.size());
            flat.push_back({node, parent});
            for (uint32_t c = 0u; c < node->mNumChildren; ++c) {
                flatten(node->mChildren[c], index);
            }
        };
        flatten(scene->mRootNode, -1);

        // 2. Determine which nodes are required (all bones + unskinned mesh attach nodes + ancestors)
        std::unordered_set<std::string> boneNames;
        std::vector<bool> meshHasBones(scene->mNumMeshes, false);
        for (uint32_t m = 0u; m < scene->mNumMeshes; ++m) {
            meshHasBones[m] = scene->mMeshes[m]->HasBones();
            for (uint32_t b = 0u; b < scene->mMeshes[m]->mNumBones; ++b) {
                boneNames.insert(scene->mMeshes[m]->mBones[b]->mName.C_Str());
            }
        }
        LYNN_ASSERT(!boneNames.empty(), "ModelLoader", "loadSkeletonModel",
            "Model has no bones (use loadModel for static meshes): " + filePath);

        std::vector<bool> needed(flat.size(), false);
        for (size_t i = 0; i < flat.size(); ++i) {
            const aiNode* node = flat[i].node;
            if (boneNames.contains(node->mName.C_Str())) needed[i] = true;
            for (uint32_t k = 0u; k < node->mNumMeshes; ++k) {
                if (!meshHasBones[node->mMeshes[k]]) needed[i] = true;
            }
        }
        needed[0] = true;
        for (size_t i = flat.size(); i-- > 0;) {
            if (needed[i] && flat[i].parent >= 0) {
                needed[static_cast<size_t>(flat[i].parent)] = true;
            }
        }

        // 3. Build compacted SkeletonAsset
        Core::SkeletonAsset asset{};
        asset.name = name;
        std::vector<int> compactOf(flat.size(), -1);
        for (size_t i = 0; i < flat.size(); ++i) {
            if (!needed[i]) continue;
            Core::SkeletonNode node{};
            node.name   = flat[i].node->mName.C_Str();
            node.parent = (flat[i].parent >= 0) ? compactOf[static_cast<size_t>(flat[i].parent)] : -1;
            node.rest   = Detail::aiToNodePose(flat[i].node->mTransformation);
            compactOf[i] = static_cast<int>(asset.nodes.size());
            asset.nodeByName[node.name] = static_cast<uint32_t>(asset.nodes.size());
            asset.nodes.push_back(std::move(node));
        }
        LYNN_ASSERT(asset.nodes.size() <= Core::MAX_BONES_PER_SKELETON,
            "ModelLoader", "loadSkeletonModel",
            "Skeleton '" + name + "' requires " + std::to_string(asset.nodes.size()) +
            " nodes, MAX_BONES_PER_SKELETON is " + std::to_string(Core::MAX_BONES_PER_SKELETON));

        for (uint32_t m = 0u; m < scene->mNumMeshes; ++m) {
            for (uint32_t b = 0u; b < scene->mMeshes[m]->mNumBones; ++b) {
                const aiBone& bone = *scene->mMeshes[m]->mBones[b];
                Core::SkeletonNode& node = asset.nodes[asset.nodeByName.at(bone.mName.C_Str())];
                node.isBone      = true;
                node.inverseBind = Detail::aiToGlmMat4(bone.mOffsetMatrix);
            }
        }

        // 4. Register in WorldRenderBridge's AnimationLibrary and emit RegisterSkeletonAsset
        Core::AnimationLibrary& library = Core::GetAnimationLibrary(world);
        const Core::SkeletonAssetId skeletonId = library.addSkeleton(std::move(asset)).id;
        const Core::SkeletonAsset& registered  = library.skeleton(skeletonId);
        const flecs::entity assetEntity        = world.entity(("SkeletonAsset::" + name).c_str());
        GetChannel(world).send(EcsRequest::RegisterSkeletonAsset{assetEntity.id(), registered});

        // 5. Bake embedded animations
        const auto bakedClips = Detail::bakeSceneAnimations(library, registered, name, scene, bakeFrameRate);

        // 6. Materials + Geometry Cluster-DAGs + Prefab
        const std::filesystem::path modelDir = std::filesystem::path(filePath).parent_path();
        ModelAssetManifest manifest{};
        manifest.skeletonAsset = assetEntity;
        std::unordered_map<std::string, flecs::entity> texCache;
        const auto parsedMaterials = Detail::parseSceneMaterials(world, scene, modelDir, prefabName, texCache, manifest);

        const flecs::entity prefab = world.entity(prefabName.c_str())
            .add(flecs::Prefab)
            .add<Component::TransformGpu>()
            .set<Component::Skeleton>({assetEntity});

        std::vector<flecs::entity> geometryOf(scene->mNumMeshes);
        uint32_t totalSkinnedClusters = 0u;
        uint32_t maxSkinnedDagLevel   = 0u;

        auto createSubmeshGeometry = [&](uint32_t meshIndex) -> flecs::entity {
            if (geometryOf[meshIndex].is_valid()) return geometryOf[meshIndex];
            const aiMesh& src = *scene->mMeshes[meshIndex];
            const std::string meshName = (src.mName.length > 0u) ? std::string(src.mName.C_Str()) : "Mesh";
            const std::string geometryName = prefabName + "::Geometry_" + meshName + "_" + std::to_string(meshIndex);

            if (!meshHasBones[meshIndex]) {
                // Unskinned submesh attached rigidly to a bone -> static Triangle-CLAS Cluster-DAG (ZERO skinning!)
                std::vector<Vertex::Mesh> verts;
                std::vector<uint32_t> idxs;
                Detail::extractMeshData(&src, glm::mat4(1.0f), verts, idxs);
                flecs::entity geo = registerMeshGeometry(world, geometryName, std::move(verts), std::move(idxs), false);
                manifest.registeredGeometries.push_back(geo);
                geometryOf[meshIndex] = geo;
                return geo;
            }

            // Skinned submesh -> extract top-4 normalized bone weights + build bone-preserving Cluster-DAG on ECS thread!
            struct Influence { uint32_t bone{0u}; float weight{0.0f}; };
            std::vector<std::array<Influence, 4>> influences(src.mNumVertices);
            std::vector<uint8_t> influenceCount(src.mNumVertices, 0u);

            for (uint32_t b = 0u; b < src.mNumBones; ++b) {
                const aiBone& bone = *src.mBones[b];
                const uint32_t nodeIdx = registered.findNode(bone.mName.C_Str());
                if (nodeIdx == UINT32_MAX) continue;
                for (uint32_t w = 0u; w < bone.mNumWeights; ++w) {
                    const uint32_t v = bone.mWeights[w].mVertexId;
                    if (v >= src.mNumVertices) continue;
                    const float weight = bone.mWeights[w].mWeight;
                    auto& list     = influences[v];
                    uint8_t& count = influenceCount[v];
                    if (count < 4u) {
                        list[count++] = {nodeIdx, weight};
                    } else {
                        uint32_t weakest = 0u;
                        for (uint32_t k = 1u; k < 4u; ++k) {
                            if (list[k].weight < list[weakest].weight) weakest = k;
                        }
                        if (weight > list[weakest].weight) list[weakest] = {nodeIdx, weight};
                    }
                }
            }

            const glm::mat3 id3(1.0f);
            std::vector<Vertex::Skeleton> vertices;
            vertices.reserve(src.mNumVertices);
            for (uint32_t v = 0u; v < src.mNumVertices; ++v) {
                Vertex::Skeleton vert{};
                vert.position = glm::vec3(src.mVertices[v].x, src.mVertices[v].y, src.mVertices[v].z);
                if (src.HasNormals()) {
                    glm::vec3 n(src.mNormals[v].x, src.mNormals[v].y, src.mNormals[v].z);
                    const float nLen = glm::length(n);
                    vert.normal = (nLen > 1e-6f) ? (n / nLen) : glm::vec3(0.0f, 1.0f, 0.0f);
                } else {
                    vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                }
                vert.tangent = Detail::computeTangent4(&src, v, vert.normal, id3, false);
                if (src.HasVertexColors(0)) {
                    const aiColor4D& c = src.mColors[0][v];
                    vert.color = glm::vec4(c.r, c.g, c.b, c.a);
                } else {
                    vert.color = glm::vec4(1.0f);
                }
                if (src.HasTextureCoords(0)) {
                    vert.texCoord = glm::vec2(src.mTextureCoords[0][v].x, src.mTextureCoords[0][v].y);
                } else {
                    vert.texCoord = glm::vec2(0.0f);
                }

                float sum = 0.0f;
                for (uint32_t k = 0u; k < influenceCount[v]; ++k) sum += influences[v][k].weight;
                if (sum > 1e-6f) {
                    for (uint32_t k = 0u; k < influenceCount[v]; ++k) {
                        vert.bones[static_cast<int>(k)]   = static_cast<int32_t>(influences[v][k].bone);
                        vert.weights[static_cast<int>(k)] = influences[v][k].weight / sum;
                    }
                } else {
                    vert.bones[0]   = 0;
                    vert.weights[0] = 1.0f;
                }
                vertices.push_back(vert);
            }

            std::vector<uint32_t> indices;
            indices.reserve(static_cast<size_t>(src.mNumFaces) * 3u);
            for (uint32_t f = 0u; f < src.mNumFaces; ++f) {
                if (src.mFaces[f].mNumIndices != 3u) continue;
                indices.push_back(src.mFaces[f].mIndices[0]);
                indices.push_back(src.mFaces[f].mIndices[1]);
                indices.push_back(src.mFaces[f].mIndices[2]);
            }
            LYNN_ASSERT(!vertices.empty() && !indices.empty(),
                "ModelLoader", "loadSkeletonModel", "Imported skeleton mesh has no triangle geometry: " + meshName);

            Shape::SkeletonClusterDagCpu dag = Shape::buildSkeletonClusterDag(vertices, indices);
            totalSkinnedClusters += static_cast<uint32_t>(dag.clusters.size());
            maxSkinnedDagLevel    = std::max(maxSkinnedDagLevel, dag.maxDagLevel);

            const flecs::entity geometry = world.entity(geometryName.c_str());
            GetChannel(world).send(EcsRequest::RegisterSkeletonGeometry{
                geometry.id(), std::move(dag), 0.002f
            });
            manifest.registeredSkeletonGeometries.push_back(geometry);
            geometryOf[meshIndex] = geometry;
            return geometry;
        };

        auto createChild = [&](uint32_t meshIndex, uint32_t nodeIndex, const std::string& suffix) {
            const flecs::entity geometry = createSubmeshGeometry(meshIndex);
            const unsigned int matIdx = scene->mMeshes[meshIndex]->mMaterialIndex;
            const Component::Material mat = (matIdx < parsedMaterials.size())
                ? parsedMaterials[matIdx]
                : Component::Material{};
            const std::string childName = prefabName + "::" + suffix;
            world.entity(childName.c_str())
                .child_of(prefab)
                .set<Component::SkeletonMesh>({
                    .mesh      = geometry,
                    .pipeline  = pipeline,
                    .nodeIndex = nodeIndex
                })
                .set<Component::Material>(mat);
        };

        std::vector<bool> placed(scene->mNumMeshes, false);
        for (size_t i = 0; i < flat.size(); ++i) {
            const aiNode* node = flat[i].node;
            for (uint32_t k = 0u; k < node->mNumMeshes; ++k) {
                const uint32_t m = node->mMeshes[k];
                const std::string suffix = std::string(scene->mMeshes[m]->mName.C_Str()) + "_" +
                                           std::to_string(i) + "_" + std::to_string(m);
                if (meshHasBones[m]) {
                    if (placed[m]) continue;
                    placed[m] = true;
                    createChild(m, UINT32_MAX, suffix);
                } else {
                    placed[m] = true;
                    const uint32_t attachNode = (compactOf[i] >= 0) ? static_cast<uint32_t>(compactOf[i]) : 0u;
                    createChild(m, attachNode, suffix);
                }
            }
        }
        // Fallback: place any mesh referenced in mMeshes not visited via scene tree
        for (uint32_t m = 0u; m < scene->mNumMeshes; ++m) {
            if (placed[m]) continue;
            const std::string suffix = std::string(scene->mMeshes[m]->mName.C_Str()) + "_orphan_" + std::to_string(m);
            createChild(m, meshHasBones[m] ? UINT32_MAX : 0u, suffix);
        }

        prefab.set<ModelAssetManifest>(std::move(manifest));
        #ifdef LYNN_DEBUG
        LYNN_LOGI("ModelLoader", "loadSkeletonModel",
            prefabName + " nodes=" + std::to_string(registered.nodeCount()) +
            " clips=" + std::to_string(bakedClips.size()) +
            " submeshes=" + std::to_string(scene->mNumMeshes) +
            " clusters=" + std::to_string(totalSkinnedClusters) +
            " dagLevels=" + std::to_string(maxSkinnedDagLevel + 1u) +
            " textures=" + std::to_string(texCache.size()));
        #endif
        return prefab;
    }

    // Loads additional animation clips from a separate .gltf / .glb / .fbx onto an existing SkeletonAsset!
    inline std::vector<std::string> loadSkeletonAnimations(
        flecs::world& world,
        const std::string& skeletonName,
        const std::string& filePath,
        const float bakeFrameRate = 30.0f) {
        LYNN_ASSERT(!skeletonName.empty() && !filePath.empty() && bakeFrameRate > 0.0f,
            "ModelLoader", "loadSkeletonAnimations", "Invalid arguments.");

        Core::AnimationLibrary& library = Core::GetAnimationLibrary(world);
        const Core::SkeletonAsset* sk = library.findSkeleton(skeletonName);
        LYNN_ASSERT(sk != nullptr, "ModelLoader", "loadSkeletonAnimations",
            "Unknown skeleton (loadSkeletonModel first): " + skeletonName);

        Assimp::Importer importer;
        const aiScene* scene = importer.ReadFile(filePath, Detail::skeletonAssimpFlags());
        LYNN_ASSERT(scene != nullptr && scene->mNumAnimations > 0u,
            "ModelLoader", "loadSkeletonAnimations",
            "Failed to load animations from '" + filePath + "': " + importer.GetErrorString());

        const auto clips = Detail::bakeSceneAnimations(library, *sk, skeletonName, scene, bakeFrameRate);
        #ifdef LYNN_DEBUG
        LYNN_LOGI("ModelLoader", "loadSkeletonAnimations",
            skeletonName + " += " + std::to_string(clips.size()) + " clips from " + filePath);
        #endif
        return clips;
    }

    // Releases ALL GPU geometries (static, rigid, & skeleton Cluster-DAGs), textures, and skeleton assets
    // associated with a loaded model/skeleton prefab, and destroys the prefab hierarchy itself. Zero VMA leaks!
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
            for (const auto& sgeo : manifest->registeredSkeletonGeometries) {
                if (sgeo.is_valid()) {
                    ch.send(EcsRequest::UnregisterSkeletonGeometry{sgeo.id()});
                    sgeo.destruct();
                }
            }
            for (const auto& tex : manifest->registeredTextures) {
                if (tex.is_valid()) {
                    ch.send(EcsRequest::UnregisterTexture{tex.id()});
                    tex.destruct();
                }
            }
            if (manifest->skeletonAsset.is_valid()) {
                ch.send(EcsRequest::UnregisterSkeletonAsset{manifest->skeletonAsset.id()});
                manifest->skeletonAsset.destruct();
            }
        }
        prefab.destruct();
    }

} // namespace Lynn::Assets
