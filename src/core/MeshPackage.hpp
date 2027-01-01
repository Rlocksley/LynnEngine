#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "ComputePipeline.hpp"
#include "DirtyTracker.hpp"
#include "instance/MeshInstance.hpp"
#include "flecs.h"

namespace Lynn::Core {

    class MeshPackage {
    public:
        using MeshEntity = flecs::entity_t;

        explicit MeshPackage(uint32_t maxMeshes)
            : instanceBuffer_(maxMeshes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
              meshBuffer_(maxMeshes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
            // Zero-initialize MeshBuffer across all frame slots so invalid slots always read valid == 0
            Command initCmd;
            initCmd.begin();
            for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
                vkCmdFillBuffer(initCmd.vkCommandBuffer, meshBuffer_.getVkBuffer(f), 0u, VK_WHOLE_SIZE, 0u);
            }
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(initCmd.vkCommandBuffer, &dep);
            initCmd.end();
            initCmd.submit();
            initCmd.waitForFence();

            createTransferPipe();
        }

        MeshId createMesh(MeshEntity entity, uint32_t pipeId, uint32_t transformId,
                        uint32_t localTransformId, uint32_t geoInfoId,
                        const Material& material, uint32_t flags, uint8_t visibilityMask,
                        uint32_t lodClampAndFlags = 0x00000700u,
                        float lodBias = 0.0f,
                        float cullScreenRadius = -1.0f,
                        float shadowCullScale = 0.35f,
                        uint32_t skeletonSlot = INVALID_INDEX,
                        uint32_t boneNodeIndex = INVALID_INDEX,
                        uint32_t ptlasPartition = PTLAS_DYNAMIC_PARTITION) {
            Mesh gpuMesh(material, transformId, localTransformId, pipeId, geoInfoId, flags, visibilityMask,
                         lodClampAndFlags, lodBias, cullScreenRadius, shadowCullScale,
                         skeletonSlot, boneNodeIndex, ptlasPartition);
            MeshId id = 0u;
            const auto it = entityToMeshId_.find(entity);
            if (it == entityToMeshId_.end()) {
                id = meshBuffer_.allocate();
                entityToMeshId_[entity] = id;
                if (id >= meshes_.size()) {
                    meshes_.resize(static_cast<size_t>(id) + 1);
                    alive_.resize(static_cast<size_t>(id) + 1, false);
                }
                meshes_[id] = gpuMesh;
                alive_[id] = true;
                dirty_.mark(id);
            } else {
                id = it->second;
                meshes_[id] = gpuMesh;
                alive_[id] = true;
                dirty_.mark(id);
            }
            anyChanged_ = true;
            if ((flags & MESH_FLAG_IS_STATIC) != 0u) {
                staticChanged_ = true;
            }
            return id;
        }

        // Returns the previous PTLAS partition of the destroyed mesh so per-partition dirtying works in O(1)
        uint32_t destroyMesh(MeshEntity entity) {
            const auto it = entityToMeshId_.find(entity);
            if (it == entityToMeshId_.end()) return INVALID_INDEX;
            const MeshId id = it->second;
            const uint32_t oldPart = meshes_[id].ptlasPartition;
            if ((meshes_[id].flags & MESH_FLAG_IS_STATIC) != 0u) {
                staticChanged_ = true;
            }
            entityToMeshId_.erase(it);
            meshBuffer_.free(id);
            // Preserve oldPart in dead slot (valid == 0) so ptlas_build_instances clears ONLY that partition!
            Mesh dead{};
            dead.ptlasPartition = oldPart;
            meshes_[id] = dead;
            alive_[id]  = false;
            dirty_.mark(id);
            anyChanged_ = true;
            return oldPart;
        }

        bool hasMesh(MeshEntity entity) const {
            return entityToMeshId_.find(entity) != entityToMeshId_.end();
        }

        MeshId getMeshId(MeshEntity entity) const {
            const auto it = entityToMeshId_.find(entity);
            return (it != entityToMeshId_.end()) ? it->second : INVALID_INDEX;
        }

        uint32_t getMeshGeometryInfoId(MeshEntity entity) const {
            const auto it = entityToMeshId_.find(entity);
            return (it != entityToMeshId_.end()) ? meshes_[it->second].geometryInfoId : INVALID_INDEX;
        }

        void setMeshFlagsBit(MeshEntity entity, uint32_t flagBit, bool enable) {
            const auto it = entityToMeshId_.find(entity);
            if (it == entityToMeshId_.end()) return;
            const MeshId id = it->second;
            const uint32_t prev = meshes_[id].flags;
            const uint32_t next = enable ? (prev | flagBit) : (prev & ~flagBit);
            if (next == prev) return;
            meshes_[id].flags = next;
            if (enable && (flagBit & MESH_FLAG_DEFORMABLE) != 0u) {
                meshes_[id].ptlasPartition = PTLAS_DYNAMIC_PARTITION;
                staticChanged_ = true;
            }
            dirty_.mark(id);
            anyChanged_ = true;
        }

        // O(1) warm-slot visibility toggle: returns affected PTLAS partition (or INVALID_INDEX if unchanged)
        uint32_t setMeshVisibility(MeshEntity entity, bool visible, uint8_t maskOverride = 0u) {
            const auto it = entityToMeshId_.find(entity);
            if (it == entityToMeshId_.end()) return INVALID_INDEX;
            const MeshId id = it->second;
            const uint32_t prevFlags = meshes_[id].flags;
            const uint32_t nextFlags = visible ? (prevFlags & ~MESH_FLAG_HIDDEN) : (prevFlags | MESH_FLAG_HIDDEN);
            const uint32_t nextMask  = (maskOverride != 0u) ? static_cast<uint32_t>(maskOverride) : meshes_[id].visibilityMask;
            if (nextFlags == prevFlags && nextMask == meshes_[id].visibilityMask) {
                return INVALID_INDEX;
            }
            meshes_[id].flags          = nextFlags;
            meshes_[id].visibilityMask = nextMask;
            dirty_.mark(id);
            anyChanged_ = true;
            if ((nextFlags & MESH_FLAG_IS_STATIC) != 0u) {
                staticChanged_ = true;
            }
            return meshes_[id].ptlasPartition;
        }

        uint32_t getMeshPtlasPartition(MeshEntity entity) const {
            const auto it = entityToMeshId_.find(entity);
            return (it != entityToMeshId_.end()) ? meshes_[it->second].ptlasPartition : INVALID_INDEX;
        }

        bool consumeChangedFlag() {
            const bool c = anyChanged_;
            anyChanged_ = false;
            return c;
        }

        bool consumeStaticChangedFlag() {
            const bool c = staticChanged_;
            staticChanged_ = false;
            return c;
        }

        void collectDirty(uint32_t frameIndex) {
            dirty_.collect([&](MeshId id) {
                instanceBuffer_.push_back(frameIndex, MeshInstance{alive_[id] ? meshes_[id] : Mesh{}, id});
            });
        }

        void copy(uint32_t frameIndex, const Command& cmd) {
            if ((instanceBufferSize_ = instanceBuffer_.sizeCpu(frameIndex)) == 0u) return;
            instanceBuffer_.copyToGpu(frameIndex, cmd);
        }

        void transfer(uint32_t frameIndex, const Command& cmd) const {
            if (instanceBufferSize_ == 0u) return;
            vkCmdBindPipeline(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, transferPipe_.getVkPipeline());
            vkCmdPushConstants(cmd.vkCommandBuffer, transferDescrSet_.getVkPipelineLayout(),
                VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t), &instanceBufferSize_);
            const VkDescriptorSet ds = transferDescrSet_.getVkDescriptorSet(frameIndex);
            vkCmdBindDescriptorSets(cmd.vkCommandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                transferDescrSet_.getVkPipelineLayout(), 0u, 1u, &ds, 0u, nullptr);
            vkCmdDispatch(cmd.vkCommandBuffer, (instanceBufferSize_ + 63u) / 64u, 1u, 1u);
        }

        const SlotBuffer<Mesh>& getMeshBuffer() const { return meshBuffer_; }
        uint32_t getMeshHighWater() const { return meshBuffer_.size(); }

    private:
        void createTransferPipe() {
            transferDescrSet_
                .addStorageBuffer(0u, instanceBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
                .addStorageBuffer(1u, meshBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
                .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t))
                .build();

            transferPipe_.create(transferDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
                .name = "mesh_transfer",
                .computeShader = "shader/mesh_transfer.comp.spv"
            });
        }

        DualBuffer<MeshInstance> instanceBuffer_;
        SlotBuffer<Mesh> meshBuffer_;
        DescriptorSet transferDescrSet_;
        ComputePipeline transferPipe_;

        std::unordered_map<MeshEntity, MeshId> entityToMeshId_;
        std::vector<Mesh> meshes_;
        std::vector<bool> alive_;
        DirtyTracker<MeshId> dirty_{MAX_FRAMES_IN_FLIGHT};
        uint32_t instanceBufferSize_{0u};
        bool anyChanged_{false};
        bool staticChanged_{false};
    };

} // namespace Lynn::Core
