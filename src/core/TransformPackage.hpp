#pragma once

#include "Global.hpp"
#include "Constant.hpp"
#include "Buffer.hpp"
#include "Command.hpp"
#include "DescriptorSet.hpp"
#include "ComputePipeline.hpp"
#include "DirtyTracker.hpp"
#include "PagedSparseMap.hpp"
#include "TripleBuffer.hpp"
#include "Channel.hpp"
#include "instance/TransformInstance.hpp"

namespace Lynn::Core {

    constexpr TransformId IDENTITY_TRANSFORM_ID = 0u;

    class TransformPackage {
    public:
        explicit TransformPackage(uint32_t maxTransforms)
            : instanceBuffer_(maxTransforms, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT),
              transformBuffer_(maxTransforms, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
            createTransferPipe();

            const TransformId id0 = transformBuffer_.allocate();
            LYNN_ASSERT(id0 == IDENTITY_TRANSFORM_ID, "TransformPackage", "TransformPackage", "Identity slot must be 0.");
            transforms_.resize(1);
            transforms_[IDENTITY_TRANSFORM_ID] = Transform{};
            dirty_.mark(IDENTITY_TRANSFORM_ID);
        }

        const SlotBuffer<Transform>& getTransformBuffer() const { return transformBuffer_; }

        TransformId getTransformId(TransformEntity e) const {
            const TransformId id = entityToId_.get(e);
            LYNN_ASSERT(id != entityToId_.kInvalid, "TransformPackage", "getTransformId",
                "Unknown TransformEntity: " + std::to_string(e));
            return id;
        }

        TransformId getLocalTransformId(TransformEntity e) const {
            const TransformId id = entityToLocalId_.get(e);
            return (id == entityToLocalId_.kInvalid) ? IDENTITY_TRANSFORM_ID : id;
        }

        bool hasTransform(TransformEntity e) const { return entityToId_.contains(e); }

        void createTransform(TransformEntity e, const Component::Transform& comp) {
            TransformId id = entityToId_.get(e);
            if (id == entityToId_.kInvalid) {
                id = transformBuffer_.allocate();
                if (id >= transforms_.size()) transforms_.resize(static_cast<size_t>(id) + 1);
                entityToId_.set(e, id);
            }
            transforms_[id] = Transform(comp);
            dirty_.mark(id);
            anyChanged_ = true;
        }

        void destroyTransform(TransformEntity e) {
            const TransformId id = entityToId_.get(e);
            if (id == entityToId_.kInvalid) return;
            transformBuffer_.free(id);
            entityToId_.erase(e);
            dirty_.cancel(id);
            anyChanged_ = true;
        }

        void createLocalTransform(TransformEntity e, const Component::Transform& comp) {
            TransformId id = entityToLocalId_.get(e);
            if (id == entityToLocalId_.kInvalid) {
                id = transformBuffer_.allocate();
                if (id >= transforms_.size()) transforms_.resize(static_cast<size_t>(id) + 1);
                entityToLocalId_.set(e, id);
            }
            transforms_[id] = Transform(comp);
            dirty_.mark(id);
            anyChanged_ = true;
        }

        void destroyLocalTransform(TransformEntity e) {
            const TransformId id = entityToLocalId_.get(e);
            if (id == entityToLocalId_.kInvalid) return;
            transforms_[id] = Transform{};
            dirty_.mark(id);
            transformBuffer_.free(id);
            entityToLocalId_.erase(e);
            anyChanged_ = true;
        }

        bool updateTransforms(
            TripleBuffer<std::vector<EcsRequest::UpdateTransform>>& worldBuf,
            TripleBuffer<std::vector<EcsRequest::UpdateMeshTransform>>& meshBuf) {
            bool moved = false;
            if (worldBuf.update()) {
                for (const auto& u : worldBuf.read_slot()) {
                    const TransformId id = entityToId_.get(u.entity);
                    if (id == entityToId_.kInvalid) continue;
                    transforms_[id] = Transform(u.transform);
                    dirty_.mark(id);
                    moved = true;
                }
            }
            if (meshBuf.update()) {
                for (const auto& u : meshBuf.read_slot()) {
                    const TransformId id = entityToLocalId_.get(u.entity);
                    if (id == entityToLocalId_.kInvalid) continue;
                    transforms_[id] = Transform(u.transform);
                    dirty_.mark(id);
                    moved = true;
                }
            }
            if (moved) anyChanged_ = true;
            return moved;
        }

        bool consumeChangedFlag() {
            const bool c = anyChanged_;
            anyChanged_ = false;
            return c;
        }

        void collectDirty(uint32_t frameIndex) {
            dirty_.collect([&](TransformId id) {
                instanceBuffer_.push_back(frameIndex, TransformInstance{transforms_[id], id});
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

    private:
        void createTransferPipe() {
            transferDescrSet_
                .addStorageBuffer(0u, instanceBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
                .addStorageBuffer(1u, transformBuffer_, VK_SHADER_STAGE_COMPUTE_BIT)
                .addPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(uint32_t))
                .build();

            transferPipe_.create(transferDescrSet_.getVkPipelineLayout(), ComputePipelineConfig{
                .name = "transform_transfer",
                .computeShader = "shader/transform_transfer.comp.spv"
            });
        }

        DualBuffer<TransformInstance> instanceBuffer_;
        SlotBuffer<Transform> transformBuffer_;
        DescriptorSet transferDescrSet_;
        ComputePipeline transferPipe_;

        PagedSparseMap<TransformEntity, TransformId> entityToId_;
        PagedSparseMap<TransformEntity, TransformId> entityToLocalId_;
        std::vector<Transform> transforms_;
        DirtyTracker<TransformId> dirty_{MAX_FRAMES_IN_FLIGHT};
        uint32_t instanceBufferSize_{0u};
        bool anyChanged_{false};
    };

} // namespace Lynn::Core
