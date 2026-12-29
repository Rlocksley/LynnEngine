#pragma once

#include "Global.hpp"

namespace Lynn::Core {

    inline thread_local VkDescriptorPool gActiveDescriptorPool{VK_NULL_HANDLE};

    // Dedicated RAII VkDescriptorPool owned by one RenderScene (Dual-World ready, UPDATE_AFTER_BIND enabled).
    class SceneDescriptorPool {
    public:
        SceneDescriptorPool(uint32_t maxSets,
                            uint32_t maxUniforms,
                            uint32_t maxStorages,
                            uint32_t maxSamplers,
                            uint32_t maxStorageImages,
                            uint32_t maxAccelStructs);
        ~SceneDescriptorPool();

        SceneDescriptorPool(const SceneDescriptorPool&) = delete;
        SceneDescriptorPool& operator=(const SceneDescriptorPool&) = delete;

        VkDescriptorPool get() const { return pool_; }

    private:
        VkDescriptorPool pool_{VK_NULL_HANDLE};
    };

    class ScopedDescriptorPool {
    public:
        explicit ScopedDescriptorPool(VkDescriptorPool newPool)
            : previous_(gActiveDescriptorPool) {
            gActiveDescriptorPool = newPool;
        }
        ~ScopedDescriptorPool() {
            gActiveDescriptorPool = previous_;
        }
        ScopedDescriptorPool(const ScopedDescriptorPool&) = delete;
        ScopedDescriptorPool& operator=(const ScopedDescriptorPool&) = delete;

    private:
        VkDescriptorPool previous_{VK_NULL_HANDLE};
    };

} // namespace Lynn::Core
