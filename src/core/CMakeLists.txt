add_library(lynn_core STATIC
    Allocator.cpp
    ClasPtlasPackage.cpp
    ClusterDagBuilder.cpp
    CameraPackage.cpp
    ComputePipeline.cpp
    Core.cpp
    DeformPackage.cpp
    DescriptorPool.cpp
    DescriptorSet.cpp
    Device.cpp
    Fence.cpp
    Input.cpp
    Instance.cpp
    PhysicalDevice.cpp
    PipelineBase.cpp
    PostProcessPackage.cpp
    Queue.cpp
    RayTracingPipelinePackage.cpp
    Renderer.cpp
    RenderScene.cpp
    Semaphore.cpp
    Shader.cpp
    SkeletonPackage.cpp
    Surface.cpp
    Swapchain.cpp
    Texture.cpp
    Time.cpp
    Window.cpp
)

target_include_directories(lynn_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(lynn_core PUBLIC
    Vulkan::Vulkan
    glm::glm
    glfw
    flecs::flecs
    assimp::assimp
    meshoptimizer::meshoptimizer
)

target_compile_features(lynn_core PUBLIC cxx_std_20)
