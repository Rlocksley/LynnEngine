add_custom_target(lynn_copy_runtime_assets ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shader"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/shader" "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/shader"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/asset"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/asset" "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/asset"
)

function(lynn_add_example target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE lynn_app)
    target_compile_features(${target} PRIVATE cxx_std_20)
    add_dependencies(${target} lynn_copy_runtime_assets)
endfunction()

lynn_add_example(hello_world     hello_world.cpp)
lynn_add_example(hello_assimp    hello_assimp.cpp)
lynn_add_example(multi_pipe_rt   multi_pipe_rt.cpp)
lynn_add_example(rt_soak_test    rt_soak_test.cpp)
lynn_add_example(lynn_demo       lynn_demo.cpp)
lynn_add_example(proctex_gallery proctex_gallery.cpp)
lynn_add_example(lod_showcase           lod_showcase.cpp)
lynn_add_example(deform_showcase        deform_showcase.cpp)
lynn_add_example(skeleton_showcase      skeleton_showcase.cpp)
lynn_add_example(streaming_showcase     streaming_showcase.cpp)
lynn_add_example(physics_showcase       physics_showcase.cpp)
lynn_add_example(streaming_physics_soak streaming_physics_soak.cpp)
