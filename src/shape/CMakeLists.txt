add_library(lynn_shape STATIC
    Shape.cpp
    ProceduralShapes.cpp
    MeshSimplifier.cpp
)

target_include_directories(lynn_shape PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(lynn_shape PUBLIC
    lynn_core
)

target_compile_features(lynn_shape PUBLIC cxx_std_20)
