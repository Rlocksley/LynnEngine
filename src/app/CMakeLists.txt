add_library(lynn_app STATIC
    App.cpp
)

target_include_directories(lynn_app PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(lynn_app PUBLIC
    lynn_core
    lynn_component
    lynn_shape
    lynn_proctex
    lynn_physics
)

target_compile_features(lynn_app PUBLIC cxx_std_20)
