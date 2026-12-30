add_library(lynn_proctex STATIC
    ProcTex.cpp
)

target_include_directories(lynn_proctex PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(lynn_proctex PUBLIC
    lynn_core
)

target_compile_features(lynn_proctex PUBLIC cxx_std_20)
