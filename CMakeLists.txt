cmake_minimum_required(VERSION 3.20)

project(LynnEngine VERSION 1.0 LANGUAGES CXX)

if(MSVC)
    add_compile_options(/bigobj /W3)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LYNN_ENABLE_VALIDATION "Enable Vulkan validation layers and LYNN_DEBUG logging" ON)
if(LYNN_ENABLE_VALIDATION)
    add_compile_definitions(LYNN_DEBUG)
endif()

find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glm REQUIRED)
find_package(flecs REQUIRED)
find_package(Jolt REQUIRED)
find_package(assimp REQUIRED)
find_package(meshoptimizer CONFIG REQUIRED)

add_subdirectory(src/core)
add_subdirectory(src/component)
add_subdirectory(src/shape)
add_subdirectory(src/proctex)
add_subdirectory(src/physics)
add_subdirectory(src/app)
add_subdirectory(examples)
