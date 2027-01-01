add_library(lynn_physics STATIC
    PhysicsLayers.hpp
    PhysicsComponents.hpp
    PhysicsCore.hpp
    PhysicsCore.cpp
    PhysicsShapes.hpp
    PhysicsRigidBodyModule.hpp
    PhysicsSensorModule.hpp
    PhysicsConstraintModule.hpp
    PhysicsCharacterModule.hpp
    PhysicsStreamingModule.hpp
    PhysicsQueryModule.hpp
    PhysicsModule.hpp
    PhysicsDebugModule.hpp
)

target_include_directories(lynn_physics PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../core
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_link_libraries(lynn_physics PUBLIC
    lynn_core
    lynn_shape
    Jolt::Jolt
)

target_compile_features(lynn_physics PUBLIC cxx_std_20)
