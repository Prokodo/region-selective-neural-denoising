cmake_minimum_required(VERSION 3.16)
project(RegionSelectiveNativeTests LANGUAGES CXX)

enable_testing()

set(DENOISER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../src/optix_denoiser")
add_executable(online_shadow_tests
    online_shadow_tests.cpp
    "${DENOISER_SOURCE_DIR}/scheduling/OnlineShadow.cpp"
    "${DENOISER_SOURCE_DIR}/spatial/SpatialGeometry.cpp"
)
set_target_properties(online_shadow_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
target_include_directories(online_shadow_tests PRIVATE
    "${DENOISER_SOURCE_DIR}/scheduling"
    "${DENOISER_SOURCE_DIR}/spatial"
)

add_test(
    NAME online_shadow_tests
    COMMAND online_shadow_tests
)
