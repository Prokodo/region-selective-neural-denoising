cmake_minimum_required(VERSION 3.24)
project(research_optix_denoiser LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED OPTIX_ROOT AND DEFINED ENV{OPTIX_ROOT})
    set(OPTIX_ROOT "$ENV{OPTIX_ROOT}")
endif()

if(NOT OPTIX_ROOT OR NOT EXISTS "${OPTIX_ROOT}/include/optix.h")
    message(FATAL_ERROR "Set OPTIX_ROOT to a local OptiX SDK root containing include/optix.h")
endif()

find_package(CUDAToolkit REQUIRED)
add_library(optix_headers INTERFACE)
target_include_directories(optix_headers SYSTEM INTERFACE "${OPTIX_ROOT}/include")

add_library(research_optix_options INTERFACE)
if(MSVC)
    target_compile_options(research_optix_options INTERFACE /W4 /EHsc /permissive-)
endif()

add_library(research_optix_core OBJECT optix_core.cpp image_data.cpp)
target_include_directories(research_optix_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(research_optix_core PUBLIC  optix_headers PRIVATE research_optix_options CUDA::cudart)
set_target_properties(research_optix_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(research_optix_denoiser worker_main.cpp worker_protocol.cpp)
target_link_libraries(research_optix_denoiser PRIVATE research_optix_core research_optix_options CUDA::cudart)

add_library(research_optix_backend SHARED c_api.cpp)
target_link_libraries(research_optix_backend PRIVATE research_optix_core research_optix_options CUDA::cudart)
set_target_properties(research_optix_backend PROPERTIES OUTPUT_NAME "research_optix_backend")
