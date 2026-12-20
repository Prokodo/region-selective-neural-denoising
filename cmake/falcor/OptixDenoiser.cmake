# Source configuration for the Falcor 9.0 OptiX denoiser plugin.

if(
    NOT DEFINED REGION_SELECTIVE_SOURCE_ROOT OR
    NOT EXISTS "${REGION_SELECTIVE_SOURCE_ROOT}/src/optix_denoiser/OptixDenoiser.h"
)
    message(FATAL_ERROR "Set REGION_SELECTIVE_SOURCE_ROOT to the root of region-selective-neural-denoising")
endif()

set(RESEARCH_OPTIX_SOURCE_DIR "${REGION_SELECTIVE_SOURCE_ROOT}/src/optix_denoiser")
set(RESEARCH_OPTIX_CORE_DIR "${RESEARCH_OPTIX_SOURCE_DIR}/core")
set(RESEARCH_OPTIX_SPATIAL_DIR "${RESEARCH_OPTIX_SOURCE_DIR}/spatial")
set(RESEARCH_OPTIX_TEMPORAL_DIR "${RESEARCH_OPTIX_SOURCE_DIR}/temporal")
set(RESEARCH_OPTIX_CONTENTION_DIR "${RESEARCH_OPTIX_SOURCE_DIR}/contention")
set(RESEARCH_OPTIX_SCHEDULING_DIR "${RESEARCH_OPTIX_SOURCE_DIR}/scheduling")

set(RESEARCH_OPTIX_SOURCES
    "${RESEARCH_OPTIX_SOURCE_DIR}/OptixDenoiser.cpp"
    "${RESEARCH_OPTIX_SOURCE_DIR}/OptixDenoiser.h"
    "${RESEARCH_OPTIX_SOURCE_DIR}/OptixDenoiserPrivate.h"
    "${RESEARCH_OPTIX_SOURCE_DIR}/OptixUtils.cpp"
    "${RESEARCH_OPTIX_SOURCE_DIR}/OptixUtils.h"

    "${RESEARCH_OPTIX_CORE_DIR}/OptixDenoiserInterop.cpp"
    "${RESEARCH_OPTIX_CORE_DIR}/OptixDenoiserSetup.cpp"

    "${RESEARCH_OPTIX_SPATIAL_DIR}/OptixDenoiserExecution.cpp"
    "${RESEARCH_OPTIX_SPATIAL_DIR}/OptixDenoiserReuse.cpp"
    "${RESEARCH_OPTIX_SPATIAL_DIR}/OptixDenoiserRun.cpp"
    "${RESEARCH_OPTIX_SPATIAL_DIR}/SpatialGeometry.cpp"
    "${RESEARCH_OPTIX_SPATIAL_DIR}/SpatialGeometry.h"

    "${RESEARCH_OPTIX_TEMPORAL_DIR}/OptixDenoiserHistory.cpp"

    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilot.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilot.h"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotPrivate.h"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotFrames.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotGpu.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotLifecycle.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotPasses.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotScheduling.cpp"
    "${RESEARCH_OPTIX_CONTENTION_DIR}/ContentionPilotTelemetry.cpp"

    "${RESEARCH_OPTIX_SCHEDULING_DIR}/OnlineShadow.cpp"
    "${RESEARCH_OPTIX_SCHEDULING_DIR}/OnlineShadow.h"

    "${RESEARCH_OPTIX_SOURCE_DIR}/shaders/ContentionWorkload.ps.slang"
    "${RESEARCH_OPTIX_SOURCE_DIR}/shaders/ReuseReproject.ps.slang"
    "${RESEARCH_OPTIX_SOURCE_DIR}/shaders/SpatialComposite.ps.slang"
)

target_sources(OptixDenoiser PRIVATE ${RESEARCH_OPTIX_SOURCES})

target_include_directories(OptixDenoiser PRIVATE
    "${RESEARCH_OPTIX_SOURCE_DIR}"
    "${RESEARCH_OPTIX_CORE_DIR}"
    "${RESEARCH_OPTIX_SPATIAL_DIR}"
    "${RESEARCH_OPTIX_TEMPORAL_DIR}"
    "${RESEARCH_OPTIX_CONTENTION_DIR}"
    "${RESEARCH_OPTIX_SCHEDULING_DIR}"
)

set(RESEARCH_OPTIX_SHADER_OUTPUT_DIR "${FALCOR_SHADER_OUTPUT_DIRECTORY}/RenderPasses/OptixDenoiser")

foreach(RESEARCH_SHADER ContentionWorkload.ps.slang ReuseReproject.ps.slang SpatialComposite.ps.slang)
    add_custom_command(TARGET OptixDenoiser POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${RESEARCH_OPTIX_SHADER_OUTPUT_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${RESEARCH_OPTIX_SOURCE_DIR}/shaders/${RESEARCH_SHADER}"
            "${RESEARCH_OPTIX_SHADER_OUTPUT_DIR}/${RESEARCH_SHADER}"
        VERBATIM
    )
endforeach()

source_group("Research" FILES ${RESEARCH_OPTIX_SOURCES})