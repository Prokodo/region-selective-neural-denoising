#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>

struct Rect {
    unsigned x, y, width, height;
};

struct OptixTimingBreakdown {
    double worker_initialization_wall_ms = 0.0;
    double cuda_context_initialization_wall_ms = 0.0;
    double optix_context_stream_setup_wall_ms = 0.0;
    double image_buffer_allocation_wall_ms = 0.0;

    double full_denoiser_create_host_ms = 0.0;
    double full_memory_query_host_ms = 0.0;
    double full_state_scratch_allocation_host_ms = 0.0;
    double full_denoiser_setup_host_ms = 0.0;

    double regional_denoiser_create_host_ms = 0.0;
    double regional_memory_query_host_ms = 0.0;
    double regional_state_scratch_allocation_host_ms = 0.0;
    double regional_denoiser_setup_host_ms = 0.0;

    double initialization_sync_wall_ms = 0.0;

    double input_upload_host_api_ms = 0.0;
    double input_upload_cuda_event_ms = 0.0;
    double cache_upload_host_api_ms = 0.0;
    double cache_upload_cuda_event_ms = 0.0;
    double cache_compose_host_api_ms = 0.0;
    double cache_compose_cuda_event_ms = 0.0;
    double hdr_intensity_host_api_ms = 0.0;
    double hdr_intensity_cuda_event_ms = 0.0;
    double denoiser_invoke_host_api_ms = 0.0;
    double denoiser_invoke_cuda_event_ms = 0.0;

    double synchronization_wait_wall_ms = 0.0;
    double readback_host_wall_ms = 0.0;
    double output_validation_host_ms = 0.0;
    double region_validation_host_ms = 0.0;
    double native_call_wall_ms = 0.0;
    double native_other_host_wall_ms = 0.0;
};

static_assert(std::is_standard_layout_v<Rect>, "Rect crosses the C ABI and must be standard-layout");
static_assert(
    std::is_standard_layout_v<OptixTimingBreakdown>,
    "OptixTimingBreakdown crosses the C ABI and must be standard-layout"
);

class Worker {
public:
    Worker(unsigned width, unsigned height, unsigned tileWidth, unsigned tileHeight);
    ~Worker();

    Worker(const Worker&) = delete;
    Worker& operator=(const Worker&) = delete;

    [[nodiscard]] unsigned overlap() const;
    [[nodiscard]] const std::string& deviceName() const;
    [[nodiscard]] const OptixTimingBreakdown& lastTimings() const;

    void fullFromFiles(
        const std::string& colorPath,
        const std::string& albedoPath,
        const std::string& normalPath,
        const std::string& outputPath
    );

    std::size_t regionsFromFiles(
        const std::string& colorPath,
        const std::string& albedoPath,
        const std::string& normalPath,
        const std::string& cachePath,
        const std::string& regionsPath,
        const std::string& outputPath
    );

    void fullFromHost(
        const float* color,
        const float* albedo,
        const float* normal,
        float* output,
        double* hostWallMs,
        float* gpuEventMs
    );

    void regionsFromHost(
        const float* color,
        const float* albedo,
        const float* normal,
        const Rect* regions,
        std::size_t regionCount,
        const float* initialCache,
        float* output,
        double* hostWallMs,
        float* gpuEventMs
    );

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
