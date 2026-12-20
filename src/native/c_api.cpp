#include "optix_core.h"

#include <cstddef>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <type_traits>


#if defined(_WIN32)
#define RESEARCH_OPTIX_API extern "C" __declspec(dllexport)
#else
#define RESEARCH_OPTIX_API extern "C" __attribute__((visibility("default")))
#endif

extern "C" {
    struct OptixRegionC {
        unsigned x, y, width, height;
    };
}

static_assert(sizeof(OptixRegionC) == sizeof(Rect), "OptixRegionC and Rect must have identical size");
static_assert(alignof(OptixRegionC) == alignof(Rect), "OptixRegionC and Rect must have identical alignment");
static_assert(std::is_standard_layout<Rect>::value, "Rect must be standard-layout to be safely reinterpreted");

namespace {

constexpr int kOk = 0;
constexpr int kFailure = 1;

void writeError(char* buffer, int capacity, const char* message) noexcept {
    if (buffer && capacity > 0) {
        std::snprintf(buffer, static_cast<std::size_t>(capacity), "%s", message ? message : "Unknown error");
    }
}

Worker& requireWorker(void* handle) {
    if (!handle) {
        throw std::runtime_error("OptiX backend handle is null");
    }
    return *static_cast<Worker*>(handle);
}

template <typename Fn> int guarded(char* error, int errorCapacity, Fn&& fn) noexcept {
    try {
        fn();
        return kOk;
    } catch (const std::exception& ex) {
        writeError(error, errorCapacity, ex.what());
    } catch (...) {
        writeError(error, errorCapacity, "Unknown error");
    }
    return kFailure;
}

} // namespace

RESEARCH_OPTIX_API void* research_optix_create(
    unsigned width,
    unsigned height,
    unsigned tileWidth,
    unsigned tileHeight,
    char* error,
    int errorCapacity) {
    try {
        return new Worker(width, height, tileWidth, tileHeight);
    } catch (const std::exception& ex) {
        writeError(error, errorCapacity, ex.what());
    } catch (...) {
        writeError(error, errorCapacity, "Unknown error");
    }
    return nullptr;
}

RESEARCH_OPTIX_API void research_optix_destroy(void* handle) {
    try {
        delete static_cast<Worker*>(handle);
    } catch (...) {
        // Never let exceptions cross the C boundary.
    }
}

RESEARCH_OPTIX_API unsigned research_optix_overlap(void* handle) {
    return handle ? static_cast<Worker*>(handle)->overlap() : 0;
}

RESEARCH_OPTIX_API const char* research_optix_device(void* handle) {
    return handle ? static_cast<Worker*>(handle)->deviceName().c_str() : "";
}

RESEARCH_OPTIX_API int research_optix_get_timings(void* handle, OptixTimingBreakdown* output) {
    if (!handle || !output) {
        return kFailure;
    }
    *output = static_cast<Worker*>(handle)->lastTimings();
    return kOk;
}

RESEARCH_OPTIX_API int research_optix_full(
    void* handle,
    const float* color,
    const float* albedo,
    const float* normal,
    float* output,
    double* hostWallMs,
    float* gpuEventMs,
    char* error,
    int errorCapacity
) {
    return guarded(error, errorCapacity, [&] {
        requireWorker(handle).fullFromHost(
            color, albedo, normal, output, hostWallMs, gpuEventMs);
    });
}

RESEARCH_OPTIX_API int research_optix_regions(
    void* handle,
    const float* color,
    const float* albedo,
    const float* normal,
    const OptixRegionC* regions,
    std::size_t regionCount,
    const float* cache,
    float* output,
    double* hostWallMs,
    float* gpuEventMs,
    char* error,
    int errorCapacity
) {
    return guarded(error, errorCapacity, [&] {
        requireWorker(handle).regionsFromHost(
            color, albedo, normal,
            reinterpret_cast<const Rect*>(regions), regionCount,
            cache, output, hostWallMs, gpuEventMs);
    });
}
