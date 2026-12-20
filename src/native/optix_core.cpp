#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "image_data.h"
#include "optix_core.h"

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr unsigned kOptixLogLevel = 3;

void cudaCheck(cudaError_t code, std::string_view where) {
    if (code != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(code));
    }
}

CUdeviceptr deviceAddress(const void* ptr) {
    return reinterpret_cast<CUdeviceptr>(ptr);
}

bool allFinite(const float* values, std::size_t count) {
    return std::all_of(values, values + count, [](float v) { return std::isfinite(v); });
}

void optixCheck(OptixResult code, std::string_view where) {
    if (code != OPTIX_SUCCESS) {
        throw std::runtime_error(
            std::string(where) + ": " + optixGetErrorName(code)
            + " (" + std::to_string(static_cast<int>(code)) + ")"
        );
    }
}

void validateFinite(const float* values, std::size_t count) {
    if (!allFinite(values, count)) {
        throw std::runtime_error("OptiX output contains a non-finite value");
    }
}

void optixLog(unsigned int level, const char* tag, const char* message, void*) {
    std::cerr << "OptiX[" << level << "][" << tag << "]: " << message << '\n';
}

class Stopwatch {
public:
    Stopwatch() : start_(Clock::now()) {}

    double elapsedMs() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

    double lap() {
        const auto now = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - start_).count();
        start_ = now;
        return ms;
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
};

struct DeviceBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        release();
    }

    void allocate(std::size_t size) {
        if (ptr && bytes == size) {
            return;
        }

        release();
        cudaCheck(cudaMalloc(&ptr, std::max<std::size_t>(size, 1)), "cudaMalloc");
        bytes = size;
    }

    void release() noexcept {
        if (ptr) {
            cudaFree(ptr);
        }

        ptr = nullptr;
        bytes = 0;
    }
};

struct Denoiser {
    OptixDenoiser handle = nullptr;
    OptixDenoiserSizes sizes{};
    DeviceBuffer state;
    DeviceBuffer scratch;
    DeviceBuffer intensity;
    DeviceBuffer intensityScratch;

    unsigned overlap = 0;
    double setupHostMs = 0.0;
    double createHostMs = 0.0;
    std::size_t scratchBytes = 0;
    double memoryQueryHostMs = 0.0;
    double stateScratchAllocationHostMs = 0.0;

    Denoiser() = default;
    Denoiser(const Denoiser&) = delete;
    Denoiser& operator=(const Denoiser&) = delete;

    ~Denoiser() {
        release();
    }

    void initialize(
        OptixDeviceContext context,
        CUstream stream,
        unsigned queryWidth,
        unsigned queryHeight,
        unsigned setupWidth,
        unsigned setupHeight,
        bool tiled
    ) {
        OptixDenoiserOptions options{};
        options.guideAlbedo = 1;
        options.guideNormal = 1;
        options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;

        Stopwatch watch;
        optixCheck(
            optixDenoiserCreate(context, OPTIX_DENOISER_MODEL_KIND_AOV, &options, &handle),
            "optixDenoiserCreate(AOV)"
        );
        createHostMs = watch.lap();

        optixCheck(
            optixDenoiserComputeMemoryResources(handle, queryWidth, queryHeight, &sizes),
            "optixDenoiserComputeMemoryResources"
        );
        memoryQueryHostMs = watch.lap();

        overlap = tiled ? sizes.overlapWindowSizeInPixels : 0;
        scratchBytes = tiled ? sizes.withOverlapScratchSizeInBytes : sizes.withoutOverlapScratchSizeInBytes;
        if (tiled) {
            setupWidth = queryWidth + 2u * overlap;
            setupHeight = queryHeight + 2u * overlap;
        }

        state.allocate(sizes.stateSizeInBytes);
        scratch.allocate(scratchBytes);
        intensity.allocate(sizeof(float));
        intensityScratch.allocate(std::max<std::size_t>(sizes.computeIntensitySizeInBytes, 1));
        stateScratchAllocationHostMs = watch.lap();

        optixCheck(
            optixDenoiserSetup(
                handle,
                stream,
                setupWidth,
                setupHeight,
                deviceAddress(state.ptr),
                state.bytes,
                deviceAddress(scratch.ptr),
                scratchBytes
            ),
            "optixDenoiserSetup"
        );
        setupHostMs = watch.lap();
    }

    void computeIntensity(CUstream stream, const Image& color) {
        const OptixImage2D input = asOptix(color);
        optixCheck(
            optixDenoiserComputeIntensity(
                handle,
                stream,
                &input,
                deviceAddress(intensity.ptr),
                deviceAddress(intensityScratch.ptr),
                intensityScratch.bytes
            ),
            "optixDenoiserComputeIntensity"
        );
    }

    void invoke(
        CUstream stream,
        const Image& color,
        const Image& albedo,
        const Image& normal,
        const Image& output,
        unsigned inputOffsetX,
        unsigned inputOffsetY
    ) {
        OptixDenoiserGuideLayer guide{};
        guide.albedo = asOptix(albedo);
        guide.normal = asOptix(normal);

        OptixDenoiserLayer layer{};
        layer.input = asOptix(color);
        layer.output = asOptix(output);

        OptixDenoiserParams params{};
        params.hdrIntensity = deviceAddress(intensity.ptr);
        params.hdrAverageColor = 0;
        params.blendFactor = 0.0f;
        params.temporalModeUsePreviousLayers = 0;

        optixCheck(
            optixDenoiserInvoke(
                handle,
                stream,
                &params,
                deviceAddress(state.ptr),
                state.bytes,
                &guide,
                &layer,
                1,
                inputOffsetX,
                inputOffsetY,
                deviceAddress(scratch.ptr),
                scratchBytes
            ),
            "optixDenoiserInvoke"
        );
    }

    void release() noexcept {
        if (handle) {
            optixDenoiserDestroy(handle);
            handle = nullptr;
        }
        state.release();
        scratch.release();
        intensity.release();
        intensityScratch.release();
    }
};

}

class Worker::Impl {
public:
    Impl(unsigned width, unsigned height, unsigned tileWidth, unsigned tileHeight) : width_(width), height_(height), tileWidth_(tileWidth), tileHeight_(tileHeight) {
        Stopwatch total;
        if (!width_ || !height_ || !tileWidth_ || !tileHeight_) {
            throw std::runtime_error("Image and tile dimensions must be positive");
        }

        Stopwatch stage;
        cudaCheck(cudaSetDevice(0), "cudaSetDevice(0)");
        cudaCheck(cudaFree(nullptr), "CUDA context initialization");
        timings_.cuda_context_initialization_wall_ms = stage.lap();

        createContextAndStream();
        timings_.optix_context_stream_setup_wall_ms = stage.lap();

        for (DeviceBuffer* buffer : {&color_, &albedo_, &normal_, &output_, &cache_}) {
            buffer->allocate(frameBytes());
        }
        timings_.image_buffer_allocation_wall_ms = stage.lap();

        full_.initialize(context_, stream_, width_, height_, width_, height_, false);
        timings_.full_denoiser_create_host_ms = full_.createHostMs;
        timings_.full_memory_query_host_ms = full_.memoryQueryHostMs;
        timings_.full_state_scratch_allocation_host_ms = full_.stateScratchAllocationHostMs;
        timings_.full_denoiser_setup_host_ms = full_.setupHostMs;

        regional_.initialize(context_, stream_, tileWidth_, tileHeight_, 0, 0, true);
        timings_.regional_denoiser_create_host_ms = regional_.createHostMs;
        timings_.regional_memory_query_host_ms = regional_.memoryQueryHostMs;
        timings_.regional_state_scratch_allocation_host_ms = regional_.stateScratchAllocationHostMs;
        timings_.regional_denoiser_setup_host_ms = regional_.setupHostMs;

        stage.lap();
        cudaCheck(cudaStreamSynchronize(stream_), "CUDA initialization sync");
        timings_.initialization_sync_wall_ms = stage.lap();

        cudaDeviceProp prop{};
        cudaCheck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        deviceName_ = prop.name;
        timings_.worker_initialization_wall_ms = total.elapsedMs();
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    ~Impl() {
        if (stream_) {
            cudaStreamSynchronize(stream_);
        }

        regional_.release();
        full_.release();
        for (DeviceBuffer* buffer : {&color_, &albedo_, &normal_, &output_, &cache_}) {
            buffer->release();
        }

        destroyEvent(eventStart_);
        destroyEvent(eventStop_);
        for (cudaEvent_t& event : timingEvents_) {
            destroyEvent(event);
        }

        if (stream_) {
            cudaStreamDestroy(stream_);
        }
        if (context_) {
            optixDeviceContextDestroy(context_);
        }
    }

    unsigned overlap() const {
        return regional_.overlap;
    }

    const std::string& deviceName() const {
        return deviceName_;
    }

    const OptixTimingBreakdown& lastTimings() const {
        return timings_;
    }

    void fullFromFiles(
        const std::string& colorPath,
        const std::string& albedoPath,
        const std::string& normalPath,
        const std::string& outputPath
    ) {
        uploadInputsFromFiles(colorPath, albedoPath, normalPath);
        const Image color = fullImage(color_);
        const Image albedo = fullImage(albedo_);
        const Image normal = fullImage(normal_);
        const Image output = fullImage(output_);

        full_.computeIntensity(stream_, color);
        full_.invoke(stream_, color, albedo, normal, output, 0, 0);
        cudaCheck(cudaStreamSynchronize(stream_), "FullRUN stream synchronization");
        download(outputPath, output_);
    }

    std::size_t regionsFromFiles(
        const std::string& colorPath,
        const std::string& albedoPath,
        const std::string& normalPath,
        const std::string& cachePath,
        const std::string& regionsPath,
        const std::string& outputPath
    ) {
        uploadInputsFromFiles(colorPath, albedoPath, normalPath);
        const std::vector<float> initial = readRgb(cachePath, floatCount());
        const std::vector<Rect> regions = readRects(regionsPath);
        validateRegions(regions);

        uploadAsync(cache_, initial.data(), "cache upload");
        uploadAsync(output_, initial.data(), "output initialization");

        regional_.computeIntensity(stream_, fullImage(color_));
        for (const Rect& region : regions) {
            invokeRegion(region);
        }
        cudaCheck(cudaStreamSynchronize(stream_), "Regional stream synchronization");
        download(outputPath, output_);
        return regions.size();
    }

    void fullFromHost(
        const float* color,
        const float* albedo,
        const float* normal,
        float* output,
        double* hostWallMs,
        float* gpuEventMs
    ) {
        Stopwatch call;
        resetCallTimings();
        const Image colorImage = fullImage(color_);
        const Image albedoImage = fullImage(albedo_);
        const Image normalImage = fullImage(normal_);
        const Image outputImage = fullImage(output_);

        Stopwatch stage;
        recordMarker(InputUploadStart);
        uploadInputsFromHost(color, albedo, normal);
        recordMarker(InputUploadStop);
        timings_.input_upload_host_api_ms = stage.lap();

        cudaCheck(cudaEventRecord(eventStart_, stream_), "FullRUN CUDA event start");
        recordMarker(IntensityStart);
        full_.computeIntensity(stream_, colorImage);
        recordMarker(IntensityStop);
        timings_.hdr_intensity_host_api_ms = stage.lap();

        recordMarker(InvokeStart);
        full_.invoke(stream_, colorImage, albedoImage, normalImage, outputImage, 0, 0);
        recordMarker(InvokeStop);
        timings_.denoiser_invoke_host_api_ms = stage.lap();

        const float elapsed = finishGpuWork("FullRUN");
        timings_.input_upload_cuda_event_ms = markerElapsed(InputUploadStart, InputUploadStop);
        timings_.hdr_intensity_cuda_event_ms = markerElapsed(IntensityStart, IntensityStop);
        timings_.denoiser_invoke_cuda_event_ms = markerElapsed(InvokeStart, InvokeStop);

        readbackAndValidate("FullRUN", output);
        if (gpuEventMs) {
            *gpuEventMs = elapsed;
        }
        finishCallTiming(call, hostWallMs);
    }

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
    ) {
        Stopwatch call;
        resetCallTimings();

        Stopwatch stage;
        if (!regions || !regionCount || !initialCache || !output) {
            throw std::runtime_error("Regional host call received a null pointer or empty region list");
        }
        const std::vector<Rect> rects(regions, regions + regionCount);
        validateRegions(rects);
        timings_.region_validation_host_ms = stage.lap();

        recordMarker(InputUploadStart);
        uploadInputsFromHost(color, albedo, normal);
        recordMarker(InputUploadStop);
        timings_.input_upload_host_api_ms = stage.lap();

        recordMarker(CacheUploadStart);
        uploadAsync(cache_, initialCache, "regional initial cache upload");
        recordMarker(CacheUploadStop);
        timings_.cache_upload_host_api_ms = stage.lap();

        recordMarker(CacheComposeStart);
        cudaCheck(
            cudaMemcpyAsync(output_.ptr, cache_.ptr, frameBytes(), cudaMemcpyDeviceToDevice, stream_),
            "regional output cache initialization"
        );
        recordMarker(CacheComposeStop);
        timings_.cache_compose_host_api_ms = stage.lap();

        const Image fullColor = fullImage(color_);
        stage.lap();
        cudaCheck(cudaEventRecord(eventStart_, stream_), "Regional CUDA event start");
        recordMarker(IntensityStart);
        regional_.computeIntensity(stream_, fullColor);
        recordMarker(IntensityStop);
        timings_.hdr_intensity_host_api_ms = stage.lap();

        recordMarker(InvokeStart);
        for (const Rect& region : rects) {
            invokeRegion(region);
        }
        recordMarker(InvokeStop);
        timings_.denoiser_invoke_host_api_ms = stage.lap();

        const float elapsed = finishGpuWork("Regional");
        timings_.input_upload_cuda_event_ms = markerElapsed(InputUploadStart, InputUploadStop);
        timings_.cache_upload_cuda_event_ms = markerElapsed(CacheUploadStart, CacheUploadStop);
        timings_.cache_compose_cuda_event_ms = markerElapsed(CacheComposeStart, CacheComposeStop);
        timings_.hdr_intensity_cuda_event_ms = markerElapsed(IntensityStart, IntensityStop);
        timings_.denoiser_invoke_cuda_event_ms = markerElapsed(InvokeStart, InvokeStop);

        readbackAndValidate("Regional", output);
        if (gpuEventMs) {
            *gpuEventMs = elapsed;
        }
        finishCallTiming(call, hostWallMs);
    }

private:
    enum TimingMarker : std::size_t {
        InputUploadStart,
        InputUploadStop,
        CacheUploadStart,
        CacheUploadStop,
        CacheComposeStart,
        CacheComposeStop,
        IntensityStart,
        IntensityStop,
        InvokeStart,
        InvokeStop,
        MarkerCount
    };

    unsigned width_;
    unsigned height_;
    unsigned tileWidth_;
    unsigned tileHeight_;
    OptixDeviceContext context_ = nullptr;
    CUstream stream_ = nullptr;
    DeviceBuffer color_;
    DeviceBuffer albedo_;
    DeviceBuffer normal_;
    DeviceBuffer output_;
    DeviceBuffer cache_;
    Denoiser full_;
    Denoiser regional_;
    cudaEvent_t eventStart_ = nullptr;
    cudaEvent_t eventStop_ = nullptr;
    std::array<cudaEvent_t, MarkerCount> timingEvents_{};
    std::string deviceName_;
    OptixTimingBreakdown timings_{};

    std::size_t floatCount() const {
        return static_cast<std::size_t>(width_) * height_ * kChannels;
    }

    std::size_t frameBytes() const {
        return floatCount() * sizeof(float);
    }

    Image fullImage(const DeviceBuffer& buffer) const {
        return imageAt(deviceAddress(buffer.ptr), width_, 0, 0, width_, height_);
    }

    static void createEvent(cudaEvent_t& event, const char* where) {
        cudaCheck(cudaEventCreate(&event), where);
    }

    static void destroyEvent(cudaEvent_t& event) noexcept {
        if (event) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }

    void createContextAndStream() {
        optixCheck(optixInit(), "optixInit");

        OptixDeviceContextOptions contextOptions{};
        contextOptions.logCallbackFunction = optixLog;
        contextOptions.logCallbackLevel = kOptixLogLevel;
        optixCheck(optixDeviceContextCreate(nullptr, &contextOptions, &context_), "optixDeviceContextCreate");

        cudaCheck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        createEvent(eventStart_, "cudaEventCreate(start)");
        createEvent(eventStop_, "cudaEventCreate(stop)");
        for (cudaEvent_t& event : timingEvents_) {
            createEvent(event, "cudaEventCreate(timing marker)");
        }
    }

    void recordMarker(TimingMarker marker) {
        cudaCheck(cudaEventRecord(timingEvents_[marker], stream_), "CUDA timing marker record");
    }

    double markerElapsed(TimingMarker start, TimingMarker stop) const {
        float ms = 0.0f;
        cudaCheck(
            cudaEventElapsedTime(&ms, timingEvents_[start], timingEvents_[stop]),
            "CUDA timing marker elapsed"
        );
        return static_cast<double>(ms);
    }

    float finishGpuWork(const std::string& tag) {
        cudaCheck(cudaEventRecord(eventStop_, stream_), tag + " CUDA event stop");

        Stopwatch wait;
        cudaCheck(cudaStreamSynchronize(stream_), tag + " host-call synchronization");
        timings_.synchronization_wait_wall_ms = wait.elapsedMs();

        float elapsed = 0.0f;
        cudaCheck(cudaEventElapsedTime(&elapsed, eventStart_, eventStop_), tag + " CUDA event elapsed");
        return elapsed;
    }

    void readbackAndValidate(const std::string& tag, float* output) {
        const std::size_t count = floatCount();

        Stopwatch stage;
        cudaCheck(
            cudaMemcpy(output, output_.ptr, frameBytes(), cudaMemcpyDeviceToHost),
            tag + " output readback"
        );
        timings_.readback_host_wall_ms = stage.lap();

        validateFinite(output, count);
        timings_.output_validation_host_ms = stage.lap();
    }

    void resetCallTimings() {
        timings_.input_upload_host_api_ms = 0.0;
        timings_.input_upload_cuda_event_ms = 0.0;
        timings_.cache_upload_host_api_ms = 0.0;
        timings_.cache_upload_cuda_event_ms = 0.0;
        timings_.cache_compose_host_api_ms = 0.0;
        timings_.cache_compose_cuda_event_ms = 0.0;
        timings_.hdr_intensity_host_api_ms = 0.0;
        timings_.hdr_intensity_cuda_event_ms = 0.0;
        timings_.denoiser_invoke_host_api_ms = 0.0;
        timings_.denoiser_invoke_cuda_event_ms = 0.0;
        timings_.synchronization_wait_wall_ms = 0.0;
        timings_.readback_host_wall_ms = 0.0;
        timings_.output_validation_host_ms = 0.0;
        timings_.region_validation_host_ms = 0.0;
        timings_.native_call_wall_ms = 0.0;
        timings_.native_other_host_wall_ms = 0.0;
    }

    void finishCallTiming(const Stopwatch& call, double* hostWallMs) {
        timings_.native_call_wall_ms = call.elapsedMs();
        timings_.native_other_host_wall_ms = std::max(
            0.0,
            timings_.native_call_wall_ms
                - timings_.input_upload_host_api_ms
                - timings_.cache_upload_host_api_ms
                - timings_.cache_compose_host_api_ms
                - timings_.hdr_intensity_host_api_ms
                - timings_.denoiser_invoke_host_api_ms
                - timings_.synchronization_wait_wall_ms
                - timings_.readback_host_wall_ms
                - timings_.output_validation_host_ms
                - timings_.region_validation_host_ms
        );
        if (hostWallMs) {
            *hostWallMs = timings_.native_call_wall_ms;
        }
    }

    void uploadAsync(DeviceBuffer& target, const float* source, const char* what) {
        cudaCheck(
            cudaMemcpyAsync(target.ptr, source, frameBytes(), cudaMemcpyHostToDevice, stream_),
            what
        );
    }

    void uploadInputsFromHost(const float* color, const float* albedo, const float* normal) {
        if (!color || !albedo || !normal) {
            throw std::runtime_error("Full-frame host inputs must not be null");
        }
        uploadAsync(color_, color, "color upload from host");
        uploadAsync(albedo_, albedo, "albedo upload from host");
        uploadAsync(normal_, normal, "normal upload from host");
    }

    void uploadInputsFromFiles(
        const std::string& colorPath,
        const std::string& albedoPath,
        const std::string& normalPath
    ) {
        const std::size_t count = floatCount();
        const std::vector<float> color = readRgb(colorPath, count);
        const std::vector<float> albedo = readRgb(albedoPath, count);
        const std::vector<float> normal = readRgb(normalPath, count);

        uploadAsync(color_, color.data(), "color upload");
        uploadAsync(albedo_, albedo.data(), "albedo upload");
        uploadAsync(normal_, normal.data(), "normal upload");
    }

    void validateRegions(const std::vector<Rect>& regions) const {
        for (const Rect& r : regions) {
            const bool emptyOrOversized =
                !r.width || !r.height || r.width > tileWidth_ || r.height > tileHeight_;
            const bool outOfBounds =
                r.x > width_ || r.y > height_ || r.width > width_ - r.x || r.height > height_ - r.y;
            if (emptyOrOversized || outOfBounds) {
                throw std::runtime_error(
                    "Region core is out of bounds or exceeds the configured maximum tile dimensions"
                );
            }
        }
    }

    void invokeRegion(const Rect& r) {
        const unsigned overlap = regional_.overlap;
        const unsigned cropX = r.x > overlap ? r.x - overlap : 0;
        const unsigned cropY = r.y > overlap ? r.y - overlap : 0;
        const unsigned cropRight = std::min(width_, r.x + r.width + overlap);
        const unsigned cropBottom = std::min(height_, r.y + r.height + overlap);
        const unsigned cropWidth = cropRight - cropX;
        const unsigned cropHeight = cropBottom - cropY;

        if (cropWidth > tileWidth_ + 2u * overlap || cropHeight > tileHeight_ + 2u * overlap) {
            throw std::runtime_error("Clipped input tile exceeds the SDK-configured maximum");
        }

        const Image color = imageAt(deviceAddress(color_.ptr), width_, cropX, cropY, cropWidth, cropHeight);
        const Image albedo = imageAt(deviceAddress(albedo_.ptr), width_, cropX, cropY, cropWidth, cropHeight);
        const Image normal = imageAt(deviceAddress(normal_.ptr), width_, cropX, cropY, cropWidth, cropHeight);
        const Image output = imageAt(deviceAddress(output_.ptr), width_, r.x, r.y, r.width, r.height);

        regional_.invoke(stream_, color, albedo, normal, output, r.x - cropX, r.y - cropY);
    }

    void download(const std::string& path, const DeviceBuffer& buffer) {
        std::vector<float> output(floatCount());
        cudaCheck(
            cudaMemcpyAsync(output.data(), buffer.ptr, frameBytes(), cudaMemcpyDeviceToHost, stream_),
            "output readback"
        );
        cudaCheck(cudaStreamSynchronize(stream_), "output readback synchronization");
        validateFinite(output.data(), output.size());
        writeRgbAtomic(path, output);
    }
};

Worker::Worker(unsigned width, unsigned height, unsigned tileWidth, unsigned tileHeight)
    : impl_(std::make_unique<Impl>(width, height, tileWidth, tileHeight)) {}

Worker::~Worker() = default;

unsigned Worker::overlap() const {
    return impl_->overlap();
}

const std::string& Worker::deviceName() const {
    return impl_->deviceName();
}

const OptixTimingBreakdown& Worker::lastTimings() const {
    return impl_->lastTimings();
}

void Worker::fullFromFiles(
    const std::string& colorPath,
    const std::string& albedoPath,
    const std::string& normalPath,
    const std::string& outputPath
) {
    impl_->fullFromFiles(colorPath, albedoPath, normalPath, outputPath);
}

std::size_t Worker::regionsFromFiles(
    const std::string& colorPath,
    const std::string& albedoPath,
    const std::string& normalPath,
    const std::string& cachePath,
    const std::string& regionsPath,
    const std::string& outputPath
) {
    return impl_->regionsFromFiles(colorPath, albedoPath, normalPath, cachePath, regionsPath, outputPath);
}

void Worker::fullFromHost(
    const float* color,
    const float* albedo,
    const float* normal,
    float* output,
    double* hostWallMs,
    float* gpuEventMs
) {
    impl_->fullFromHost(color, albedo, normal, output, hostWallMs, gpuEventMs);
}

void Worker::regionsFromHost(
    const float* color,
    const float* albedo,
    const float* normal,
    const Rect* regions,
    std::size_t regionCount,
    const float* initialCache,
    float* output,
    double* hostWallMs,
    float* gpuEventMs
) {
    impl_->regionsFromHost(
        color, albedo, normal, regions, regionCount, initialCache, output, hostWallMs, gpuEventMs
    );
}
