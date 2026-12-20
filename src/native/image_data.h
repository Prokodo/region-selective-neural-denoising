#pragma once

#include "optix_core.h"

#include <cuda_runtime.h>
#include <optix.h>

#include <cstddef>
#include <string>
#include <vector>

constexpr std::size_t kChannels = 3;
constexpr std::size_t kPixelBytes = kChannels * sizeof(float);

struct Image {
    CUdeviceptr data = 0;
    unsigned width = 0;
    unsigned height = 0;
    unsigned rowStride = 0;
    unsigned pixelStride = static_cast<unsigned>(kPixelBytes);
    OptixPixelFormat format = OPTIX_PIXEL_FORMAT_FLOAT3;
};

OptixImage2D asOptix(const Image& image);
Image imageAt(CUdeviceptr base, unsigned fullWidth, unsigned x, unsigned y, unsigned width, unsigned height);

std::vector<Rect> readRects(const std::string& path);
std::vector<float> readRgb(const std::string& path, std::size_t count);
void writeRgbAtomic(const std::string& path, const std::vector<float>& values);
