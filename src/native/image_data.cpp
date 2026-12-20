#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "image_data.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

Image imageAt(CUdeviceptr base, unsigned fullWidth, unsigned x, unsigned y, unsigned width, unsigned height) {
    const std::size_t rowBytes = static_cast<std::size_t>(fullWidth) * kPixelBytes;

    Image image;
    image.width = width;
    image.height = height;
    image.rowStride = static_cast<decltype(image.rowStride)>(rowBytes);
    image.data = base + static_cast<std::size_t>(y) * rowBytes + static_cast<std::size_t>(x) * kPixelBytes;
    return image;
}

OptixImage2D asOptix(const Image& image) {
    OptixImage2D result{};
    result.data = image.data;
    result.width = image.width;
    result.height = image.height;
    result.format = image.format;
    result.rowStrideInBytes = image.rowStride;
    result.pixelStrideInBytes = image.pixelStride;
    return result;
}

std::vector<float> readRgb(const std::string& path, std::size_t count) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open RGB input: " + path);
    }

    const auto size = stream.tellg();
    const std::size_t expectedBytes = count * sizeof(float);
    if (size < 0 || static_cast<std::uint64_t>(size) != expectedBytes) {
        throw std::runtime_error("RGB input has an unexpected byte size: " + path);
    }

    std::vector<float> values(count);
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(expectedBytes));
    if (!stream) {
        throw std::runtime_error("Short read from RGB input: " + path);
    }

    const bool allFinite = std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
    if (!allFinite) {
        throw std::runtime_error("Non-finite value in RGB input: " + path);
    }
    return values;
}

void writeRgbAtomic(const std::string& path, const std::vector<float>& values) {
    const fs::path target(path);
    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path());
    }

    fs::path temporary = target;
    temporary += ".partial";
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) {
            throw std::runtime_error("Cannot create output: " + temporary.string());
        }
        stream.write(
            reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float))
        );

        stream.flush();
        if (!stream) {
            throw std::runtime_error("Failed writing output: " + temporary.string());
        }
    }

    std::error_code ec;
    fs::remove(target, ec);
    fs::rename(temporary, target);
}

std::vector<Rect> readRects(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("Cannot open region CSV: " + path);
    }

    std::string line;
    unsigned lineNo = 0;
    std::vector<Rect> regions;
    while (std::getline(stream, line)) {
        ++lineNo;
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        Rect rect{};
        if (!(row >> rect.x >> rect.y >> rect.width >> rect.height)) {
            throw std::runtime_error("Malformed region CSV at line " + std::to_string(lineNo));
        }
        regions.push_back(rect);
    }

    if (regions.empty()) {
        throw std::runtime_error("No region cores were provided");
    }
    return regions;
}
