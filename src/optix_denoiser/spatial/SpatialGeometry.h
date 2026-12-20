/***************************************************************************
 # Copyright (c) 2015-24, NVIDIA CORPORATION. All rights reserved.
 #
 # Redistribution and use in source and binary forms, with or without
 # modification, are permitted provided that the following conditions
 # are met:
 #  * Redistributions of source code must retain the above copyright
 #    notice, this list of conditions and the following disclaimer.
 #  * Redistributions in binary form must reproduce the above copyright
 #    notice, this list of conditions and the following disclaimer in the
 #    documentation and/or other materials provided with the distribution.
 #  * Neither the name of NVIDIA CORPORATION nor the names of its
 #    contributors may be used to endorse or promote products derived
 #    from this software without specific prior written permission.
 #
 # THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS "AS IS" AND ANY
 # EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 # IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 # PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 # CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 # EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 # PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 # PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 # OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 # (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 # OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **************************************************************************/
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace OptixDenoiserSpatial {

struct Rect {
    uint32_t x;
    uint32_t y;
    uint32_t width;
    uint32_t height;
};

struct Crop {
    Rect rect;
    // Position of the output core within the halo-expanded input rectangle.
    uint32_t offsetX;
    uint32_t offsetY;
};

std::array<uint32_t, 4> selectTiles(
    const std::string& strategy,
    const std::array<uint32_t, 16>& ages,
    uint32_t updateCount
);

// Extract exactly four tile IDs from the 4x4 grid mask in ascending order.
bool tileIdsFromMask(uint32_t mask, std::array<uint32_t, 4>& ids);

std::vector<std::vector<uint32_t>> tileGroups(const std::array<uint32_t, 4>& selectedIds, const std::string& grouping);

// Return the smallest axis-aligned rectangle enclosing the indexed rectangles.
std::optional<Rect> bounds(const std::vector<Rect>& rects, const std::vector<size_t>& indices);

// Expand the ROI by the halo, clipping it to the image boundaries.
std::optional<Crop> crop(const Rect& roi, uint32_t imageWidth, uint32_t imageHeight, uint32_t halo);

// Compute the total covered area without counting overlapping regions twice.
uint64_t unionArea(const std::vector<Rect>& rects);

} // namespace OptixDenoiserSpatial
