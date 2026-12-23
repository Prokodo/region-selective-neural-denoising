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
#include "SpatialGeometry.h"

#include <algorithm>
#include <utility>

namespace OptixDenoiserSpatial {

std::array<uint32_t, 4> selectTiles(
    const std::string& strategy,
    const std::array<uint32_t, 16>& ages,
    uint32_t updateCount
) {
    uint32_t blockRow = 1;
    uint32_t blockCol = 1;
    if (strategy == "rotating_block") {
        // Visit all nine possible 2x2 blocks, continuing across forced full refreshes.
        constexpr uint32_t origins[9][2] = {
            {1, 1},
            {2, 0},
            {2, 2},
            {0, 0},
            {0, 2},
            {0, 1},
            {1, 0},
            {1, 2},
            {2, 1}
        };
        blockRow = origins[updateCount % 9u][0];
        blockCol = origins[updateCount % 9u][1];
    } else if (strategy == "soft_refresh_cycle") {
        // Four disjoint 2x2 blocks cover the entire grid in four REUSE frames.
        constexpr uint32_t origins[4][2] = {
            {0, 0},
            {0, 2},
            {2, 0},
            {2, 2}
        };
        blockRow = origins[updateCount % 4u][0];
        blockCol = origins[updateCount % 4u][1];
    } else if (strategy == "age_priority_block") {
        uint32_t bestScore = 0;

        // Rank candidate blocks by their cumulative tile age.
        // Strict comparison keeps the first maximum. If all scores are zero, the default
        // central block remains selected.
        for (uint32_t row = 0; row < 3; ++row) {
            for (uint32_t col = 0; col < 3; ++col) {
                const uint32_t score = ages[row * 4 + col] + ages[row * 4 + col + 1] + ages[(row + 1) * 4 + col] + ages[(row + 1) * 4 + col + 1];
                if (score > bestScore) {
                    bestScore = score;
                    blockRow = row;
                    blockCol = col;
                }
            }
        }
    } else {
        // Fixed central 2x2 block.
        return {5, 6, 9, 10};
    }

    return {
        blockRow * 4 + blockCol,
        blockRow * 4 + blockCol + 1,
        (blockRow + 1) * 4 + blockCol,
        (blockRow + 1) * 4 + blockCol + 1
    };
}

bool tileIdsFromMask(uint32_t mask, std::array<uint32_t, 4>& ids) {
    uint32_t count = 0;
    // Extract selected tile IDs in ascending order from the 4x4 grid mask.
    for (uint32_t tile = 0; tile < 16; ++tile) {
        if (mask & (1u << tile)) {
            if (count == ids.size()) {
                return false;
            }
            ids[count++] = tile;
        }
    }
    return count == ids.size();
}

std::vector<std::vector<uint32_t>> tileGroups(const std::array<uint32_t, 4>& selectedIds, const std::string& grouping) {
    // Preserve the selection order when assigning tiles to ROI groups.
    if (grouping == "tiles4" || grouping == "g4") {
        return {
            {selectedIds[0]},
            {selectedIds[1]},
            {selectedIds[2]},
            {selectedIds[3]}
        };
    }

    if (grouping == "rows2" || grouping == "g2") {
        return {
            {selectedIds[0], selectedIds[1]},
            {selectedIds[2], selectedIds[3]}
        };
    }

    if (grouping == "merged1" || grouping == "g1") {
        return {
            {selectedIds[0], selectedIds[1], selectedIds[2], selectedIds[3]}
        };
    }
    return {};
}

std::optional<Rect> bounds(const std::vector<Rect>& rects, const std::vector<size_t>& indices) {
    if (indices.empty()) {
        return std::nullopt;
    }

    uint32_t right = 0;
    uint32_t bottom = 0;
    uint32_t top = UINT32_MAX;
    uint32_t left = UINT32_MAX;
    // Find the smallest axis-aligned rectangle enclosing the selected tiles.
    for (const size_t index : indices) {
        if (index >= rects.size()) {
            return std::nullopt;
        }

        const auto& rect = rects[index];
        left = std::min(left, rect.x);
        top = std::min(top, rect.y);
        right = std::max(right, rect.x + rect.width);
        bottom = std::max(bottom, rect.y + rect.height);
    }
    return Rect{left, top, right - left, bottom - top};
}

std::optional<Crop> crop(const Rect& roi, uint32_t imageWidth, uint32_t imageHeight, uint32_t halo) {
    // Expand the input region by the halo and clip it to the image boundaries.
    const uint32_t left = roi.x > halo ? roi.x - halo : 0u;
    const uint32_t top = roi.y > halo ? roi.y - halo : 0u;
    const uint32_t right = std::min(imageWidth, roi.x + roi.width + halo);
    const uint32_t bottom = std::min(imageHeight, roi.y + roi.height + halo);
    if (
        roi.x + roi.width > imageWidth ||
        roi.y + roi.height > imageHeight ||
        right <= left ||
        bottom <= top
    ) {
        return std::nullopt;
    }

    // The offsets locate the original output core within the expanded input.
    return Crop{
        {left, top, right - left, bottom - top},
        roi.x - left,
        roi.y - top
    };
}

uint64_t unionArea(const std::vector<Rect>& rects) {
    std::vector<uint32_t> xEdges;
    xEdges.reserve(rects.size() * 2);
    // Partition the rectangles into vertical strips at every distinct x boundary.
    for (const auto& rect : rects) {
        xEdges.push_back(rect.x);
        xEdges.push_back(rect.x + rect.width);
    }

    std::sort(xEdges.begin(), xEdges.end());
    xEdges.erase(std::unique(xEdges.begin(), xEdges.end()), xEdges.end());

    uint64_t area = 0;
    for (size_t i = 1; i < xEdges.size(); ++i) {
        const uint32_t x0 = xEdges[i - 1];
        const uint32_t x1 = xEdges[i];
        if (x1 <= x0) {
            continue;
        }

        // Collect the vertical intervals intersecting the current strip.
        std::vector<std::pair<uint32_t, uint32_t>> intervals;
        for (const auto& rect : rects) {
            if (rect.x < x1 && rect.x + rect.width > x0) {
                intervals.emplace_back(rect.y, rect.y + rect.height);
            }
        }

        std::sort(intervals.begin(), intervals.end());
        uint64_t covered = 0;

        // Merge overlapping intervals to count each covered pixel only once.
        if (!intervals.empty()) {
            uint32_t lo = intervals.front().first;
            uint32_t hi = intervals.front().second;
            for (size_t j = 1; j < intervals.size(); ++j) {
                if (intervals[j].first <= hi) {
                    hi = std::max(hi, intervals[j].second);
                } else {
                    covered += hi - lo;
                    lo = intervals[j].first;
                    hi = intervals[j].second;
                }
            }
            covered += hi - lo;
        }
        area += uint64_t(x1 - x0) * covered;
    }
    return area;
}

} // namespace OptixDenoiserSpatial
