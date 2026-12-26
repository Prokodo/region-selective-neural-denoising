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
#include <optional>
#include <string>
#include <vector>
#include "spatial/SpatialGeometry.h"
#include <optix_denoiser_tiling.h>

namespace {

inline constexpr char kOutput[] = "output";
inline constexpr char kColorInput[] = "color";
inline constexpr char kMotionInput[] = "mvec";
inline constexpr char kAlbedoInput[] = "albedo";
inline constexpr char kNormalInput[] = "normal";
inline constexpr char kLinearZInput[] = "linearZ";
inline constexpr char kWorldMotionInput[] = "mvecW";
inline constexpr char kWorldPositionInput[] = "posW";
inline constexpr char kReuseValidity[] = "reuseValidity";

inline constexpr char kBlend[] = "blend";
inline constexpr char kModel[] = "model";
inline constexpr char kEnabled[] = "enabled";
inline constexpr char kDenoiseAlpha[] = "denoiseAlpha";

inline constexpr char kReuseMode[] = "reuseMode";
inline constexpr char kExecutionMode[] = "executionMode";
inline constexpr char kCameraCutTranslationThreshold[] = "cameraCutTranslationThreshold";
inline constexpr char kCameraCutAngleThresholdDegrees[] = "cameraCutAngleThresholdDegrees";

inline constexpr char kSpatialReuseGrid[] = "spatialReuseGrid";
inline constexpr char kSpatialHaloPixels[] = "spatialHaloPixels";
inline constexpr char kSpatialRoiGrouping[] = "spatialRoiGrouping";
inline constexpr char kSpatialReuseEnabled[] = "spatialReuseEnabled";
inline constexpr char kSpatialFeatherPixels[] = "spatialFeatherPixels";
inline constexpr char kSpatialReuseActiveTiles[] = "spatialReuseActiveTiles";
inline constexpr char kSpatialSelectionStrategy[] = "spatialSelectionStrategy";

inline constexpr char kSpatialBenchmarkMode[] = "spatialBenchmarkMode";
inline constexpr char kSpatialBenchmarkMask[] = "spatialBenchmarkMask";

inline const std::string kReuseReprojectFile = "RenderPasses/OptixDenoiser/ReuseReproject.ps.slang";
inline const std::string kConvertBufToTexFile = "RenderPasses/OptixDenoiser/ConvertBufToTex.ps.slang";
inline const std::string kConvertTexToBufFile = "RenderPasses/OptixDenoiser/ConvertTexToBuf.cs.slang";
inline const std::string kSpatialCompositeFile = "RenderPasses/OptixDenoiser/SpatialComposite.ps.slang";
inline const std::string kConvertNormalsToBufFile = "RenderPasses/OptixDenoiser/ConvertNormalsToBuf.cs.slang";
inline const std::string kConvertMotionVecFile = "RenderPasses/OptixDenoiser/ConvertMotionVectorInputs.cs.slang";

} // namespace

namespace OptixDenoiserPrivate {

using SpatialRect = OptixDenoiserSpatial::Rect;

struct ExecutionFrame {
    RenderContext* renderContext = nullptr;
    const RenderData* renderData = nullptr;

    ref<Texture> output;
    ref<Texture> color;
    ref<Texture> linearZ;
    ref<Texture> positionW;
    ref<Texture> reuseValidity;
    // Selection precedes scheduling so the freshness check can inspect the remaining
    // tiles. A forced RUN ignores this selection and refreshes the entire image.
    std::optional<std::array<uint32_t, 4>> selectedSpatialTiles;

    double spatialSelectionCpuUs = 0.0;
    bool historyTrackingEnabled = false;
    bool perTileFreshnessAuthoritative = false;
    bool spatialUpdate = false;
};

std::array<uint32_t, 4> spatialTileIdsFromMask(uint32_t mask);
std::vector<std::vector<uint32_t>> makeSpatialTileGroups(const std::array<uint32_t, 4>& selectedIds, const std::string& grouping);
// Tile IDs refer to the full grid. Each group yields one output rectangle
// in full-image pixels. Apply the halo only after grouping so internal
// tile boundaries do not become separate input margins.
std::vector<SpatialRect> makeSpatialRois(
    const std::vector<OptixUtilDenoiserImageTile>& layout,
    const OptixImage2D& output,
    uint2 size,
    uint32_t grid,
    const std::array<uint32_t, 4>& selectedIds,
    const std::string& grouping,
    bool useSdkLayout
);

OptixUtilDenoiserImageTile makeSpatialTile(const OptixImage2D& input, const OptixImage2D& output, const SpatialRect& roi, uint32_t halo);
OptixImage2D cropSpatialInput(const OptixImage2D& image, const SpatialRect& roi, uint32_t halo, uint32_t& offsetX, uint32_t& offsetY);
SpatialRect spatialRectBounds(const std::vector<SpatialRect>& tiles, const std::vector<size_t>& indices);
uint64_t spatialRectUnionArea(const std::vector<SpatialRect>& rects);

template <typename T, size_t N> std::string spatialTileValuesCsv(const std::array<T, N>& values) {
    std::string result;
    for (size_t i = 0; i < N; ++i) {
        if (i != 0) {
            result += ',';
        }
        result += std::to_string(values[i]);
    }
    return result;
}

} // namespace OptixDenoiserPrivate
