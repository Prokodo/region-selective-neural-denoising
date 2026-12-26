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
#include "OptixDenoiser.h"
#include "OptixDenoiserPrivate.h"
#include "ContentionPilot.h"

#include <optix_denoiser_tiling.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <sstream>
#include <vector>

namespace OptixDenoiserPrivate {

std::array<uint32_t, 4> selectSpatialTiles(const std::string& strategy, const std::array<uint32_t, 16>& ages, uint32_t updateCount);

} // namespace OptixDenoiserPrivate

using namespace OptixDenoiserPrivate;

void OptixDenoiser_::execute(RenderContext* pRenderContext, const RenderData& renderData) {
    if (mSpatialReuseEnabled) {
        collectSpatialGpuSamples();
    }

    if (mEnabled && mpScene) {
        const ref<Texture> pOutput = renderData.getTexture(kOutput);
        const ref<Texture> pColor = renderData.getTexture(kColorInput);
        const ref<Texture> pLinearZ = mHasLinearZInput ? renderData.getTexture(kLinearZInput) : nullptr;
        const ref<Texture> pPositionW = mHasWorldPositionInput ? renderData.getTexture(kWorldPositionInput) : nullptr;
        const ref<Texture> pReuseValidity = mReuseMode == "reproject" ? renderData.getTexture(kReuseValidity) : nullptr;

        const bool schedulerActive = contention_pilot::isActive();
        if (mRecreateDenoiser) {
            invalidateHistory("denoiser_recreated");
        }

        const bool historyTrackingEnabled = (schedulerActive && !mFullFrameMode) || mSpatialReuseEnabled;
        if (historyTrackingEnabled) {
            ensureHistoryResources(pRenderContext, pOutput, pLinearZ, pPositionW);
        }

        // Camera cuts and projection or exposure changes invalidate the history anchor.
        if ((schedulerActive && !mFullFrameMode) || mSpatialReuseEnabled) {
            const auto& camera = mpScene->getCamera();
            const float3 position = camera->getPosition();
            const float3 direction = normalize(camera->getTarget() - position);
            if (mPreviousCameraPoseValid) {
                const float translation = length(position - mPreviousCameraPosition);
                const float cosine = std::clamp(dot(direction, mPreviousCameraDirection), -1.f, 1.f);
                const float angleDegrees = acos(cosine) * (180.f / 3.14159265358979323846f);

                if (translation > mCameraCutTranslationThreshold || angleDegrees > mCameraCutAngleThresholdDegrees) {
                    invalidateHistory("camera_cut");
                }
            }

            mPreviousCameraPosition = position;
            mPreviousCameraDirection = direction;
            mPreviousCameraPoseValid = true;
            const float cameraProperties[] = {
                camera->getFocalLength(),
                camera->getAspectRatio(),
                camera->getFrameWidth(),
                camera->getFrameHeight(),
                camera->getNearPlane(),
                camera->getFarPlane(),
                camera->getFocalDistance(),
                camera->getApertureRadius(),
                camera->getShutterSpeed(),
                camera->getISOSpeed()
            };

            if (mPreviousCameraPropertiesValid) {
                bool propertiesChanged = false;
                for (size_t i = 0; i < 10; ++i) {
                    propertiesChanged |= cameraProperties[i] != mPreviousCameraProperties[i];
                }

                if (propertiesChanged) {
                    invalidateHistory("camera_projection_or_exposure_changed");
                }
            }

            std::copy(cameraProperties, cameraProperties + 10, mPreviousCameraProperties);
            mPreviousCameraPropertiesValid = true;
        }

        // The temporal model consumes the previous OptiX output on each invocation.
        // Skipping an invocation would leave that input out of step with the motion
        // vectors, which describe only the transition from the preceding frame.
        const bool nonTemporalModel = mDenoiser.modelKind != OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_TEMPORAL;
        const bool baseReuseInputsValid = nonTemporalModel && (
            mReuseMode == "diagnostic_copy" ||
            (
                mHasMotionInput &&
                mHasWorldPositionInput &&
                mHasWorldMotionInput &&
                mHasLinearZInput &&
                pLinearZ && pPositionW && pReuseValidity &&
                mpHistoryLinearZ && mpPreviousFrameLinearZ &&
                mpRunHistoryPositionW && mpPreviousFramePositionW
            )
        );

        std::optional<std::array<uint32_t, 4>> selectedSpatialTiles;
        double spatialSelectionCpuUs = 0.0;

        // Measure selection alone, excluding the subsequent freshness checks.
        if (mSpatialReuseEnabled) {
            const auto spatialSelectionStart = std::chrono::steady_clock::now();
            selectedSpatialTiles = mSpatialSelectionStrategy == "explicit_mask"
                ? mSpatialBenchmarkTileIds
                : selectSpatialTiles(mSpatialSelectionStrategy, mSpatialTileAges, mSpatialRotationCursor);

            spatialSelectionCpuUs = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - spatialSelectionStart
            ).count();
        }

        bool spatialTileAgeSafe = true;

        // Selected tiles would be refreshed now. An unselected tile already three
        // frames old would exceed the limit, forcing a full RUN outside benchmarks.
        if (mSpatialReuseEnabled) {
            FALCOR_CHECK(selectedSpatialTiles.has_value(), "Spatial reuse is enabled without a selected tile set.");

            const auto& selectedTileIds = selectedSpatialTiles.value();

            for (uint32_t tile = 0; tile < mSpatialTileAges.size(); ++tile) {
                const bool selected = std::find(selectedTileIds.begin(), selectedTileIds.end(), tile) != selectedTileIds.end();
                if (!mSpatialBenchmarkMode && !selected && mSpatialTileAges[tile] >= 3) {
                    spatialTileAgeSafe = false;
                }
            }
        }

        const bool spatialReuseValid = !mSpatialReuseEnabled || (
            mReuseMode == "reproject" &&
            mDenoiser.modelKind == OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR &&
            spatialTileAgeSafe
        );

        const bool reuseInputsValid = baseReuseInputsValid && spatialReuseValid;
        // The soft-refresh cycle enforces freshness per tile, so its tile-age guard
        // replaces the global history-age limit in decideAction().
        const bool perTileFreshnessAuthoritative = mSpatialReuseEnabled && mSpatialSelectionStrategy == "soft_refresh_cycle";
        const contention_pilot::Action action = contention_pilot::decideAction(
            pRenderContext,
            mHistoryValid,
            mHistoryAge,
            mHistoryInvalidReason,
            reuseInputsValid,
            mHistoryValid ? std::optional<uint64_t>(mHistorySourceFrameIndex) : std::nullopt,
            perTileFreshnessAuthoritative
        );

        FALCOR_CHECK(
            !mFullFrameMode || action == contention_pilot::Action::Run,
            "Full-frame reference mode must execute a full RUN on every frame."
        );

        const bool spatialUpdate = mSpatialReuseEnabled && action == contention_pilot::Action::Reuse;
        OptixDenoiserPrivate::ExecutionFrame executionFrame{
            pRenderContext,
            &renderData,
            pOutput,
            pColor,
            pLinearZ,
            pPositionW,
            pReuseValidity,
            selectedSpatialTiles,
            spatialSelectionCpuUs,
            historyTrackingEnabled,
            perTileFreshnessAuthoritative,
            spatialUpdate
        };

        if (action == contention_pilot::Action::Run) {
            executeFullFrameRun(executionFrame);
        } else {
            executeReuseFrame(executionFrame);
        }
    } else {
        invalidateHistory("denoiser_disabled_or_scene_missing");
        pRenderContext->blit(renderData.getTexture(kColorInput)->getSRV(), renderData.getTexture(kOutput)->getRTV());
    }
}

namespace OptixDenoiserPrivate {

std::vector<SpatialRect> makeSpatialRois(
    const std::vector<OptixUtilDenoiserImageTile>& layout,
    const OptixImage2D& output,
    uint2 size,
    uint32_t grid,
    const std::array<uint32_t, 4>& selectedIds,
    const std::string& grouping,
    bool useSdkLayout
) {
    if (useSdkLayout) {
        FALCOR_CHECK(layout.size() == 16, "Expected a 4x4 SDK tile layout, got {} descriptors.", layout.size());
    }

    uint32_t pixelStride = 0;
    if (useSdkLayout) {
        FALCOR_CHECK(optixUtilGetPixelStride(output, pixelStride) == OPTIX_SUCCESS, "Unsupported OptiX output format.");
    }

    std::vector<SpatialRect> selected;
    const uint32_t tileWidth = (size.x + grid - 1u) / grid;
    const uint32_t tileHeight = (size.y + grid - 1u) / grid;
    for (const uint32_t id : selectedIds) {
        FALCOR_CHECK(id < grid * grid, "Spatial tile index {} is outside the {}x{} grid.", id, grid, grid);

        if (useSdkLayout) {
            // Recover the SDK output rectangle from its byte offset in the full image.
            const auto& tile = layout[id];
            const size_t offset = static_cast<size_t>(tile.output.data - output.data);

            const uint32_t y = static_cast<uint32_t>(offset / output.rowStrideInBytes);
            const uint32_t x = static_cast<uint32_t>((offset % output.rowStrideInBytes) / pixelStride);

            selected.push_back(
                {x, y, static_cast<uint32_t>(tile.output.width), static_cast<uint32_t>(tile.output.height)}
            );
        } else {
            // Clip the logical grid tiles at the image boundary.
            const uint32_t row = id / grid, col = id % grid;
            const uint32_t x = col * tileWidth, y = row * tileHeight;

            selected.push_back({x, y, std::min(tileWidth, size.x - x), std::min(tileHeight, size.y - y)});
        }
    }

    if (grouping == "rows2") {
        FALCOR_CHECK(
            selected[0].y == selected[1].y && selected[0].y + selected[0].height == selected[2].y &&
                selected[2].y == selected[3].y,
            "SDK selected tiles do not form two mergeable rows."
        );
        return {spatialRectBounds(selected, {0, 1}), spatialRectBounds(selected, {2, 3})};
    }

    if (grouping == "merged1") {
        FALCOR_CHECK(
            selected[0].y + selected[0].height == selected[2].y && selected[0].x + selected[0].width == selected[1].x &&
                selected[2].x + selected[2].width == selected[3].x,
            "SDK selected tiles do not form one rectangular 2x2 ROI."
        );
    }

    std::vector<SpatialRect> rois;

    for (const auto& group : makeSpatialTileGroups(selectedIds, grouping)) {
        std::vector<size_t> indices;
        indices.reserve(group.size());
        // Groups contain tile IDs; selected rectangles follow the selection order.
        for (const uint32_t tileId : group) {
            const auto it = std::find(selectedIds.begin(), selectedIds.end(), tileId);
            FALCOR_CHECK(it != selectedIds.end(), "Spatial ROI group references unselected tile {}.", tileId);
            indices.push_back(static_cast<size_t>(it - selectedIds.begin()));
        }
        rois.push_back(indices.size() == 1 ? selected[indices.front()] : spatialRectBounds(selected, indices));
    }

    return rois;
}

OptixUtilDenoiserImageTile makeSpatialTile(const OptixImage2D& input, const OptixImage2D& output, const SpatialRect& roi, uint32_t halo) {
    OptixUtilDenoiserImageTile tile{};
    tile.input = cropSpatialInput(input, roi, halo, tile.inputOffsetX, tile.inputOffsetY);

    uint32_t outputPixelStride = 0;
    FALCOR_CHECK(optixUtilGetPixelStride(output, outputPixelStride) == OPTIX_SUCCESS, "Unsupported OptiX output pixel format.");

    // The output covers only the core ROI, not the surrounding input halo.
    tile.output = output;
    tile.output.data += size_t(roi.y) * output.rowStrideInBytes + size_t(roi.x) * outputPixelStride;
    tile.output.width = roi.width;
    tile.output.height = roi.height;
    return tile;
}

OptixImage2D cropSpatialInput(
    const OptixImage2D& image, const SpatialRect& roi, uint32_t halo, uint32_t& offsetX, uint32_t& offsetY
) {
    uint32_t pixelStride = 0;

    FALCOR_CHECK(optixUtilGetPixelStride(image, pixelStride) == OPTIX_SUCCESS, "Unsupported OptiX image pixel format.");
    const auto crop = OptixDenoiserSpatial::crop(roi, image.width, image.height, halo);
    FALCOR_CHECK(crop.has_value(), "Spatial ROI lies outside its input image.");

    // Crop by offsetting the device pointer; retain the full-image row stride.
    OptixImage2D cropped = image;
    cropped.data += size_t(crop->rect.y) * image.rowStrideInBytes + size_t(crop->rect.x) * pixelStride;
    cropped.width = crop->rect.width;
    cropped.height = crop->rect.height;

    // Offsets locate the output core within the halo-expanded input.
    offsetX = crop->offsetX;
    offsetY = crop->offsetY;
    return cropped;
}

std::array<uint32_t, 4> spatialTileIdsFromMask(uint32_t mask) {
    std::array<uint32_t, 4> ids{};
    FALCOR_CHECK(
        OptixDenoiserSpatial::tileIdsFromMask(mask, ids),
        "Spatial benchmark mask 0x{:04x} must select exactly four tiles.",
        mask
    );
    return ids;
}

std::vector<std::vector<uint32_t>> makeSpatialTileGroups(const std::array<uint32_t, 4>& selectedIds, const std::string& grouping) {
    auto groups = OptixDenoiserSpatial::tileGroups(selectedIds, grouping);
    FALCOR_CHECK(!groups.empty(), "Unsupported spatial ROI grouping '{}'.", grouping);
    return groups;
}

std::array<uint32_t, 4> selectSpatialTiles(const std::string& strategy, const std::array<uint32_t, 16>& ages, uint32_t updateCount) {
    return OptixDenoiserSpatial::selectTiles(strategy, ages, updateCount);
}

SpatialRect spatialRectBounds(const std::vector<SpatialRect>& tiles, const std::vector<size_t>& indices) {
    const auto rect = OptixDenoiserSpatial::bounds(tiles, indices);
    FALCOR_CHECK(rect.has_value(), "Cannot form a spatial ROI from an empty or invalid tile group.");
    return rect.value();
}

uint64_t spatialRectUnionArea(const std::vector<SpatialRect>& rects) {
    return OptixDenoiserSpatial::unionArea(rects);
}

} // namespace OptixDenoiserPrivate
