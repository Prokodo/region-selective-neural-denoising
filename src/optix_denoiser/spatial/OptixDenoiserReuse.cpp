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

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <optional>
#include <sstream>
#include <vector>

using namespace OptixDenoiserPrivate;

// Reprojection supplies a complete frame before any spatial work begins.
// A spatial update replaces parts of that frame and makes the composite
// the new history image. Without an update, only the mapping and previous
// geometry advance during reprojection. Diagnostic copies skip both steps.
void OptixDenoiser_::executeReuseFrame(const OptixDenoiserPrivate::ExecutionFrame& frame) {
    auto* pRenderContext = frame.renderContext;
    const auto& renderData = *frame.renderData;

    const auto& pColor = frame.color;
    const auto& pOutput = frame.output;
    const auto& pLinearZ = frame.linearZ;
    const auto& pPositionW = frame.positionW;
    const bool spatialUpdate = frame.spatialUpdate;
    const auto& pReuseValidity = frame.reuseValidity;
    const auto& selectedSpatialTiles = frame.selectedSpatialTiles;
    const double spatialSelectionCpuUs = frame.spatialSelectionCpuUs;
    const bool historyTrackingEnabled = frame.historyTrackingEnabled;
    const bool perTileFreshnessAuthoritative = frame.perTileFreshnessAuthoritative;

    // The auxiliary queue competes for GPU time without gating output readiness.
    contention_pilot::releaseAuxiliaryQueue(pRenderContext);
    contention_pilot::submitGraphicsWorkload();
    contention_pilot::beginOutputProduction(pRenderContext);

    const bool exactMaskComposition = mSpatialReuseEnabled && mSpatialSelectionStrategy == "explicit_mask";
    const ref<Texture> pReprojectedOutput = mSpatialReuseEnabled && (mSpatialFeatherPixels > 0 || exactMaskComposition)
        ? mpSpatialBaseTexture
        : pOutput;

    if (mReuseMode == "diagnostic_copy") {
        pRenderContext->copyResource(pReprojectedOutput.get(), mpHistoryTexture.get());
    } else {
        // Ping-pong the source map so reprojection never reads its own writes.
        const int32_t mapWriteIndex = mActiveSourceMap < 0 ? 0 : (1 - mActiveSourceMap);
        const int32_t mapReadIndex = mActiveSourceMap < 0 ? 1 : mActiveSourceMap;

        mpReuseFbo->attachColorTarget(pReprojectedOutput, 0);
        mpReuseFbo->attachColorTarget(mpSourceMap[mapWriteIndex], 1);
        mpReuseFbo->attachColorTarget(pReuseValidity, 2);

        auto var = mpReuseReproject->getRootVar();
        var["gHistoryColor"] = mpHistoryTexture;
        var["gRunHistoryLinearZ"] = mpHistoryLinearZ;
        var["gRunHistoryPositionW"] = mpRunHistoryPositionW;

        var["gCurrentColor"] = pColor;
        var["gCurrentLinearZ"] = pLinearZ;
        var["gMotionVec"] = renderData.getTexture(kMotionInput);
        var["gMotionVecW"] = renderData.getTexture(kWorldMotionInput);
        var["gCurrentPositionW"] = renderData.getTexture(kWorldPositionInput);

        var["gHistoryAge"] = mHistoryAge;
        var["gLinearSampler"] = mpHistorySampler;
        var["gRunViewProjNoJitter"] = mRunViewProjNoJitter;
        var["gPreviousFrameLinearZ"] = mpPreviousFrameLinearZ;
        var["gPreviousSourceMap"] = mpSourceMap[mapReadIndex];
        var["gPreviousFramePositionW"] = mpPreviousFramePositionW;
        var["gSpatialHistoryRebased"] = mSpatialReuseEnabled && mSpatialHistoryRebased ? 1u : 0u;
        var["gPreviousViewProjNoJitter"] = mpScene->getCamera()->getData().prevViewProjMatNoJitter;

        mpReuseReproject->execute(pRenderContext, mpReuseFbo);
        // Advance the previous-frame guides only after reprojection has consumed them.
        pRenderContext->copyResource(mpPreviousFrameLinearZ.get(), pLinearZ.get());
        pRenderContext->copyResource(mpPreviousFramePositionW.get(), pPositionW.get());
        mActiveSourceMap = mapWriteIndex;
    }

    if (spatialUpdate) {
        FALCOR_CHECK(selectedSpatialTiles.has_value(), "Spatial reuse action has no selected tile set.");
        const auto& selectedTileIds = selectedSpatialTiles.value();

        // Seed the output buffer with reprojected history before overwriting the ROI cores.
        contention_pilot::beginNeuralPreprocessing(pRenderContext);
        convertTexToBuf(pRenderContext, pColor, mDenoiser.interop.denoiserInput.buffer, mBufferSize);
        if (mHasAlbedoInput && mDenoiser.options.guideAlbedo) {
            convertTexToBuf(pRenderContext, renderData.getTexture(kAlbedoInput), mDenoiser.interop.albedo.buffer, mBufferSize);
        }

        if (mHasNormalInput && mDenoiser.options.guideNormal) {
            convertNormalsToBuf(
                pRenderContext,
                renderData.getTexture(kNormalInput),
                mDenoiser.interop.normal.buffer,
                mBufferSize,
                transpose(inverse(mpScene->getCamera()->getViewMatrix()))
            );
        }

        convertTexToBuf(pRenderContext, pReprojectedOutput, mDenoiser.interop.denoiserOutput.buffer, mBufferSize);
        contention_pilot::endNeuralPreprocessing(pRenderContext);

        pRenderContext->waitForFalcor();
        contention_pilot::recordNeuralBranchStart();
        contention_pilot::recordNeuralHdrPreprocessStart();
        // All regions share one HDR intensity estimate. Computing it per ROI would
        // change the normalization when the same tiles are grouped differently.
        if (mDenoiser.params.hdrIntensity) {
            optixDenoiserComputeIntensity(
                mDenoiser.denoiser,
                nullptr,
                &mDenoiser.layer.input,
                mDenoiser.params.hdrIntensity,
                mDenoiser.scratchBuffer.getDevicePtr(),
                mDenoiser.scratchBuffer.getSize()
            );
        }
        contention_pilot::recordNeuralHdrPreprocessEnd();

        const uint32_t tileWidth = (mBufferSize.x + mSpatialGrid - 1u) / mSpatialGrid;
        const uint32_t tileHeight = (mBufferSize.y + mSpatialGrid - 1u) / mSpatialGrid;
        const uint32_t sdkOverlap = mSpatialDenoiser.sizes.overlapWindowSizeInPixels;
        const bool useSdkLayout = mSpatialSelectionStrategy == "fixed_central";
        std::vector<OptixUtilDenoiserImageTile> tileLayout;

        if (useSdkLayout) {
            const OptixResult splitResult = optixUtilDenoiserSplitImage(
                mDenoiser.layer.input,
                mDenoiser.layer.output,
                sdkOverlap,
                tileWidth,
                tileHeight,
                tileLayout
            );
            FALCOR_CHECK(splitResult == OPTIX_SUCCESS, "OptiX reference tile layout split failed ({})", static_cast<int>(splitResult));
        }

        const auto roiBuildStart = std::chrono::steady_clock::now();
        const auto rois = makeSpatialRois(
            tileLayout,
            mDenoiser.layer.output,
            mBufferSize,
            mSpatialGrid,
            selectedTileIds,
            mSpatialRoiGrouping,
            useSdkLayout
        );
        const double roiBuildCpuUs = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - roiBuildStart
        ).count();

        FALCOR_CHECK(!rois.empty(), "Spatial ROI grouping produced no regions.");

        const uint32_t tileOverlap = mSpatialHaloPixels;
        std::vector<OptixUtilDenoiserImageTile> albedoLayout, normalLayout;

        // Reuse SDK guide descriptors only when the grouping and halo match its layout.
        if (useSdkLayout && mSpatialRoiGrouping == "tiles4" && tileOverlap == sdkOverlap && mDenoiser.options.guideAlbedo && mDenoiser.guideLayer.albedo.data) {
            const OptixResult result = optixUtilDenoiserSplitImage(
                mDenoiser.guideLayer.albedo, mDenoiser.layer.output, sdkOverlap, tileWidth, tileHeight, albedoLayout
            );
            FALCOR_CHECK(result == OPTIX_SUCCESS && albedoLayout.size() == tileLayout.size(), "OptiX albedo tile split failed.");
        }

        if (useSdkLayout && mSpatialRoiGrouping == "tiles4" && tileOverlap == sdkOverlap &&
            mDenoiser.options.guideNormal && mDenoiser.guideLayer.normal.data) {
            const OptixResult result = optixUtilDenoiserSplitImage(
                mDenoiser.guideLayer.normal, mDenoiser.layer.output, sdkOverlap, tileWidth, tileHeight, normalLayout
            );
            FALCOR_CHECK(result == OPTIX_SUCCESS && normalLayout.size() == tileLayout.size(), "OptiX normal tile split failed.");
        }

        // Merging reduces the number of invocations but can include gaps between
        // tiles. The union counts those extra pixels once. Summing the boxes also
        // counts work repeated where groups overlap. Neither includes input halos.
        uint64_t activePixels = 0;
        std::vector<SpatialRect> requestedRects;
        requestedRects.reserve(selectedTileIds.size());

        for (const uint32_t tileId : selectedTileIds) {
            const uint32_t row = tileId / mSpatialGrid, col = tileId % mSpatialGrid;
            const uint32_t x = col * tileWidth, y = row * tileHeight;

            const SpatialRect target{
                x, y, std::min(tileWidth, mBufferSize.x - x), std::min(tileHeight, mBufferSize.y - y)
            };

            requestedRects.push_back(target);
            activePixels += uint64_t(target.width) * target.height;
        }

        uint64_t bboxOutputPixels = 0;
        for (const auto& roi : rois) {
            bboxOutputPixels += uint64_t(roi.width) * roi.height;
        }

        const uint64_t bboxOutputUnionPixels = spatialRectUnionArea(rois);
        FALCOR_CHECK(
            bboxOutputUnionPixels >= activePixels,
            "ROI grouping does not cover requested output tiles (bbox union {}, requested {}).",
            bboxOutputUnionPixels,
            activePixels
        );

        const uint64_t unrequestedOutputPixels = bboxOutputUnionPixels - activePixels;
        const uint64_t outputOverlapPixels = bboxOutputPixels - bboxOutputUnionPixels;

        SpatialGpuSample sample;

        sample.tileCount = 4;
        sample.activePixels = activePixels;
        sample.bboxOutputPixels = bboxOutputUnionPixels;
        sample.outputOverlapPixels = outputOverlapPixels;
        sample.unrequestedOutputPixels = unrequestedOutputPixels;
        sample.frameIndex = contention_pilot::currentFrameIndex();
        sample.roiCount = static_cast<uint32_t>(rois.size());
        sample.selectorCpuUs = spatialSelectionCpuUs;
        sample.roiBuildCpuUs = roiBuildCpuUs;

        // CUDA events delimit the invocation interval; CPU dispatch includes event setup and ROI submission.
        const auto dispatchStart = std::chrono::steady_clock::now();
        FALCOR_CUDA_CHECK(cudaEventCreate(&sample.start));
        FALCOR_CUDA_CHECK(cudaEventCreate(&sample.end));
        FALCOR_CUDA_CHECK(cudaEventRecord(sample.start, nullptr));
        contention_pilot::recordNeuralInvokeStart();

        mSpatialDenoiser.params = mDenoiser.params;

        std::vector<SpatialRect> inputRects;
        const auto groups = makeSpatialTileGroups(selectedTileIds, mSpatialRoiGrouping);
        for (size_t roiIndex = 0; roiIndex < rois.size(); ++roiIndex) {
            const SpatialRect& roi = rois[roiIndex];
            const bool useSdkTile = useSdkLayout && mSpatialRoiGrouping == "tiles4" && tileOverlap == sdkOverlap;
            const OptixUtilDenoiserImageTile tile = useSdkTile
                ? tileLayout[selectedTileIds[roiIndex]]
                : makeSpatialTile(mDenoiser.layer.input, mDenoiser.layer.output, roi, tileOverlap);

            OptixDenoiserLayer tileLayer{};
            tileLayer.input = tile.input;
            tileLayer.output = tile.output;

            // Guide inputs must cover the same halo-expanded rectangle as the noisy input.
            OptixDenoiserGuideLayer tileGuide = mDenoiser.guideLayer;
            if (mDenoiser.options.guideAlbedo && mDenoiser.guideLayer.albedo.data) {
                if (!albedoLayout.empty()) {
                    tileGuide.albedo = albedoLayout[selectedTileIds[roiIndex]].input;
                } else {
                    uint32_t ignoredX = 0, ignoredY = 0;
                    tileGuide.albedo = cropSpatialInput(mDenoiser.guideLayer.albedo, roi, tileOverlap, ignoredX, ignoredY);
                }
            }

            if (mDenoiser.options.guideNormal && mDenoiser.guideLayer.normal.data) {
                if (!normalLayout.empty()) {
                    tileGuide.normal = normalLayout[selectedTileIds[roiIndex]].input;
                } else {
                    uint32_t ignoredX = 0, ignoredY = 0;
                    tileGuide.normal = cropSpatialInput(mDenoiser.guideLayer.normal, roi, tileOverlap, ignoredX, ignoredY);
                }
            }

            const OptixResult invokeResult = optixDenoiserInvoke(
                mSpatialDenoiser.denoiser,
                nullptr,
                &mSpatialDenoiser.params,
                mSpatialDenoiser.stateBuffer.getDevicePtr(),
                mSpatialDenoiser.stateBuffer.getSize(),
                &tileGuide,
                &tileLayer,
                1u,
                tile.inputOffsetX,
                tile.inputOffsetY,
                mSpatialDenoiser.scratchBuffer.getDevicePtr(),
                mSpatialDenoiser.scratchBuffer.getSize()
            );

            FALCOR_CHECK(invokeResult == OPTIX_SUCCESS, "OptiX spatial ROI {} invoke failed ({})", roiIndex, static_cast<int>(invokeResult));
            sample.processedInputPixels += uint64_t(tile.input.width) * tile.input.height;

            const uint32_t inputX = roi.x - tile.inputOffsetX;
            const uint32_t inputY = roi.y - tile.inputOffsetY;
            inputRects.push_back({inputX, inputY, static_cast<uint32_t>(tile.input.width), static_cast<uint32_t>(tile.input.height)});

            std::ostringstream tileIdText;
            for (size_t i = 0; i < groups[roiIndex].size(); ++i) {
                if (i) {
                    tileIdText << ',';
                }

                tileIdText << groups[roiIndex][i];
            }

            logInfo(
                "SPATIAL_ROI_INVOKE frame={} roi={} tile_ids={} x={} y={} "
                "output={}x{} input={}x{} input_origin={},{} input_offset={},{} halo={}",
                sample.frameIndex,
                roiIndex,
                tileIdText.str(),
                roi.x,
                roi.y,
                tile.output.width,
                tile.output.height,
                tile.input.width,
                tile.input.height,
                inputX,
                inputY,
                tile.inputOffsetX,
                tile.inputOffsetY,
                tileOverlap
            );
        }

        // Count repeated input pixels separately from the union of the input ROIs.
        sample.inputOverlapPixels = sample.processedInputPixels - spatialRectUnionArea(inputRects);
        contention_pilot::recordNeuralInvokeEnd();
        FALCOR_CUDA_CHECK(cudaEventRecord(sample.end, nullptr));
        contention_pilot::recordNeuralBranchEnd();

        sample.dispatchCpuUs = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - dispatchStart
        ).count();

        mSpatialGpuSamples.push_back(sample);

        // Finish CUDA writes before Falcor reads the shared output buffer.
        pRenderContext->waitForCuda();

        // Direct replacement can reuse the output seeded before inference. Both
        // other paths need the original reprojection inside a denoised rectangle,
        // either to restore gaps in a mask or to blend along the boundary.
        if (mSpatialFeatherPixels > 0 || exactMaskComposition) {
            if (exactMaskComposition) {
                // A merged ROI may span gaps between selected tiles. Preserve reprojected color in those gaps.
                FALCOR_CHECK(
                    mpSpatialCandidateTexture && mpSpatialComposite,
                    "Explicit-mask composition requires the candidate texture and spatial composite pass."
                );
                convertBufToTex(pRenderContext, mDenoiser.interop.denoiserOutput.buffer, mpSpatialCandidateTexture, mBufferSize);
                mpFbo->attachColorTarget(pOutput, 0);

                auto compositeVar = mpSpatialComposite->getRootVar();
                compositeVar["gReprojected"] = pReprojectedOutput;
                compositeVar["gSpatialCandidate"] = mpSpatialCandidateTexture;
                compositeVar["GlobalCB"]["gTileMask"] = mSpatialBenchmarkMask;
                compositeVar["GlobalCB"]["gGrid"] = mSpatialGrid;
                compositeVar["GlobalCB"]["gTileWidth"] = tileWidth;
                compositeVar["GlobalCB"]["gTileHeight"] = tileHeight;
                compositeVar["GlobalCB"]["gUseTileMask"] = 1u;

                mpSpatialComposite->execute(pRenderContext, mpFbo);

                logInfo(
                    "SPATIAL_COMPOSITE frame={} mode=exact_tile_mask mask=0x{:04x} "
                    "requested_pixels={} bbox_union_pixels={} unrequested_pixels={}",
                    sample.frameIndex,
                    mSpatialBenchmarkMask,
                    activePixels,
                    bboxOutputUnionPixels,
                    unrequestedOutputPixels
                );
            } else {
                FALCOR_CHECK(
                    rois.size() == 1 && mpSpatialCandidateTexture,
                    "Spatial feather compositing requires one merged ROI and a candidate texture."
                );
                convertBufToTex(pRenderContext, mDenoiser.interop.denoiserOutput.buffer, mpSpatialCandidateTexture, mBufferSize);

                const SpatialRect& roi = rois[0];
                auto compositeVar = mpSpatialComposite->getRootVar();
                compositeVar["gReprojected"] = pReprojectedOutput;
                compositeVar["gSpatialCandidate"] = mpSpatialCandidateTexture;
                compositeVar["GlobalCB"]["gRoiOrigin"] = uint2(roi.x, roi.y);
                compositeVar["GlobalCB"]["gRoiSize"] = uint2(roi.width, roi.height);
                compositeVar["GlobalCB"]["gFeatherPixels"] = mSpatialFeatherPixels;
                compositeVar["GlobalCB"]["gUseTileMask"] = 0u;

                mpFbo->attachColorTarget(pOutput, 0);
                mpSpatialComposite->execute(pRenderContext, mpFbo);

                logInfo(
                    "SPATIAL_COMPOSITE frame={} mode=feathered width={} roi={}x{}+{},{}",
                    sample.frameIndex,
                    mSpatialFeatherPixels,
                    roi.width,
                    roi.height,
                    roi.x,
                    roi.y
                );
            }
        } else {
            convertBufToTex(pRenderContext, mDenoiser.interop.denoiserOutput.buffer, pOutput, mBufferSize);
        }

        // The composite becomes the next history image in current-frame coordinates.
        // Old source maps point into the previous image and must be discarded.
        // Tile ages still track the last denoising pass over each tile.
        pRenderContext->copyResource(mpHistoryTexture.get(), pOutput.get());
        if (pLinearZ && mpHistoryLinearZ) {
            pRenderContext->copyResource(mpHistoryLinearZ.get(), pLinearZ.get());
        }
        if (pLinearZ && mpPreviousFrameLinearZ) {
            pRenderContext->copyResource(mpPreviousFrameLinearZ.get(), pLinearZ.get());
        }
        if (pPositionW && mpRunHistoryPositionW && mpPreviousFramePositionW) {
            pRenderContext->copyResource(mpRunHistoryPositionW.get(), pPositionW.get());
            pRenderContext->copyResource(mpPreviousFramePositionW.get(), pPositionW.get());
        }

        mActiveSourceMap = -1;
        mSpatialHistoryRebased = true;
        mHistorySourceFrameIndex = contention_pilot::currentFrameIndex();
        mRunViewProjNoJitter = mpScene->getCamera()->getData().viewProjMatNoJitter;
        for (auto& age : mSpatialTileAges) {
            ++age;
        }
        for (const uint32_t tileId : selectedTileIds) {
            mSpatialTileAges[tileId] = 0;
            mSpatialTileLastRefreshFrames[tileId] = sample.frameIndex;
        }

        uint32_t selectedMask = 0;
        for (const uint32_t tileId : selectedTileIds) {
            selectedMask |= (1u << tileId);
        }
        ++mSpatialRotationCursor;

        logInfo(
            "SPATIAL_REUSE_ACTION frame={} policy=REUSE selection={} selected_tiles={},{},{},{} "
            "tile_mask=0x{:04x} roi_grouping={} roi_count={} active_pixels={} bbox_output_pixels={} "
            "unrequested_output_pixels={} output_overlap_pixels={} processed_input_pixels={} input_overlap_pixels={} "
            "total_pixels={} max_tile_age={} tile_ages={} tile_last_refresh_frames={} "
            "selector_cpu_us={:.3f} roi_build_cpu_us={:.3f} benchmark_mode={}",
            sample.frameIndex,
            mSpatialSelectionStrategy,
            selectedTileIds[0],
            selectedTileIds[1],
            selectedTileIds[2],
            selectedTileIds[3],
            selectedMask,
            mSpatialRoiGrouping,
            rois.size(),
            activePixels,
            bboxOutputUnionPixels,
            unrequestedOutputPixels,
            outputOverlapPixels,
            sample.processedInputPixels,
            sample.inputOverlapPixels,
            uint64_t(mBufferSize.x) * uint64_t(mBufferSize.y),
            *std::max_element(mSpatialTileAges.begin(), mSpatialTileAges.end()),
            spatialTileValuesCsv(mSpatialTileAges),
            spatialTileValuesCsv(mSpatialTileLastRefreshFrames),
            spatialSelectionCpuUs,
            roiBuildCpuUs,
            mSpatialBenchmarkMode
        );
    }

    contention_pilot::recordOutputReady(pRenderContext);
    ++mHistoryAge;
}
