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

// OptiX temporal feedback and render-graph history serve different consumers.
// The temporal model reads its previous output through the OptiX layer.
// External REUSE reads a texture snapshot that survives subsequent writes
// to the shared output buffer.
void OptixDenoiser_::executeFullFrameRun(const OptixDenoiserPrivate::ExecutionFrame& frame) {
    auto* pRenderContext = frame.renderContext;
    const auto& renderData = *frame.renderData;
    const auto& pColor = frame.color;
    const auto& pOutput = frame.output;
    const auto& pLinearZ = frame.linearZ;
    const auto& pPositionW = frame.positionW;
    const auto& pReuseValidity = frame.reuseValidity;

    const bool spatialUpdate = frame.spatialUpdate;
    const auto& selectedSpatialTiles = frame.selectedSpatialTiles;
    const double spatialSelectionCpuUs = frame.spatialSelectionCpuUs;
    const bool historyTrackingEnabled = frame.historyTrackingEnabled;
    const bool perTileFreshnessAuthoritative = frame.perTileFreshnessAuthoritative;

    if (mRecreateDenoiser) {
        // Temporal denoising requires motion vectors. Fall back to HDR when flow is unavailable.
        if (!mHasMotionInput && mDenoiser.modelKind == OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_TEMPORAL) {
            mSelectedModel = OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR;
            mDenoiser.modelKind = OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR;
        }
        setupDenoiser();
        mRecreateDenoiser = false;
        mIsFirstFrame = true;
    }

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

    if (mHasMotionInput && mDenoiser.modelKind == OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_TEMPORAL) {
        convertMotionVectors(pRenderContext, renderData.getTexture(kMotionInput), mDenoiser.interop.motionVec.buffer, mBufferSize);
    }
    contention_pilot::endNeuralPreprocessing(pRenderContext);

    // Complete Falcor's buffer writes before OptiX accesses the shared memory.
    pRenderContext->waitForFalcor();
    contention_pilot::releaseAuxiliaryQueue(pRenderContext);
    contention_pilot::submitGraphicsWorkload();
    contention_pilot::recordNeuralBranchStart();
    contention_pilot::recordNeuralHdrPreprocessStart();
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

    if (mDenoiser.params.hdrAverageColor) {
        optixDenoiserComputeAverageColor(
            mDenoiser.denoiser,
            nullptr,
            &mDenoiser.layer.input,
            mDenoiser.params.hdrAverageColor,
            mDenoiser.scratchBuffer.getDevicePtr(),
            mDenoiser.scratchBuffer.getSize()
        );
    }

    contention_pilot::recordNeuralHdrPreprocessEnd();

    // Seed the previous-output descriptor with the noisy input after initialization.
    // The denoised output becomes the history source after the first invocation.
    if (mIsFirstFrame) {
        mDenoiser.layer.previousOutput = mDenoiser.layer.input;
    }

    if (!mSpatialReuseEnabled) {
        logInfo(
            "OPTIX_FULL_FRAME_INVOKE frame={} model={} input={}x{} output={}x{} offset=0,0 spatial_reuse=false",
            contention_pilot::currentFrameIndex(),
            mDenoiser.modelKind == OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR ? "HDR" : "non_HDR",
            mDenoiser.layer.input.width,
            mDenoiser.layer.input.height,
            mDenoiser.layer.output.width,
            mDenoiser.layer.output.height
        );
    }

    contention_pilot::recordNeuralInvokeStart();
    optixDenoiserInvoke(
        mDenoiser.denoiser,
        nullptr,
        &mDenoiser.params,
        mDenoiser.stateBuffer.getDevicePtr(),
        mDenoiser.stateBuffer.getSize(),
        &mDenoiser.guideLayer,
        &mDenoiser.layer,
        1u,
        0u,
        0u,
        mDenoiser.scratchBuffer.getDevicePtr(),
        mDenoiser.scratchBuffer.getSize()
    );

    contention_pilot::recordNeuralInvokeEnd();
    contention_pilot::recordNeuralBranchEnd();
    // Complete CUDA writes before reading the denoised buffer from Falcor.
    pRenderContext->waitForCuda();
    contention_pilot::beginOutputProduction(pRenderContext);
    convertBufToTex(pRenderContext, mDenoiser.interop.denoiserOutput.buffer, pOutput, mBufferSize);
    // Preserve the nine-output capture contract. A zero validity mask indicates
    // that the full-frame reference did not consume reused history.
    if (mFullFrameMode && pReuseValidity) {
        pRenderContext->clearRtv(pReuseValidity->getRTV().get(), float4(0.f, 0.f, 0.f, 0.f));
    }

    if (historyTrackingEnabled) {
        // Store the denoised color and matching geometry as the new history anchor.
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

        mHistoryValid = true;
        mHistoryAge = 0;
        mActiveSourceMap = -1;
        mHistorySourceFrameIndex = contention_pilot::currentFrameIndex();
        // A full RUN refreshes every tile, regardless of the spatial selection policy.
        if (mSpatialReuseEnabled) {
            mSpatialTileAges.fill(0);
            mSpatialTileLastRefreshFrames.fill(contention_pilot::currentFrameIndex());
            mSpatialHistoryRebased = false;
        }

        mRunViewProjNoJitter = mpScene->getCamera()->getData().viewProjMatNoJitter;
        mHistoryInvalidReason.clear();
        if (pReuseValidity) {
            pRenderContext->clearRtv(pReuseValidity->getRTV().get(), float4(1.f, 1.f, 1.f, 1.f));
        }

        if (perTileFreshnessAuthoritative) {
            logInfo(
                "SOFT_REFRESH_TILE_STATE frame={} action=FULL_RUN tile_ages={} tile_last_refresh_frames={}",
                contention_pilot::currentFrameIndex(),
                spatialTileValuesCsv(mSpatialTileAges),
                spatialTileValuesCsv(mSpatialTileLastRefreshFrames)
            );
        }
    }

    contention_pilot::recordOutputReady(pRenderContext);
    if (mIsFirstFrame) {
        mDenoiser.layer.previousOutput = mDenoiser.layer.output;
        mIsFirstFrame = false;
    }
}
