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

// Invalidation keeps the allocations alive. Until a full RUN establishes
// a new image and matching geometry, mHistoryValid prevents reads even
// though the cleared age counters look like a freshly denoised frame.
void OptixDenoiser_::invalidateHistory(const std::string& reason) {
    mHistoryValid = false;
    mHistoryAge = 0;
    mActiveSourceMap = -1;
    mHistorySourceFrameIndex = 0;
    if (mSpatialReuseEnabled) {
        mSpatialTileAges.fill(0);
        mSpatialTileLastRefreshFrames.fill(0);
        mSpatialRotationCursor = 0;
        mSpatialHistoryRebased = false;
    }
    mHistoryInvalidReason = reason.empty() ? "history_invalid" : reason;
}

bool OptixDenoiser_::ensureHistoryResources(
    RenderContext* pRenderContext,
    const ref<Texture>& pOutput,
    const ref<Texture>& pLinearZ,
    const ref<Texture>& pPositionW
) {
    const bool colorMismatch =
        !mpHistoryTexture ||
        mpHistoryTexture->getWidth() != pOutput->getWidth() ||
        mpHistoryTexture->getHeight() != pOutput->getHeight() ||
        mpHistoryTexture->getFormat() != pOutput->getFormat();

    // Feathering and explicit-mask composition require separate base and candidate textures.
    const bool needSpatialCompositionResources = mSpatialReuseEnabled && (mSpatialFeatherPixels > 0 || mSpatialSelectionStrategy == "explicit_mask");
    const bool candidateMismatch = needSpatialCompositionResources && (
        !mpSpatialCandidateTexture ||
        mpSpatialCandidateTexture->getWidth() != pOutput->getWidth() ||
        mpSpatialCandidateTexture->getHeight() != pOutput->getHeight() ||
        mpSpatialCandidateTexture->getFormat() != pOutput->getFormat()
    );

    const bool baseMismatch = needSpatialCompositionResources && (
        !mpSpatialBaseTexture ||
        mpSpatialBaseTexture->getWidth() != pOutput->getWidth() ||
        mpSpatialBaseTexture->getHeight() != pOutput->getHeight() ||
        mpSpatialBaseTexture->getFormat() != pOutput->getFormat()
    );

    const bool depthMismatch = pLinearZ && (
        !mpHistoryLinearZ ||
        mpHistoryLinearZ->getWidth() != pLinearZ->getWidth() ||
        mpHistoryLinearZ->getHeight() != pLinearZ->getHeight() ||
        mpHistoryLinearZ->getFormat() != pLinearZ->getFormat()
    );

    const bool depthNoLongerAvailable = !pLinearZ && mpHistoryLinearZ;
    const bool positionMismatch = mReuseMode == "reproject" && pPositionW && (
        !mpRunHistoryPositionW ||
        mpRunHistoryPositionW->getWidth() != pPositionW->getWidth() ||
        mpRunHistoryPositionW->getHeight() != pPositionW->getHeight() ||
        mpRunHistoryPositionW->getFormat() != pPositionW->getFormat()
    );

    const bool positionNoLongerAvailable = mReuseMode == "reproject" && !pPositionW && mpRunHistoryPositionW;
    if (!colorMismatch && !candidateMismatch && !baseMismatch && !depthMismatch && !depthNoLongerAvailable && !positionMismatch && !positionNoLongerAvailable) {
        return mHistoryValid;
    }

    // In-flight command lists may still reference the old history textures.
    // Wait for pending GPU work before replacing them.
    if (mpHistoryTexture || mpHistoryLinearZ || mpRunHistoryPositionW) {
        pRenderContext->submit(true);
    }

    mpHistoryTexture = mpDevice->createTexture2D(
        pOutput->getWidth(),
        pOutput->getHeight(),
        pOutput->getFormat(),
        1, 1, nullptr,
        ResourceBindFlags::ShaderResource | ResourceBindFlags::RenderTarget
    );

    mpSpatialCandidateTexture = needSpatialCompositionResources
        ? mpDevice->createTexture2D(
            pOutput->getWidth(),
            pOutput->getHeight(),
            pOutput->getFormat(),
            1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::RenderTarget
        )
        : nullptr;

    mpSpatialBaseTexture = needSpatialCompositionResources
        ? mpDevice->createTexture2D(
            pOutput->getWidth(),
            pOutput->getHeight(),
            pOutput->getFormat(),
            1, 1, nullptr,
            ResourceBindFlags::ShaderResource | ResourceBindFlags::RenderTarget
        )
        : nullptr;

    mpHistoryLinearZ = pLinearZ
        ? mpDevice->createTexture2D(
            pLinearZ->getWidth(),
            pLinearZ->getHeight(),
            pLinearZ->getFormat(),
            1, 1, nullptr,
            ResourceBindFlags::ShaderResource
        )
        : nullptr;

    // Motion vectors reach only the preceding frame. Keep its depth for the first
    // visibility test and the history image's depth for the final source lookup.
    if (mReuseMode == "reproject" && pLinearZ) {
        mpPreviousFrameLinearZ = mpDevice->createTexture2D(
            pLinearZ->getWidth(),
            pLinearZ->getHeight(),
            pLinearZ->getFormat(),
            1, 1, nullptr,
            ResourceBindFlags::ShaderResource
        );
    } else {
        mpPreviousFrameLinearZ = nullptr;
    }

    if (mReuseMode == "reproject" && pPositionW) {
        mpRunHistoryPositionW = mpDevice->createTexture2D(
            pPositionW->getWidth(),
            pPositionW->getHeight(),
            pPositionW->getFormat(),
            1,
            1,
            nullptr,
            ResourceBindFlags::ShaderResource
        );

        mpPreviousFramePositionW = mpDevice->createTexture2D(
            pPositionW->getWidth(),
            pPositionW->getHeight(),
            pPositionW->getFormat(),
            1,
            1,
            nullptr,
            ResourceBindFlags::ShaderResource
        );

        // Ping-pong source maps preserve the mapping back to the history anchor
        // without reading from and writing to the same texture.
        for (auto& pMap : mpSourceMap) {
            pMap = mpDevice->createTexture2D(
                pPositionW->getWidth(),
                pPositionW->getHeight(),
                ResourceFormat::RGBA32Float,
                1,
                1,
                nullptr,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::RenderTarget
            );
        }
    } else {
        mpRunHistoryPositionW = nullptr;
        mpPreviousFramePositionW = nullptr;
        mpSourceMap[0] = nullptr;
        mpSourceMap[1] = nullptr;
    }

    mActiveSourceMap = -1;
    invalidateHistory("history_resources_created_or_resized");
    logInfo(
        "PHASE2C3_BUFFER_DIMS output={}x{} history={}x{} linearZ={}x{} positionW={}x{}",
        pOutput->getWidth(),
        pOutput->getHeight(),
        mpHistoryTexture->getWidth(),
        mpHistoryTexture->getHeight(),
        mpHistoryLinearZ ? mpHistoryLinearZ->getWidth() : 0,
        mpHistoryLinearZ ? mpHistoryLinearZ->getHeight() : 0,
        mpRunHistoryPositionW ? mpRunHistoryPositionW->getWidth() : 0,
        mpRunHistoryPositionW ? mpRunHistoryPositionW->getHeight() : 0
    );
    return false;
}
