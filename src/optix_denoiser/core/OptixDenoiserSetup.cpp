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

void OptixDenoiser_::setupDenoiser() {
    // Full-frame denoiser
    if (mDenoiser.denoiser) {
        FALCOR_CHECK(optixDenoiserDestroy(mDenoiser.denoiser) == OPTIX_SUCCESS, "OptiX full-frame denoiser destruction failed");
        mDenoiser.denoiser = nullptr;
    }

    FALCOR_CHECK(
        optixDenoiserCreate(mOptixContext, mDenoiser.modelKind, &mDenoiser.options, &mDenoiser.denoiser) == OPTIX_SUCCESS,
        "OptiX full-frame denoiser creation failed"
    );
    FALCOR_CHECK(
        optixDenoiserComputeMemoryResources(mDenoiser.denoiser, mDenoiser.tileWidth, mDenoiser.tileHeight, &mDenoiser.sizes) == OPTIX_SUCCESS,
        "OptiX full-frame memory query failed"
    );

    // Full-frame inference does not require overlap between tiles.
    mDenoiser.tileOverlap = 0u;
    mDenoiser.scratchBuffer.resize(mDenoiser.sizes.withoutOverlapScratchSizeInBytes);
    mDenoiser.stateBuffer.resize(mDenoiser.sizes.stateSizeInBytes);
    FALCOR_CHECK(
        optixDenoiserSetup(
            mDenoiser.denoiser,
            nullptr,
            mDenoiser.tileWidth,
            mDenoiser.tileHeight,
            mDenoiser.stateBuffer.getDevicePtr(),
            mDenoiser.stateBuffer.getSize(),
            mDenoiser.scratchBuffer.getDevicePtr(),
            mDenoiser.scratchBuffer.getSize()
        ) == OPTIX_SUCCESS,
        "OptiX full-frame setup failed"
    );

    // Spatial denoiser
    // The spatial instance shares image and guide buffers with the full-frame
    // denoiser but maintains its own handle, state and scratch memory.
    if (mSpatialDenoiser.denoiser) {
        FALCOR_CHECK(optixDenoiserDestroy(mSpatialDenoiser.denoiser) == OPTIX_SUCCESS, "OptiX tile denoiser destruction failed");
        mSpatialDenoiser.denoiser = nullptr;
    }

    if (mSpatialDenoiser.scratchBuffer.getSize()) {
        mSpatialDenoiser.scratchBuffer.free();
    }
    if (mSpatialDenoiser.stateBuffer.getSize()) {
        mSpatialDenoiser.stateBuffer.free();
    }

    if (mSpatialReuseEnabled) {
        FALCOR_CHECK(
            optixDenoiserCreate(mOptixContext, mDenoiser.modelKind, &mDenoiser.options, &mSpatialDenoiser.denoiser) == OPTIX_SUCCESS,
            "OptiX tile denoiser creation failed"
        );

        const uint32_t tileWidth = (mBufferSize.x + mSpatialGrid - 1u) / mSpatialGrid;
        const uint32_t tileHeight = (mBufferSize.y + mSpatialGrid - 1u) / mSpatialGrid;

        // Explicit masks may produce differently sized bounding rectangles.
        // Size the denoiser for the largest ROI in each dimension.
        if (mSpatialSelectionStrategy == "explicit_mask") {
            const auto rois = OptixDenoiserPrivate::makeSpatialRois(
                {},
                mDenoiser.layer.output,
                mBufferSize,
                mSpatialGrid,
                mSpatialBenchmarkTileIds,
                mSpatialRoiGrouping,
                false
            );

            mSpatialDenoiser.coreWidth = 0;
            mSpatialDenoiser.coreHeight = 0;
            for (const auto& roi : rois) {
                mSpatialDenoiser.coreWidth = std::max(mSpatialDenoiser.coreWidth, roi.width);
                mSpatialDenoiser.coreHeight = std::max(mSpatialDenoiser.coreHeight, roi.height);
            }
        } else {
            // Regular grouping produces single-tile, two-tile or 2x2 output regions.
            mSpatialDenoiser.coreWidth = tileWidth * (mSpatialRoiGrouping == "tiles4" ? 1u : 2u);
            mSpatialDenoiser.coreHeight = tileHeight * (mSpatialRoiGrouping == "merged1" ? 2u : 1u);
        }

        mSpatialDenoiser.coreWidth = std::min(mSpatialDenoiser.coreWidth, mBufferSize.x);
        mSpatialDenoiser.coreHeight = std::min(mSpatialDenoiser.coreHeight, mBufferSize.y);

        FALCOR_CHECK(
            optixDenoiserComputeMemoryResources(mSpatialDenoiser.denoiser, mSpatialDenoiser.coreWidth, mSpatialDenoiser.coreHeight, &mSpatialDenoiser.sizes) == OPTIX_SUCCESS,
            "OptiX tile memory query failed"
        );

        // Keep setup dimensions and scratch capacity based on the SDK-recommended
        // overlap, even when an experiment uses a smaller input halo.
        const uint32_t overlap = mSpatialDenoiser.sizes.overlapWindowSizeInPixels;
        FALCOR_CHECK(
            mSpatialHaloPixels <= overlap,
            "Requested halo {} exceeds OptiX recommended overlap {}.",
            mSpatialHaloPixels,
            overlap
        );

        const uint32_t setupWidth = mSpatialDenoiser.coreWidth + 2u * overlap;
        const uint32_t setupHeight = mSpatialDenoiser.coreHeight + 2u * overlap;
        // Scratch memory must accommodate both overlapped inference and HDR intensity computation.
        const size_t scratchBytes = std::max(
            mSpatialDenoiser.sizes.withOverlapScratchSizeInBytes,
            mSpatialDenoiser.sizes.computeIntensitySizeInBytes
        );

        mSpatialDenoiser.scratchBuffer.resize(scratchBytes);
        mSpatialDenoiser.stateBuffer.resize(mSpatialDenoiser.sizes.stateSizeInBytes);
        FALCOR_CHECK(
            optixDenoiserSetup(
                mSpatialDenoiser.denoiser,
                nullptr,
                setupWidth,
                setupHeight,
                mSpatialDenoiser.stateBuffer.getDevicePtr(),
                mSpatialDenoiser.stateBuffer.getSize(),
                mSpatialDenoiser.scratchBuffer.getDevicePtr(),
                mSpatialDenoiser.scratchBuffer.getSize()
            ) == OPTIX_SUCCESS,
            "OptiX tile setup failed for {}x{} core with overlap {} (setup {}x{})",
            mSpatialDenoiser.coreWidth,
            mSpatialDenoiser.coreHeight,
            overlap,
            setupWidth,
            setupHeight
        );

        mSpatialDenoiser.params = mDenoiser.params;
        logInfo(
            "SPATIAL_DENOISER_SETUP core={}x{} overlap={} requested_halo={} "
            "grouping={} setup={}x{} scratch_bytes={} state_bytes={}",
            mSpatialDenoiser.coreWidth,
            mSpatialDenoiser.coreHeight,
            overlap,
            mSpatialHaloPixels,
            mSpatialRoiGrouping,
            setupWidth,
            setupHeight,
            mSpatialDenoiser.scratchBuffer.getSize(),
            mSpatialDenoiser.stateBuffer.getSize()
        );
    }
}
