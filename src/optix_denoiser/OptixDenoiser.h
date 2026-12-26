/***************************************************************************
 # Copyright (c) 2015-23, NVIDIA CORPORATION. All rights reserved.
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

#include "Falcor.h"
#include "Core/Enum.h"
#include "Core/Pass/FullScreenPass.h"
#include "RenderGraph/RenderPass.h"

#include "OptixUtils.h"
#include "Utils/CudaUtils.h"

#include <array>
#include <vector>

using namespace Falcor;

namespace OptixDenoiserPrivate {

struct ExecutionFrame;

}

/**
 * Denoises Falcor frames with OptiX. A full RUN establishes a history image and
 * its matching geometry. REUSE can reproject that image and denoise selected
 * regions, or hold the last RUN output for diagnostic comparisons.
 *
 * The trailing underscore distinguishes the pass from the OptiX SDK handle.
 * This pass does not support AOV denoising.
 *
 * Original upstream requirements: OptiX 7.3 and NVIDIA driver 465.84 or later.
 * Older Falcor forks may also require cudart64_101.dll in the binary directory.
 */
class OptixDenoiser_ : public RenderPass {
public:
    FALCOR_PLUGIN_CLASS(OptixDenoiser_, "OptixDenoiser", "Apply OptiX denoising.");

    static ref<OptixDenoiser_> create(ref<Device> pDevice, const Properties& props) {
        return make_ref<OptixDenoiser_>(pDevice, props);
    }

    OptixDenoiser_(ref<Device> pDevice, const Properties& props);
    virtual Properties getProperties() const override;
    virtual RenderPassReflection reflect(const CompileData& compileData) override;
    virtual void compile(RenderContext* pRenderContext, const CompileData& compileData) override;
    virtual void execute(RenderContext* pRenderContext, const RenderData& renderData) override;
    virtual void renderUI(Gui::Widgets& widget) override;
    virtual void setScene(RenderContext* pRenderContext, const ref<Scene>& pScene) override;
    virtual void onSceneUpdates(RenderContext* pRenderContext, IScene::UpdateFlags sceneUpdates) override;

    bool getEnabled() const {
        return mEnabled;
    }

    void setEnabled(bool enabled) {
        mEnabled = enabled;
    }

private:
    void readProperties(const Properties& props);
    void createPasses();
    void configureReuse();

    void setupDenoiser();

    void invalidateHistory(const std::string& reason);
    void collectSpatialGpuSamples();
    void executeFullFrameRun(const OptixDenoiserPrivate::ExecutionFrame& frame);
    void executeReuseFrame(const OptixDenoiserPrivate::ExecutionFrame& frame);
    bool ensureHistoryResources(RenderContext* pRenderContext, const ref<Texture>& pOutput, const ref<Texture>& pLinearZ, const ref<Texture>& pPositionW);

    ref<Scene> mpScene;
    bool mEnabled = true;
    // An explicitly configured model disables automatic selection.
    bool mSelectBestMode = true;
    bool mIsFirstFrame = true;

    bool mHasColorInput = true;
    bool mHasAlbedoInput = false;
    bool mHasNormalInput = false;
    bool mHasMotionInput = false;
    bool mHasWorldPositionInput = false;
    bool mHasWorldMotionInput = false;
    bool mHasLinearZInput = false;

    // Reuse and execution modes. Full-frame references bypass spatial reuse and scheduler history.
    std::string mReuseMode = "reproject";
    std::string mExecutionMode = "legacy";
    bool mFullFrameMode = false;

    bool mSpatialReuseEnabled = false;

    // Explicit-mask cost runs may bypass the freshness guard.
    bool mSpatialBenchmarkMode = false;
    uint32_t mSpatialBenchmarkMask = 0;
    std::array<uint32_t, 4> mSpatialBenchmarkTileIds{5, 6, 9, 10};

    uint32_t mSpatialGrid = 4;
    uint32_t mSpatialActiveTiles = 4;
    std::string mSpatialRoiGrouping = "tiles4";
    // The default halo matches the SDK overlap used by this implementation.
    uint32_t mSpatialHaloPixels = 128;
    // Zero feather width preserves direct replacement.
    uint32_t mSpatialFeatherPixels = 0;
    std::string mSpatialSelectionStrategy = "fixed_central";

    float mCameraCutTranslationThreshold = 1.f;
    float mCameraCutAngleThresholdDegrees = 45.f;

    uint2 mBufferSize = uint2(0, 0);
    bool mRecreateDenoiser = true;

    Gui::DropdownList mModelChoices = {};
    uint32_t mSelectedModel = OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR;

    OptixDeviceContext mOptixContext = nullptr;

    // Falcor and CUDA access the same allocation. The OptiX image borrows the
    // mapped pointer, so its lifetime ends when the CUDA mapping is released.
    // waitForFalcor() hands the converted inputs to CUDA. waitForCuda() makes
    // the denoised pixels available to the render graph again.
    struct Interop {
        ref<Buffer> buffer;
        CUdeviceptr devicePtr = (CUdeviceptr)0;
    };

    struct {
        OptixDenoiserOptions options = {0u, 0u};
        OptixDenoiserModelKind modelKind = OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR;
        OptixDenoiser denoiser = nullptr;
        OptixDenoiserParams params = {static_cast<CUdeviceptr>(0), 0.0f, static_cast<CUdeviceptr>(0), 0u};
        OptixDenoiserSizes sizes = {};

        // Kernel prediction and AOVs are not exposed or validated.
        bool kernelPredictionMode = false;
        bool useAOVs = false;
        uint32_t tileOverlap = 0u;

        // Full-frame input/output dimensions; SDK tiling is untested here.
        uint32_t tileWidth = 0u;
        uint32_t tileHeight = 0u;

        OptixDenoiserGuideLayer guideLayer = {};
        OptixDenoiserLayer layer = {};

        struct Intermediates {
            Interop normal;
            Interop albedo;
            Interop motionVec;
            Interop denoiserInput;
            Interop denoiserOutput;
        } interop;

        CudaBuffer scratchBuffer;
        CudaBuffer stateBuffer;
        CudaBuffer intensityBuffer;
        CudaBuffer hdrAverageBuffer;
    } mDenoiser;

    // Spatial invocations use separate OptiX state and scratch memory.
    // Converted image and guide buffers and the HDR intensity scalar are shared.
    struct {
        OptixDenoiser denoiser = nullptr;
        OptixDenoiserSizes sizes = {};
        OptixDenoiserParams params = {static_cast<CUdeviceptr>(0), 0.0f, static_cast<CUdeviceptr>(0), 0u};
        uint32_t coreWidth = 0;
        uint32_t coreHeight = 0;
        CudaBuffer scratchBuffer;
        CudaBuffer stateBuffer;
    } mSpatialDenoiser;

    ref<ComputePass> mpConvertTexToBuf;
    ref<ComputePass> mpConvertNormalsToBuf;
    ref<ComputePass> mpConvertMotionVectors;
    ref<FullScreenPass> mpConvertBufToTex;
    ref<FullScreenPass> mpReuseReproject;
    ref<FullScreenPass> mpSpatialComposite;
    ref<Fbo> mpFbo;
    ref<Fbo> mpReuseFbo;
    ref<Sampler> mpHistorySampler;

    // The history image and its geometry share a coordinate system. During
    // ordinary REUSE they stay fixed while the previous-frame guides advance.
    // Each source map takes a pixel in a newer frame back to this image.
    ref<Texture> mpHistoryTexture;
    ref<Texture> mpSpatialBaseTexture;
    ref<Texture> mpSpatialCandidateTexture;
    ref<Texture> mpHistoryLinearZ;
    ref<Texture> mpRunHistoryPositionW;
    ref<Texture> mpPreviousFrameLinearZ;
    ref<Texture> mpPreviousFramePositionW;
    ref<Texture> mpSourceMap[2];

    int32_t mActiveSourceMap = -1;
    float4x4 mRunViewProjNoJitter = float4x4::identity();
    bool mHistoryValid = false;
    // Age counts consecutive REUSE decisions since the last full RUN.
    // A spatial refresh advances the source frame and resets selected tile
    // ages, but still counts as REUSE for the frame-level scheduler.
    uint32_t mHistoryAge = 0;
    uint64_t mHistorySourceFrameIndex = 0;

    std::array<uint32_t, 16> mSpatialTileAges{};
    std::array<uint64_t, 16> mSpatialTileLastRefreshFrames{};
    // Advance the rotation only when a spatial update actually runs. A forced
    // RUN refreshes every tile without consuming the next block in the cycle.
    uint32_t mSpatialRotationCursor = 0;
    bool mSpatialHistoryRebased = false;

    // CUDA events can complete several frames later. Keep the coverage counters from
    // the same invocation so timing and pixel counts describe the same work.
    struct SpatialGpuSample {
        cudaEvent_t start = nullptr;
        cudaEvent_t end = nullptr;
        uint64_t frameIndex = 0;
        uint64_t activePixels = 0;
        uint64_t bboxOutputPixels = 0;
        uint64_t unrequestedOutputPixels = 0;
        uint64_t outputOverlapPixels = 0;
        uint64_t processedInputPixels = 0;
        uint64_t inputOverlapPixels = 0;
        uint32_t tileCount = 0;
        uint32_t roiCount = 0;
        double dispatchCpuUs = 0.0;
        double selectorCpuUs = 0.0;
        double roiBuildCpuUs = 0.0;
    };
    std::vector<SpatialGpuSample> mSpatialGpuSamples;

    bool mPreviousCameraPoseValid = false;
    float3 mPreviousCameraPosition = float3(0.f);
    float3 mPreviousCameraDirection = float3(0.f, 0.f, -1.f);
    bool mPreviousCameraPropertiesValid = false;
    float mPreviousCameraProperties[10] = {};
    std::string mHistoryInvalidReason = "no_valid_history";

    // OptiX requires linear image buffers rather than tiled GPU textures.
    void convertTexToBuf(RenderContext* pRenderContext, const ref<Texture>& tex, const ref<Buffer>& buf, const uint2& size);
    void convertNormalsToBuf(
        RenderContext* pRenderContext,
        const ref<Texture>& tex,
        const ref<Buffer>& buf,
        const uint2& size,
        float4x4 viewIT
    );
    void convertBufToTex(RenderContext* pRenderContext, const ref<Buffer>& buf, const ref<Texture>& tex, const uint2& size);
    void convertMotionVectors(RenderContext* pRenderContext, const ref<Texture>& tex, const ref<Buffer>& buf, const uint2& size);

    void allocateStagingBuffer(
        RenderContext* pRenderContext,
        Interop& interop,
        OptixImage2D& image,
        OptixPixelFormat format = OPTIX_PIXEL_FORMAT_FLOAT4
    );

    void freeStagingBuffer(Interop& interop, OptixImage2D& image);
    void reallocateStagingBuffers(RenderContext* pRenderContext);
    void* exportBufferToCudaDevice(ref<Buffer>& buf);
};
