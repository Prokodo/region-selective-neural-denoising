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
#include <chrono>
#include <filesystem>
#include <sstream>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

extern "C" FALCOR_API_EXPORT void registerContentionPilotPasses(Falcor::PluginRegistry& registry);

FALCOR_ENUM_INFO(
    OptixDenoiserModelKind, {
        {OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_LDR, "LDR"},
        {OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR, "HDR"},
        {OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_AOV, "AOV"},
        {OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_TEMPORAL, "Temporal"},
    }
);
FALCOR_ENUM_REGISTER(OptixDenoiserModelKind);

namespace {

std::string researchPluginModulePath();

}

static void regOptixDenoiser(pybind11::module& m);

extern "C" FALCOR_API_EXPORT void registerPlugin(Falcor::PluginRegistry& registry) {
    registry.registerClass<RenderPass, OptixDenoiser_>();
    registerContentionPilotPasses(registry);
    ScriptBindings::registerBinding(regOptixDenoiser);
}

OptixDenoiser_::OptixDenoiser_(ref<Device> pDevice, const Properties& props) : RenderPass(pDevice) {
    logInfo("OPTIX_RESEARCH_PLUGIN_PATH {}", researchPluginModulePath());

    readProperties(props);
    createPasses();
    configureReuse();
}

Properties OptixDenoiser_::getProperties() const {
    Properties props;
    // Denoiser settings
    props[kEnabled] = mEnabled;
    props[kBlend] = mDenoiser.params.blendFactor;
    props[kModel] = mDenoiser.modelKind;
    props[kDenoiseAlpha] = bool(mDenoiser.options.denoiseAlpha > 0);

    // Reuse and execution modes
    props[kReuseMode] = mReuseMode;
    // Preserve the implicit mode in legacy configurations.
    if (mExecutionMode != "legacy") {
        props[kExecutionMode] = mExecutionMode;
    }

    // Camera cut thresholds
    props[kCameraCutTranslationThreshold] = mCameraCutTranslationThreshold;
    props[kCameraCutAngleThresholdDegrees] = mCameraCutAngleThresholdDegrees;

    // Spatial reuse
    props[kSpatialReuseEnabled] = mSpatialReuseEnabled;
    props[kSpatialReuseGrid] = mSpatialGrid;
    props[kSpatialReuseActiveTiles] = mSpatialActiveTiles;
    props[kSpatialRoiGrouping] = mSpatialRoiGrouping;
    props[kSpatialHaloPixels] = mSpatialHaloPixels;
    props[kSpatialFeatherPixels] = mSpatialFeatherPixels;
    props[kSpatialSelectionStrategy] = mSpatialSelectionStrategy;

    // Explicit-mask benchmarks
    props[kSpatialBenchmarkMode] = mSpatialBenchmarkMode;
    props[kSpatialBenchmarkMask] = mSpatialBenchmarkMask;

    return props;
}

RenderPassReflection OptixDenoiser_::reflect(const CompileData& compileData) {
    RenderPassReflection r;

    // Denoiser input and optional guides
    r.addInput(kColorInput, "Color input");
    r.addInput(kAlbedoInput, "Albedo input").flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kNormalInput, "Normal input").flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kMotionInput, "Motion vector input").flags(RenderPassReflection::Field::Flags::Optional);

    // Geometry buffers used to validate reprojected history.
    r.addInput(kWorldPositionInput, "World position for REUSE reprojection").flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kWorldMotionInput, "World-space motion for REUSE reprojection").flags(RenderPassReflection::Field::Flags::Optional);
    r.addInput(kLinearZInput, "Linear depth for REUSE disocclusion checks").flags(RenderPassReflection::Field::Flags::Optional);
    r.addOutput(kOutput, "Denoised output").format(ResourceFormat::RGBA32Float);
    if (mReuseMode == "reproject") {
        r.addOutput(kReuseValidity, "REUSE reprojection validity mask").format(ResourceFormat::R8Unorm);
    }
    return r;
}

void OptixDenoiser_::compile(RenderContext* pRenderContext, const CompileData& compileData) {
    if (!mOptixContext) {
        mOptixContext = initOptix(mpDevice.get());
    }

    mHasColorInput = (compileData.connectedResources.getField(kColorInput) != nullptr);
    mHasAlbedoInput = (compileData.connectedResources.getField(kAlbedoInput) != nullptr);
    mHasNormalInput = (compileData.connectedResources.getField(kNormalInput) != nullptr);
    mHasMotionInput = (compileData.connectedResources.getField(kMotionInput) != nullptr);
    mHasWorldPositionInput = (compileData.connectedResources.getField(kWorldPositionInput) != nullptr);
    mHasWorldMotionInput = (compileData.connectedResources.getField(kWorldMotionInput) != nullptr);
    mHasLinearZInput = (compileData.connectedResources.getField(kLinearZInput) != nullptr);

    mDenoiser.options.guideNormal = mHasNormalInput ? 1u : 0u;
    mDenoiser.options.guideAlbedo = mHasAlbedoInput ? 1u : 0u;

    // An explicitly configured model takes precedence over motion-based selection.
    if (mSelectBestMode) {
        auto best = mHasMotionInput
            ? OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_TEMPORAL
            : OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR;

        mSelectedModel = best;
        mDenoiser.modelKind = best;
    }

    mModelChoices = {};
    mModelChoices.push_back({OPTIX_DENOISER_MODEL_KIND_LDR, "LDR denoising"});
    mModelChoices.push_back({OPTIX_DENOISER_MODEL_KIND_HDR, "HDR denoising"});
    if (mHasMotionInput) {
        mModelChoices.push_back({OPTIX_DENOISER_MODEL_KIND_TEMPORAL, "Temporal denoising"});
    }

    uint2 newSize = compileData.defaultTexDims;
    mDenoiser.tileWidth = newSize.x;
    mDenoiser.tileHeight = newSize.y;

    if (any(newSize != mBufferSize) && all(newSize > 0u)) {
        // Finish pending GPU work before releasing the old history texture.
        if (mpHistoryTexture) {
            pRenderContext->submit(true);
        }

        mpHistoryTexture = nullptr;
        mpHistoryLinearZ = nullptr;
        invalidateHistory("resolution_changed");
        mBufferSize = newSize;
        reallocateStagingBuffers(pRenderContext);
        logInfo("PHASE2C3_STAGING_DIMS width={} height={}", newSize.x, newSize.y);
    }

    // Allocate both statistics buffers; only one is passed to OptiX at a time.
    if (mDenoiser.intensityBuffer.getSize() != (1 * sizeof(float))) {
        mDenoiser.intensityBuffer.resize(1 * sizeof(float));
    }
    if (mDenoiser.hdrAverageBuffer.getSize() != (3 * sizeof(float))) {
        mDenoiser.hdrAverageBuffer.resize(3 * sizeof(float));
    }

    // The standard path uses intensity; kernel prediction with AOVs uses average color.
    if (!mDenoiser.kernelPredictionMode || !mDenoiser.useAOVs) {
        mDenoiser.params.hdrIntensity = mDenoiser.intensityBuffer.getDevicePtr();
        mDenoiser.params.hdrAverageColor = static_cast<CUdeviceptr>(0);
    } else {
        mDenoiser.params.hdrIntensity = static_cast<CUdeviceptr>(0);
        mDenoiser.params.hdrAverageColor = mDenoiser.hdrAverageBuffer.getDevicePtr();
    }

    mRecreateDenoiser = true;
}

void OptixDenoiser_::setScene(RenderContext* pRenderContext, const ref<Scene>& pScene) {
    if (mpScene != pScene) {
        invalidateHistory("scene_changed");
    }
    mpScene = pScene;
    mPreviousCameraPoseValid = false;
    mPreviousCameraPropertiesValid = false;
}

void OptixDenoiser_::onSceneUpdates(RenderContext* pRenderContext, IScene::UpdateFlags sceneUpdates) {
    if (sceneUpdates == IScene::UpdateFlags::None) {
        return;
    }

    // Falcor reports subpixel jitter as CameraPropertiesChanged. Jitter must not
    // discard the RUN history; execute() checks actual camera settings.
    // diagnostic_copy deliberately holds the RUN image as a negative control.
    const auto nonCameraUpdates = sceneUpdates & ~(IScene::UpdateFlags::CameraMoved | IScene::UpdateFlags::CameraPropertiesChanged);
    const bool cameraSwitched = (sceneUpdates & IScene::UpdateFlags::CameraSwitched) != IScene::UpdateFlags::None;
    if (nonCameraUpdates != IScene::UpdateFlags::None || cameraSwitched) {
        invalidateHistory("scene_or_camera_discontinuity");
    }
}

void OptixDenoiser_::renderUI(Gui::Widgets& widget) {
    const bool wasEnabled = mEnabled;
    widget.checkbox("Use OptiX Denoiser?", mEnabled);
    if (wasEnabled != mEnabled) {
        invalidateHistory(mEnabled ? "denoiser_reenabled" : "denoiser_disabled");
    }

    if (mEnabled) {
        if (widget.dropdown("Model", mModelChoices, mSelectedModel)) {
            mDenoiser.modelKind = static_cast<OptixDenoiserModelKind>(mSelectedModel);
            mRecreateDenoiser = true;
        }
        widget.tooltip(
            "Selects the OptiX denosing model. See OptiX documentation for details.\n\n"
            "For best results:\n"
            " LDR assumes inputs [0..1]\n"
            " HDR assumes inputs [0..10,000]"
        );

        if (mHasAlbedoInput) {
            bool useAlbedoGuide = mDenoiser.options.guideAlbedo != 0u;
            if (widget.checkbox("Use albedo guide?", useAlbedoGuide)) {
                mDenoiser.options.guideAlbedo = useAlbedoGuide ? 1u : 0u;
                mRecreateDenoiser = true;
            }
            widget.tooltip("Use input, noise-free albedo channel to help guide denoising.");
        }

        if (mHasNormalInput) {
            bool useNormalGuide = mDenoiser.options.guideNormal != 0u;
            if (widget.checkbox("Use normal guide?", useNormalGuide)) {
                mDenoiser.options.guideNormal = useNormalGuide ? 1u : 0u;
                mRecreateDenoiser = true;
            }

            widget.tooltip(
                "Use input, noise-free normal buffer to help guide denoising. "
                "(Note: The Optix 7.3 API is unclear on this point, but, "
                "correct use of normal guides appears to also require using an albedo guide.)"
            );
        }

        {
            bool denoiseAlpha = mDenoiser.options.denoiseAlpha == OptixDenoiserAlphaMode::OPTIX_DENOISER_ALPHA_MODE_DENOISE;
            if (widget.checkbox("Denoise Alpha?", denoiseAlpha)) {
                mDenoiser.options.denoiseAlpha = (
                    denoiseAlpha
                        ? OptixDenoiserAlphaMode::OPTIX_DENOISER_ALPHA_MODE_DENOISE
                        : OptixDenoiserAlphaMode::OPTIX_DENOISER_ALPHA_MODE_COPY
                );
            }
            widget.tooltip("Denoise the alpha channel, not just RGB.");
        }

        widget.slider("Blend", mDenoiser.params.blendFactor, 0.f, 1.f);
        widget.tooltip("Blend denoised and original input. (0 = denoised only, 1 = noisy only)");
    }
}

void OptixDenoiser_::readProperties(const Properties& props) {
    // Read the mode before parsing spatial properties. Unused legacy values must
    // not cause a full-frame reference to fail during construction.
    for (const auto& [key, value] : props) {
        if (key == kExecutionMode) {
            mExecutionMode = props.get<std::string>(key);
            FALCOR_CHECK(
                mExecutionMode == "full_frame" || mExecutionMode == "spatial_reuse",
                "executionMode must be 'full_frame' or 'spatial_reuse'."
            );
            mFullFrameMode = mExecutionMode == "full_frame";
        }
    }

    // Still read the spatial enable flag and tile count to reject invalid references.
    const auto ignoreFullFrameProperty = [](const auto& key) {
        return key != kExecutionMode && key != kEnabled && key != kModel && key != kBlend &&
               key != kDenoiseAlpha && key != kReuseMode && key != kSpatialReuseEnabled &&
               key != kSpatialReuseActiveTiles;
    };

    const auto readReuseProperty = [&](const auto& key, const auto& value) {
        if (key == kCameraCutTranslationThreshold) {
            mCameraCutTranslationThreshold = props.get<float>(key);
        } else if (key == kCameraCutAngleThresholdDegrees) {
            mCameraCutAngleThresholdDegrees = props.get<float>(key);
        } else if (key == kSpatialReuseEnabled) {
            mSpatialReuseEnabled = value;
        } else if (key == kSpatialReuseGrid) {
            mSpatialGrid = props.get<uint32_t>(key);
        } else if (key == kSpatialReuseActiveTiles) {
            mSpatialActiveTiles = props.get<uint32_t>(key);
        } else if (key == kSpatialRoiGrouping) {
            mSpatialRoiGrouping = props.get<std::string>(key);
        } else if (key == kSpatialHaloPixels) {
            mSpatialHaloPixels = props.get<uint32_t>(key);
        } else if (key == kSpatialFeatherPixels) {
            mSpatialFeatherPixels = props.get<uint32_t>(key);
        } else if (key == kSpatialSelectionStrategy) {
            mSpatialSelectionStrategy = props.get<std::string>(key);
        } else if (key == kSpatialBenchmarkMode) {
            mSpatialBenchmarkMode = value;
        } else if (key == kSpatialBenchmarkMask) {
            mSpatialBenchmarkMask = props.get<uint32_t>(key);
        } else {
            return false;
        }
        return true;
    };

    for (const auto& [key, value] : props) {
        if (mFullFrameMode && ignoreFullFrameProperty(key)) {
            continue;
        }

        if (key == kEnabled) {
            mEnabled = value;
        } else if (key == kModel) {
            mDenoiser.modelKind = value;
            mSelectBestMode = false;
        } else if (key == kBlend) {
            mDenoiser.params.blendFactor = value;
        } else if (key == kDenoiseAlpha) {
            mDenoiser.options.denoiseAlpha = (
                value
                    ? OptixDenoiserAlphaMode::OPTIX_DENOISER_ALPHA_MODE_DENOISE
                    : OptixDenoiserAlphaMode::OPTIX_DENOISER_ALPHA_MODE_COPY
            );
        } else if (key == kReuseMode) {
            mReuseMode = props.get<std::string>(key);
        } else if (key == kExecutionMode) {
            mExecutionMode = props.get<std::string>(key);
        } else if (!readReuseProperty(key, value)) {
            logWarning("Unknown property '{}' in a OptixDenoiser properties.", key);
        }
    }
}

void OptixDenoiser_::createPasses() {
    // Convert render graph textures to the linear buffers expected by OptiX.
    mpConvertTexToBuf = ComputePass::create(mpDevice, kConvertTexToBufFile, "main");
    mpConvertNormalsToBuf = ComputePass::create(mpDevice, kConvertNormalsToBufFile, "main");
    mpConvertMotionVectors = ComputePass::create(mpDevice, kConvertMotionVecFile, "main");
    mpConvertBufToTex = FullScreenPass::create(mpDevice, kConvertBufToTexFile);

    mpFbo = Fbo::create(mpDevice);
    // Full-frame references must not allocate resources for the reuse path.
    if (!mFullFrameMode) {
        mpReuseReproject = FullScreenPass::create(mpDevice, kReuseReprojectFile);
        mpReuseFbo = Fbo::create(mpDevice);
        Sampler::Desc samplerDesc;
        samplerDesc.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
        mpHistorySampler = mpDevice->createSampler(samplerDesc);
    }
}

void OptixDenoiser_::configureReuse() {
    FALCOR_CHECK(mReuseMode == "reproject" || mReuseMode == "diagnostic_copy", "reuseMode must be 'reproject' or 'diagnostic_copy'.");
    FALCOR_CHECK(
        mCameraCutTranslationThreshold > 0.f && mCameraCutAngleThresholdDegrees > 0.f && mCameraCutAngleThresholdDegrees <= 180.f,
        "Camera cut thresholds must be positive and the angle must be at most 180 degrees."
    );
    FALCOR_CHECK(
        !mFullFrameMode || !mSpatialReuseEnabled,
        "Full-frame reference mode cannot enable spatial reuse."
    );
    FALCOR_CHECK(
        mExecutionMode != "spatial_reuse" || mSpatialReuseEnabled,
        "spatial_reuse executionMode requires spatialReuseEnabled=true."
    );

    if (mSpatialReuseEnabled) {
        // The spatial prototype is limited to four active tiles on a 4 x 4 grid.
        FALCOR_CHECK(
            mSpatialGrid == 4 && mSpatialActiveTiles == 4,
            "The feasibility prototype currently supports only spatialReuseGrid=4 and spatialReuseActiveTiles=4."
        );
        const bool explicitMask = mSpatialSelectionStrategy == "explicit_mask";
        FALCOR_CHECK(
            mSpatialRoiGrouping == "tiles4" || mSpatialRoiGrouping == "rows2" || mSpatialRoiGrouping == "merged1" ||
                (explicitMask && (mSpatialRoiGrouping == "g1" || mSpatialRoiGrouping == "g2" || mSpatialRoiGrouping == "g4")),
            "spatialRoiGrouping must be tiles4, rows2, merged1, or explicit-mask g1/g2/g4."
        );
        FALCOR_CHECK(
            mSpatialSelectionStrategy == "fixed_central" || mSpatialSelectionStrategy == "rotating_block" ||
                mSpatialSelectionStrategy == "soft_refresh_cycle" || mSpatialSelectionStrategy == "age_priority_block" || explicitMask,
            "Unsupported spatialSelectionStrategy."
        );
        FALCOR_CHECK(!mSpatialBenchmarkMode || explicitMask, "spatialBenchmarkMode requires spatialSelectionStrategy='explicit_mask'.");

        // Explicit masks use exact tile replacement, without feathering.
        if (explicitMask) {
            FALCOR_CHECK(mSpatialBenchmarkMask <= 0xffffu, "spatialBenchmarkMask must be a 16-bit tile mask.");
            mSpatialBenchmarkTileIds = OptixDenoiserPrivate::spatialTileIdsFromMask(mSpatialBenchmarkMask);
            FALCOR_CHECK(mSpatialFeatherPixels == 0, "Explicit-mask composition uses exact tile replacement; feathering is unsupported.");
        }

        FALCOR_CHECK(mSpatialHaloPixels <= 128, "spatialHaloPixels must be between 0 and the current SDK overlap of 128 pixels.");
        FALCOR_CHECK(mSpatialFeatherPixels <= 32, "spatialFeatherPixels must be between 0 and 32 pixels.");
        FALCOR_CHECK(
            mSpatialFeatherPixels == 0 || mSpatialRoiGrouping == "merged1",
            "Spatial feathering currently supports one merged output ROI."
        );

        if (mSpatialFeatherPixels > 0 || explicitMask) {
            mpSpatialComposite = FullScreenPass::create(mpDevice, kSpatialCompositeFile);
        }
        logInfo(
            "SPATIAL_REUSE_CONFIG enabled=true grid=4 active_tiles=4 selection={} grouping={} halo={} feather={} max_tile_age=3 benchmark_mode={} mask=0x{:04x} soft_refresh={}",
            mSpatialSelectionStrategy,
            mSpatialRoiGrouping,
            mSpatialHaloPixels,
            mSpatialFeatherPixels,
            mSpatialBenchmarkMode,
            mSpatialBenchmarkMask,
            mSpatialSelectionStrategy == "soft_refresh_cycle"
        );
    } else {
        FALCOR_CHECK(
            !mFullFrameMode || mSpatialActiveTiles == 0,
            "Full-frame reference mode requires spatialReuseActiveTiles=0."
        );
        FALCOR_CHECK(
            !mFullFrameMode || mDenoiser.modelKind == OptixDenoiserModelKind::OPTIX_DENOISER_MODEL_KIND_HDR,
            "Full-frame reference mode requires OptiX HDR."
        );
        logInfo(
            "OPTIX_DENOISER_EXECUTION_MODE mode={} spatial_reuse_enabled=false active_tiles={} (spatial properties ignored)",
            mFullFrameMode ? "full_frame" : "spatial_disabled",
            mFullFrameMode ? mSpatialActiveTiles : 0u
        );
    }
}

namespace {

// Resolve the loaded plugin rather than an assumed build path.
std::string researchPluginModulePath() {
    HMODULE module = nullptr;
    const auto address = reinterpret_cast<LPCWSTR>(&registerContentionPilotPasses);
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address,
            &module
        )) {
        return {};
    }

    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    if (length == 0 || length >= path.size()) {
        return {};
    }

    path.resize(length);
    return std::filesystem::path(path).string();
}

} // namespace

static void regOptixDenoiser(pybind11::module& m) {
    pybind11::class_<OptixDenoiser_, RenderPass, ref<OptixDenoiser_>> pass(m, "OptixDenoiser");
    pass.def_property(kEnabled, &OptixDenoiser_::getEnabled, &OptixDenoiser_::setEnabled);
}
