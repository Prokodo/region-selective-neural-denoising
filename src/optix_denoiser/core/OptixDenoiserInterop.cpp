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

void OptixDenoiser_::collectSpatialGpuSamples() {
    auto it = mSpatialGpuSamples.begin();
    while (it != mSpatialGpuSamples.end()) {
        // Leave pending timing samples for a later frame rather than blocking the CPU.
        const cudaError_t status = cudaEventQuery(it->end);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }

        if (status == cudaSuccess) {
            float elapsedMs = 0.f;
            const cudaError_t elapsedStatus = cudaEventElapsedTime(&elapsedMs, it->start, it->end);
            if (elapsedStatus == cudaSuccess) {
                logInfo(
                    "SPATIAL_REUSE_TIMING frame={} optix_gpu_us={:.3f} "
                    "active_pixels={} bbox_output_pixels={} unrequested_output_pixels={} "
                    "output_overlap_pixels={} processed_input_pixels={} input_overlap_pixels={} "
                    "tile_count={} dispatch_cpu_us={:.3f} selector_cpu_us={:.3f} roi_build_cpu_us={:.3f} roi_count={}",
                    it->frameIndex,
                    double(elapsedMs) * 1000.0,
                    it->activePixels,
                    it->bboxOutputPixels,
                    it->unrequestedOutputPixels,
                    it->outputOverlapPixels,
                    it->processedInputPixels,
                    it->inputOverlapPixels,
                    it->tileCount,
                    it->dispatchCpuUs,
                    it->selectorCpuUs,
                    it->roiBuildCpuUs,
                    it->roiCount
                );
            } else {
                logWarning("SPATIAL_REUSE_TIMING_FAILED frame={} error={}", it->frameIndex, cudaGetErrorName(elapsedStatus));
            }
        } else {
            logWarning("SPATIAL_REUSE_TIMING_FAILED frame={} error={}", it->frameIndex, cudaGetErrorName(status));
        }

        cudaEventDestroy(it->start);
        cudaEventDestroy(it->end);
        it = mSpatialGpuSamples.erase(it);
    }
}

void OptixDenoiser_::reallocateStagingBuffers(RenderContext* pRenderContext) {
    allocateStagingBuffer(pRenderContext, mDenoiser.interop.denoiserInput, mDenoiser.layer.input);
    allocateStagingBuffer(pRenderContext, mDenoiser.interop.denoiserOutput, mDenoiser.layer.output);

    // Guide buffers are allocated only when the corresponding guide is enabled.
    if (mDenoiser.options.guideNormal > 0) {
        allocateStagingBuffer(pRenderContext, mDenoiser.interop.normal, mDenoiser.guideLayer.normal, OPTIX_PIXEL_FORMAT_FLOAT4);
    } else {
        freeStagingBuffer(mDenoiser.interop.normal, mDenoiser.guideLayer.normal);
    }

    if (mDenoiser.options.guideAlbedo > 0) {
        allocateStagingBuffer(pRenderContext, mDenoiser.interop.albedo, mDenoiser.guideLayer.albedo);
    } else {
        freeStagingBuffer(mDenoiser.interop.albedo, mDenoiser.guideLayer.albedo);
    }

    // Motion buffer allocation depends on the connected input, not the selected denoiser model.
    if (mHasMotionInput) {
        allocateStagingBuffer(pRenderContext, mDenoiser.interop.motionVec, mDenoiser.guideLayer.flow, OPTIX_PIXEL_FORMAT_FLOAT2);
    } else {
        freeStagingBuffer(mDenoiser.interop.motionVec, mDenoiser.guideLayer.flow);
    }
}

// Texture and buffer conversion

void OptixDenoiser_::convertTexToBuf(RenderContext* pRenderContext, const ref<Texture>& tex, const ref<Buffer>& buf, const uint2& size) {
    auto var = mpConvertTexToBuf->getRootVar();
    var["GlobalCB"]["gStride"] = size.x;
    var["gInTex"] = tex;
    var["gOutBuf"] = buf;
    mpConvertTexToBuf->execute(pRenderContext, size.x, size.y);
}

void OptixDenoiser_::convertBufToTex(RenderContext* pRenderContext, const ref<Buffer>& buf, const ref<Texture>& tex, const uint2& size) {
    auto var = mpConvertBufToTex->getRootVar();
    var["GlobalCB"]["gStride"] = size.x;
    var["gInBuf"] = buf;
    mpFbo->attachColorTarget(tex, 0);
    mpConvertBufToTex->execute(pRenderContext, mpFbo);
}

void OptixDenoiser_::convertMotionVectors(RenderContext* pRenderContext, const ref<Texture>& tex, const ref<Buffer>& buf, const uint2& size) {
    auto var = mpConvertMotionVectors->getRootVar();
    var["GlobalCB"]["gStride"] = size.x;
    var["GlobalCB"]["gSize"] = size;
    var["gInTex"] = tex;
    var["gOutBuf"] = buf;
    mpConvertMotionVectors->execute(pRenderContext, size.x, size.y);
}

void OptixDenoiser_::convertNormalsToBuf(RenderContext* pRenderContext, const ref<Texture>& tex, const ref<Buffer>& buf, const uint2& size, float4x4 viewIT) {
    auto var = mpConvertNormalsToBuf->getRootVar();
    var["GlobalCB"]["gStride"] = size.x;
    var["GlobalCB"]["gViewIT"] = viewIT;
    var["gInTex"] = tex;
    var["gOutBuf"] = buf;
    mpConvertNormalsToBuf->execute(pRenderContext, size.x, size.y);
}

// DirectX/CUDA interop
void OptixDenoiser_::allocateStagingBuffer(RenderContext* pRenderContext, Interop& interop, OptixImage2D& image, OptixPixelFormat format) {
    uint32_t elemSize = 4 * sizeof(float);
    ResourceFormat falcorFormat = ResourceFormat::RGBA32Float;

    switch (format) {
        case OPTIX_PIXEL_FORMAT_FLOAT4:
            elemSize = 4 * sizeof(float);
            falcorFormat = ResourceFormat::RGBA32Float;
            break;
        case OPTIX_PIXEL_FORMAT_FLOAT3:
            // FLOAT3 uses RGBA32Float backing storage with a three-component OptiX pixel stride.
            elemSize = 3 * sizeof(float);
            falcorFormat = ResourceFormat::RGBA32Float;
            break;
        case OPTIX_PIXEL_FORMAT_FLOAT2:
            elemSize = 2 * sizeof(float);
            falcorFormat = ResourceFormat::RG32Float;
            break;
        default:
            FALCOR_THROW("OptixDenoiser called allocateStagingBuffer() with unsupported format");
    }

    // Release the existing CUDA mapping before replacing the shared buffer.
    if (interop.devicePtr) {
        cuda_utils::freeSharedDevicePtr((void*)interop.devicePtr);
        interop.devicePtr = 0;
    }

    interop.buffer = mpDevice->createTypedBuffer(
        falcorFormat,
        mBufferSize.x * mBufferSize.y,
        ResourceBindFlags::ShaderResource |
        ResourceBindFlags::UnorderedAccess |
        ResourceBindFlags::RenderTarget |
        ResourceBindFlags::Shared
    );

    interop.devicePtr = (CUdeviceptr)exportBufferToCudaDevice(interop.buffer);

    // The OptiX descriptor references the shared buffer through its CUDA device pointer.
    image.width = mBufferSize.x;
    image.height = mBufferSize.y;
    image.rowStrideInBytes = mBufferSize.x * elemSize;
    image.pixelStrideInBytes = elemSize;
    image.format = format;
    image.data = interop.devicePtr;
}

void OptixDenoiser_::freeStagingBuffer(Interop& interop, OptixImage2D& image) {
    if (interop.devicePtr) {
        cuda_utils::freeSharedDevicePtr((void*)interop.devicePtr);
        interop.devicePtr = 0;
    }

    interop.buffer = nullptr;
    image.data = static_cast<CUdeviceptr>(0);
}

void* OptixDenoiser_::exportBufferToCudaDevice(ref<Buffer>& buf) {
    if (buf == nullptr) {
        return nullptr;
    }

    return cuda_utils::getSharedDevicePtr(
        buf->getDevice()->getType(),
        buf->getSharedApiHandle(),
        (uint32_t)buf->getSize()
    );
}
