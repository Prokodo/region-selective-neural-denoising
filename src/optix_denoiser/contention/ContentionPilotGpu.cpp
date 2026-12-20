#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot::detail {

void Session::submitProbeSample() {
    if (!mProbeEnabled || !mProbeStream || mProbeSlots.empty()) {
        return;
    }

    ProbeSlot& slot = mProbeSlots[static_cast<size_t>(mProbeSubmissionCount++ % mProbeSlots.size())];
    // Do not overwrite events belonging to an unfinished probe.
    if (slot.pending) {
        ++mProbeDroppedSubmissions;
        return;
    }

    const auto submitStart = std::chrono::steady_clock::now();
    const int64_t submitNs = std::chrono::duration_cast<std::chrono::nanoseconds>(submitStart.time_since_epoch()).count();
    // Record the memory operation on a dedicated stream without blocking the CPU.
    cudaError_t status = cudaEventRecord(slot.start, mProbeStream);
    if (status == cudaSuccess) {
        status = cudaMemsetAsync(mProbeBuffer, 0, mProbeBufferBytes, mProbeStream);
    }
    if (status == cudaSuccess) {
        status = cudaEventRecord(slot.end, mProbeStream);
    }

    const double submitUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - submitStart).count();
    mProbeSubmitCpuSamplesUs.push_back(submitUs);
    if (status != cudaSuccess) {
        logWarning("Asynchronous GPU probe submission failed at frame {}: {}", mCurrentFrameIndex, cudaGetErrorString(status));
        return;
    }

    slot.pending = true;
    slot.submitCpuUs = submitUs;
    slot.submitSteadyNs = submitNs;
    slot.visibleAtNextDecision = false;
    slot.submitFrame = mCurrentFrameIndex;
    slot.submitMeasuredFrame = mCurrentMeasuredFrame;
}

void Session::pollProbeSamples(bool atShutdown) {
    if (!mProbeEnabled || !mProbeCsv.is_open()) {
        return;
    }

    const uint64_t observationFrame = atShutdown ? mNextFrameIndex : mCurrentFrameIndex;
    for (auto& slot : mProbeSlots) {
        if (!slot.pending) {
            continue;
        }

        // Measure the CPU cost of polling separately from the GPU probe duration.
        const auto queryStart = std::chrono::steady_clock::now();
        const cudaError_t status = cudaEventQuery(slot.end);
        const auto observed = std::chrono::steady_clock::now();

        const int64_t observedNs = std::chrono::duration_cast<std::chrono::nanoseconds>(observed.time_since_epoch()).count();
        const double queryUs = std::chrono::duration<double, std::micro>(observed - queryStart).count();
        mProbeQueryCpuSamplesUs.push_back(queryUs);
        if (status == cudaErrorNotReady) {
            continue;
        }

        if (status != cudaSuccess) {
            logWarning("Asynchronous GPU probe event query failed at frame {}: {}", observationFrame, cudaGetErrorString(status));
            slot.pending = false;
            continue;
        }

        // A probe is available at the next decision only if completion is observed
        // exactly one frame after submission.
        slot.visibleAtNextDecision = observationFrame == slot.submitFrame + 1;

        float elapsedMs = 0.0f;
        const cudaError_t elapsedStatus = cudaEventElapsedTime(&elapsedMs, slot.start, slot.end);
        const uint64_t sampleAge = observationFrame >= slot.submitFrame
            ? observationFrame - slot.submitFrame
            : 0;

        const bool measuredObservation = observationFrame >= mWarmupFrames && observationFrame < mFrameLimit;
        const std::string resultStatus = elapsedStatus == cudaSuccess
            ? "ok"
            : std::string("elapsed_") + cudaGetErrorName(elapsedStatus);

        // Keep unavailable measurement fields empty to preserve the CSV schema.
        mProbeCsv
            << csvQuote(mRunId) << ','
            << slot.submitFrame << ','
            << slot.submitMeasuredFrame << ','
            << observationFrame << ',';

        if (measuredObservation) {
            mProbeCsv << (observationFrame - mWarmupFrames);
        }

        mProbeCsv
            << ','
            << (slot.visibleAtNextDecision ? "true" : "false") << ','
            << sampleAge << ','
            << slot.submitSteadyNs << ','
            << observedNs << ','
            << number(static_cast<double>(observedNs - slot.submitSteadyNs) / 1000.0) << ',';

        if (elapsedStatus == cudaSuccess) {
            mProbeCsv << number(static_cast<double>(elapsedMs) * 1000.0);
        }

        mProbeCsv
            << ','
            << number(slot.submitCpuUs) << ','
            << number(queryUs) << ','
            << mProbeBufferBytes << ','
            << resultStatus << '\n';

        slot.pending = false;
    }
}

void Session::pollCompletedSlots() {
    const uint64_t mainCompleted = mMainFence ? mMainFence->getCurrentValue() : 0;
    const uint64_t graphicsCompleted = mGraphicsFence ? mGraphicsFence->getCurrentValue() : 0;

    const uint64_t observedFrame = mNextFrameIndex;
    const int64_t observedSteadyNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    for (auto& slot : mSlots) {
        if (!slot.occupied || !slot.mainSubmitted || !slot.graphicsSubmitted) {
            continue;
        }

        // Track the first observed completion of each queue independently.
        // These timestamps describe CPU observations, not exact GPU completion times.
        if (!slot.mainCompletionObserved && mainCompleted >= slot.mainFenceValue) {
            slot.mainCompletionObserved = true;
            slot.mainCompletionObservedFrame = observedFrame;
            slot.mainCompletionObservedSteadyNs = observedSteadyNs;
            slot.graphicsPendingAtMainCompletion = graphicsCompleted < slot.graphicsFenceValue;
        }

        if (!slot.graphicsCompletionObserved && graphicsCompleted >= slot.graphicsFenceValue) {
            slot.graphicsCompletionObserved = true;
            slot.graphicsCompletionObservedFrame = observedFrame;
            slot.graphicsCompletionObservedSteadyNs = observedSteadyNs;
        }

        // Both queues must complete before their query results can be consumed.
        if (mainCompleted < slot.mainFenceValue || graphicsCompleted < slot.graphicsFenceValue) {
            continue;
        }

        std::optional<double> neuralInvokeDuration;
        std::optional<double> neuralCudaBranchDuration;
        std::optional<double> cudaHdrPreprocessDuration;
        // These CUDA timing fields are populated only for full RUN actions.
        std::string cudaStatus = slot.actualAction == Action::Reuse ? "not_executed" : "ok";

        if (
            slot.actualAction == Action::Run &&
            (
                !slot.neuralBranchStartRecorded ||
                !slot.neuralBranchEndRecorded ||
                !slot.neuralHdrStartRecorded ||
                !slot.neuralHdrEndRecorded ||
                !slot.neuralInvokeStartRecorded ||
                !slot.neuralInvokeEndRecorded
            )
        ) {
            cudaStatus = "event_record_failed";
        } else if (slot.actualAction == Action::Run) {
            // Defer collection if the CUDA branch has not completed yet.
            const cudaError_t queryStatus = cudaEventQuery(slot.neuralBranchEnd);
            if (queryStatus == cudaErrorNotReady) {
                continue;
            }

            if (queryStatus != cudaSuccess) {
                cudaStatus = std::string("event_query_") + cudaGetErrorName(queryStatus);
            } else {
                float hdrElapsedMs = 0.0f;
                float branchElapsedMs = 0.0f;
                float invokeElapsedMs = 0.0f;

                const cudaError_t branchElapsedStatus = cudaEventElapsedTime(
                    &branchElapsedMs,
                    slot.neuralBranchStart,
                    slot.neuralBranchEnd
                );
                const cudaError_t hdrElapsedStatus = cudaEventElapsedTime(
                    &hdrElapsedMs,
                    slot.neuralHdrStart,
                    slot.neuralHdrEnd
                );
                const cudaError_t invokeElapsedStatus = cudaEventElapsedTime(
                    &invokeElapsedMs,
                    slot.neuralInvokeStart,
                    slot.neuralInvokeEnd
                );

                // Publish durations only when all three event pairs are valid.
                if (branchElapsedStatus == cudaSuccess && hdrElapsedStatus == cudaSuccess && invokeElapsedStatus == cudaSuccess) {
                    neuralCudaBranchDuration = static_cast<double>(branchElapsedMs) * 1000.0;
                    cudaHdrPreprocessDuration = static_cast<double>(hdrElapsedMs) * 1000.0;
                    neuralInvokeDuration = static_cast<double>(invokeElapsedMs) * 1000.0;
                } else {
                    // Report the first failing interval in branch, HDR, invocation order.
                    const cudaError_t elapsedStatus = branchElapsedStatus != cudaSuccess
                        ? branchElapsedStatus
                        : hdrElapsedStatus != cudaSuccess
                            ? hdrElapsedStatus
                            : invokeElapsedStatus;

                    cudaStatus = std::string("elapsed_") + cudaGetErrorName(elapsedStatus);
                }
            }
        }

        writeCompleted(slot, neuralCudaBranchDuration, cudaHdrPreprocessDuration, neuralInvokeDuration, cudaStatus);
        writeQueueAudit(slot);

        // Reclaim the slot only after its measurement and audit records are written.
        slot.occupied = false;
    }
}

// GPU timestamp queries

void Session::writeTimestamp(RenderContext* pContext, const ref<QueryHeap>& pHeap, uint32_t query) {
    pContext->getLowLevelData()->getResourceCommandEncoder()->writeTimestamp(pHeap->getGfxQueryPool(), query);
    pContext->setPendingCommands(true);
}

void Session::resolveQueries(
    RenderContext* pContext,
    const ref<QueryHeap>& pHeap,
    const uint32_t* queries,
    size_t count,
    const ref<Buffer>& pResolve,
    const ref<Buffer>& pReadback
) {
    // The previous readback copy leaves the resolve buffer in CopySource.
    // Restore CopyDest before writing query results into the reused ring slot.
    pContext->resourceBarrier(pResolve.get(), Resource::State::CopyDest);
    auto* encoder = pContext->getLowLevelData()->getResourceCommandEncoder();
    for (size_t i = 0; i < count; ++i) {
        encoder->resolveQuery(
            pHeap->getGfxQueryPool(),
            queries[i],
            1,
            pResolve->getGfxBufferResource(),
            i * sizeof(uint64_t)
        );
    }

    pContext->setPendingCommands(true);
    // Copy the resolved timestamps to CPU-readable memory.
    // Falcor transitions the resolve buffer to CopySource and the readback buffer to CopyDest.
    pContext->copyResource(pReadback.get(), pResolve.get());
}

} // namespace Falcor::contention_pilot::detail
