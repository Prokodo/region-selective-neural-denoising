#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot::detail {

void Session::beginFrame(RenderContext* pRenderContext) {
    if (!mConfigured) {
        return;
    }

    pollCompletedSlots();
    mFrameBeginSteady = std::chrono::steady_clock::now();

    mCurrentFrameIndex = mNextFrameIndex++;
    mCurrentActive = mCurrentFrameIndex < mFrameLimit;
    mCurrentMeasured = mCurrentFrameIndex >= mWarmupFrames && mCurrentActive;
    mCurrentMeasuredFrame = mCurrentMeasured ? mCurrentFrameIndex - mWarmupFrames : 0;

    mCurrentSlot = -1;
    mCurrentScale = 0;
    mCurrentSegment = 0;
    mCurrentGraphicsFenceValue = 0;
    mCurrentAuxContextWaitUs = 0.0;
    mCurrentScheduleSelectUs = 0.0;
    mCurrentMainToAuxFenceValue = 0;
    mCurrentAuxContextPrepareUs = 0.0;
    mCurrentAuxContextFenceAgeUs = 0.0;
    mCurrentAuxContextFencePending = false;
    mCurrentRequestedAction = requestedActionForCurrentFrame();

    const auto contextPrepareStart = std::chrono::steady_clock::now();
    prepareGraphicsContext(static_cast<size_t>(mCurrentFrameIndex % mGraphicsContexts.size()));
    mCurrentAuxContextPrepareUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - contextPrepareStart).count();
    if (!mCurrentActive) {
        return;
    }

    // Warmup frames execute the workload but do not occupy measurement slots.
    const auto workloadSelectStart = std::chrono::steady_clock::now();
    selectWorkload(mCurrentMeasuredFrame, mCurrentScale, mCurrentSegment);
    mCurrentScheduleSelectUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - workloadSelectStart).count();
    if (!mCurrentMeasured) {
        return;
    }

    const size_t slotIndex = static_cast<size_t>(mCurrentMeasuredFrame % mRingSize);
    FrameSlot& slot = mSlots[slotIndex];
    // An occupied slot still belongs to an earlier frame.
    // Drop the measurement rather than overwrite its queries or CUDA events.
    if (slot.occupied) {
        writeDropped(mCurrentFrameIndex, mCurrentMeasuredFrame, mCurrentSegment, mCurrentScale, "ring_overrun");
        return;
    }

    slot.occupied = true;
    slot.mainSubmitted = false;
    slot.graphicsSubmitted = false;

    slot.neuralHdrEndRecorded = false;
    slot.neuralHdrStartRecorded = false;
    slot.neuralBranchEndRecorded = false;
    slot.neuralInvokeEndRecorded = false;
    slot.neuralBranchStartRecorded = false;
    slot.neuralInvokeStartRecorded = false;

    slot.historyAgeBefore = 0;
    slot.actualAction = Action::Run;
    slot.historyValidBefore = false;
    slot.reuseSourceFrameIndex.reset();
    slot.decisionReason = "decision_not_recorded";
    slot.requestedAction = mCurrentRequestedAction;

    slot.segment = mCurrentSegment;
    slot.loadScale = mCurrentScale;
    slot.frameIndex = mCurrentFrameIndex;
    slot.measuredFrameIndex = mCurrentMeasuredFrame;

    slot.mainCompletionObserved = false;
    slot.mainCompletionObservedFrame = 0;
    slot.graphicsCompletionObserved = false;
    slot.mainCompletionObservedSteadyNs = 0;
    slot.graphicsCompletionObservedFrame = 0;
    slot.graphicsCompletionObservedSteadyNs = 0;
    slot.graphicsPendingAtMainCompletion = false;

    mCurrentSlot = static_cast<int>(slotIndex);
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[0]);
}

Action Session::decideAction(
    RenderContext* pRenderContext,
    bool historyValid,
    uint32_t historyAge,
    const std::string& historyInvalidReason,
    bool reuseInputsValid,
    std::optional<uint64_t> historySourceFrameIndex,
    bool perTileFreshnessAuthoritative
) {
    pollProbeSamples();
    if (mProbeEnabled && mCurrentMeasured) {
        submitProbeSample();
    }

    mCurrentSignalRecordCpuUs = 0.0;
    // Collect decision-time signals for both explicit logging and online prediction.
    if ((mDecisionSignalsEnabled || mShadowEnabled) && mCurrentActive) {
        const auto signalRecordStart = std::chrono::steady_clock::now();
        recordDecisionSignals();

        mCurrentSignalRecordCpuUs = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - signalRecordStart
        ).count();

        mFeatureCollectionCpuSamplesUs.push_back(mCurrentSignalRecordCpuUs);
        if (mDecisionSignalsEnabled) {
            mDecisionSignalRecordCpuSamplesUs.push_back(mCurrentSignalRecordCpuUs);
        }
    }

    double shadowPredictionUs = 0.0;
    double shadowFeatureBuildUs = 0.0;
    std::optional<online_shadow::Result> shadowResult;
    std::optional<online_shadow::Snapshot> shadowSnapshot;
    // Measure snapshot construction separately from predictor evaluation.
    if (mShadowEnabled && mCurrentActive) {
        const auto featureBuildStart = std::chrono::steady_clock::now();
        shadowSnapshot = makeShadowSnapshot(historyValid, historyAge, reuseInputsValid);
        shadowFeatureBuildUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - featureBuildStart).count();

        const auto predictionStart = std::chrono::steady_clock::now();
        shadowResult = online_shadow::evaluate(*shadowSnapshot, mShadowPredictor);
        shadowPredictionUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - predictionStart).count();
        mCurrentShadowEvalEndSteadyNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

        mShadowFeatureBuildCpuSamplesUs.push_back(shadowFeatureBuildUs);
        mShadowPredictionCpuSamplesUs.push_back(shadowPredictionUs);
    }

    if (mCurrentSlot >= 0) {
        FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
        slot.historyValidBefore = historyValid;
        slot.historyAgeBefore = historyAge;
    }
    if (mCurrentSlot >= 0) {
        writeTimestamp(pRenderContext, mMainQueries, mSlots[static_cast<size_t>(mCurrentSlot)].mainQueries[1]);
    }

    Action requestedAction = mCurrentActive ? mCurrentRequestedAction : Action::Run;
    std::string reason = !mCurrentActive
        ? "scheduler_inactive"
        : (mDecisionPolicy == "always_run" ? "policy_always_run" : "policy_run");

    // Only active mode allows the online prediction to replace the scheduled action.
    // The resulting request remains subject to the reuse guards below.
    if (mCurrentActive && mOnlineSchedulerMode == "active") {
        if (shadowResult) {
            const auto strategySelectionStart = std::chrono::steady_clock::now();
            const bool strategyRequestsReuse = activeStrategyRequestsReuse(*shadowSnapshot, *shadowResult, reason);
            const double strategySelectionUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - strategySelectionStart).count();
            if (mCurrentMeasured) {
                mStrategySelectionCpuSamplesUs.push_back(strategySelectionUs);
            }

            requestedAction = strategyRequestsReuse ? Action::Reuse : Action::Run;
        } else {
            requestedAction = Action::Run;
            reason = "forced_run_online_prediction_unavailable";
        }

        if (mCurrentSlot >= 0) {
            mSlots[static_cast<size_t>(mCurrentSlot)].requestedAction = requestedAction;
        }
    }

    Action actualAction = requestedAction;

    // Keep the requested action separate from the action permitted by the history guards.
    if (mCurrentActive && requestedAction == Action::Reuse) {
        if (!historyValid) {
            actualAction = Action::Run;
            reason = historyInvalidReason.empty() ? "history_invalid" : historyInvalidReason;
        } else if (historyAge >= mMaxReuseAge && !perTileFreshnessAuthoritative) {
            // Spatial freshness policies may enforce their own per-tile age limit.
            actualAction = Action::Run;
            reason = "max_reuse_age";
        } else if (!reuseInputsValid) {
            actualAction = Action::Run;
            reason = "reuse_inputs_unavailable";
        } else if (!historySourceFrameIndex) {
            actualAction = Action::Run;
            reason = "history_source_unavailable";
        } else if (mOnlineSchedulerMode == "active") {
            reason = "active_risk_policy_reuse";
        } else {
            reason = "policy_reuse";
        }
    }

    if (mCurrentSlot >= 0) {
        FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
        slot.actualAction = actualAction;
        slot.decisionReason = reason;

        if (actualAction == Action::Reuse) {
            slot.reuseSourceFrameIndex = historySourceFrameIndex;
        }
    }

    // Preserve the CSV schema and leave unavailable frame indices empty.
    if (mSchemaVersion >= 4) {
        mActionLog << "2,";
    }
    mActionLog
        << csvQuote(mRunId) << ','
        << mCurrentFrameIndex << ','
        << (mCurrentMeasured ? "true" : "false") << ',';

    if (mCurrentMeasured) {
        mActionLog << mCurrentMeasuredFrame;
    }

    mActionLog
        << ','
        << csvQuote(actionName(requestedAction)) << ','
        << csvQuote(actionName(actualAction)) << ','
        << csvQuote(reason) << ','
        << (historyValid ? "true" : "false") << ','
        << historyAge << ','
        << mCurrentScale << ','
        << mCurrentSegment;

    if (mSchemaVersion >= 4) {
        mActionLog << ',';
        if (actualAction == Action::Reuse && historySourceFrameIndex) {
            mActionLog << *historySourceFrameIndex;
        }
    }

    mActionLog << '\n';
    if (shadowResult) {
        writeShadowDecision(
            *shadowResult,
            actualAction,
            reason,
            historyValid,
            historyAge,
            reuseInputsValid,
            shadowFeatureBuildUs,
            shadowPredictionUs
        );
    }

    if (actualAction == Action::Reuse || (mCurrentActive && reason != "policy_always_run")) {
        logInfo(
            "RUN/REUSE frame {}: requested {}, actual {}, history_valid={}, history_age={}, reason={}",
            mCurrentFrameIndex,
            actionName(requestedAction),
            actionName(actualAction),
            historyValid,
            historyAge,
            reason
        );
    }
    return actualAction;
}

void Session::endFrame(RenderContext* pRenderContext) {
    if (mCurrentSlot < 0) {
        return;
    }

    FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[3]);
    resolveQueries(
        pRenderContext,
        mMainQueries,
        slot.mainQueries.data(),
        slot.mainQueries.size(),
        slot.mainResolve,
        slot.mainReadback
    );

    // Submit the query readback without blocking the CPU.
    // Slot reclamation is deferred until the recorded GPU work has completed.
    pRenderContext->submit(false);
    slot.mainFenceValue = pRenderContext->signal(mMainFence.get());
    slot.mainSubmitted = true;
}

// Auxiliary graphics workload

void Session::releaseAuxiliaryQueue(RenderContext* pRenderContext) {
    if (!mCurrentActive) {
        return;
    }

    FALCOR_CHECK(mMainToAuxFence, "Main-to-auxiliary release fence is not initialized.");
    // RUN releases the workload after input conversion, while REUSE releases it
    // before reprojection. The fence does not gate neural output readiness.
    if (pRenderContext->hasPendingCommands()) {
        pRenderContext->submit(false);
    }
    mCurrentMainToAuxFenceValue = pRenderContext->signal(mMainToAuxFence.get());
}

void Session::submitGraphicsWorkload() {
    if (!mCurrentActive) {
        return;
    }

    FALCOR_CHECK(
        mCurrentMainToAuxFenceValue != 0,
        "Auxiliary work was submitted before the main-to-auxiliary release."
    );

    FrameSlot* pSlot = currentSlot();
    RenderContext* pGraphicsContext = currentGraphicsContext();
    FALCOR_CHECK(pGraphicsContext, "Auxiliary graphics context is not ready.");
    // Queue-side synchronization excludes the release wait from the measured workload interval.
    pGraphicsContext->wait(mMainToAuxFence.get(), mCurrentMainToAuxFenceValue);
    if (pSlot) {
        writeTimestamp(pGraphicsContext, mGraphicsQueries, pSlot->graphicsQueries[0]);
    }

    const uint32_t drawCount = mCurrentScale * mDrawsPerScale;
    for (uint32_t i = 0; i < drawCount; ++i) {
        mWorkloadPass->execute(pGraphicsContext, mWorkloadFbo);
    }

    if (pSlot) {
        writeTimestamp(pGraphicsContext, mGraphicsQueries, pSlot->graphicsQueries[1]);
        resolveQueries(
            pGraphicsContext,
            mGraphicsQueries,
            pSlot->graphicsQueries.data(),
            pSlot->graphicsQueries.size(),
            pSlot->graphicsResolve,
            pSlot->graphicsReadback
        );
    }

    pGraphicsContext->submit(false);
    mCurrentGraphicsFenceValue = pGraphicsContext->signal(mGraphicsFence.get());
    // Retain completion metadata before the graphics context can be reused.
    mGraphicsContexts[mCurrentGraphicsContextIndex].fenceValue = mCurrentGraphicsFenceValue;
    mGraphicsContexts[mCurrentGraphicsContextIndex].signalSteady = std::chrono::steady_clock::now();
    if (pSlot) {
        pSlot->graphicsFenceValue = mCurrentGraphicsFenceValue;
        pSlot->graphicsSubmitted = true;
    }
}

// Main queue timestamps

void Session::beginNeuralPreprocessing(RenderContext* pRenderContext) {
    if (mCurrentSlot < 0) {
        return;
    }

    FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
    // Input conversion is measured for full RUN and spatial REUSE.
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[4]);
}

void Session::endNeuralPreprocessing(RenderContext* pRenderContext) {
    if (mCurrentSlot < 0) {
        return;
    }

    FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[5]);
}

void Session::beginOutputProduction(RenderContext* pRenderContext) {
    if (mCurrentSlot < 0) {
        return;
    }

    FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
    // Mark the beginning of output production: RUN conversion or REUSE copy/reprojection.
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[2]);
}

void Session::recordOutputReady(RenderContext* pRenderContext) {
    if (mCurrentSlot < 0) {
        return;
    }

    FrameSlot& slot = mSlots[static_cast<size_t>(mCurrentSlot)];
    // Output production and optional history updates precede this marker.
    // Downstream render graph consumers execute after it on the main queue.
    writeTimestamp(pRenderContext, mMainQueries, slot.mainQueries[6]);
}

// CUDA event timestamps

void Session::recordNeuralBranchStart() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralBranchStart, nullptr);
    pSlot->neuralBranchStartRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA branch-start event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

void Session::recordNeuralBranchEnd() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralBranchEnd, nullptr);
    pSlot->neuralBranchEndRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA branch-end event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

void Session::recordNeuralHdrPreprocessStart() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralHdrStart, nullptr);
    pSlot->neuralHdrStartRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA HDR-start event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

void Session::recordNeuralHdrPreprocessEnd() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralHdrEnd, nullptr);
    pSlot->neuralHdrEndRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA HDR-end event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

void Session::recordNeuralInvokeStart() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralInvokeStart, nullptr);
    pSlot->neuralInvokeStartRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA invoke-start event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

void Session::recordNeuralInvokeEnd() {
    FrameSlot* pSlot = currentSlot();
    if (!pSlot) {
        return;
    }

    const cudaError_t status = cudaEventRecord(pSlot->neuralInvokeEnd, nullptr);
    pSlot->neuralInvokeEndRecorded = status == cudaSuccess;
    if (status != cudaSuccess) {
        logWarning("CUDA invoke-end event failed for frame {}: {}", pSlot->frameIndex, cudaGetErrorString(status));
    }
}

} // namespace Falcor::contention_pilot::detail
