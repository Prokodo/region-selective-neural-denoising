#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot::detail {

void Session::writeCompleted(
    const FrameSlot& slot,
    std::optional<double> neuralCudaBranchDuration,
    std::optional<double> cudaHdrPreprocessDuration,
    std::optional<double> neuralInvokeDuration,
    const std::string& cudaStatus
) {
    std::array<uint64_t, 7> mainTicks{};
    std::array<uint64_t, 2> graphicsTicks{};
    // The slot is harvested only after both queue fences have completed.
    void* pMainData = slot.mainReadback->map();
    void* pGraphicsData = slot.graphicsReadback->map();

    FALCOR_CHECK(pMainData && pGraphicsData, "Failed to map a completed pilot query slot.");
    std::memcpy(mainTicks.data(), pMainData, sizeof(mainTicks));
    std::memcpy(graphicsTicks.data(), pGraphicsData, sizeof(graphicsTicks));

    slot.mainReadback->unmap();
    slot.graphicsReadback->unmap();
    // The main queue measures frame start to decision [0,1], decision to
    // output ready [1,6], and the remaining work [6,3]. Auxiliary work can overlap the
    // main queue after release. Measure it on its own clock and keep its
    // elapsed time out of the sum of main-queue intervals.
    const double ctUs = mainTicks[6] >= mainTicks[1]
        ? (mainTicks[6] - mainTicks[1]) * 1.0e6 / static_cast<double>(mMainFrequency)
        : 0.0;
    const double fullFrameUs = mainTicks[3] >= mainTicks[0]
        ? (mainTicks[3] - mainTicks[0]) * 1.0e6 / static_cast<double>(mMainFrequency)
        : 0.0;
    const double graphicsUs = graphicsTicks[1] >= graphicsTicks[0]
        ? (graphicsTicks[1] - graphicsTicks[0]) * 1.0e6 / static_cast<double>(mGraphicsFrequency)
        : 0.0;

    const bool didRun = slot.actualAction == Action::Run;
    const bool inputTicksValid = didRun && mainTicks[5] >= mainTicks[4] && mainTicks[4] > 0;
    const std::optional<double> neuralInputConversionDuration = inputTicksValid
        ? std::optional<double>((mainTicks[5] - mainTicks[4]) * 1.0e6 / static_cast<double>(mMainFrequency))
        : std::nullopt;

    const bool outputTicksValid = mainTicks[6] >= mainTicks[2] && mainTicks[2] > 0;
    const std::optional<double> outputPathDuration = outputTicksValid
        ? std::optional<double>((mainTicks[6] - mainTicks[2]) * 1.0e6 / static_cast<double>(mMainFrequency))
        : std::nullopt;

    // Input conversion timestamps are required only for RUN records.
    const bool runTimestampsValid = !didRun || (
        mainTicks[4] > 0 &&
        mainTicks[5] > 0 &&
        mainTicks[1] <= mainTicks[4] &&
        mainTicks[4] <= mainTicks[5]
    );

    const bool timestampsValid =
        mainTicks[0] > 0 &&
        mainTicks[1] > 0 &&
        mainTicks[2] > 0 &&
        mainTicks[3] > 0 &&
        mainTicks[6] > 0 &&
        outputTicksValid &&
        runTimestampsValid &&
        graphicsTicks[0] > 0 &&
        graphicsTicks[1] >= graphicsTicks[0] &&
        mainTicks[0] <= mainTicks[1] &&
        mainTicks[1] <= mainTicks[2] &&
        mainTicks[2] <= mainTicks[6] &&
        mainTicks[6] <= mainTicks[3];

    // These events time the full-frame branch. Spatial REUSE records its
    // own invocation samples, so "not_executed" here says nothing about
    // whether individual regions were denoised.
    const bool cudaValid = didRun
        ? cudaStatus == "ok" && neuralCudaBranchDuration && neuralInvokeDuration
        : cudaStatus == "not_executed";

    const bool outputReady = timestampsValid && cudaValid;
    const std::string validationStatus = !timestampsValid
        ? "invalid_timestamp_order"
        : !cudaValid
            ? "cuda_event_invalid"
            : "valid";

    const uint64_t harvestDelay = mNextFrameIndex >= slot.frameIndex ? mNextFrameIndex - slot.frameIndex : 0;
    const uint64_t drawCount = static_cast<uint64_t>(slot.loadScale) * mDrawsPerScale;
    // The deadline applies to decision-to-output-ready latency, not presentation time.
    const std::string missIndicator = mDeadlineBudgetUs ? (ctUs > *mDeadlineBudgetUs ? "true" : "false") : "";

    if (mShadowEnabled && outputReady) {
        online_shadow::Observation observation;
        observation.sourceFrameIndex = slot.frameIndex;
        observation.availableFrameIndex = mNextFrameIndex;
        observation.queryLagFrames = harvestDelay;
        observation.preDecisionGpuUs = mainTicks[1] >= mainTicks[0]
            ? (mainTicks[1] - mainTicks[0]) * 1.0e6 / static_cast<double>(mMainFrequency)
            : std::numeric_limits<double>::quiet_NaN();

        observation.postReadyTailUs = std::max(0.0, fullFrameUs - observation.preDecisionGpuUs - ctUs);
        // REUSE observations contribute to budget estimation, but not to RUN cost prediction.
        observation.runCostValid = didRun;
        observation.runCostUs = didRun ? ctUs : std::numeric_limits<double>::quiet_NaN();
        observation.valid = std::isfinite(observation.preDecisionGpuUs) && std::isfinite(observation.postReadyTailUs);
        if (observation.valid) {
            mShadowObservations.push_back(observation);
        }
    }

    // Keep this row and the missing-sample row aligned with openCsv(). Empty
    // timing fields distinguish unavailable samples from measured zero durations.
    std::vector<std::string> fields = {
        number(static_cast<uint64_t>(mSchemaVersion)),
        csvQuote(mRunId),
        csvQuote(mConfigHash),
        number(slot.frameIndex),
        number(slot.measuredFrameIndex),
        csvQuote(mRunName),
        number(static_cast<uint64_t>(slot.segment)),
        "true",
        number(static_cast<uint64_t>(slot.loadScale)),

        csvQuote(actionName(slot.requestedAction)),
        csvQuote(actionName(slot.actualAction)),
        csvQuote(slot.decisionReason),
        slot.historyValidBefore ? "true" : "false",
        number(static_cast<uint64_t>(slot.historyAgeBefore)),

        number(mainTicks[0]),
        number(mainTicks[1]),
        number(mainTicks[2]),
        number(mainTicks[6]),
        number(mainTicks[3]),
        "d3d12_main_direct_queue",
        number(mMainFrequency),
        number(ctUs),
        number(fullFrameUs),

        didRun ? number(mainTicks[4]) : "",
        didRun ? number(mainTicks[5]) : "",
        neuralInputConversionDuration ? number(*neuralInputConversionDuration) : "",
        didRun && outputPathDuration ? number(*outputPathDuration) : "",
        !didRun && outputPathDuration ? number(*outputPathDuration) : "",

        neuralCudaBranchDuration ? number(*neuralCudaBranchDuration) : "",
        cudaHdrPreprocessDuration ? number(*cudaHdrPreprocessDuration) : "",
        neuralInvokeDuration ? number(*neuralInvokeDuration) : "",
        "cuda_event_default_stream",

        number(graphicsTicks[0]),
        number(graphicsTicks[1]),
        number(graphicsUs),
        "d3d12_aux_direct_queue",
        number(mGraphicsFrequency),

        mDeadlineBudgetUs ? number(*mDeadlineBudgetUs) : "",
        missIndicator,
        outputReady ? "true" : "false",
        number(harvestDelay),
        "complete",
        "true",
        "",
        "",

        number(drawCount),
        number(static_cast<uint64_t>(mWorkloadWidth)),
        number(static_cast<uint64_t>(mWorkloadHeight)),
        csvQuote(cudaStatus),
        csvQuote(validationStatus),
        didRun ? "true" : "false"
    };

    if (mSchemaVersion >= 4) {
        fields.push_back(slot.reuseSourceFrameIndex ? number(*slot.reuseSourceFrameIndex) : std::string());
    }
    writeRow(fields);
}

void Session::writeDropped(
    uint64_t frameIndex, uint64_t measuredFrameIndex, uint32_t segment, uint32_t loadScale, const std::string& status
) {
    const uint64_t drawCount = static_cast<uint64_t>(loadScale) * mDrawsPerScale;

    // Retain frame identity and workload metadata even when timing is unavailable.
    std::vector<std::string> fields = {
        number(static_cast<uint64_t>(mSchemaVersion)),
        csvQuote(mRunId),
        csvQuote(mConfigHash),
        number(frameIndex),
        number(measuredFrameIndex),
        csvQuote(mRunName),
        number(static_cast<uint64_t>(segment)),
        "true",
        number(static_cast<uint64_t>(loadScale)),

        csvQuote(actionName(mCurrentRequestedAction)),
        "",
        csvQuote(status),
        "",
        "",

        "",
        "",
        "",
        "",
        "",
        "d3d12_main_direct_queue",
        number(mMainFrequency),
        "",
        "",

        "",
        "",
        "",
        "",
        "",

        "",
        "",
        "",
        "cuda_event_default_stream",

        "",
        "",
        "",
        "d3d12_aux_direct_queue",
        number(mGraphicsFrequency),

        mDeadlineBudgetUs ? number(*mDeadlineBudgetUs) : "",
        "",
        "false",
        "0",
        csvQuote(status),
        "false",
        "",
        "",

        number(drawCount),
        number(static_cast<uint64_t>(mWorkloadWidth)),
        number(static_cast<uint64_t>(mWorkloadHeight)),
        csvQuote("not_recorded"),
        csvQuote("not_recorded"),
        ""
    };

    if (mSchemaVersion >= 4) {
        fields.push_back("");
    }
    writeRow(fields);
}

void Session::writeIncomplete(const FrameSlot& slot) {
    mCurrentRequestedAction = slot.requestedAction;
    writeDropped(slot.frameIndex, slot.measuredFrameIndex, slot.segment, slot.loadScale, "incomplete_no_block");
}

void Session::writeShadowDecision(
    const online_shadow::Result& result,
    Action actualAction,
    const std::string& actualReason,
    bool historyValid,
    uint32_t historyAge,
    bool reuseInputsValid,
    double featureBuildUs,
    double predictionUs
) {
    if (!mShadowCsv.is_open()) {
        return;
    }

    const auto recordStart = std::chrono::steady_clock::now();
    mShadowCsv << csvQuote(mRunId) << ',' << mCurrentFrameIndex << ',' << (mCurrentMeasured ? "true" : "false") << ',';

    if (mCurrentMeasured) {
        mShadowCsv << mCurrentMeasuredFrame;
    }

    // Decision-time CPU signals and application-owned queue progress.
    mShadowCsv
        << ','
        << mCurrentFrameBeginSteadyNs << ','
        << mCurrentDecisionSteadyNs << ','
        << mCurrentShadowEvalEndSteadyNs << ','
        << number(mCurrentCpuPreDecisionUs) << ','
        << number(mCurrentCpuPreDecisionAdjustedUs) << ','
        << number(mCurrentAuxContextPrepareUs) << ','
        << number(mCurrentAuxContextWaitUs) << ','
        << (mCurrentAuxContextFencePending ? "true" : "false") << ','
        << number(mCurrentAuxContextFenceAgeUs) << ','
        << (mCurrentMainFenceSubmitted >= mCurrentMainFenceCompleted ? mCurrentMainFenceSubmitted - mCurrentMainFenceCompleted : 0) << ','
        << (mCurrentGraphicsFenceSubmitted >= mCurrentGraphicsFenceCompleted ? mCurrentGraphicsFenceSubmitted - mCurrentGraphicsFenceCompleted : 0) << ','
        << result.visibleFrameObservationCount << ','
        << result.visibleRunObservationCount << ',';

    // Observation age and query lag are exported only when RUN history is available.
    if (result.visibleRunObservationCount == 0) {
        mShadowCsv << ',';
    } else {
        mShadowCsv << result.newestObservationAgeFrames << ',';
    }

    if (result.visibleRunObservationCount == 0) {
        mShadowCsv << ',';
    } else {
        mShadowCsv << result.newestObservationQueryLagFrames << ',';
    }

    if (result.budget.valid) {
        mShadowCsv << number(result.budget.expectedPreDecisionUs);
    }

    mShadowCsv << ',';
    if (result.budget.valid) {
        mShadowCsv << number(result.budget.reserveUs);
    }

    mShadowCsv << ',';
    if (result.budget.valid) {
        mShadowCsv << number(result.budget.availableUs);
    }

    mShadowCsv << ',';
    if (result.prediction.valid) {
        mShadowCsv << number(result.prediction.predictedRunP95Us);
    }

    mShadowCsv << ',';
    if (result.prediction.valid) {
        mShadowCsv << number(result.prediction.predictedRisk);
    }

    // Preserve the predictor recommendation separately from the actual action.
    mShadowCsv
        << ','
        << result.prediction.runObservationCount << ','
        << result.prediction.newestRunObservationAgeFrames << ','
        << (historyValid ? "true" : "false") << ','
        << historyAge << ','
        << (reuseInputsValid ? "true" : "false") << ','
        << mMaxReuseAge << ','
        << csvQuote(result.recommendation) << ','
        << csvQuote(result.reason) << ','
        << csvQuote(actionName(actualAction)) << ','
        << csvQuote(actualReason) << ','
        << number(mCurrentSignalRecordCpuUs) << ','
        << number(featureBuildUs) << ','
        << number(predictionUs) << ','
        << csvQuote(mShadowPredictor.name()) << '\n';

    mShadowLogRecordCpuSamplesUs.push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - recordStart).count()
    );
}

void Session::writeQueueAudit(const FrameSlot& slot) {
    if (!mQueueCompletionAuditEnabled || !mQueueAuditCsv.is_open()) {
        return;
    }

    const auto writeStart = std::chrono::steady_clock::now();
    mQueueAuditCsv << csvQuote(mRunId) << ',' << slot.frameIndex << ',' << slot.measuredFrameIndex << ','
                   << slot.mainFenceValue << ',' << slot.graphicsFenceValue << ',';

    // Completion timestamps represent the first CPU observation of a signaled fence.
    if (slot.mainCompletionObserved) {
        mQueueAuditCsv << slot.mainCompletionObservedFrame;
    }

    mQueueAuditCsv << ',';
    if (slot.mainCompletionObserved) {
        mQueueAuditCsv << slot.mainCompletionObservedSteadyNs;
    }

    mQueueAuditCsv << ',';
    if (slot.graphicsCompletionObserved) {
        mQueueAuditCsv << slot.graphicsCompletionObservedFrame;
    }

    mQueueAuditCsv << ',';
    if (slot.graphicsCompletionObserved) {
        mQueueAuditCsv << slot.graphicsCompletionObservedSteadyNs;
    }

    mQueueAuditCsv
        << ','
        << (slot.mainCompletionObserved && slot.graphicsPendingAtMainCompletion ? "true" : "false") << ',';

    // Report the absolute frame gap between completion observations.
    // This is a polling-based measure, not a difference between GPU timestamps.
    if (slot.mainCompletionObserved && slot.graphicsCompletionObserved) {
        const uint64_t first = std::min(slot.mainCompletionObservedFrame, slot.graphicsCompletionObservedFrame);
        const uint64_t second = std::max(slot.mainCompletionObservedFrame, slot.graphicsCompletionObservedFrame);
        mQueueAuditCsv << (second - first);
    }

    mQueueAuditCsv << ',' << (mNextFrameIndex >= slot.frameIndex ? mNextFrameIndex - slot.frameIndex : 0) << '\n';

    mQueueAuditWriteCpuSamplesUs.push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - writeStart).count()
    );
}

void Session::writeInstrumentationOverhead() const {
    if (!mDecisionSignalsEnabled && !mQueueCompletionAuditEnabled && !mShadowEnabled && !mProbeEnabled) {
        return;
    }

    const std::filesystem::path outputPath =
        std::filesystem::path(mCsvPath).replace_extension(".instrumentation_overhead.json");
    std::ofstream output(outputPath, std::ios::out | std::ios::trunc);
    if (!output.is_open()) {
        return;
    }

    json metadata = {
        {"record_type", "instrumentation_cpu_overhead"},
        {"run_id", mRunId},

        {
            "signal_sample_cpu_us_definition",
            "time to read nonblocking application fence values and construct scalar signal values; "
            "excludes sidecar stream insertion"
        },
        {
            "signal_sidecar_record_cpu_us_definition",
            "total time inside decision signal collection and buffered CSV formatting/insertion; "
            "excludes filesystem flush/close"
        },
        {
            "queue_audit_record_cpu_us_definition",
            "time to format and insert one completed-frame fence-observation audit row; "
            "excludes filesystem flush/close"
        },
        {
            "feature_collection_cpu_us_definition",
            "CPU time to collect current decision-time application signals and, "
            "when enabled, insert the signal CSV row"
        },
        {
            "shadow_feature_build_cpu_us_definition",
            "CPU time to copy causally visible observations and assemble the shadow feature snapshot"
        },
        {
            "shadow_prediction_cpu_us_definition",
            "CPU time spent estimating the budget, evaluating the rolling baseline, "
            "and applying history/T_max guards"
        },
        {
            "strategy_selection_cpu_us_definition",
            "CPU time in activeStrategyRequestsReuse after predictor evaluation, including strategy "
            "guards/threshold and causal history scan only for strategies that require RUN history; "
            "excludes q95 prediction, feature collection, logging and GPU work"
        },
        {
            "shadow_log_record_cpu_us_definition",
            "CPU time to format and insert one buffered shadow telemetry row; "
            "excludes filesystem flush/close"
        },

        {"signal_sample_cpu_us", summarizeCpuSamples(mSignalSampleCpuSamplesUs)},
        {"signal_sidecar_record_cpu_us", summarizeCpuSamples(mDecisionSignalRecordCpuSamplesUs)},
        {"queue_audit_record_cpu_us", summarizeCpuSamples(mQueueAuditWriteCpuSamplesUs)},

        {"feature_collection_cpu_us", summarizeCpuSamples(mFeatureCollectionCpuSamplesUs)},
        {"shadow_feature_build_cpu_us", summarizeCpuSamples(mShadowFeatureBuildCpuSamplesUs)},
        {"shadow_prediction_cpu_us", summarizeCpuSamples(mShadowPredictionCpuSamplesUs)},
        {"strategy_selection_cpu_us", summarizeCpuSamples(mStrategySelectionCpuSamplesUs)},
        {"shadow_log_record_cpu_us", summarizeCpuSamples(mShadowLogRecordCpuSamplesUs)},

        {"probe_submission_cpu_us", summarizeCpuSamples(mProbeSubmitCpuSamplesUs)},
        {"probe_event_query_cpu_us", summarizeCpuSamples(mProbeQueryCpuSamplesUs)},
        {"probe_dropped_submissions", mProbeDroppedSubmissions},

        {
            "notes",
            "CPU-side durations only. Does not include GPU fence completion latency "
            "or buffered file flush/close cost."
        }
    };

    output << metadata.dump(2) << '\n';
}

void Session::writeRow(const std::vector<std::string>& fields) {
    for (size_t i = 0; i < fields.size(); ++i) {
        if (i) {
            mCsv << ',';
        }
        mCsv << fields[i];
    }
    mCsv << '\n';
    mCsv.flush();
}

} // namespace Falcor::contention_pilot::detail
