#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot::detail {

// Deferring a RUN consumes one frame of usable history. The anticipatory and
// short-horizon strategies can spend the current frame on a refresh to avoid
// a more expensive forced RUN later. The age-aware strategy instead accepts
// progressively higher costs as the remaining opportunities run out.
bool Session::activeStrategyRequestsReuse(
    const online_shadow::Snapshot& snapshot, const online_shadow::Result& result, std::string& reason
) {
    reason = result.reason;
    if (!result.prediction.valid || !result.budget.valid) {
        return false;
    }

    // Only strategies that depend on recent RUN costs need the observation history.
    std::vector<const online_shadow::Observation*> runs;
    const bool needsRunHistory =
        mOnlineSchedulerStrategy == "hysteresis" ||
        mOnlineSchedulerStrategy == "anticipatory" ||
        mOnlineSchedulerStrategy == "short_horizon";

    if (needsRunHistory) {
        const auto visible = online_shadow::visibleObservations(snapshot);
        for (const auto* observation : visible) {
            if (observation->runCostValid && std::isfinite(observation->runCostUs) && observation->runCostUs >= 0.0) {
                runs.push_back(observation);
            }
        }
    }

    // Update the regime even when history forces a RUN. Those mandatory
    // refreshes provide the cost samples needed to leave the elevated state
    // while the strategy would otherwise keep choosing REUSE.
    if (mOnlineSchedulerStrategy == "hysteresis") {
        for (const auto* observation : runs) {
            // Process each harvested RUN observation only once.
            if (mStrategyHasSeenRun && observation->sourceFrameIndex <= mStrategyLastRunSourceFrame) {
                continue;
            }

            mStrategyHasSeenRun = true;
            mStrategyLastRunSourceFrame = observation->sourceFrameIndex;
            // Enter the elevated regime after a budget overrun. Require two
            // consecutive RUN costs below 90% of the budget before leaving it.
            if (observation->runCostUs > result.budget.availableUs) {
                mContentionRegimeElevated = true;
                mHysteresisSafeRunCount = 0;
            } else if (mContentionRegimeElevated && observation->runCostUs < 0.90 * result.budget.availableUs) {
                if (++mHysteresisSafeRunCount >= 2) {
                    mContentionRegimeElevated = false;
                    mHysteresisSafeRunCount = 0;
                }
            } else if (mContentionRegimeElevated) {
                mHysteresisSafeRunCount = 0;
            }
        }
    }

    // Strategy-specific rules cannot override history validity or freshness limits.
    if (!snapshot.reuseHistoryValid || snapshot.reuseHistoryAge >= snapshot.maxReuseAge || !snapshot.reuseInputsValid) {
        return false;
    }

    const bool baselineReuse = online_shadow::activeRequestsReuse(result);

    bool reuse = baselineReuse;
    const double budget = result.budget.availableUs;
    const double q95 = result.prediction.predictedRunP95Us;
    if (mOnlineSchedulerStrategy == "anticipatory") {
        // Refresh one frame before the age limit if the latest RUN cost
        // has fallen by more than 10% and is at most 95% of the budget.
        if (baselineReuse && snapshot.reuseHistoryAge + 1 >= snapshot.maxReuseAge && runs.size() >= 2) {
            const double previous = runs[runs.size() - 2]->runCostUs;
            const double latest = runs.back()->runCostUs;

            if (latest < 0.90 * previous && latest <= 0.95 * budget) {
                reuse = false;
                reason = "strategy_anticipatory_refresh_before_forced_run";
                return reuse;
            }
        }

        reason = reuse ? "strategy_anticipatory_q95_reuse" : "strategy_anticipatory_q95_run";
    } else if (mOnlineSchedulerStrategy == "age_aware") {
        // Increase the RUN cost threshold from 95% to 105% of the budget
        // as history approaches its maximum permitted age.
        const double ageFraction =
            snapshot.maxReuseAge <= 1
                ? 1.0
                : std::min(
                      1.0, static_cast<double>(snapshot.reuseHistoryAge) / static_cast<double>(snapshot.maxReuseAge - 1)
                  );

        const double ageThreshold = budget * (0.95 + 0.10 * ageFraction);
        reuse = q95 > ageThreshold;
        reason = reuse ? "strategy_age_aware_reuse" : "strategy_age_aware_run";
    } else if (mOnlineSchedulerStrategy == "hysteresis") {
        // Prefer REUSE while the elevated contention regime persists.
        reuse = mContentionRegimeElevated || baselineReuse;
        reason = mContentionRegimeElevated ? "strategy_hysteresis_elevated_reuse"
                                           : (reuse ? "strategy_hysteresis_q95_reuse" : "strategy_hysteresis_low_run");
    } else if (mOnlineSchedulerStrategy == "short_horizon") {
        // Extrapolate the cost of the next forced RUN from the two latest
        // query-visible RUN measurements. Refresh early if the forecast
        // exceeds the current q95 estimate by more than 5% of the budget.
        if (baselineReuse && runs.size() >= 2) {
            const auto* previous = runs[runs.size() - 2];
            const auto* latest = runs.back();

            const uint64_t frameGap = latest->sourceFrameIndex - previous->sourceFrameIndex;
            const uint32_t remaining = std::max<uint32_t>(1, snapshot.maxReuseAge - snapshot.reuseHistoryAge);
            if (frameGap > 0) {
                const double slopePerFrame = (latest->runCostUs - previous->runCostUs) / static_cast<double>(frameGap);
                const double deferredRunEstimate = latest->runCostUs + slopePerFrame * static_cast<double>(remaining);
                if (deferredRunEstimate > q95 + 0.05 * budget) {
                    reuse = false;
                    reason = "strategy_short_horizon_run_before_forecast_rise";
                    return reuse;
                }
            }
        }

        reason = reuse
          ? "strategy_short_horizon_q95_reuse"
          : "strategy_short_horizon_q95_run";
    }
    return reuse;
}

Action Session::requestedActionForCurrentFrame() const {
    if (!mCurrentActive || mDecisionPolicy == "always_run") {
        return Action::Run;
    }

    // Measured frames restart the deterministic policy sequence after warmup.
    const uint64_t policyFrame = mCurrentMeasured ? mCurrentMeasuredFrame : mCurrentFrameIndex;
    if (mDecisionPolicy == "forced_reuse_after_history_initialization") {
        return Action::Reuse;
    }
    if (mDecisionPolicy == "alternating_run_reuse") {
        return (policyFrame % 2 == 0) ? Action::Run : Action::Reuse;
    }
    if (mDecisionPolicy == "fixed_interval_run") {
        return (policyFrame % mFixedRunInterval == 0) ? Action::Run : Action::Reuse;
    }
    return Action::Run;
}

void Session::recordDecisionSignals() {
    if ((!mDecisionSignalsEnabled && !mShadowEnabled) || !mCurrentActive) {
        return;
    }

    // Sample application-owned queue progress without waiting for GPU completion.
    const auto sampleStart = std::chrono::steady_clock::now();
    const uint64_t mainSubmitted = mMainFence ? mMainFence->getSignaledValue() : 0;
    const uint64_t mainCompleted = mMainFence ? mMainFence->getCurrentValue() : 0;
    const uint64_t graphicsSubmitted = mGraphicsFence ? mGraphicsFence->getSignaledValue() : 0;
    const uint64_t graphicsCompleted = mGraphicsFence ? mGraphicsFence->getCurrentValue() : 0;

    const auto sampleEnd = std::chrono::steady_clock::now();
    const auto monotonicNs = std::chrono::duration_cast<std::chrono::nanoseconds>(sampleEnd.time_since_epoch()).count();

    const auto frameBeginNs = std::chrono::duration_cast<std::chrono::nanoseconds>(mFrameBeginSteady.time_since_epoch()).count();
    const double predecisionUs = std::chrono::duration<double, std::micro>(sampleEnd - mFrameBeginSteady).count();
    const double sampleUs = std::chrono::duration<double, std::micro>(sampleEnd - sampleStart).count();

    mCurrentDecisionSteadyNs = monotonicNs;
    mCurrentCpuPreDecisionUs = predecisionUs;
    mCurrentFrameBeginSteadyNs = frameBeginNs;

    // Exclude synthetic schedule selection and signal sampling from the adjusted CPU feature.
    mCurrentCpuPreDecisionAdjustedUs = std::max(0.0, predecisionUs - mCurrentScheduleSelectUs - sampleUs);
    mCurrentSignalSampleCpuUs = sampleUs;
    mCurrentMainFenceSubmitted = mainSubmitted;
    mCurrentMainFenceCompleted = mainCompleted;
    mCurrentGraphicsFenceSubmitted = graphicsSubmitted;
    mCurrentGraphicsFenceCompleted = graphicsCompleted;

    mSignalSampleCpuSamplesUs.push_back(sampleUs);
    // Online prediction can consume the sampled signals without a CSV sidecar.
    if (!mSignalsCsv.is_open()) {
        return;
    }

    mSignalsCsv << csvQuote(mRunId) << ',' << mCurrentFrameIndex << ',' << (mCurrentMeasured ? "true" : "false") << ',';

    if (mCurrentMeasured) {
        mSignalsCsv << mCurrentMeasuredFrame;
    }

    mSignalsCsv
        << ','
        << frameBeginNs << ','
        << monotonicNs << ','
        << number(predecisionUs) << ','
        << number(mCurrentCpuPreDecisionAdjustedUs) << ','
        << number(mCurrentAuxContextPrepareUs) << ','
        << number(mCurrentAuxContextWaitUs) << ','
        << (mCurrentAuxContextFencePending ? "true" : "false") << ','
        << number(mCurrentAuxContextFenceAgeUs) << ','
        << number(mCurrentScheduleSelectUs) << ','
        << mainSubmitted << ','
        << mainCompleted << ','
        << (mainSubmitted >= mainCompleted ? mainSubmitted - mainCompleted : 0) << ','
        << graphicsSubmitted << ','
        << graphicsCompleted << ','
        << (graphicsSubmitted >= graphicsCompleted ? graphicsSubmitted - graphicsCompleted : 0) << ','
        << number(sampleUs) << '\n';
}

void Session::selectWorkload(uint64_t measuredFrame, uint32_t& scale, uint32_t& segment) const {
    const json& workload = mConfig.at("workload");
    const std::string schedule = workload.at("schedule").get<std::string>();
    if (schedule == "constant") {
        scale = workload.at("load_scale").get<uint32_t>();
        segment = 0;
        return;
    }

    const auto& segments = workload.at("segments");
    FALCOR_CHECK(!segments.empty(), "Frame-segment schedule must not be empty.");

    size_t active = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        if (segments[i].at("first_measured_frame").get<uint64_t>() > measuredFrame) {
            break;
        }
        active = i;
    }
    segment = static_cast<uint32_t>(active);
    scale = segments[active].at("load_scale").get<uint32_t>();
}

} // namespace Falcor::contention_pilot::detail
