#include "OnlineShadow.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>

namespace Falcor::contention_pilot::online_shadow {

namespace {

double linearQ95(const std::vector<double>& sorted);

} // namespace

Result evaluate(const Snapshot& snapshot, const Predictor& predictor) noexcept {
    Result result;

    try {
        const auto visible = visibleObservations(snapshot);
        result.visibleFrameObservationCount = visible.size();
        result.budget = estimateBudget(visible);
        if (!visible.empty()) {
            const Observation& newest = *visible.back();
            result.newestObservationAgeFrames = snapshot.decisionFrameIndex - newest.sourceFrameIndex;
            result.newestObservationQueryLagFrames = newest.queryLagFrames;
        }

        // Keep RUN observations separate from REUSE costs to avoid biasing the predictor.
        std::vector<const Observation*> runs;
        for (const Observation* observation : visible) {
            if (observation->runCostValid && std::isfinite(observation->runCostUs) && observation->runCostUs >= 0.0) {
                runs.push_back(observation);
            }
        }

        if (runs.size() > kHistorySize) {
            runs.erase(runs.begin(), runs.end() - kHistorySize);
        }

        result.visibleRunObservationCount = runs.size();
        if (!runs.empty()) {
            const Observation& newestRun = *runs.back();
            result.prediction.newestRunObservationAgeFrames = snapshot.decisionFrameIndex - newestRun.sourceFrameIndex;
        }

        // Missing or stale measurements force a RUN before the predictor is consulted.
        if (!result.budget.valid) {
            result.reason = "forced_run_budget_history_unavailable";
            return result;
        }
        if (runs.size() < kHistorySize) {
            result.reason = "forced_run_run_history_insufficient";
            return result;
        }
        if (snapshot.decisionFrameIndex - runs.back()->sourceFrameIndex > kHistorySize) {
            result.reason = "forced_run_run_history_stale";
            return result;
        }

        std::vector<double> costs;
        costs.reserve(runs.size());
        for (const Observation* observation : runs) {
            costs.push_back(observation->runCostUs);
        }
        result.prediction = predictor.predict(costs, result.budget.availableUs);

        if (
            !result.prediction.valid ||
            !std::isfinite(result.prediction.predictedRisk) ||
            result.prediction.predictedRisk < 0.0 ||
            result.prediction.predictedRisk > 1.0 ||
            !std::isfinite(result.prediction.predictedRunP95Us) ||
            result.prediction.predictedRunP95Us < 0.0
        ) {
            result.recommendation = "RUN";
            result.reason = result.prediction.error.empty() ? "forced_run_predictor_invalid_output" : "forced_run_predictor_failure";
            return result;
        }

        if (result.prediction.predictedRisk > kRiskThreshold) {
            result.recommendation = "REUSE";
            result.reason = "predicted_budget_risk_above_rho";
        } else {
            result.recommendation = "RUN";
            result.reason = "predicted_budget_risk_at_or_below_rho";
        }

        // A predictor may request REUSE, but only the history guards can permit it.
        if (!snapshot.reuseHistoryValid) {
            result.recommendation = "RUN";
            result.reason = "forced_run_history_invalid";
        } else if (snapshot.reuseHistoryAge >= snapshot.maxReuseAge) {
            result.recommendation = "RUN";
            result.reason = "forced_run_tmax";
        } else if (!snapshot.reuseInputsValid) {
            result.recommendation = "RUN";
            result.reason = "forced_run_reuse_inputs_unavailable";
        }
    } catch (const std::exception& exception) {
        result.recommendation = "RUN";
        result.reason = std::string("forced_run_predictor_exception:") + exception.what();
        result.prediction.valid = false;
        result.prediction.error = result.reason;
    } catch (...) {
        result.recommendation = "RUN";
        result.reason = "forced_run_predictor_exception:unknown";
        result.prediction.valid = false;
        result.prediction.error = result.reason;
    }

    return result;
}

bool activeRequestsReuse(const Result& result) {
    return result.prediction.valid && result.recommendation == "REUSE";
}

Prediction RollingEmpiricalRiskPredictor::predict(const std::vector<double>& runCostsUs, double budgetUs) const {
    Prediction result;
    if (runCostsUs.size() < kHistorySize || !std::isfinite(budgetUs)) {
        result.error = "insufficient_run_history";
        return result;
    }

    for (double value : runCostsUs) {
        if (!std::isfinite(value) || value < 0.0) {
            result.error = "invalid_run_observation";
            return result;
        }
    }

    std::vector<double> sorted = runCostsUs;
    std::sort(sorted.begin(), sorted.end());
    result.predictedRunP95Us = linearQ95(sorted);

    // Compare every sample with the current budget, even if its original frame
    // had more headroom. With eight samples, one miss gives 12.5% risk and
    // already exceeds the 10% threshold for requesting REUSE.
    const std::size_t misses = static_cast<std::size_t>(
        std::count_if(runCostsUs.begin(), runCostsUs.end(), [budgetUs](double value) { return value > budgetUs; })
    );

    result.predictedRisk = static_cast<double>(misses) / static_cast<double>(runCostsUs.size());
    result.runObservationCount = runCostsUs.size();
    result.valid = std::isfinite(result.predictedRunP95Us) && std::isfinite(result.predictedRisk) &&
                   result.predictedRisk >= 0.0 && result.predictedRisk <= 1.0;
    if (!result.valid) {
        result.error = "nonfinite_prediction";
    }
    return result;
}

const char* RollingEmpiricalRiskPredictor::name() const {
    return "rolling_empirical_q95_risk_v1";
}

Prediction EwmaCostPredictor::predict(const std::vector<double>& runCostsUs, double budgetUs) const {
    Prediction result;
    if (runCostsUs.size() < kHistorySize || !std::isfinite(budgetUs)) {
        result.error = "insufficient_run_history";
        return result;
    }

    double estimate = runCostsUs.front();
    for (std::size_t i = 1; i < runCostsUs.size(); ++i) {
        if (!std::isfinite(runCostsUs[i]) || runCostsUs[i] < 0.0) {
            result.error = "invalid_run_observation";
            return result;
        }
        estimate = 0.25 * runCostsUs[i] + 0.75 * estimate;
    }

    // The EWMA baseline reports a point estimate rather than an empirical quantile.
    result.predictedRunP95Us = estimate;
    result.runObservationCount = runCostsUs.size();
    result.predictedRisk = estimate > budgetUs ? 1.0 : 0.0;
    result.valid = std::isfinite(estimate) && estimate >= 0.0;
    if (!result.valid) {
        result.error = "nonfinite_prediction";
    }
    return result;
}

const char* EwmaCostPredictor::name() const {
    return "ewma_alpha_0_25_v1";
}

Prediction UnconditionalRollingQ95Predictor::predict(const std::vector<double>& runCostsUs, double budgetUs) const {
    Prediction result;
    if (runCostsUs.size() < kHistorySize || !std::isfinite(budgetUs)) {
        result.error = "insufficient_run_history";
        return result;
    }

    for (double value : runCostsUs) {
        if (!std::isfinite(value) || value < 0.0) {
            result.error = "invalid_run_observation";
            return result;
        }
    }

    std::vector<double> sorted = runCostsUs;
    std::sort(sorted.begin(), sorted.end());
    result.predictedRunP95Us = linearQ95(sorted);

    // Unlike the empirical-risk predictor, this baseline returns a binary risk.
    result.predictedRisk = result.predictedRunP95Us > budgetUs ? 1.0 : 0.0;
    result.runObservationCount = runCostsUs.size();
    result.valid = std::isfinite(result.predictedRunP95Us) && result.predictedRunP95Us >= 0.0;
    if (!result.valid) {
        result.error = "nonfinite_prediction";
    }
    return result;
}

const char* UnconditionalRollingQ95Predictor::name() const {
    return "unconditional_rolling_q95_v1";
}

bool ConfigurablePredictor::setKind(const std::string& kind) {
    if (kind == "rolling_risk") {
        mKind = 0;
    } else if (kind == "ewma") {
        mKind = 1;
    } else if (kind == "unconditional_q95") {
        mKind = 2;
    } else {
        return false;
    }
    return true;
}

Prediction ConfigurablePredictor::predict(const std::vector<double>& runCostsUs, double budgetUs) const {
    if (mKind == 1) {
        return mEwma.predict(runCostsUs, budgetUs);
    }
    if (mKind == 2) {
        return mUnconditional.predict(runCostsUs, budgetUs);
    }
    return mRisk.predict(runCostsUs, budgetUs);
}

const char* ConfigurablePredictor::name() const {
    if (mKind == 1) {
        return mEwma.name();
    }
    if (mKind == 2) {
        return mUnconditional.name();
    }
    return mRisk.name();
}

Budget estimateBudget(const std::vector<const Observation*>& visible) {
    Budget budget;
    if (visible.size() < kHistorySize) {
        return budget;
    }

    // Use the same recent frame window for both the mean pre-decision cost and tail reserve.
    const std::size_t begin = visible.size() - kHistorySize;
    std::vector<double> preDecision;
    std::vector<double> tails;

    preDecision.reserve(kHistorySize);
    tails.reserve(kHistorySize);

    for (std::size_t i = begin; i < visible.size(); ++i) {
        const Observation& observation = *visible[i];
        if (!std::isfinite(observation.preDecisionGpuUs) || !std::isfinite(observation.postReadyTailUs) ||
            observation.preDecisionGpuUs < 0.0 || observation.postReadyTailUs < 0.0) {
            return budget;
        }

        preDecision.push_back(observation.preDecisionGpuUs);
        tails.push_back(observation.postReadyTailUs);
    }

    const double meanPre = std::accumulate(preDecision.begin(), preDecision.end(), 0.0) / static_cast<double>(preDecision.size());

    std::sort(tails.begin(), tails.end());
    const double p95Tail = linearQ95(tails);
    budget.expectedPreDecisionUs = meanPre;

    // Reserve at least the configured floor, even when the observed tail is small.
    budget.reserveUs = std::max(kReserveFloorUs, p95Tail);
    // The remaining budget excludes GPU work queued before the decision, the reserved
    // post-ready tail, and the fixed safety margin.
    budget.availableUs = kDeadlineUs - budget.expectedPreDecisionUs - budget.reserveUs - kSafetyMarginUs;
    budget.visibleFrameCount = kHistorySize;
    budget.valid = std::isfinite(budget.availableUs);
    return budget;
}

std::vector<const Observation*> visibleObservations(const Snapshot& snapshot) {
    std::vector<const Observation*> visible;
    for (const auto& observation : snapshot.observations) {
        if (isVisible(observation, snapshot.decisionFrameIndex)) {
            visible.push_back(&observation);
        }
    }

    // History windows are defined by source frame order, not query completion order.
    std::sort(visible.begin(), visible.end(), [](const Observation* left, const Observation* right) {
        return left->sourceFrameIndex < right->sourceFrameIndex;
    });
    return visible;
}

bool isVisible(const Observation& observation, uint64_t decisionFrameIndex) {
    // Both the recorded availability and the query delay must allow this sample.
    // Otherwise an earlier decision could use information from a later frame.
    if (!observation.valid || observation.availableFrameIndex > decisionFrameIndex || observation.sourceFrameIndex > decisionFrameIndex) {
        return false;
    }

    // Check the lag before adding it to the source frame index to avoid overflow.
    if (observation.queryLagFrames > decisionFrameIndex - observation.sourceFrameIndex) {
        return false;
    }
    return observation.sourceFrameIndex + observation.queryLagFrames <= decisionFrameIndex;
}

namespace {

double linearQ95(const std::vector<double>& sorted) {
    const double position = 0.95 * static_cast<double>(sorted.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(position);
    const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
    const double weight = position - static_cast<double>(lower);

    return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
}

} // namespace

} // namespace Falcor::contention_pilot::online_shadow
