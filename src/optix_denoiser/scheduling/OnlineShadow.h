#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace Falcor::contention_pilot::online_shadow {

constexpr std::size_t kHistorySize = 8;
constexpr double kDeadlineUs = 16667.0;
constexpr double kRiskThreshold = 0.10;
constexpr double kReserveFloorUs = 1000.0;
constexpr double kSafetyMarginUs = 1000.0;

struct Observation {
    uint64_t sourceFrameIndex = 0;
    uint64_t availableFrameIndex = 0;
    uint64_t queryLagFrames = 0;
    double preDecisionGpuUs = std::numeric_limits<double>::quiet_NaN();
    double runCostUs = std::numeric_limits<double>::quiet_NaN();
    double postReadyTailUs = std::numeric_limits<double>::quiet_NaN();
    bool runCostValid = false;
    bool valid = false;
};

struct Snapshot {
    uint64_t decisionFrameIndex = 0;
    int64_t frameBeginSteadyNs = 0;
    int64_t decisionSteadyNs = 0;
    double cpuPreDecisionUs = std::numeric_limits<double>::quiet_NaN();
    double auxiliaryContextWaitUs = std::numeric_limits<double>::quiet_NaN();
    bool auxiliaryContextFencePending = false;
    double auxiliaryContextFenceAgeUs = std::numeric_limits<double>::quiet_NaN();
    uint64_t mainFenceOutstandingSignals = 0;
    uint64_t auxiliaryFenceOutstandingSignals = 0;
    bool reuseHistoryValid = false;
    uint32_t reuseHistoryAge = 0;
    bool reuseInputsValid = false;
    uint32_t maxReuseAge = 3;
    std::vector<Observation> observations;
};

struct Budget {
    bool valid = false;
    double expectedPreDecisionUs = std::numeric_limits<double>::quiet_NaN();
    double reserveUs = std::numeric_limits<double>::quiet_NaN();
    double availableUs = std::numeric_limits<double>::quiet_NaN();
    std::size_t visibleFrameCount = 0;
};

struct Prediction {
    bool valid = false;
    double predictedRunP95Us = std::numeric_limits<double>::quiet_NaN();
    double predictedRisk = std::numeric_limits<double>::quiet_NaN();
    std::size_t runObservationCount = 0;
    uint64_t newestRunObservationAgeFrames = 0;
    std::string error;
};

struct Result {
    Budget budget;
    Prediction prediction;
    std::string recommendation = "RUN";
    std::string reason = "uninitialized";
    std::size_t visibleFrameObservationCount = 0;
    std::size_t visibleRunObservationCount = 0;
    uint64_t newestObservationAgeFrames = 0;
    uint64_t newestObservationQueryLagFrames = 0;
};

// Invalid predictions fall back to RUN. The native action path rechecks the history guards.
bool activeRequestsReuse(const Result& result);

class Predictor {
    public:
    virtual ~Predictor() = default;
    virtual Prediction predict(const std::vector<double>& runCostsUs, double budgetUs) const = 0;
    virtual const char* name() const = 0;
};

class EwmaCostPredictor final : public Predictor {
    public:
    Prediction predict(const std::vector<double>& runCostsUs, double budgetUs) const override;
    const char* name() const override;
};

class RollingEmpiricalRiskPredictor final : public Predictor {
    public:
    Prediction predict(const std::vector<double>& runCostsUs, double budgetUs) const override;
    const char* name() const override;
};

class UnconditionalRollingQ95Predictor final : public Predictor {
    public:
    Prediction predict(const std::vector<double>& runCostsUs, double budgetUs) const override;
    const char* name() const override;
};

class ConfigurablePredictor final : public Predictor {
    public:
    bool setKind(const std::string& kind);
    Prediction predict(const std::vector<double>& runCostsUs, double budgetUs) const override;
    const char* name() const override;

    private:
    int mKind = 0;
    RollingEmpiricalRiskPredictor mRisk;
    EwmaCostPredictor mEwma;
    UnconditionalRollingQ95Predictor mUnconditional;
};

bool isVisible(const Observation& observation, uint64_t decisionFrameIndex);
std::vector<const Observation*> visibleObservations(const Snapshot& snapshot);
Budget estimateBudget(const std::vector<const Observation*>& visible);
Result evaluate(const Snapshot& snapshot, const Predictor& predictor) noexcept;
}
