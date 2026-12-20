#pragma once

#include "ContentionPilot.h"
#include "scheduling/OnlineShadow.h"

#include "Core/API/Buffer.h"
#include "Core/API/Device.h"
#include "Core/API/Fence.h"
#include "Core/API/Fbo.h"
#include "Core/API/GFXAPI.h"
#include "Core/API/QueryHeap.h"
#include "Core/API/RenderContext.h"
#include "Core/API/NativeHandleTraits.h"
#include "Core/API/Texture.h"
#include "Core/Pass/FullScreenPass.h"
#include "Utils/CudaUtils.h"
#include "Utils/Logger.h"

#include <d3d12.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace Falcor::contention_pilot::detail {

using json = nlohmann::json;

inline constexpr uint32_t kWorkloadWidthDefault = 1920;
inline constexpr uint32_t kWorkloadHeightDefault = 1080;
inline constexpr uint32_t kShaderIterationsDefault = 96;

/**
 * Per-frame measurement slot.
 *
 * Owns timestamp queries, readback buffers and CUDA events until the
 * corresponding GPU work has completed and its measurements are harvested.
 */
struct FrameSlot {
    bool occupied = false;
    bool mainSubmitted = false;
    bool graphicsSubmitted = false;

    bool neuralBranchStartRecorded = false;
    bool neuralBranchEndRecorded = false;
    bool neuralHdrStartRecorded = false;
    bool neuralHdrEndRecorded = false;
    bool neuralInvokeStartRecorded = false;
    bool neuralInvokeEndRecorded = false;

    // Requested action and the final decision after applying history guards.
    Action requestedAction = Action::Run;
    Action actualAction = Action::Run;
    bool historyValidBefore = false;
    uint32_t historyAgeBefore = 0;
    std::optional<uint64_t> reuseSourceFrameIndex;
    std::string decisionReason = "policy_always_run";

    uint64_t frameIndex = 0;
    uint64_t measuredFrameIndex = 0;
    uint64_t mainFenceValue = 0;
    uint64_t graphicsFenceValue = 0;

    // Completion is observed through CPU-side polling of queue fences.
    bool mainCompletionObserved = false;
    bool graphicsCompletionObserved = false;
    bool graphicsPendingAtMainCompletion = false;
    uint64_t mainCompletionObservedFrame = 0;
    uint64_t graphicsCompletionObservedFrame = 0;
    int64_t mainCompletionObservedSteadyNs = 0;
    int64_t graphicsCompletionObservedSteadyNs = 0;

    uint32_t segment = 0;
    uint32_t loadScale = 0;

    // Query indices belong to separate D3D12 queue clock domains.
    std::array<uint32_t, 7> mainQueries{};
    std::array<uint32_t, 2> graphicsQueries{};

    ref<Buffer> mainResolve;
    ref<Buffer> mainReadback;
    ref<Buffer> graphicsResolve;
    ref<Buffer> graphicsReadback;

    cudaEvent_t neuralBranchStart = nullptr;
    cudaEvent_t neuralBranchEnd = nullptr;
    cudaEvent_t neuralHdrStart = nullptr;
    cudaEvent_t neuralHdrEnd = nullptr;
    cudaEvent_t neuralInvokeStart = nullptr;
    cudaEvent_t neuralInvokeEnd = nullptr;
};

/**
 * Asynchronous GPU probe measurement.
 *
 * Tracks submission, completion visibility and CUDA event timing
 * independently of the main rendering workload.
 */
struct ProbeSlot {
    bool pending = false;
    bool visibleAtNextDecision = false;

    uint64_t submitFrame = 0;
    uint64_t submitMeasuredFrame = 0;
    int64_t submitSteadyNs = 0;
    double submitCpuUs = 0.0;

    cudaEvent_t start = nullptr;
    cudaEvent_t end = nullptr;
};

/**
 * Contention pilot session.
 *
 * Coordinates frame scheduling, auxiliary graphics workloads and GPU timing.
 * Online predictions use observations available at the decision boundary.
 */
class Session {
public:
    ~Session();

    void configure(
        ref<Device> pDevice,
        const std::string& configPath,
        const std::string& csvPath,
        const std::string& configHash,
        const std::string& runId
    );

    bool isActive() const;
    uint64_t currentFrameIndex() const;
    Action decideAction(
        RenderContext* pRenderContext,
        bool historyValid,
        uint32_t historyAge,
        const std::string& historyInvalidReason,
        bool reuseInputsValid,
        std::optional<uint64_t> historySourceFrameIndex,
        bool perTileFreshnessAuthoritative
    );

    void beginFrame(RenderContext* pRenderContext);
    void endFrame(RenderContext* pRenderContext);
    void releaseAuxiliaryQueue(RenderContext* pRenderContext);
    void submitGraphicsWorkload();

    void beginNeuralPreprocessing(RenderContext* pRenderContext);
    void endNeuralPreprocessing(RenderContext* pRenderContext);
    void beginOutputProduction(RenderContext* pRenderContext);
    void recordOutputReady(RenderContext* pRenderContext);

    void recordNeuralBranchStart();
    void recordNeuralBranchEnd();
    void recordNeuralHdrPreprocessStart();
    void recordNeuralHdrPreprocessEnd();
    void recordNeuralInvokeStart();
    void recordNeuralInvokeEnd();

private:
    struct GraphicsContextSlot {
        Slang::ComPtr<gfx::ITransientResourceHeap> heap;
        std::unique_ptr<RenderContext> context;

        // The heap cannot be recycled until this submission has completed.
        uint64_t fenceValue = 0;
        std::chrono::steady_clock::time_point signalSteady{};
    };

    void createQueuesAndResources();
    void createProbeResources();
    void prepareGraphicsContext(size_t index);

    Action requestedActionForCurrentFrame() const;
    bool activeStrategyRequestsReuse(
        const online_shadow::Snapshot& snapshot,
        const online_shadow::Result& result,
        std::string& reason
    );

    void selectWorkload(uint64_t measuredFrame, uint32_t& scale, uint32_t& segment) const;
    void recordDecisionSignals();

    online_shadow::Snapshot makeShadowSnapshot(bool historyValid, uint32_t historyAge, bool reuseInputsValid) const {
        online_shadow::Snapshot snapshot;

        snapshot.decisionFrameIndex = mCurrentFrameIndex;
        snapshot.decisionSteadyNs = mCurrentDecisionSteadyNs;
        snapshot.frameBeginSteadyNs = mCurrentFrameBeginSteadyNs;
        snapshot.cpuPreDecisionUs = mCurrentCpuPreDecisionAdjustedUs;

        snapshot.auxiliaryContextWaitUs = mCurrentAuxContextWaitUs;
        snapshot.auxiliaryContextFenceAgeUs = mCurrentAuxContextFenceAgeUs;
        snapshot.auxiliaryContextFencePending = mCurrentAuxContextFencePending;
        // Clamp outstanding signal counts to avoid unsigned underflow.
        snapshot.mainFenceOutstandingSignals = mCurrentMainFenceSubmitted >= mCurrentMainFenceCompleted
            ? mCurrentMainFenceSubmitted - mCurrentMainFenceCompleted
            : 0;
        snapshot.auxiliaryFenceOutstandingSignals = mCurrentGraphicsFenceSubmitted >= mCurrentGraphicsFenceCompleted
            ? mCurrentGraphicsFenceSubmitted - mCurrentGraphicsFenceCompleted
            : 0;

        snapshot.maxReuseAge = mMaxReuseAge;
        snapshot.reuseHistoryAge = historyAge;
        snapshot.reuseHistoryValid = historyValid;
        snapshot.reuseInputsValid = reuseInputsValid;
        // The predictor receives recorded observations; visibility is checked during evaluation.
        snapshot.observations = mShadowObservations;
        return snapshot;
    }

    void submitProbeSample();
    void pollProbeSamples(bool atShutdown = false);
    void pollCompletedSlots();

    void writeTimestamp(RenderContext* pContext, const ref<QueryHeap>& pHeap, uint32_t query);
    void resolveQueries(
        RenderContext* pContext,
        const ref<QueryHeap>& pHeap,
        const uint32_t* queries,
        size_t count,
        const ref<Buffer>& pResolve,
        const ref<Buffer>& pReadback
    );

    void openCsv();
    void writeRunMetadata();
    void writeInstrumentationOverhead() const;
    void writeCompleted(
        const FrameSlot& slot,
        std::optional<double> neuralCudaBranchDuration,
        std::optional<double> cudaHdrPreprocessDuration,
        std::optional<double> neuralInvokeDuration,
        const std::string& cudaStatus
    );
    void writeDropped(
        uint64_t frameIndex,
        uint64_t measuredFrameIndex,
        uint32_t segment,
        uint32_t loadScale,
        const std::string& status
    );

    void writeIncomplete(const FrameSlot& slot);
    void writeQueueAudit(const FrameSlot& slot);
    void writeShadowDecision(
        const online_shadow::Result& result,
        Action actualAction,
        const std::string& actualReason,
        bool historyValid,
        uint32_t historyAge,
        bool reuseInputsValid,
        double featureBuildUs,
        double predictionUs
    );

    void writeRow(const std::vector<std::string>& fields);

    static const char* actionName(Action action) {
        return action == Action::Run ? "RUN" : "REUSE";
    }

    RenderContext* currentGraphicsContext() {
        return mGraphicsContexts.empty()
            ? nullptr
            : mGraphicsContexts[mCurrentGraphicsContextIndex].context.get();
    }

    FrameSlot* currentSlot() {
        return mCurrentSlot < 0 ? nullptr : &mSlots[static_cast<size_t>(mCurrentSlot)];
    }

    static json summarizeCpuSamples(const std::vector<double>& samples) {
        // Missing measurements are represented by null rather than zero latency.
        if (samples.empty()) {
            return {
                {"count", 0},
                {"p50_us", nullptr},
                {"p95_us", nullptr},
                {"p99_us", nullptr}
            };
        }

        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());

        // Linear interpolation between adjacent order statistics.
        auto quantile = [&sorted](double q) {
            const double position = q * static_cast<double>(sorted.size() - 1);
            const size_t lower = static_cast<size_t>(position);
            const size_t upper = std::min(lower + 1, sorted.size() - 1);
            const double weight = position - static_cast<double>(lower);
            return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
        };

        return {
            {"count", samples.size()},
            {"p50_us", quantile(0.50)},
            {"p95_us", quantile(0.95)},
            {"p99_us", quantile(0.99)}
        };
    }

    // Session configuration and output paths

    ref<Device> mDevice;

    std::string mConfigPath;
    std::string mCsvPath;
    std::string mActionLogPath;
    std::string mSignalsCsvPath;
    std::string mQueueAuditCsvPath;
    std::string mShadowCsvPath;
    std::string mProbeCsvPath;

    std::string mConfigHash;
    std::string mRunId;
    std::string mRunName;
    uint32_t mSchemaVersion = 3;
    json mConfig;

    // Measurement output streams

    std::ofstream mCsv;
    std::ofstream mActionLog;
    std::ofstream mSignalsCsv;
    std::ofstream mQueueAuditCsv;
    std::ofstream mShadowCsv;
    std::ofstream mProbeCsv;

    // Measurement slots and frame counters

    std::vector<FrameSlot> mSlots;
    std::vector<ProbeSlot> mProbeSlots;
    size_t mRingSize = 0;

    uint64_t mWarmupFrames = 0;
    uint64_t mMeasuredFrames = 0;
    uint64_t mFrameLimit = 0;
    uint64_t mNextFrameIndex = 0;
    uint64_t mCurrentFrameIndex = 0;
    uint64_t mCurrentMeasuredFrame = 0;

    // CPU observation timestamps

    std::chrono::steady_clock::time_point mFrameBeginSteady{};
    int64_t mCurrentFrameBeginSteadyNs = 0;
    int64_t mCurrentDecisionSteadyNs = 0;
    int64_t mCurrentShadowEvalEndSteadyNs = 0;

    // D3D12 queue timestamp frequencies

    uint64_t mMainFrequency = 0;
    uint64_t mGraphicsFrequency = 0;

    // Synthetic graphics workload configuration

    uint32_t mWorkloadWidth = kWorkloadWidthDefault;
    uint32_t mWorkloadHeight = kWorkloadHeightDefault;
    uint32_t mShaderIterations = kShaderIterationsDefault;
    uint32_t mDrawsPerScale = 1;

    uint32_t mCurrentScale = 0;
    uint32_t mCurrentSegment = 0;
    uint64_t mCurrentGraphicsFenceValue = 0;
    uint64_t mCurrentMainToAuxFenceValue = 0;
    int mCurrentSlot = -1;

    // Session and instrumentation state

    bool mConfigured = false;
    bool mCurrentActive = false;
    bool mCurrentMeasured = false;
    bool mDecisionSignalsEnabled = false;
    bool mQueueCompletionAuditEnabled = false;
    bool mShadowEnabled = false;
    bool mProbeEnabled = false;

    // Decision-time CPU features and auxiliary context state

    bool mCurrentAuxContextFencePending = false;
    double mCurrentAuxContextPrepareUs = 0.0;
    double mCurrentAuxContextWaitUs = 0.0;
    double mCurrentAuxContextFenceAgeUs = 0.0;
    double mCurrentScheduleSelectUs = 0.0;
    double mCurrentCpuPreDecisionUs = 0.0;
    double mCurrentCpuPreDecisionAdjustedUs = 0.0;
    double mCurrentSignalSampleCpuUs = 0.0;
    double mCurrentSignalRecordCpuUs = 0.0;

    // Fence progress describes application-owned work, not total GPU utilization.

    uint64_t mCurrentMainFenceSubmitted = 0;
    uint64_t mCurrentMainFenceCompleted = 0;
    uint64_t mCurrentGraphicsFenceSubmitted = 0;
    uint64_t mCurrentGraphicsFenceCompleted = 0;

    // Instrumentation overhead samples in microseconds

    std::vector<double> mSignalSampleCpuSamplesUs;
    std::vector<double> mDecisionSignalRecordCpuSamplesUs;
    std::vector<double> mQueueAuditWriteCpuSamplesUs;
    std::vector<double> mFeatureCollectionCpuSamplesUs;
    std::vector<double> mShadowFeatureBuildCpuSamplesUs;
    std::vector<double> mShadowPredictionCpuSamplesUs;
    std::vector<double> mStrategySelectionCpuSamplesUs;
    std::vector<double> mShadowLogRecordCpuSamplesUs;
    std::vector<double> mProbeSubmitCpuSamplesUs;
    std::vector<double> mProbeQueryCpuSamplesUs;

    // Online predictor and harvested observations

    std::vector<online_shadow::Observation> mShadowObservations;
    online_shadow::ConfigurablePredictor mShadowPredictor;

    // Auxiliary graphics queue and rotating contexts

    Slang::ComPtr<gfx::ICommandQueue> mGraphicsQueue;
    std::vector<GraphicsContextSlot> mGraphicsContexts;
    size_t mCurrentGraphicsContextIndex = 0;

    // Scheduler configuration and persistent strategy state

    json mScheduler;
    std::string mDecisionPolicy = "always_run";
    std::string mOnlineSchedulerMode = "shadow";
    std::string mOnlineSchedulerStrategy = "baseline";

    bool mStrategyHasSeenRun = false;
    uint64_t mStrategyLastRunSourceFrame = 0;
    bool mContentionRegimeElevated = false;
    uint32_t mHysteresisSafeRunCount = 0;

    uint32_t mFixedRunInterval = 3;
    uint32_t mMaxReuseAge = 1;
    std::optional<double> mDeadlineBudgetUs;
    Action mCurrentRequestedAction = Action::Run;

    // Queue synchronization and timestamp query heaps

    ref<Fence> mMainFence;
    ref<Fence> mMainToAuxFence;
    ref<Fence> mGraphicsFence;

    ref<QueryHeap> mMainQueries;
    ref<QueryHeap> mGraphicsQueries;

    // Asynchronous CUDA probe resources

    cudaStream_t mProbeStream = nullptr;
    void* mProbeBuffer = nullptr;
    size_t mProbeBufferBytes = size_t(64) * 1024 * 1024;

    uint64_t mProbeSubmissionCount = 0;
    uint64_t mProbeDroppedSubmissions = 0;

    // Independent offscreen graphics workload

    ref<Fbo> mWorkloadFbo;
    ref<FullScreenPass> mWorkloadPass;
};

// CSV formatting utilities

inline std::string csvQuote(const std::string& value) {
    std::string result = "\"";
    // Escape embedded quotation marks by doubling them.
    for (char c : value) {
        if (c == '\"') {
            result += "\"\"";
        } else {
            result += c;
        }
    }

    result += "\"";
    return result;
}

inline std::string number(uint64_t value) {
    return std::to_string(value);
}

inline std::string number(double value) {
    std::ostringstream stream;
    stream << std::fixed << std::setprecision(6) << value;
    return stream.str();
}

} // namespace Falcor::contention_pilot::detail
