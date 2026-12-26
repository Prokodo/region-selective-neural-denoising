#pragma once

#include "Falcor.h"

#include <optional>
#include <string>

namespace Falcor::contention_pilot {

// RUN denoises the full image. REUSE starts from history and may still invoke
// OptiX on selected regions. Only RUN timings feed the full-frame predictor.
enum class Action {
    Run,
    Reuse,
};

void configure(
    ref<Device> pDevice,
    const std::string& configPath,
    const std::string& csvPath,
    const std::string& configHash,
    const std::string& runId
);

bool isActive();
uint64_t currentFrameIndex();
// The render graph brackets the measured interval with beginFrame() and
// endFrame(). Inside it, decideAction() and recordOutputReady() delimit the
// cost attributed to denoising. Downstream passes occupy the remaining tail.
void beginFrame(RenderContext* pRenderContext);

// A REUSE request can still become a RUN if history or reprojection inputs are
// invalid. When the caller checks freshness per tile, the global age limit is redundant.
Action decideAction(
    RenderContext* pRenderContext,
    bool historyValid,
    uint32_t historyAge,
    const std::string& historyInvalidReason,
    bool reuseInputsValid,
    std::optional<uint64_t> historySourceFrameIndex,
    bool perTileFreshnessAuthoritative = false
);

void endFrame(RenderContext* pRenderContext);

void releaseAuxiliaryQueue(RenderContext* pRenderContext);
void submitGraphicsWorkload();

void beginNeuralPreprocessing(RenderContext* pRenderContext);
void endNeuralPreprocessing(RenderContext* pRenderContext);

void recordNeuralBranchStart();
void recordNeuralHdrPreprocessStart();
void recordNeuralHdrPreprocessEnd();
void recordNeuralInvokeStart();
void recordNeuralInvokeEnd();
void recordNeuralBranchEnd();

void beginOutputProduction(RenderContext* pRenderContext);
void recordOutputReady(RenderContext* pRenderContext);

} // namespace Falcor::contention_pilot
