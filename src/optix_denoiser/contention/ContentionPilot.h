#pragma once

#include "Falcor.h"

#include <optional>
#include <string>

namespace Falcor::contention_pilot {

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
void beginFrame(RenderContext* pRenderContext);

// Select the frame action based on the scheduler policy and history validity.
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
