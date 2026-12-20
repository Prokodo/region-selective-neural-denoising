#include "ContentionPilot.h"
#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot {

namespace {

// The session owns the experiment state and is absent when the pilot is disabled.
std::unique_ptr<detail::Session> gSession;

} // namespace

void configure(
    ref<Device> pDevice,
    const std::string& configPath,
    const std::string& csvPath,
    const std::string& configHash,
    const std::string& runId
) {
    gSession = std::make_unique<detail::Session>();
    gSession->configure(pDevice, configPath, csvPath, configHash, runId);
}

bool isActive() {
    return gSession && gSession->isActive();
}

uint64_t currentFrameIndex() {
    return gSession ? gSession->currentFrameIndex() : 0;
}

// ------------------------------------ Frame lifecycle and scheduling ------------------------------------

void beginFrame(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->beginFrame(pRenderContext);
    }
}

Action decideAction(
    RenderContext* pRenderContext,
    bool historyValid,
    uint32_t historyAge,
    const std::string& historyInvalidReason,
    bool reuseInputsValid,
    std::optional<uint64_t> historySourceFrameIndex,
    bool perTileFreshnessAuthoritative
) {
    // Without a configured session, retain the ordinary full-frame execution path.
    return gSession
        ? gSession->decideAction(
            pRenderContext,
            historyValid,
            historyAge,
            historyInvalidReason,
            reuseInputsValid,
            historySourceFrameIndex,
            perTileFreshnessAuthoritative
        )
        : Action::Run;
}

void endFrame(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->endFrame(pRenderContext);
    }
}

// ------------------------------------ Auxiliary workload ------------------------------------

void submitGraphicsWorkload() {
    if (gSession) {
        gSession->submitGraphicsWorkload();
    }
}

void releaseAuxiliaryQueue(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->releaseAuxiliaryQueue(pRenderContext);
    }
}

// ------------------------------------ Neural preprocessing ------------------------------------

void endNeuralPreprocessing(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->endNeuralPreprocessing(pRenderContext);
    }
}

void beginNeuralPreprocessing(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->beginNeuralPreprocessing(pRenderContext);
    }
}

// ------------------------------------ Neural branch timing ------------------------------------

void recordNeuralInvokeEnd() {
    if (gSession) {
        gSession->recordNeuralInvokeEnd();
    }
}

void recordNeuralBranchEnd() {
    if (gSession) {
        gSession->recordNeuralBranchEnd();
    }
}

void recordNeuralBranchStart() {
    if (gSession) {
        gSession->recordNeuralBranchStart();
    }
}

void recordNeuralInvokeStart() {
    if (gSession) {
        gSession->recordNeuralInvokeStart();
    }
}

void recordNeuralHdrPreprocessEnd() {
    if (gSession) {
        gSession->recordNeuralHdrPreprocessEnd();
    }
}

void recordNeuralHdrPreprocessStart() {
    if (gSession) {
        gSession->recordNeuralHdrPreprocessStart();
    }
}

// ------------------------------------ Output production ------------------------------------

void recordOutputReady(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->recordOutputReady(pRenderContext);
    }
}

void beginOutputProduction(RenderContext* pRenderContext) {
    if (gSession) {
        gSession->beginOutputProduction(pRenderContext);
    }
}

} // namespace Falcor::contention_pilot
