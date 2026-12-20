#include "ContentionPilot.h"

#include "Core/Plugin.h"
#include "RenderGraph/RenderPass.h"
#include "Utils/Logger.h"

namespace {

class PilotStartPass : public Falcor::RenderPass {
public:
    FALCOR_PLUGIN_CLASS(
        PilotStartPass,
        "PilotStart",
        "Starts a scheduled RUN/REUSE frame and selects its auxiliary graphics load."
    );

    static Falcor::ref<PilotStartPass> create(Falcor::ref<Falcor::Device> pDevice, const Falcor::Properties& props) {
        return Falcor::make_ref<PilotStartPass>(pDevice, props);
    }

    PilotStartPass(Falcor::ref<Falcor::Device> pDevice, const Falcor::Properties& props) : RenderPass(pDevice) {
        mConfigPath = props.get<std::string>("configFile");
        mCsvPath = props.get<std::string>("outputCsv");
        mConfigHash = props.get<std::string>("configHash", "unknown");
        mRunId = props.get<std::string>("runId", "pilot_run");
        Falcor::contention_pilot::configure(pDevice, mConfigPath, mCsvPath, mConfigHash, mRunId);
    }

    Falcor::Properties getProperties() const override {
        Falcor::Properties props;
        props["configFile"] = mConfigPath;
        props["outputCsv"] = mCsvPath;
        props["configHash"] = mConfigHash;
        props["runId"] = mRunId;
        return props;
    }

    Falcor::RenderPassReflection reflect(const CompileData&) override {
        Falcor::RenderPassReflection r;
        // The visibility buffer establishes the measurement boundary after GBuffer generation.
        // This pass does not modify the buffer contents.
        r.addInputOutput("vbuffer", "Passthrough visibility buffer used to order the measurement start marker")
            .texture2D()
            .format(Falcor::ResourceFormat::Unknown)
            .bindFlags(Falcor::ResourceBindFlags::ShaderResource | Falcor::ResourceBindFlags::UnorderedAccess);
        return r;
    }

    void execute(Falcor::RenderContext* pRenderContext, const Falcor::RenderData& renderData) override {
        FALCOR_CHECK(renderData.getTexture("vbuffer"), "PilotStart requires the GBuffer visibility buffer.");
        Falcor::contention_pilot::beginFrame(pRenderContext);
    }

private:
    std::string mConfigPath;
    std::string mCsvPath;
    std::string mConfigHash;
    std::string mRunId;
};

class PilotEndPass : public Falcor::RenderPass {
public:
    FALCOR_PLUGIN_CLASS(
        PilotEndPass, "PilotEnd",
        "Records the frame-complete timestamp and harvests completed timing slots later."
    );

    static Falcor::ref<PilotEndPass> create(Falcor::ref<Falcor::Device> pDevice, const Falcor::Properties&) {
        return Falcor::make_ref<PilotEndPass>(pDevice);
    }

    explicit PilotEndPass(Falcor::ref<Falcor::Device> pDevice) : RenderPass(pDevice) {}

    Falcor::RenderPassReflection reflect(const CompileData&) override {
        Falcor::RenderPassReflection r;
        // Depend on the tone-mapped output to place the frame-complete marker
        // after image production without modifying the rendered image.
        r.addInputOutput("color", "Passthrough tone-mapped image used to order frame-complete instrumentation")
            .texture2D()
            .format(Falcor::ResourceFormat::RGBA32Float)
            .bindFlags(Falcor::ResourceBindFlags::ShaderResource | Falcor::ResourceBindFlags::RenderTarget);

        return r;
    }

    void execute(Falcor::RenderContext* pRenderContext, const Falcor::RenderData& renderData) override {
        FALCOR_CHECK(renderData.getTexture("color"), "PilotEnd requires the tone-mapped output.");
        Falcor::contention_pilot::endFrame(pRenderContext);
    }
};

} // namespace

extern "C" FALCOR_API_EXPORT void registerContentionPilotPasses(Falcor::PluginRegistry& registry) {
    registry.registerClass<Falcor::RenderPass, PilotStartPass>();
    registry.registerClass<Falcor::RenderPass, PilotEndPass>();
}
