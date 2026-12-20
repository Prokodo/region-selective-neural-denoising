#include "ContentionPilotPrivate.h"

namespace Falcor::contention_pilot::detail {

Session::~Session() {
    // Keep query heaps, transient resources and CUDA events alive until
    // the queues that reference them have completed.
    if (mMainFence && mMainFence->getSignaledValue() > 0) {
        mMainFence->wait();
    }
    if (mGraphicsFence && mGraphicsFence->getSignaledValue() > 0) {
        mGraphicsFence->wait();
    }

    // Drain outstanding probe samples only during shutdown.
    if (mProbeStream) {
        cudaStreamSynchronize(mProbeStream);
        pollProbeSamples(true);
    }

    for (auto& slot : mSlots) {
        if (slot.neuralBranchStart) {
            cudaEventDestroy(slot.neuralBranchStart);
        }
        if (slot.neuralBranchEnd) {
            cudaEventDestroy(slot.neuralBranchEnd);
        }
        if (slot.neuralHdrStart) {
            cudaEventDestroy(slot.neuralHdrStart);
        }
        if (slot.neuralHdrEnd) {
            cudaEventDestroy(slot.neuralHdrEnd);
        }
        if (slot.neuralInvokeStart) {
            cudaEventDestroy(slot.neuralInvokeStart);
        }
        if (slot.neuralInvokeEnd) {
            cudaEventDestroy(slot.neuralInvokeEnd);
        }
        if (slot.occupied) {
            writeIncomplete(slot);
        }
    }

    for (auto& slot : mProbeSlots) {
        if (slot.start) {
            cudaEventDestroy(slot.start);
        }
        if (slot.end) {
            cudaEventDestroy(slot.end);
        }
    }

    if (mProbeStream) {
        cudaStreamDestroy(mProbeStream);
    }
    if (mProbeBuffer) {
        cudaFree(mProbeBuffer);
    }

    // Flush enabled logs before writing the instrumentation overhead summary.
    if (mCsv.is_open()) {
        mCsv.flush();
    }
    if (mActionLog.is_open()) {
        mActionLog.flush();
    }
    if (mSignalsCsv.is_open()) {
        mSignalsCsv.flush();
    }
    if (mQueueAuditCsv.is_open()) {
        mQueueAuditCsv.flush();
    }
    if (mShadowCsv.is_open()) {
        mShadowCsv.flush();
    }
    if (mProbeCsv.is_open()) {
        mProbeCsv.flush();
    }
    writeInstrumentationOverhead();
}

void Session::configure(
    ref<Device> pDevice,
    const std::string& configPath,
    const std::string& csvPath,
    const std::string& configHash,
    const std::string& runId
) {
    mRunId = runId;
    mDevice = pDevice;
    mCsvPath = csvPath;
    mConfigPath = configPath;
    mConfigHash = configHash;

    std::ifstream configStream(configPath);
    FALCOR_CHECK(configStream.good(), "Unable to open pilot config '{}'.", configPath);
    mConfig = json::parse(configStream);

    // Retain schema compatibility with earlier experimental configurations.
    mSchemaVersion = mConfig.value("status", std::string()) == "phase2b_motion_quality" ? 4 : 3;
    mRunName = mConfig.at("run_name").get<std::string>();

    // Scheduler configuration
    mScheduler = mConfig.value("scheduler", json::object());
    mDecisionPolicy = mScheduler.value("decision_policy", std::string("always_run"));
    mOnlineSchedulerMode = mConfig.value("online_scheduler", json::object()).value("mode", std::string("shadow"));
    mOnlineSchedulerStrategy = mConfig.value("online_scheduler", json::object()).value("strategy", std::string("baseline"));
    mFixedRunInterval = mScheduler.value("fixed_run_interval_frames", 3u);
    mMaxReuseAge = mScheduler.value("max_reuse_age", 1u);

    if (mScheduler.contains("deadline_budget_us") && !mScheduler.at("deadline_budget_us").is_null()) {
        mDeadlineBudgetUs = mScheduler.at("deadline_budget_us").get<double>();
    }

    FALCOR_CHECK(
        mDecisionPolicy == "always_run" ||
        mDecisionPolicy == "forced_reuse_after_history_initialization" ||
        mDecisionPolicy == "alternating_run_reuse" ||
        mDecisionPolicy == "fixed_interval_run" ||
        mDecisionPolicy == "online_risk_aware",
        "Unknown scheduler decision_policy '{}'.",
        mDecisionPolicy
    );
    FALCOR_CHECK(mFixedRunInterval > 0, "fixed_run_interval_frames must be positive.");
    FALCOR_CHECK(mMaxReuseAge > 0, "max_reuse_age must be positive.");
    FALCOR_CHECK(!mDeadlineBudgetUs || *mDeadlineBudgetUs > 0.0, "deadline_budget_us must be positive when configured.");

    // Capture and instrumentation configuration
    mWarmupFrames = mConfig.at("capture").at("warmup_frames").get<uint64_t>();
    mMeasuredFrames = mConfig.at("capture").at("measured_frames").get<uint64_t>();
    mRingSize = mConfig.at("capture").value("gpu_query_ring_slots", 8u);

    mDecisionSignalsEnabled = mConfig.value("decision_signals", json::object()).value("enabled", false);
    mQueueCompletionAuditEnabled = mConfig.value("queue_completion_audit", json::object()).value("enabled", false);
    mShadowEnabled = mConfig.value("online_shadow", json::object()).value("enabled", false);

    const json probeConfig = mConfig.value("async_gpu_probe", json::object());
    mProbeEnabled = probeConfig.value("enabled", false);
    mProbeBufferBytes = probeConfig.value("buffer_bytes", size_t(64) * 1024 * 1024);
    FALCOR_CHECK(
        !mProbeEnabled || (mProbeBufferBytes >= 1024 * 1024 && mProbeBufferBytes <= size_t(256) * 1024 * 1024),
        "async_gpu_probe.buffer_bytes must be between 1 MiB and 256 MiB."
    );

    const std::string predictorKind = mConfig.value("online_shadow", json::object()).value("predictor", std::string("rolling_risk"));
    FALCOR_CHECK(mShadowPredictor.setKind(predictorKind), "Unsupported online_shadow.predictor '{}'.", predictorKind);
    FALCOR_CHECK(mOnlineSchedulerMode == "shadow" || mOnlineSchedulerMode == "active", "online_scheduler.mode must be 'shadow' or 'active'.");
    FALCOR_CHECK(
        mOnlineSchedulerStrategy == "baseline" ||
        mOnlineSchedulerStrategy == "anticipatory" ||
        mOnlineSchedulerStrategy == "age_aware" ||
        mOnlineSchedulerStrategy == "hysteresis" ||
        mOnlineSchedulerStrategy == "short_horizon",
        "Unknown online_scheduler.strategy '{}'.",
        mOnlineSchedulerStrategy
    );

    // Active scheduling requires explicit opt-in and an enabled online predictor.
    FALCOR_CHECK(
        (mOnlineSchedulerMode != "active" || (mDecisionPolicy == "online_risk_aware" && mShadowEnabled)) &&
        (mDecisionPolicy != "online_risk_aware" || mOnlineSchedulerMode == "active"),
        "Active online scheduling requires scheduler.decision_policy='online_risk_aware', "
        "online_scheduler.mode='active', and online_shadow.enabled=true."
    );
    FALCOR_CHECK(mRingSize >= 2 && mRingSize <= 64, "gpu_query_ring_slots must be between 2 and 64.");

    // Auxiliary graphics workload
    mWorkloadWidth = mConfig.at("workload").value("graphics_width", kWorkloadWidthDefault);
    mWorkloadHeight = mConfig.at("workload").value("graphics_height", kWorkloadHeightDefault);
    mShaderIterations = mConfig.at("workload").value("shader_iterations", kShaderIterationsDefault);
    mDrawsPerScale = mConfig.at("workload").value("draws_per_scale", 1u);
    mFrameLimit = mWarmupFrames + mMeasuredFrames;

    // Resource initialization and output files
    FALCOR_CHECK(mDevice->getType() == Device::Type::D3D12, "ContentionPilot requires the Direct3D 12 backend.");
    createQueuesAndResources();
    if (mProbeEnabled) {
        createProbeResources();
    }

    openCsv();
    writeRunMetadata();
    mConfigured = true;
    logInfo(
        "ContentionPilot configured run '{}' ({} warm-up, {} measured frames, "
        "ring size {}, graphics workload {}x{}, {} draws per scale).",
        mRunName,
        mWarmupFrames,
        mMeasuredFrames,
        mRingSize,
        mWorkloadWidth,
        mWorkloadHeight,
        mDrawsPerScale
    );
}

bool Session::isActive() const {
    return mCurrentActive;
}

uint64_t Session::currentFrameIndex() const {
    return mCurrentFrameIndex;
}

void Session::createQueuesAndResources() {
    gfx::ICommandQueue::Desc queueDesc = {};
    queueDesc.type = gfx::ICommandQueue::QueueType::Graphics;
    FALCOR_GFX_CALL(mDevice->getGfxDevice()->createCommandQueue(queueDesc, mGraphicsQueue.writeRef()));

    // The main context already owns an open command buffer in the device's transient heap.
    // Separate heaps allow auxiliary contexts to record commands independently.
    gfx::ITransientResourceHeap::Desc graphicsHeapDesc = {};
    graphicsHeapDesc.flags = gfx::ITransientResourceHeap::Flags::AllowResizing;
    graphicsHeapDesc.constantBufferSize = 16 * 1024 * 1024;
    graphicsHeapDesc.samplerDescriptorCount = 2048;
    graphicsHeapDesc.uavDescriptorCount = 4096;
    graphicsHeapDesc.srvDescriptorCount = 4096;
    graphicsHeapDesc.constantBufferDescriptorCount = 4096;
    graphicsHeapDesc.accelerationStructureDescriptorCount = 4096;

    mGraphicsContexts.resize(std::min<size_t>(mRingSize, 4));
    for (auto& slot : mGraphicsContexts) {
        FALCOR_GFX_CALL(mDevice->getGfxDevice()->createTransientResourceHeap(graphicsHeapDesc, slot.heap.writeRef()));
        slot.context = std::make_unique<RenderContext>(mDevice.get(), mGraphicsQueue.get(), slot.heap.get());
    }

    // Query timestamp frequencies separately for the two queue clock domains.
    ID3D12CommandQueue* pMainQueue = mDevice->getRenderContext()->getLowLevelData()->getCommandQueueNativeHandle().as<ID3D12CommandQueue*>();
    ID3D12CommandQueue* pGraphicsQueue = mGraphicsContexts.front().context->getLowLevelData()->getCommandQueueNativeHandle().as<ID3D12CommandQueue*>();
    FALCOR_CHECK(pMainQueue && pGraphicsQueue, "Failed to obtain native Direct3D 12 command queues.");
    FALCOR_CHECK(
        SUCCEEDED(pMainQueue->GetTimestampFrequency(&mMainFrequency)),
        "Failed to query main D3D12 queue timestamp frequency."
    );
    FALCOR_CHECK(
        SUCCEEDED(pGraphicsQueue->GetTimestampFrequency(&mGraphicsFrequency)),
        "Failed to query workload D3D12 queue timestamp frequency."
    );
    FALCOR_CHECK(mMainFrequency > 0 && mGraphicsFrequency > 0, "D3D12 queue timestamp frequencies must be non-zero.");

    // Completion fences and the independent main-to-auxiliary release fence.
    mMainFence = mDevice->createFence();
    mMainToAuxFence = mDevice->createFence();
    mGraphicsFence = mDevice->createFence();
    mMainFence->breakStrongReferenceToDevice();
    mMainToAuxFence->breakStrongReferenceToDevice();
    mGraphicsFence->breakStrongReferenceToDevice();

    // Each measurement slot owns seven main-queue and two auxiliary-queue timestamps.
    mMainQueries = QueryHeap::create(mDevice, QueryHeap::Type::Timestamp, static_cast<uint32_t>(mRingSize * 7));
    mGraphicsQueries = QueryHeap::create(mDevice, QueryHeap::Type::Timestamp, static_cast<uint32_t>(mRingSize * 2));

    mSlots.resize(mRingSize);

    for (size_t i = 0; i < mSlots.size(); ++i) {
        FrameSlot& slot = mSlots[i];
        for (size_t q = 0; q < slot.mainQueries.size(); ++q) {
            slot.mainQueries[q] = mMainQueries->allocate();
            FALCOR_CHECK(slot.mainQueries[q] != QueryHeap::kInvalidIndex, "Main timestamp query heap exhausted.");
        }

        for (size_t q = 0; q < slot.graphicsQueries.size(); ++q) {
            slot.graphicsQueries[q] = mGraphicsQueries->allocate();
            FALCOR_CHECK(slot.graphicsQueries[q] != QueryHeap::kInvalidIndex, "Workload timestamp query heap exhausted.");
        }

        // Resolve buffers receive GPU timestamps; readback buffers expose them to the CPU.
        slot.mainResolve = mDevice->createBuffer(
            sizeof(uint64_t) * slot.mainQueries.size(),
            ResourceBindFlags::None,
            MemoryType::DeviceLocal
        );

        slot.mainReadback = mDevice->createBuffer(
            sizeof(uint64_t) * slot.mainQueries.size(),
            ResourceBindFlags::None,
            MemoryType::ReadBack
        );

        slot.graphicsResolve = mDevice->createBuffer(
            sizeof(uint64_t) * slot.graphicsQueries.size(),
            ResourceBindFlags::None,
            MemoryType::DeviceLocal
        );

        slot.graphicsReadback = mDevice->createBuffer(
            sizeof(uint64_t) * slot.graphicsQueries.size(),
            ResourceBindFlags::None,
            MemoryType::ReadBack
        );

        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralBranchStart));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralBranchEnd));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralHdrStart));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralHdrEnd));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralInvokeStart));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.neuralInvokeEnd));
    }

    // The synthetic graphics workload renders to an independent offscreen target.
    mWorkloadFbo = Fbo::create2D(mDevice, mWorkloadWidth, mWorkloadHeight, ResourceFormat::RGBA16Float);

    DefineList defines;
    defines.add("WORKLOAD_ITERATIONS", std::to_string(mShaderIterations));
    mWorkloadPass = FullScreenPass::create(mDevice, "RenderPasses/OptixDenoiser/ContentionWorkload.ps.slang", defines);
}

void Session::createProbeResources() {
    // A nonblocking stream avoids implicit synchronization with the default CUDA stream.
    FALCOR_CUDA_CHECK(cudaStreamCreateWithFlags(&mProbeStream, cudaStreamNonBlocking));
    FALCOR_CUDA_CHECK(cudaMalloc(&mProbeBuffer, mProbeBufferBytes));

    mProbeSlots.resize(64);
    for (auto& slot : mProbeSlots) {
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.start));
        FALCOR_CUDA_CHECK(cudaEventCreate(&slot.end));
    }
}

void Session::openCsv() {
    const std::filesystem::path outputPath(mCsvPath);
    if (!outputPath.parent_path().empty()) {
        std::filesystem::create_directories(outputPath.parent_path());
    }

    // Main frame measurements

    mCsv.open(outputPath, std::ios::out | std::ios::trunc);
    FALCOR_CHECK(mCsv.is_open(), "Unable to create pilot CSV '{}'.", mCsvPath);
    // Column order is part of the measurement schema and must match the row writer.
    mCsv
        << "csv_schema_version,run_id,config_hash,frame_index,measured_frame_index,"
           "condition,segment,measured,load_scale,requested_action,actual_action,"
           "decision_reason,history_valid_before,history_age_before,"
           "frame_start_gpu_ticks,decision_gpu_ticks,output_path_start_main_gpu_ticks,"
           "output_ready_main_gpu_ticks,frame_complete_gpu_ticks,"
           "main_queue_clock_domain,main_timestamp_frequency_hz,"
           "decision_to_output_ready_us,full_frame_gpu_us,"
           "run_input_conversion_start_gpu_ticks,run_input_conversion_end_gpu_ticks,"
           "run_input_conversion_us,run_output_gpu_us,reuse_gpu_us,"
           "neural_cuda_branch_duration_us,cuda_hdr_preprocess_duration_us,"
           "optix_invoke_duration_us,cuda_clock_domain,"
           "graphics_start_d3d_ticks,graphics_end_d3d_ticks,graphics_duration_us,"
           "graphics_queue_clock_domain,graphics_timestamp_frequency_hz,"
           "deadline_budget_us,miss_indicator,output_ready,query_harvest_delay_frames,"
           "query_status,gpu_complete,trace_overlap_confirmed,output_path,"
           "graphics_draw_count,graphics_width,graphics_height,"
           "cuda_event_status,validation_status,optix_invoked";

    if (mSchemaVersion >= 4) {
        mCsv << ",reuse_source_frame_index";
    }

    mCsv << '\n';
    mCsv.flush();

    // Scheduler action log

    std::filesystem::path actionPath(mCsvPath);
    actionPath.replace_extension(".actions.csv");
    mActionLogPath = actionPath.string();

    mActionLog.open(actionPath, std::ios::out | std::ios::trunc);
    FALCOR_CHECK(mActionLog.is_open(), "Unable to create scheduler action log '{}'.", mActionLogPath);
    if (mSchemaVersion >= 4) {
        mActionLog
            << "action_log_schema_version,run_id,frame_index,measured,measured_frame_index,"
               "requested_action,actual_action,decision_reason,history_valid_before,"
               "history_age_before,load_scale,segment,reuse_source_frame_index\n";
    } else {
        mActionLog
            << "run_id,frame_index,measured,measured_frame_index,"
               "requested_action,actual_action,decision_reason,history_valid_before,"
               "history_age_before,load_scale,segment\n";
    }

    // Optional instrumentation sidecars

    if (mProbeEnabled) {
        std::filesystem::path probePath(mCsvPath);
        probePath.replace_extension(".probe.csv");
        mProbeCsvPath = probePath.string();

        mProbeCsv.open(probePath, std::ios::out | std::ios::trunc);
        FALCOR_CHECK(mProbeCsv.is_open(), "Unable to create asynchronous probe log '{}'.", mProbeCsvPath);
        mProbeCsv
            << "run_id,submission_frame,submission_measured_frame,"
               "completion_observation_frame,completion_observation_measured_frame,"
               "visible_by_next_decision,sample_age_frames,"
               "submission_steady_ns,observation_steady_ns,"
               "host_submit_to_observed_completion_us,gpu_memset_execution_us,"
               "submit_cpu_us,event_query_cpu_us,probe_bytes,status\n";
    }

    if (mDecisionSignalsEnabled) {
        std::filesystem::path signalsPath(mCsvPath);
        signalsPath.replace_extension(".signals.csv");
        mSignalsCsvPath = signalsPath.string();

        mSignalsCsv.open(signalsPath, std::ios::out | std::ios::trunc);
        FALCOR_CHECK(mSignalsCsv.is_open(), "Unable to create decision-time signal log '{}'.", mSignalsCsvPath);
        mSignalsCsv
            << "run_id,frame_index,measured,measured_frame_index,"
               "frame_begin_steady_ns,decision_steady_ns,cpu_predecision_us,"
               "cpu_predecision_excluding_schedule_and_sampling_us,"
               "aux_context_prepare_us,aux_context_wait_us,"
               "aux_context_fence_pending,aux_context_fence_age_us,schedule_select_us,"
               "main_fence_submitted_value,main_fence_completed_value,"
               "main_fence_outstanding_signals,graphics_fence_submitted_value,"
               "graphics_fence_completed_value,graphics_fence_outstanding_signals,"
               "signal_sample_cpu_us\n";
    }

    if (mShadowEnabled) {
        std::filesystem::path shadowPath(mCsvPath);
        shadowPath.replace_extension(".shadow.csv");
        mShadowCsvPath = shadowPath.string();

        mShadowCsv.open(shadowPath, std::ios::out | std::ios::trunc);
        FALCOR_CHECK(mShadowCsv.is_open(), "Unable to create online shadow log '{}'.", mShadowCsvPath);
        mShadowCsv
            << "run_id,frame_index,measured,measured_frame_index,"
               "frame_begin_steady_ns,feature_snapshot_steady_ns,shadow_eval_end_steady_ns,"
               "cpu_predecision_us,cpu_predecision_excluding_schedule_and_sampling_us,"
               "aux_context_prepare_us,aux_context_wait_us,"
               "aux_context_fence_pending,aux_context_fence_age_us,"
               "main_fence_outstanding_signals,auxiliary_fence_outstanding_signals,"
               "visible_frame_observations,visible_run_observations,"
               "newest_observation_age_frames,newest_observation_query_lag_frames,"
               "budget_E_hat_us,budget_R_hat_us,budget_B_us,"
               "predicted_run_p95_us,predicted_budget_risk,"
               "prediction_run_observation_count,prediction_newest_run_age_frames,"
               "history_valid,history_age,reuse_inputs_valid,max_reuse_age,"
               "shadow_recommendation,shadow_reason,actual_action,actual_decision_reason,"
               "feature_collection_cpu_us,feature_build_cpu_us,prediction_cpu_us,predictor_name\n";
    }

    if (mQueueCompletionAuditEnabled) {
        std::filesystem::path auditPath(mCsvPath);
        auditPath.replace_extension(".queue_audit.csv");
        mQueueAuditCsvPath = auditPath.string();

        mQueueAuditCsv.open(auditPath, std::ios::out | std::ios::trunc);
        FALCOR_CHECK(mQueueAuditCsv.is_open(), "Unable to create queue completion audit '{}'.", mQueueAuditCsvPath);
        mQueueAuditCsv
            << "run_id,frame_index,measured_frame_index,main_fence_value,aux_fence_value,"
               "main_completion_observed_frame,main_completion_observed_steady_ns,"
               "aux_completion_observed_frame,aux_completion_observed_steady_ns,"
               "aux_pending_at_main_completion,completion_observation_frame_gap,"
               "query_harvest_delay_frames\n";
    }
}

void Session::writeRunMetadata() {
    // Record the configuration and measurement definitions alongside the raw results.
    json metadata = {
        {"record_type", "gpu_run_metadata"},
        {"csv_schema_version", mSchemaVersion},
        {"run_id", mRunId},
        {"run_name", mRunName},
        {"action_log_path", mActionLogPath},
        {
            "action_log_definition",
            "one scheduler action per rendered frame including warm-up, "
            "measured, and post-measurement drain frames"
        },
        {"config_path", mConfigPath},
        {"config_sha256", mConfigHash},

        // Scheduler configuration
        {"decision_policy", mDecisionPolicy},
        {"max_reuse_age", mMaxReuseAge},
        {"fixed_run_interval_frames", mFixedRunInterval},
        {"deadline_budget_us", mDeadlineBudgetUs ? json(*mDeadlineBudgetUs) : json(nullptr)},
        {"reuse_implementation", mScheduler.value("reuse_implementation", std::string("reproject"))},

        // Renderer and clock domains
        {"falcor_revision", "759aad033ff610fb0d82c74f7e0a508d0096d5f2"},
        {"scene", mConfig.value("scene", json::object())},
        {"render", mConfig.value("render", json::object())},
        {"gpu_api", "D3D12"},
        {"main_queue_clock_domain", "d3d12_main_direct_queue"},
        {"main_queue_timestamp_frequency_hz", mMainFrequency},
        {"graphics_queue_clock_domain", "d3d12_aux_direct_queue"},
        {"graphics_queue_timestamp_frequency_hz", mGraphicsFrequency},
        {"cuda_clock_domain", "cuda_event_default_stream"},

        // Asynchronous GPU probe
        {"async_gpu_probe_enabled", mProbeEnabled},
        {"async_gpu_probe_log", mProbeCsvPath},
        {
            "async_gpu_probe_definition",
            "fixed cudaMemsetAsync on a dedicated cudaStreamNonBlocking stream; "
            "event duration reports only device-memory-fill execution, while host "
            "submit-to-observed latency ends at the first nonblocking event query "
            "that reports completion"
        },

        // Measurement boundaries and duration definitions
        {
            "clock_domain_policy",
            "derive each duration only from timestamp pairs in the same D3D12 queue "
            "or CUDA event domain; never subtract main-queue, auxiliary-queue, "
            "and CUDA timestamps from one another"
        },
        {
            "decision_definition",
            "main D3D12 timestamp before denoiser setup and all RUN-only input conversions; "
            "requested and actual actions are recorded per measured frame"
        },
        {
            "neural_input_conversion_definition",
            "main-queue timestamp interval after the decision marker through completion "
            "of all OptiX input conversions"
        },
        {
            "neural_cuda_branch_duration_definition",
            "CUDA default-stream events around HDR intensity/average preprocessing "
            "and optixDenoiserInvoke; reported independently from other intervals"
        },
        {
            "cuda_hdr_preprocess_duration_definition",
            "CUDA default-stream events around HDR intensity/average preprocessing only"
        },
        {
            "neural_invoke_duration_definition",
            "CUDA default-stream events immediately around optixDenoiserInvoke"
        },
        {
            "decision_to_output_ready_us_definition",
            "output_ready_main_gpu_ticks minus decision_gpu_ticks on the main D3D12 queue; "
            "waits only for dependencies needed by the selected action"
        },
        {
            "run_output_gpu_us_definition",
            "RUN-only main-queue output conversion plus history update after CUDA inference completed"
        },
        {
            "reuse_gpu_us_definition",
            "REUSE-only main-queue history copy or motion/depth validated reprojection plus history refresh"
        },
        {
            "full_frame_gpu_us_definition",
            "frame_complete_gpu_ticks minus frame_start_gpu_ticks on the main D3D12 queue; "
            "this is distinct from output readiness and presentation"
        },
        {
            "deadline_definition",
            "optional miss_indicator is decision_to_output_ready_us > configured deadline_budget_us; "
            "no actual presentation deadline is measured"
        },
        {
            "output_ready_definition",
            "GPU timestamp is ordered before downstream graph consumers after output "
            "and reusable history are valid"
        },
        {
          "frame_start_definition",
          "after GBufferRT and before PathTracer"
        },

        // Queue dependencies
        {
            "decision_release_definition",
            "auxiliary queue waits on a dedicated main-to-auxiliary GPU fence after the frame's "
            "decision marker; there is no auxiliary-to-neural-output wait"
        },
        {
            "dependency_graph_before",
            "PathTracer -> OptixDenoiser RUN -> CUDA wait; OptixDenoiser also unconditionally "
            "waited on the independent auxiliary graphics fence before output conversion"
        },
        {
            "dependency_graph_after",
            "RUN: conversions -> CUDA preprocessing/invoke -> main-queue CUDA wait -> "
            "output conversion/history update. REUSE: completed history -> copy or reproject -> "
            "output/history update. Auxiliary graphics waits only for its release fence; "
            "its completion is harvested for instrumentation but does not gate output-ready"
        },

        // Query ownership and validation
        {"query_ring_slots", mRingSize},
        {
            "query_readback_policy",
            "transition reused resolve buffers to CopyDest before resolving; read back after "
            "main and auxiliary D3D12 fences and, for RUN only, recorded CUDA events complete; "
            "do not reuse occupied slots; skip samples on ring overrun without touching their query indices"
        },
        {
            "critical_path_validation",
            "validate main-queue timestamp ordering and RUN CUDA event status; auxiliary duration "
            "is measured independently and is not required to fit inside decision-to-output-ready"
        },
        {
            "duration_clock_policy",
            "timestamps are subtracted only within their own main D3D12, auxiliary D3D12, "
            "or CUDA event domain; no cross-domain raw tick subtraction is performed"
        },

        // Synthetic graphics workload
        {
            "workload",
            {
                {"kind", "independent offscreen D3D12 fullscreen raster draws"},
                {"draws_per_scale", mDrawsPerScale},
                {"shader_iterations", mShaderIterations},
                {"width", mWorkloadWidth},
                {"height", mWorkloadHeight}
            }
        },
        {
            "auxiliary_transient_resource_policy",
            "use one transient resource heap/context per rotating auxiliary slot; "
            "wait for its fence before finish/reset/reopen so descriptor and command "
            "allocator lifetime does not overlap GPU execution"
        },
        {"nsight_overlap_verified", false}
    };

    if (mDecisionSignalsEnabled) {
        metadata["decision_time_signal_log"] = mSignalsCsvPath;

        metadata["decision_time_signal_definition"] =
            "At the denoiser action boundary before the main-queue decision timestamp, "
            "record raw CPU steady-clock time since beginFrame and a derived time subtracting "
            "measured schedule-selection and signal-sampling durations, the duration of "
            "auxiliary-context preparation, any blocking wait needed to recycle the application's "
            "auxiliary context, its prior submission fence pending state/age before that wait, "
            "time spent selecting the synthetic schedule, and nonblocking current/completed "
            "submitted fence values for this application. frame_begin_steady_ns is sampled after "
            "frame-start completion polling. Schedule-select duration is diagnostic only and "
            "excluded from the adjusted CPU feature. No load scale, segment, transition, "
            "or future measurement is included in this sidecar. Fence counts describe only "
            "this application's queue work, not total GPU utilization or external-process work.";
    }

    if (mShadowEnabled) {
        metadata["online_shadow_log"] = mShadowCsvPath;

        metadata["online_shadow_mode"] = mOnlineSchedulerMode == "active"
            ? "active_experimental; predictor requests an action and history/T_max/reuse-input guards can only force RUN"
            : "shadow; recommendations are logged while the configured deterministic or Always-RUN policy selects the actual action";

        metadata["online_scheduler_mode"] = mOnlineSchedulerMode;
        metadata["online_scheduler_strategy"] = mOnlineSchedulerStrategy;

        metadata["online_scheduler_strategy_definition"] =
            "baseline uses the existing unconditional rolling q95 decision; "
            "anticipatory refreshes at T_max-1 only when the latest two visible RUN costs are falling "
            "and the latest is below 0.95B; age_aware scales the q95 RUN threshold from 0.95B "
            "at age 0 to 1.05B at age T_max-1; hysteresis enters elevated state after a visible "
            "RUN cost exceeds B and exits after two visible RUN costs below 0.90B; "
            "short_horizon compares q95 now with a two-point linear estimate of the next forced RUN "
            "and refreshes early when forecast cost exceeds q95 by 0.05B. "
            "All inputs are query-visible and no current/future workload labels are used.";

        metadata["online_shadow_predictor_name"] = mShadowPredictor.name();

        metadata["online_shadow_predictor_definition"] =
            "The selected predictor uses the last eight causally query-visible RUN costs: "
            "rolling_risk uses their empirical budget exceedance frequency; ewma uses alpha=0.25 "
            "and compares its cost estimate with B; unconditional_q95 compares their empirical "
            "linear q95 with B. Budget E_hat is the mean predecision main-queue interval over "
            "the last eight visible completed frames; R_hat is max(1000 us, linear p95 of their "
            "post-output tails); B = 16667 - E_hat - R_hat - 1000 us; rho=0.10. "
            "In shadow mode recommendations do not change actual actions; active mode is "
            "separately opt-in and cannot override history/T_max/reuse-input guards.";

        metadata["online_shadow_causality"] =
            "An observation is usable only if its readback was already harvested, its source frame "
            "precedes the decision frame, and source_frame_index + query_harvest_delay_frames "
            "<= decision_frame_index. Current/future load scale, sequence segment/order, "
            "transition labels, and future GPU timestamps are never placed in the feature snapshot.";

        metadata["online_shadow_feature_sources"] =
            "historical RUN main-queue GPU timings and query-lag age; optional predecision CPU time "
            "excluding schedule-selection and signal-sampling durations; application-owned D3D12 "
            "fence progress; auxiliary-context fence wait state; current reuse history validity/age "
            "and input validity. No external GPU utilization is inferred from application fences.";
    }

    if (mQueueCompletionAuditEnabled) {
        metadata["queue_completion_audit_log"] = mQueueAuditCsvPath;

        metadata["queue_completion_audit_definition"] =
            "At frame-start polls, independently record when main and auxiliary application fences "
            "are first observed complete for each measured frame and whether auxiliary work is still "
            "outstanding when main completion is observed. Poll frame/time are upper bounds on "
            "actual completion time. Auxiliary and main GPU timestamps remain in separate clock "
            "domains; no cross-domain subtraction is performed.";
    }

    const std::filesystem::path metadataPath = std::filesystem::path(mCsvPath).replace_extension(".run.json");
    std::ofstream output(metadataPath, std::ios::out | std::ios::trunc);

    FALCOR_CHECK(output.is_open(), "Unable to write pilot run metadata '{}'.", metadataPath.string());
    output << metadata.dump(2) << '\n';
}

// Auxiliary context management

void Session::prepareGraphicsContext(size_t index) {
    FALCOR_CHECK(!mGraphicsContexts.empty(), "Auxiliary graphics contexts have not been initialized.");

    mCurrentGraphicsContextIndex = index % mGraphicsContexts.size();
    GraphicsContextSlot& slot = mGraphicsContexts[mCurrentGraphicsContextIndex];
    if (slot.fenceValue == 0) {
        return;
    }

    // Sample the previous submission's fence state before waiting for completion.
    const uint64_t completedBeforeWait = mGraphicsFence->getCurrentValue();
    mCurrentAuxContextFencePending = completedBeforeWait < slot.fenceValue;
    if (slot.signalSteady.time_since_epoch().count() != 0) {
        mCurrentAuxContextFenceAgeUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - slot.signalSteady).count();
    }

    const auto waitStart = std::chrono::steady_clock::now();
    mGraphicsFence->wait(slot.fenceValue);
    mCurrentAuxContextWaitUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - waitStart).count();

    // Recycle transient descriptors and command allocators only after the GPU
    // has finished using the previous submission from this context.
    LowLevelContextData* pLowLevel = slot.context->getLowLevelData();
    pLowLevel->closeCommandBuffer();
    slot.heap->finish();
    slot.heap->synchronizeAndReset();
    pLowLevel->openCommandBuffer();
    slot.fenceValue = 0;
}

} // namespace Falcor::contention_pilot::detail
