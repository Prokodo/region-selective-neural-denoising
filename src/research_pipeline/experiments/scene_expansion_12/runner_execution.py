import json
import os
import subprocess
import sys
from pathlib import Path
from ...core.io import canonical_digest, sha256_file, utc_now
from ...core.hardware import gpu_execution_fingerprint, probe_nvidia_devices, validate_gpu_policy
from .runner import (
    ROOT,
    UNIT_SCHEMA,
    _all_manifest_rows,
    _assert_checkpoint_kind,
    _atomic_json,
    _configuration_index,
    _corrected_original_capture_ids,
    _experiment_root,
    _load_documents,
    _model_payload,
    _read_unit_state,
    _rooted,
    _runtime,
    _scene_and_job_indexes,
    _unit_key,
    _unit_paths,
    _validate_entry_files,
    _validate_worker_summary,
    _worker_job,
    _write_unit_state,
    load_configuration,
    resolve_trajectory,
)


def run_worker_unit(
    config_path: Path,
    trajectory_id: str,
    configuration_id: str,
    experiment_kind: str,
    repetition: int = 1,
    model_mode: str | None = None,
    heldout_scene: str | None = None,
    retry_failed: bool = False,
    report_frames: list[int] | None = None,
    include_optional_backfill: bool = False,
) -> dict:
    config, _ = load_configuration(config_path)
    docs = _load_documents(config)
    rows = {
        str(row["dataset_id"]): row
        for row in _all_manifest_rows(
            docs["combined_trajectory_manifest"],
            include_optional=include_optional_backfill,
        )
    }

    if trajectory_id not in rows:
        raise KeyError(f"Trajectory is not in the primary cohort: {trajectory_id}")

    entry = resolve_trajectory(config, rows[trajectory_id], require_files=False)
    data_audit = _validate_entry_files(config, entry)
    entry["dataset_audit"] = data_audit

    if report_frames is None:
        report_frames = (config["execution"].get("sample_frames", [])
                         if experiment_kind == "timing" else entry["frames"])

    report_frames = list(map(int, report_frames))

    if len(set(report_frames)) != len(report_frames) or not set(report_frames).issubset(set(entry["frames"])):
        raise ValueError("Selected report frames must be unique members of the trajectory")

    if experiment_kind == "timing" and not set(report_frames) - {int(entry["frames"][0])}:
        raise ValueError("Timing frame selection must include at least one post-initial streaming frame")

    configurations = _configuration_index(config, include_secondary=True)

    if configuration_id not in configurations:
        raise KeyError(f"Unconfigured streaming method: {configuration_id}")

    setting = configurations[configuration_id]
    backend = str(setting.get("backend", "oidn_cuda"))

    if backend not in {"oidn_cuda", "optix_spatial_aov"}:
        raise ValueError(f"Unsupported declared streaming backend: {backend}")

    if backend == "optix_spatial_aov" and model_mode is not None:
        raise ValueError("OptiX configuration does not use a FeaturePredictor transfer/LOSO checkpoint")

    if experiment_kind not in {"quality", "timing"}:
        raise ValueError("experiment_kind must be quality or timing")

    if experiment_kind == "quality" and int(repetition) != 1:
        raise ValueError(
            "Quality is computed once per trajectory/configuration; process repeats belong to timing",
        )

    if experiment_kind == "timing" and not 1 <= int(repetition) <= int(config["execution"]["timing_process_repetitions"]):
        raise ValueError("Timing repetition is outside the declared process-repeat range")

    predictor, model_hash = _model_payload(config, configuration_id, entry, model_mode, heldout_scene)

    if model_mode == "transfer":
        experiment_id = str(config["experiments"]["six_to_six_transfer"])
    elif model_mode == "loso":
        experiment_id = str(config["experiments"]["twelve_scene_loso"])
    elif backend == "optix_spatial_aov":
        experiment_id = str(config["experiments"]["optix_quality" if experiment_kind == "quality" else "optix_timing"])
    elif setting.get("quality") == "BALANCED":
        experiment_id = str(config["experiments"][f"oidn_balanced_{experiment_kind}"])
    else:
        experiment_id = str(config["experiments"][experiment_kind])

    unit_key = _unit_key(experiment_kind, trajectory_id, configuration_id, repetition)
    unit_root, state_path = _unit_paths(config, experiment_id, unit_key)
    runtime = _runtime(config, backend)
    hardware_policy = dict(config.get("hardware", {"device_policy": "compatible_any"}))
    hardware_devices = probe_nvidia_devices()
    hardware_decision = validate_gpu_policy(hardware_policy, hardware_devices)
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected_device_ordinal = int(runtime.get("optix_device_id", 0) if backend == "optix_spatial_aov"
    else config["runtime"].get("cuda_device_id", 0))
    hardware_fingerprint = gpu_execution_fingerprint(
        hardware_devices, cuda_visible_devices=cuda_visible_devices,
        selected_device_ordinal=selected_device_ordinal)
    hardware_identity = {
        "devices": hardware_devices, "fingerprint": hardware_fingerprint,
        "cuda_visible_devices": cuda_visible_devices,
        "selected_device_ordinal": selected_device_ordinal,
        "decision": hardware_decision
    }
    attempt_number = 1
    state = _read_unit_state(state_path)
    _assert_checkpoint_kind(state, experiment_kind, unit_key)

    if state:
        if state.get("hardware_fingerprint") != hardware_fingerprint:
            raise ValueError(
                "Checkpoint hardware identity differs from the current GPU inventory; "
                "use a separate runs/benchmark output root for this hardware."
            )

        if state.get("status") == "VALIDATED":
            if state.get("runtime_hashes") != runtime["runtime_hashes"]:
                raise ValueError("Validated unit runtime hashes have changed; preserve it and create a new design ID")

            summary_path = Path(state.get("summary_path", ""))

            if not summary_path.is_file() or sha256_file(summary_path) != state.get("summary_sha256"):
                raise ValueError("Previously validated unit summary is missing or changed")

            summary = _validate_worker_summary(summary_path, state["unit_fingerprint"], experiment_kind == "timing")

            if summary.get("hardware_identity", {}).get("fingerprint") != hardware_fingerprint:
                raise ValueError("Validated worker summary belongs to a different GPU inventory")

            return {"status": "REUSED_VALIDATED", "unit_key": unit_key, "summary": state.get("summary_path")}

        if state.get("status") == "RUNNING":
            raise RuntimeError("Unit is marked RUNNING; inspect its process before explicit stale-state resolution")

        if state.get("status") == "COMPLETED":
            raise RuntimeError("Completed unit must pass the separate validate command before it can be reused")

        if state.get("status") == "FAILED" and not retry_failed:
            raise RuntimeError("Failed attempt is preserved; use --retry-failed to create a new attempt directory")

        if state.get("status") == "FAILED":
            attempt_number = len(state.get("attempts", [])) + 1

    attempt_dir = unit_root / "attempts" / f"attempt_{attempt_number:03d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    runtime_fingerprint_inputs = {
        "job": {
            "entry": entry, "configuration": setting,
            "repetition": int(repetition), "experiment_kind": experiment_kind,
            "model_sha256": model_hash, "report_frames": report_frames
        }, "runtime_hashes": runtime["runtime_hashes"],
        "hardware_fingerprint": hardware_fingerprint,
        "source_data_audit_sha256": data_audit["sha256"],
        "runner_config_sha256": sha256_file(_rooted(config_path)),
        "worker_sha256": sha256_file(ROOT / str(config["runtime"]["worker"]))
    }
    unit_fingerprint = canonical_digest(runtime_fingerprint_inputs)
    job = _worker_job(
        config,
        entry,
        setting,
        runtime,
        attempt_dir,
        int(repetition),
        predictor,
        experiment_kind,
        unit_fingerprint,
        report_frames,
    )
    job["unit_fingerprint"] = unit_fingerprint
    job["hardware_policy"] = hardware_policy
    job["hardware_identity"] = hardware_identity
    job["software_environment"] = {
        "python": sys.version.split()[0],
        "platform": sys.platform, "runtime_hashes": runtime["runtime_hashes"],
        "oidn_binary_dir": runtime.get("binary_dir"), "oidn_implementation": runtime.get("oidn_implementation"),
        "cuda_runtime": runtime.get("cudart_path"),
        "optix_native_library": runtime.get("optix_native_library")
    }
    job_path = attempt_dir / "worker_job.json"
    _atomic_json(job_path, job)
    attempts = list(state.get("attempts", [])) if state else []
    attempt_record = {
        "attempt": attempt_number, "status": "RUNNING", "started_utc": utc_now(),
        "directory": str(attempt_dir.resolve()), "unit_fingerprint": unit_fingerprint,
        "job_sha256": sha256_file(job_path)
    }
    attempts.append(attempt_record)
    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "RUNNING", "unit_key": unit_key,
        "experiment_id": experiment_id, "experiment_kind": experiment_kind,
        "trajectory_id": trajectory_id, "scene_id": entry["scene_id"],
        "configuration_id": configuration_id, "repetition": int(repetition),
        "unit_fingerprint": unit_fingerprint, "runtime_hashes": runtime["runtime_hashes"],
        "hardware_fingerprint": hardware_fingerprint, "hardware_identity": hardware_identity,
        "input_manifest_sha256": entry["input_manifest_sha256"],
        "source_data_audit_sha256": data_audit["sha256"], "model_sha256": model_hash,
        "started_by_pid": os.getpid(), "attempts": attempts
    })
    command = [
        sys.executable, "-m", "src.research_pipeline.workers.streaming",
        "--job", str(job_path.resolve())
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str((ROOT / "src").resolve()), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    log_path = attempt_dir / "worker.log"

    try:
        with log_path.open("w", encoding="utf-8", newline="\n") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=int(config["runtime"]["timeout_seconds"]),
                check=False,
            )

        if completed.returncode != 0:
            raise RuntimeError(f"Streaming worker exited with code {completed.returncode}; see {log_path}")

        summary_path = attempt_dir / "summary.json"
        summary = _validate_worker_summary(summary_path, unit_fingerprint, experiment_kind == "timing")

        if summary.get("hardware_identity", {}).get("fingerprint") != hardware_fingerprint:
            raise ValueError("Worker ran with a different GPU inventory than the unit preflight")

        attempt_record.update({
            "status": "COMPLETED", "finished_utc": utc_now(),
            "returncode": completed.returncode,
            "summary_path": str(summary_path.resolve()), "summary_sha256": sha256_file(summary_path),
            "worker_log": str(log_path.resolve()), "worker_log_sha256": sha256_file(log_path)
        })
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "COMPLETED", "unit_key": unit_key,
            "experiment_id": experiment_id, "experiment_kind": experiment_kind,
            "trajectory_id": trajectory_id, "scene_id": entry["scene_id"],
            "configuration_id": configuration_id, "repetition": int(repetition),
            "unit_fingerprint": unit_fingerprint, "runtime_hashes": runtime["runtime_hashes"],
            "hardware_fingerprint": hardware_fingerprint, "hardware_identity": hardware_identity,
            "input_manifest_sha256": entry["input_manifest_sha256"],
            "source_data_audit_sha256": data_audit["sha256"], "model_sha256": model_hash,
            "summary_path": str(summary_path.resolve()), "summary_sha256": sha256_file(summary_path),
            "worker_log": str(log_path.resolve()), "attempts": attempts
        })
        return {
            "status": "COMPLETED_REQUIRES_SEPARATE_VALIDATION", "unit_key": unit_key,
            "summary": str(summary_path.resolve()), "attempt": attempt_number
        }
    except Exception as exc:
        attempt_record.update({
            "status": "FAILED", "finished_utc": utc_now(),
            "error_type": type(exc).__name__, "error": str(exc),
            "worker_log": str(log_path.resolve())
        })
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "FAILED", "unit_key": unit_key,
            "experiment_id": experiment_id, "experiment_kind": experiment_kind,
            "trajectory_id": trajectory_id, "scene_id": entry["scene_id"],
            "configuration_id": configuration_id, "repetition": int(repetition),
            "unit_fingerprint": unit_fingerprint, "runtime_hashes": runtime["runtime_hashes"],
            "hardware_fingerprint": hardware_fingerprint, "hardware_identity": hardware_identity,
            "input_manifest_sha256": entry["input_manifest_sha256"],
            "source_data_audit_sha256": data_audit["sha256"], "model_sha256": model_hash,
            "attempts": attempts
        })
        raise


def run_capture_unit(
    config_path: Path,
    trajectory_id: str,
    attempt_number: int = 1,
    retry_failed: bool = False,
    include_optional_backfill: bool = False,
) -> dict:
    config, _ = load_configuration(config_path)
    documents = _load_documents(config)
    scene_rows, job_rows = _scene_and_job_indexes(documents)
    allowed_ids = {trajectory for trajectory, job in job_rows.items()
                   if job.get("scene_id") in scene_rows}
    allowed_ids.update(_corrected_original_capture_ids(config, job_rows))
    optional_ids = {trajectory for trajectory, job in job_rows.items()
                    if job.get("status") == "optional_authorized_backfill_only"}

    if include_optional_backfill:
        allowed_ids.update(optional_ids)

    if trajectory_id not in allowed_ids:
        raise ValueError(
            "Capture is restricted to the twelve declared new-scene trajectories; "
            "enable the explicit backfill flag for DynamicOcclusion lateral-pan",
        )

    experiment_id = str(config["experiments"]["input_and_reference"])
    key = f"{trajectory_id}__capture_reference_attempt{int(attempt_number):03d}"
    unit_root, state_path = _unit_paths(config, experiment_id, key)
    state = _read_unit_state(state_path)

    if state and state.get("status") == "VALIDATED":
        manifest_path = Path(state.get("input_manifest", ""))
        complete_path = Path(state.get("generation_complete", ""))

        if (not manifest_path.is_file() or not complete_path.is_file()
            or sha256_file(manifest_path) != state.get("input_manifest_sha256")
            or sha256_file(complete_path) != state.get("generation_complete_sha256")):
            raise ValueError("Previously validated capture package is missing or changed")

        return {"status": "REUSED_VALIDATED", "unit_key": key}

    if state and state.get("status") == "RUNNING":
        raise RuntimeError("Capture is marked RUNNING; inspect Mogwai before resolving this checkpoint")

    if state and state.get("status") == "FAILED" and not retry_failed:
        raise RuntimeError("Failed capture attempt is preserved; retry only with a new attempt number")

    if state and state.get("status") == "COMPLETED":
        raise RuntimeError("Completed capture must be validated through its generation manifest before reuse")

    attempt_dir = unit_root / "attempts" / "capture"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    attempt_record = {
        "attempt": int(attempt_number),
        "status": "RUNNING",
        "started_utc": utc_now(),
        "directory": str(attempt_dir.resolve()),
    }
    attempts = list(state.get("attempts", [])) if state else []
    attempts.append(attempt_record)
    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "RUNNING", "unit_key": key,
        "experiment_id": experiment_id, "experiment_kind": "capture", "trajectory_id": trajectory_id,
        "started_by_pid": os.getpid(), "attempts": attempts
    })

    try:
        from .execution import execute_trajectory
        result = execute_trajectory(trajectory_id, config_path=_rooted(config["dataset_config"]), jobs_path=_rooted(
            config["generation_jobs"]), attempt_id=int(attempt_number))
        manifest_path = Path(result["input_manifest"])
        complete_path = Path(result["generation_complete"])

        if result.get("status") != "COMPLETE" or not manifest_path.is_file() or not complete_path.is_file():
            raise ValueError("Capture package did not produce complete dataset manifests")

        complete = json.loads(complete_path.read_text(encoding="utf-8"))

        if complete.get("status") != "COMPLETE" or complete.get("input_manifest_sha256") != sha256_file(manifest_path):
            raise ValueError("Capture generation manifest failed completion/hash validation")

        for path_text, digest in complete.get("artifact_sha256", {}).items():
            path = Path(path_text)

            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Captured artifact is missing or hash-invalid: {path}")

        attempt_record.update({
            "status": "VALIDATED", "finished_utc": utc_now(),
            "input_manifest": str(manifest_path.resolve()), "input_manifest_sha256": sha256_file(manifest_path),
            "generation_complete": str(complete_path.resolve()), "generation_complete_sha256": sha256_file(complete_path)
        })
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "VALIDATED", "unit_key": key,
            "experiment_id": experiment_id, "experiment_kind": "capture", "trajectory_id": trajectory_id,
            "attempts": attempts, "input_manifest": str(manifest_path.resolve()),
            "input_manifest_sha256": sha256_file(manifest_path), "generation_complete": str(complete_path.resolve()),
            "generation_complete_sha256": sha256_file(complete_path), "validated_utc": utc_now()
        })
        return {**result, "checkpoint_status": "VALIDATED", "unit_key": key}
    except Exception as exc:
        attempt_record.update(
            {"status": "FAILED", "finished_utc": utc_now(), "error_type": type(exc).__name__, "error": str(exc)},
        )
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "FAILED", "unit_key": key,
            "experiment_id": experiment_id, "experiment_kind": "capture", "trajectory_id": trajectory_id,
            "attempts": attempts
        })
        raise


def validate_unit(config_path: Path, unit_key: str, experiment_id: str | None = None) -> dict:
    config, _ = load_configuration(config_path)
    checkpoint_root = _experiment_root(config) / "runner" / "checkpoints"

    if experiment_id is not None:
        allowed = set(map(str, config["experiments"].values()))

        if experiment_id not in allowed:
            raise ValueError(f"Unknown isolated experiment ID for unit validation: {experiment_id}")

        matches = [checkpoint_root / experiment_id / "units" / unit_key / "unit_state.json"]
        matches = [path for path in matches if path.is_file()]
    else:
        matches = list(checkpoint_root.glob(f"*/units/{unit_key}/unit_state.json"))

    if len(matches) != 1:
        raise ValueError(f"Expected one checkpoint for {unit_key}, found {len(matches)}")

    state_path = matches[0]
    state = _read_unit_state(state_path)

    if not state or state.get("status") != "COMPLETED":
        raise ValueError(f"Only COMPLETED units can be validated: {unit_key}")

    summary_path = Path(state["summary_path"])

    if sha256_file(summary_path) != state["summary_sha256"]:
        raise ValueError("Worker summary hash mismatch")

    _validate_worker_summary(
        summary_path,
        state["unit_fingerprint"],
        state.get("experiment_kind") == "timing",
    )
    state["status"] = "VALIDATED"
    state["validated_utc"] = utc_now()
    _write_unit_state(state_path, state)
    return {"status": "VALIDATED", "unit_key": unit_key, "summary": str(summary_path)}


def resolve_stale_unit(
    config_path: Path,
    unit_key: str,
    reason: str,
    process_confirmed_exited: bool,
) -> dict:
    if not process_confirmed_exited:
        raise PermissionError(
            "A RUNNING checkpoint may be failed only after confirming its native/worker process exited",
        )

    config, _ = load_configuration(config_path)
    root = _experiment_root(config) / "runner" / "checkpoints"
    matches = list(root.glob(f"*/units/{unit_key}/unit_state.json"))

    if len(matches) != 1:
        raise ValueError(f"Expected one checkpoint for {unit_key}, found {len(matches)}")

    state_path = matches[0]
    state = _read_unit_state(state_path)

    if state is None:
        raise ValueError(f"Checkpoint state is unreadable: {state_path}")

    if state.get("status") != "RUNNING":
        raise ValueError(f"Only RUNNING checkpoints can be explicitly resolved: {unit_key}")

    state["status"] = "FAILED"
    state["stale_resolution"] = {"reason": reason, "process_confirmed_exited": True, "resolved_utc": utc_now()}
    attempts = state.get("attempts", [])

    if attempts and attempts[-1].get("status") == "RUNNING":
        attempts[-1].update(
            {"status": "FAILED", "finished_utc": utc_now()},
        )

    state["attempts"] = attempts
    _write_unit_state(state_path, state)
    return {
        "status": "FAILED_EXPLICITLY_RESOLVED", "unit_key": unit_key,
        "state_path": str(state_path.resolve()), "reason": reason
    }
