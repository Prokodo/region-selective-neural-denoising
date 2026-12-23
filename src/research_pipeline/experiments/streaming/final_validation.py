import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ...data.catalog import load_yaml
from ...core.io import atomic_write_json, sha256_file, utc_now
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir

from ...core.checkpoints import phase as _phase, valid_attempt as _valid_attempt, write_state as _write_state
from ...core.provenance import fingerprint as _fingerprint
from ...core.worker_execution import launch_unit as _launch_unit
from ...data.generation import read_exr_rgb
from ...denoising.native_runtime import read_pfm


ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = ROOT / "configs" / "streaming" / "confirmatory_validation.yaml"
EXPERIMENT_ID = "denoising_independent_pilot_79f6192b19f8"



def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    tmp = path.with_name(f".{path.name}.{hashlib.sha256(str(rows).encode()).hexdigest()[:10]}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})
        stream.flush()
    tmp.replace(path)


def _csv_value(value):
    if value is None:
        return ""

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    if isinstance(value, bool):
        return "true" if value else "false"

    return value


def _read_csv(path_text: str | Path) -> list[dict]:
    path = Path(path_text)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _latest_final_records(exp_dir: Path, design_fingerprint: str) -> list[tuple[str, dict, dict]]:
    state: dict[str, Any] = json.loads(
        (exp_dir / "checkpoints" / "run_state.json").read_text(encoding="utf-8"),
    )
    result = []
    prefix = "streaming_final_validation:"
    units = state.get("units", {})

    if not isinstance(units, dict):
        return result

    for state_key, unit_state in sorted(units.items(), key=lambda item: str(item[0])):
        if not isinstance(state_key, str) or not state_key.startswith(prefix) or not isinstance(unit_state, dict):
            continue

        attempts = unit_state.get("attempts", [])

        if not isinstance(attempts, list):
            continue

        for attempt in reversed(attempts):
            if not _valid_attempt(attempt, attempt.get("fingerprint", "")):
                continue
            record_path = Path(attempt["record_path"])
            record = json.loads(record_path.read_text(encoding="utf-8"))

            if record.get("status") != "COMPLETE" or record.get("design_fingerprint") != design_fingerprint:
                continue
            result.append((state_key[len(prefix):], record, attempt))
            break
    return result


def _valid_reference_state(exp_dir: Path) -> tuple[dict, dict, dict]:
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {exp_dir.name}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for phase in ("quality_limit_validation", "denoiser_error_decomposition"):
        if state.get("phases", {}).get(phase, {}).get("status") != "VALIDATED_REFERENCE":
            raise ValueError(f"Final streaming validation requires {phase}=VALIDATED_REFERENCE")
    return metadata, state, load_yaml(exp_dir / "config.yaml")


def _prepare_design(
    exp_dir: Path,
    state: dict,
    base_config: dict,
    final_config: dict,
    smoke_only: bool,
) -> tuple[dict, dict, Path, dict]:
    from ..diagnostics.gpu_cost_study import _cuda_runtime_path
    from .study import (_trajectory_sources, STUDY_CONFIG_PATH, MANIFEST_PATH,
                        _job_base)

    stream_config = load_yaml(STUDY_CONFIG_PATH)
    manifest = load_yaml(MANIFEST_PATH)["datasets"]
    quality_design_path = (
        exp_dir / "checkpoints" / "quality_limit_validation_design.json"
    )
    quality_design = json.loads(quality_design_path.read_text(encoding="utf-8"))
    dataset_ids = list(map(str, final_config["data"]["dataset_ids"]))
    trajectories = {
        dataset_id: _trajectory_sources(
            exp_dir,
            state,
            manifest,
            stream_config,
            dataset_id,
        )
        for dataset_id in dataset_ids
    }

    if (
        len(trajectories) != 6
        or len({t["scene_id"] for t in trajectories.values()}) != 3
        or any(len(t["frames"]) != 16 for t in trajectories.values())
    ):
        raise ValueError("Final validation requires the six registered 16-frame trajectories across three scenes")

    oidn_implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(base_config["oidn"].get("binary_dir"), ROOT)
    cudart_path = _cuda_runtime_path()
    runtime_files = [
        binary_dir / "OpenImageDenoise.dll",
        binary_dir / "OpenImageDenoise_device_cuda.dll",
        cudart_path,
    ]

    if any(not path.is_file() for path in runtime_files):
        raise FileNotFoundError("The configured OIDN and CUDA runtime files are incomplete")
    runtime = {
        "oidn_implementation": oidn_implementation, "binary_dir": str(binary_dir.resolve()),
        "cudart_path": str(cudart_path.resolve()),
        "quality": int(base_config["oidn"].get("quality_enum", 6)),
        "input_scale": float(base_config["oidn"].get("input_scale", 1.0)),
        "runtime_hashes": {
            str(path.resolve()): sha256_file(path)
            for path in runtime_files
        },
    }
    worker = ROOT / "src" / "research_pipeline" / "workers/streaming.py"
    source_files = [
        CONFIG_PATH,
        STUDY_CONFIG_PATH,
        ROOT / "research.py",
        ROOT / "src" / "research_pipeline" / "workers/streaming.py",
        Path(__file__).resolve(),
        ROOT / "src" / "research_pipeline" / "workers/gpu_cost.py",
        ROOT / "src" / "research_pipeline" / "denoising/native_runtime.py",
        ROOT / "src" / "research_pipeline" / "analysis/metrics.py",
        ROOT / "src" / "research_pipeline" / "scheduling/region_selection.py",
        ROOT / "configs" / "validation" / "quality_limits.yaml",
        MANIFEST_PATH,
    ]
    source_hashes: dict[str, str] = {
        str(path.resolve()): sha256_file(path)
        for path in source_files
        if path.is_file()
    }
    runtime_hashes = runtime.get("runtime_hashes", {})

    if isinstance(runtime_hashes, dict):
        source_hashes.update({str(path): str(digest) for path, digest in runtime_hashes.items()})
    source_hashes[oidn_implementation["path"]] = oidn_implementation["sha256"]
    input_hashes = {
        dataset_id: trajectory["input_frame_hashes"]
        for dataset_id, trajectory in trajectories.items()
    }
    nsight = {"nsys": shutil.which("nsys"), "ncu": shutil.which("ncu")}
    design = {
        "schema": "research_streaming_final_validation_design_v1",
        "experiment_id": exp_dir.name,
        "created_utc": utc_now(),
        "protocol_frozen_before_new_measurement": True,
        "configuration": final_config,
        "source_hashes": source_hashes,
        "input_hashes_by_trajectory": input_hashes,
        "trajectory_design": [
            {
                key: value
                for key, value in trajectory.items()
                if key not in (
                    "input_paths",
                    "input_frame_hashes",
                    "dataset_validation",
                    "source_hashes",
                    "predictor_model",
                )
            }
            for trajectory in trajectories.values()
        ],
        "runtime": runtime,
        "gpu_tools": nsight,
        "measurement": {
            "lifecycle": (
                "persistent OIDN device and per-shape/per-concurrent-slot "
                "filter+buffer reuse"
            ),
            "slot_key": (
                "actual width x height plus ordinal among same-shaped regions "
                "in each batch; never shares a mutable slot concurrently"
            ),
            "configuration_pairing": (
                "FullRUN and each policy/K use the same trajectory, frame order, process replicate seed and "
                "OIDN parameters; AgeMotion branches select the same cores at both halos or the worker fails."
            ),
            "pipeline_latency": (
                "ready host AOV arrays through decision, extraction, input update, required synchronization, "
                "OIDN, readback, and host composition; disk reads excluded."
            ),
            "gpu_resident_wall": "synchronized GPU inputs through execute, synchronization, readback, and composition.",
            "cuda_events": (
                "events bracket OIDN execute calls on the exact external CUDA "
                "stream; not an isolated kernel-time sum."
            ),
            "quality": (
                "per-frame global pixel-weighted linear HDR RGB MSE/RMSE "
                "against the hash-validated mean of two independent "
                "PathTracer 64-SPP renders."
            ),
            "primary_process_repetitions": int(final_config["execution"]["process_repetitions"]),
            "replication_unit": (
                "separate worker process nested within one of six fixed "
                "trajectories; trajectories/frames are not independent scenes."
            ),
            "smoke_only": bool(smoke_only),
            "wddm": (
                "nvidia-smi snapshots cannot prove exclusive GPU access; "
                "timing remains EXPLORATORY if other WDDM contexts are present."
            ),
        },
    }
    design["design_fingerprint"] = _fingerprint({k: v for k, v in design.items() if k != "created_utc"})
    design_path = exp_dir / "checkpoints" / "streaming_final_validation_design.json"

    if design_path.is_file():
        old = json.loads(design_path.read_text(encoding="utf-8"))
        if old.get("design_fingerprint") != design["design_fingerprint"]:
            archive = design_path.with_name(
                "streaming_final_validation_design_"
                f"{old.get('design_fingerprint', 'unknown')[:12]}.json"
            )
            if not archive.exists():
                atomic_write_json(archive, old)
            atomic_write_json(design_path, design)
    else:
        atomic_write_json(design_path, design)
    return trajectories, runtime, worker, {
        "design": design, "design_path": design_path,
        "source_hashes": source_hashes, "stream_config": stream_config,
        "job_base": _job_base
    }


def run_streaming_final_validation(
    experiment_id: str = EXPERIMENT_ID,
    force: bool = False,
    smoke_only: bool = False,
) -> tuple[int, dict]:

    exp_dir = ROOT / "results" / experiment_id
    metadata, state, base_config = _valid_reference_state(exp_dir)
    final_config = load_yaml(CONFIG_PATH)
    trajectories, runtime, worker, prep = _prepare_design(
        exp_dir,
        state,
        base_config,
        final_config,
        smoke_only,
    )
    design = prep["design"]
    design_fingerprint = design["design_fingerprint"]
    process_repetitions = 1 if smoke_only else int(final_config["execution"]["process_repetitions"])
    policies = list(final_config["execution"]["policies"])
    target_ids = list(trajectories)

    if smoke_only:
        target_ids = [key for key, value in trajectories.items()
                      if value["scene_id"] == "Arcade" and value["sequence_type"] == "camera_cut"][:1]
    jobs = []
    for dataset_id in target_ids:
        trajectory = trajectories[dataset_id]
        for replicate in range(1, process_repetitions + 1):
            for spec in policies:
                policy = str(spec["policy"])
                budget = int(spec["budget_regions"])
                unit_key = f"{dataset_id}_{policy}_k{budget}_rep{replicate}"
                job = prep['job_base'](
                    trajectory,
                    runtime,
                    prep['stream_config'],
                    design_fingerprint,
                    exp_dir / 'measurements' / 'streaming_final_validation' / unit_key,
                    replicate,
                )
                job.update({
                    "lifecycle": str(final_config["execution"]["optimized_lifecycle"]),
                    "filter_sharing_mode": str(final_config["execution"]["filter_sharing_mode"]),
                    "implementation_variant": str(final_config["execution"]["implementation_variant"]),
                    "replay_mode": "actual_streaming", "policy": policy, "budget_regions": budget,
                    "budgets_regions": [1, 4, 8], "warmup_groups": int(final_config["execution"]["warmup_groups"]),
                    "sample_frames": (list(map(int, final_config["execution"]["sample_frames"]))
                                      if replicate == 1 else []),
                    "verify_frame": int(final_config["execution"]["verify_frame"]),
                    "seed": int(final_config["execution"]["random_seed"]) + replicate - 1,
                    "measurement_order_seed": int(final_config["execution"]["random_seed"]) + 971 * replicate,
                    "timeout_seconds": int(final_config["execution"]["timeout_seconds"]),
                    "final_design_fingerprint": design_fingerprint,
                })
                payload = {
                    "job": job, "design_fingerprint": design_fingerprint,
                    "runner_implementation": final_config["execution"]["implementation_variant"],
                    "worker_sha256": sha256_file(worker),
                    "source_hashes": prep["source_hashes"],
                    "input_hashes": trajectory["input_frame_hashes"],
                    "reference_sha256": trajectory["dataset_validation"].get("reference_hashes"),
                    "predictor_model_sha256": trajectory.get("predictor_model_sha256"),
                }
                jobs.append((unit_key, job, payload))

    if bool(final_config["execution"].get("randomized_process_order", True)):
        random.Random(int(final_config["execution"]["random_seed"])).shuffle(jobs)

    state.setdefault("phases", {})
    failures = []
    reused = 0
    completed = 0
    _phase(state, "streaming_final_validation", "RUNNING",
        f"Running/resuming {len(jobs)} randomized process units with compatible-shape OIDN filter reuse.",
        design_fingerprint=design_fingerprint, smoke_only=smoke_only,
        process_repetitions=process_repetitions, planned_process_units=len(jobs),
        data_status="VALIDATED_REFERENCE", timing_status="EXPLORATORY_WDDM")
    _write_state(exp_dir / "checkpoints" / "run_state.json", state)
    for index, (unit_key, job, payload) in enumerate(jobs, start=1):
        record, info = _launch_unit(exp_dir, state, "streaming_final_validation", unit_key, worker, job, payload, force)
        reused += int(bool(info.get("reused")))

        if record is None:
            failure = {
                "unit_key": unit_key, "attempt": info.get("attempt", {}).get("attempt_id"),
                "failure": info.get("attempt", {}).get("failure")
            }
            failures.append(failure)
            _phase(state, "streaming_final_validation", "INCOMPLETE" if completed else "BLOCKED",
                f"Worker {unit_key} failed; earlier successful process units remain checkpointed.",
                design_fingerprint=design_fingerprint, completed_process_units=completed,
                planned_process_units=len(jobs), failures=failures, stopped_at=unit_key,
                smoke_only=smoke_only, data_status="VALIDATED_REFERENCE", timing_status="INCOMPLETE")
            _write_state(exp_dir / "checkpoints" / "run_state.json", state)
            break
        completed += 1
        parity = record.get("parity_validation", {})

        parity_status = parity.get("status")
        accepted_parity_statuses = (
            "PASS",
            "MATCHES_AUDITED_DEFAULT_RUNNER_BY_IMPLEMENTATION",
        )
        if (
            record.get("parity_failure_count", 0)
            or parity_status not in accepted_parity_statuses
        ):
            failures.append(
                {
                    "unit_key": unit_key,
                    "failure": "persistent filter reuse failed fresh-filter parity",
                    "parity_validation": parity,
                },
            )
            _phase(state, "streaming_final_validation", "INCONCLUSIVE",
                f"Numerical parity failed in {unit_key}; timing results are not accepted as validated runner output.",
                design_fingerprint=design_fingerprint, completed_process_units=completed,
                planned_process_units=len(jobs), failures=failures, stopped_at=unit_key,
                smoke_only=smoke_only, data_status="INCONCLUSIVE", timing_status="INCOMPLETE")
            _write_state(exp_dir / "checkpoints" / "run_state.json", state)
            break

        if index % 3 == 0 or index == len(jobs):
            _phase(state, "streaming_final_validation", "RUNNING",
                f"Completed {index}/{len(jobs)} process units; independent references, action pairing, and runner parity are checked per unit.",
                design_fingerprint=design_fingerprint, completed_process_units=completed,
                planned_process_units=len(jobs), failures=failures,
                smoke_only=smoke_only, data_status="VALIDATED_REFERENCE", timing_status="EXPLORATORY_WDDM")
            _write_state(exp_dir / "checkpoints" / "run_state.json", state)

    if failures:
        phase_status = "INCOMPLETE" if completed else "BLOCKED"
        has_parity_failure = any(
            "parity" in failure.get("failure", "")
            for failure in failures
        )
        data_status = (
            "INCONCLUSIVE" if has_parity_failure else "VALIDATED_REFERENCE"
        )
    elif smoke_only:
        phase_status, data_status = "INCOMPLETE", "VALIDATED_REFERENCE"
    else:
        phase_status, data_status = "EXPLORATORY", "VALIDATED_REFERENCE"

    if not failures:
        _phase(state, "streaming_final_validation", phase_status, "",
            design_fingerprint=design_fingerprint, completed_process_units=completed,
            planned_process_units=len(jobs), process_repetitions=process_repetitions,
            failures=failures, smoke_only=smoke_only, data_status=data_status,
            timing_status="EXPLORATORY_WDDM")
    _write_state(exp_dir / "checkpoints" / "run_state.json", state)
    report = build_streaming_final_validation_report(exp_dir, design)
    result = {
        "experiment_id": experiment_id, "status": phase_status,
        "completed_process_units": completed, "planned_process_units": len(jobs),
        "reused_units": reused, "failures": failures,
        "design_fingerprint": design_fingerprint,
        "timing_validity": "EXPLORATORY_WDDM",
        "quality_validity": data_status,
        "summary": report
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if not failures else 2), result


def _median_or_none(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(median(clean)) if clean else None


def _percentile(values: list[float], fraction: float) -> float | None:
    clean = sorted(
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    )
    if not clean:
        return None
    return float(np.quantile(clean, fraction, method="linear"))


def _process_table(records: list[tuple[str, dict, dict]]) -> dict:
    timing_rows, quality_rows, action_rows, process_rows = [], [], [], []
    first_frame_rows, warmup_rows = [], []
    for unit_key, record, attempt in records:
        common = {
            "unit_key": unit_key, "attempt_id": attempt["attempt_id"],
            "dataset_id": record["dataset_id"], "scene_id": record["scene_id"],
            "sequence_id": record["sequence_id"], "sequence_type": record["sequence_type"],
            "policy": record["policy"], "budget_regions": record.get("budget_regions"),
            "replicate": record["replicate"], "runner": record["lifecycle"],
            "implementation_variant": record.get("implementation_variant"),
            "design_fingerprint": record.get("design_fingerprint"),
            "quality_validity": "VALIDATED_REFERENCE" if record.get("independent_reference_available") else "BLOCKED",
            "timing_validity": "EXPLORATORY_WDDM"
        }
        for row in _read_csv(record["stage_log"]):
            timing_rows.append({**common, **row})

        for row in _read_csv(record["quality_log"]):
            quality_rows.append({**common, **row})

        for row in _read_csv(record["action_log"]):
            action_rows.append({**common, **row})
        env = record.get("environment", {})
        gpu_before = record.get("gpu_snapshots", {}).get("before", {})
        gpu_after = record.get("gpu_snapshots", {}).get("after", {})
        process_rows.append({
            **common,
            "parity_status": record.get("parity_validation", {}).get("status"),
            "parity_failure_count": record.get("parity_failure_count"),
            "filter_lifecycle": record.get("filter_lifecycle"),
            "gpu_environment_classification": env.get("classification"),
            "wddm": gpu_before.get("driver_model_is_wddm"),
            "gpu_before": gpu_before.get("gpu_csv"),
            "gpu_after": gpu_after.get("gpu_csv"),
            "other_gpu_contexts_observed": bool(gpu_before.get("compute_process_csv")),
            "process_id": record.get("pid"),
            "captured_utc": record.get("captured_utc"),
            "record_sha256": attempt.get("record_sha256"),
            "status": record.get("status"),
        })
        first_frame = record.get("first_frame", {})
        if first_frame:
            first_frame_rows.append({
                **common, **{
                    key: first_frame.get(key) for key in (
                        "first_frame_pipeline_ms", "first_frame_total_with_device_setup_ms",
                        "first_frame_gpu_resident_wall_ms", "first_frame_cuda_event_elapsed_ms",
                        "first_frame_aov_disk_io_ms", "first_frame_reference_disk_io_ms",
                        "device_setup_wall_ms", "cuda_stream_setup_wall_ms", "streaming_frames"
                    )
                }, "first_frame_cache_sha256": first_frame.get("first_frame_cache_sha256")
            })
            for warmup in first_frame.get("warmup_groups", []):
                warmup_rows.append({
                    **common,
                    "halo_each_side_pixels": warmup.get("halo_each_side_pixels"),
                    "warmup_wall_ms": warmup.get("warmup_wall_ms"),
                    "warmup_prepare_wall_ms": warmup.get("warmup_prepare_wall_ms"),
                    "warmup_execute_sync_wall_ms": warmup.get("warmup_execute_sync_wall_ms"),
                    "warmup_readback_wall_ms": warmup.get("warmup_readback_wall_ms"),
                    "warmup_cuda_event_elapsed_ms": warmup.get("warmup_cuda_event_elapsed_ms"),
                    "stage_delta_ms": warmup.get("stage_delta_ms"),
                })
    return {
        "timing": timing_rows, "quality": quality_rows, "actions": action_rows,
        "processes": process_rows, "first_frames": first_frame_rows, "warmups": warmup_rows
    }


def _compute_paired_metrics(
    timing_rows: list[dict],
    quality_rows: list[dict],
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], list[dict]]:
    full_timing = {}
    for row in timing_rows:
        if str(row.get("policy")) != "FullRUN":
            continue
        key = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], int(row["frame"]),
            int(row["replicate"]), str(row["runner"]), str(row["implementation_variant"])
        )
        full_timing[key] = row

    ratios_by_process = defaultdict(list)
    timing_by_process = defaultdict(list)
    paired_timing = []
    for row in timing_rows:
        if str(row.get("policy")) == "FullRUN":
            continue
        key = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], int(row["frame"]),
            int(row["replicate"]), str(row["runner"]), str(row["implementation_variant"])
        )
        full = full_timing.get(key)

        if not full:
            continue
        halo = int(row["halo_each_side_pixels"])
        budget = int(row["budget_regions"])
        policy = str(row["policy"])
        regional = float(row["pipeline_latency_ms"])
        base = float(full["pipeline_latency_ms"])
        speedup = base / regional if regional > 0 else None
        group = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], policy, budget, halo,
            int(row["replicate"]), row["runner"], row["implementation_variant"]
        )

        if speedup is not None:
            ratios_by_process[group].append(speedup)
        timing_by_process[group].append({
            "regional_pipeline_ms": regional,
            "fullrun_pipeline_ms": base,
            "regional_gpu_resident_ms": _to_float(row.get("gpu_resident_wall_ms")),
            "fullrun_gpu_resident_ms": _to_float(full.get("gpu_resident_wall_ms")),
            "regional_cuda_event_ms": _to_float(row.get("cuda_event_elapsed_ms")),
            "fullrun_cuda_event_ms": _to_float(full.get("cuda_event_elapsed_ms"))
        })
        paired_timing.append({
            "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
            "sequence_id": row["sequence_id"], "frame": row["frame"],
            "policy": policy, "budget_regions": budget, "halo_each_side_pixels": halo,
            "replicate": int(row["replicate"]), "runner": row["runner"],
            "implementation_variant": row["implementation_variant"],
            "regional_pipeline_latency_ms": regional, "fullrun_pipeline_latency_ms": base,
            "paired_pipeline_speedup": speedup,
            "regional_gpu_resident_latency_ms": _to_float(row.get("gpu_resident_wall_ms")),
            "fullrun_gpu_resident_latency_ms": _to_float(full.get("gpu_resident_wall_ms")),
            "pair_key": "|".join(map(str, key)), "timing_validity": "EXPLORATORY_WDDM"
        })

    process_timing = []
    for key, values in sorted(timing_by_process.items(), key=lambda item: tuple(map(str, item[0]))):
        summary = {name: _median_or_none([v[name] for v in values]) for name in values[0]}
        ratios = ratios_by_process[key]
        process_timing.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "policy": key[3], "budget_regions": key[4], "halo_each_side_pixels": key[5],
            "replicate": key[6], "runner": key[7], "implementation_variant": key[8],
            **summary, "process_median_paired_speedup": _median_or_none(ratios),
            "paired_frame_count": len(values), "timing_validity": "EXPLORATORY_WDDM"
        })
    group_timing = defaultdict(list)
    for row in process_timing:
        group = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], row["policy"],
            row["budget_regions"], row["halo_each_side_pixels"], row["runner"], row["implementation_variant"]
        )
        group_timing[group].append(row)
    timing_summary = []
    for key, values in sorted(group_timing.items(), key=lambda item: tuple(map(str, item[0]))):
        process_speedups = [
            value["process_median_paired_speedup"]
            for value in values
        ]
        regional_pipeline = [value["regional_pipeline_ms"] for value in values]
        fullrun_pipeline = [value["fullrun_pipeline_ms"] for value in values]
        regional_gpu = [value["regional_gpu_resident_ms"] for value in values]
        fullrun_gpu = [value["fullrun_gpu_resident_ms"] for value in values]
        timing_summary.append(
            {
                "dataset_id": key[0],
                "scene_id": key[1],
                "sequence_id": key[2],
                "policy": key[3],
                "budget_regions": key[4],
                "halo_each_side_pixels": key[5],
                "runner": key[6],
                "implementation_variant": key[7],
                "process_repetitions": len(values),
                "regional_pipeline_p50_across_process_medians_ms": (
                    _median_or_none(regional_pipeline)
                ),
                "regional_pipeline_p10_ms": _percentile(regional_pipeline, 0.10),
                "regional_pipeline_p90_ms": _percentile(regional_pipeline, 0.90),
                "fullrun_pipeline_p50_across_paired_process_medians_ms": (
                    _median_or_none(fullrun_pipeline)
                ),
                "regional_gpu_resident_p50_ms": _median_or_none(regional_gpu),
                "fullrun_gpu_resident_p50_ms": _median_or_none(fullrun_gpu),
                "paired_speedup_median_of_process_medians": (
                    _median_or_none(process_speedups)
                ),
                "paired_speedup_p10_across_processes": (
                    _percentile(process_speedups, 0.10)
                ),
                "paired_speedup_p90_across_processes": (
                    _percentile(process_speedups, 0.90)
                ),
                "frames_per_process": int(
                    median(value["paired_frame_count"] for value in values),
                ),
                "timing_validity": "EXPLORATORY_WDDM",
            },
        )

    # Pixel-weighted sequence RMSE is sqrt(mean of per-frame global MSE); pair on
    # dataset, scene, trajectory, frame and process repetition before aggregating.
    quality_by = defaultdict(dict)
    for row in quality_rows:
        try:
            frame = int(row["frame"])
            mse = float(row["mse"])
            replicate = int(row["replicate"])
        except (KeyError, ValueError, TypeError):
            continue

        if not math.isfinite(mse):
            continue
        halo_raw = str(row.get("halo_each_side_pixels", ""))
        key = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], str(row["policy"]),
            int(row["budget_regions"]) if str(row.get("budget_regions", "")).isdigit() else 1,
            replicate, str(row["runner"]), str(row["implementation_variant"])
        )
        halo = halo_raw
        quality_by[key][(frame, halo)] = mse

    full_quality_by_process = {}
    for key, values in quality_by.items():
        if key[3] == "FullRUN":
            per_frame = {frame: mse for (frame, halo), mse in values.items() if halo == "all"}
            full_quality_by_process[key[:3] + (key[5], key[6], key[7])] = per_frame
    quality_process_rows = []
    quality_frames = []
    for key, values in quality_by.items():
        if key[3] == "FullRUN":
            continue
        dataset_id, scene_id, sequence_id, policy, budget, replicate, runner, variant = key
        full_key = (dataset_id, scene_id, sequence_id, replicate, runner, variant)
        full_frames = full_quality_by_process.get(full_key, {})
        for halo in ("48", "96"):
            first_frame = min((frame for frame, _ in values), default=-1)
            regional_frames = {
                frame: mse
                for (frame, current_halo), mse in values.items()
                if current_halo == halo
                or (frame == first_frame and current_halo == "all")
            }
            # The initial frame is a shared FullRUN state labeled "all"; include it in both branches.
            for frame, regional_mse in sorted(regional_frames.items()):
                full_mse = full_frames.get(frame)
                if full_mse is None:
                    continue
                quality_frames.append({
                    "dataset_id": dataset_id, "scene_id": scene_id,
                    "sequence_id": sequence_id, "policy": policy,
                    "budget_regions": budget, "halo_each_side_pixels": int(halo),
                    "replicate": replicate, "runner": runner,
                    "implementation_variant": variant, "frame": frame,
                    "regional_mse": regional_mse, "regional_rmse": math.sqrt(max(regional_mse, 0.0)),
                    "fullrun_mse": full_mse, "fullrun_rmse": math.sqrt(max(full_mse, 0.0)),
                    "delta_rmse_vs_fullrun": (
                        math.sqrt(max(regional_mse, 0.0))
                        - math.sqrt(max(full_mse, 0.0))
                    ),
                    "quality_validity": "VALIDATED_REFERENCE"
                })
            matched = [row for row in quality_frames if row["dataset_id"] == dataset_id
                       and row["sequence_id"] == sequence_id and row["policy"] == policy
                       and row["budget_regions"] == budget and row["replicate"] == replicate
                       and row["runner"] == runner and row["implementation_variant"] == variant
                       and row["halo_each_side_pixels"] == int(halo)]
            if not matched:
                continue
            reg_mse = _median_or_none([x["regional_mse"] for x in matched])
            full_mse = _median_or_none([x["fullrun_mse"] for x in matched])
            reg_rmse = math.sqrt(max(float(np.mean([x["regional_mse"] for x in matched])), 0.0))
            full_rmse = math.sqrt(max(float(np.mean([x["fullrun_mse"] for x in matched])), 0.0))
            deltas = [x["delta_rmse_vs_fullrun"] for x in matched]
            quality_process_rows.append({
                "dataset_id": dataset_id, "scene_id": scene_id,
                "sequence_id": sequence_id, "policy": policy,
                "budget_regions": budget, "halo_each_side_pixels": int(halo),
                "replicate": replicate, "runner": runner,
                "implementation_variant": variant,
                "sequence_rmse_vs_reference": reg_rmse,
                "fullrun_sequence_rmse_vs_reference": full_rmse,
                "delta_sequence_rmse_vs_fullrun": reg_rmse - full_rmse,
                "relative_delta_sequence_rmse_percent": (
                    (reg_rmse / full_rmse - 1.0) * 100.0
                    if full_rmse > 1e-12
                    else None
                ),
                "worst_frame_delta_rmse": max(deltas),
                "matched_frames": len(matched), "quality_validity": "VALIDATED_REFERENCE"
            })
    qgroups = defaultdict(list)
    for row in quality_process_rows:
        group = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], row["policy"],
            row["budget_regions"], row["halo_each_side_pixels"], row["runner"], row["implementation_variant"]
        )
        qgroups[group].append(row)
    quality_summary = []
    for key, values in sorted(qgroups.items(), key=lambda item: tuple(map(str, item[0]))):
        quality_summary.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "policy": key[3], "budget_regions": key[4], "halo_each_side_pixels": key[5],
            "runner": key[6], "implementation_variant": key[7],
            "process_repetitions": len(values),
            "regional_sequence_rmse_median": _median_or_none([v["sequence_rmse_vs_reference"] for v in values]),
            "fullrun_sequence_rmse_median": _median_or_none([v["fullrun_sequence_rmse_vs_reference"] for v in values]),
            "delta_sequence_rmse_median": _median_or_none([v["delta_sequence_rmse_vs_fullrun"] for v in values]),
            'relative_delta_rmse_percent_median': _median_or_none(
                [
                    v['relative_delta_sequence_rmse_percent']
                    for v in values
                    if v['relative_delta_sequence_rmse_percent'] is not None
                ]
            ),
            "worst_frame_delta_rmse_median": _median_or_none([v["worst_frame_delta_rmse"] for v in values]),
            "quality_validity": "VALIDATED_REFERENCE"
        })
    return paired_timing, process_timing, timing_summary, quality_summary, quality_frames, quality_process_rows


def _to_float(value):
    if value in (None, ""):
        return None

    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _historical_runner_rows(exp_dir: Path) -> list[dict]:
    path = exp_dir / "reports" / "streaming_feasibility" / "tables" / "streaming_existing_vs_persistent_source.csv"
    if not path.is_file():
        return []
    rows = []
    for row in _read_csv(path):
        if row.get("replay_mode") != "actual_streaming" or row.get("policy") != "AgeMotion":
            continue
        rows.append({
            **row, "dataset_id": "recovered_from_legacy_scene_sequence_key",
            "timing_validity": "EXPLORATORY_WDDM_HISTORICAL"
        })
    return rows


def _figure_outputs(
    root: Path,
    design: dict,
    timing_summary: list[dict],
    quality_summary: list[dict],
    quality_frames: list[dict],
    process_rows: list[dict],
    first_frame_rows: list[dict],
    warmup_rows: list[dict],
) -> list[dict]:
    figures = root / "figures"
    metadata_dir = root / "metadata"
    tables = root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    qmap = {(
                r["dataset_id"], r["scene_id"], r["sequence_id"], r["policy"], r["budget_regions"],
                r["halo_each_side_pixels"]
            ): r for r in quality_summary}
    # Figure 1: process-level paired pipeline speedups by budget and context.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, halo in zip(axes, (48, 96)):
        subset = [r for r in timing_summary if r["policy"] == "AgeMotion" and r["halo_each_side_pixels"] == halo]
        groups = defaultdict(list)
        for r in subset:
            groups[int(r["budget_regions"])].append(float(r["paired_speedup_median_of_process_medians"]))

        for budget in (1, 4, 8):
            vals = groups.get(budget, [])
            if not vals:
                continue
            ax.scatter([budget] * len(vals), vals, alpha=.7, s=28, label=f"trajectory (n={len(vals)})")
            ax.plot([budget], [median(vals)], "D", color="black", markersize=6)
        ax.axhline(1.0, color="0.4", linestyle="--", linewidth=1)
        ax.set(title=f"Halo {halo} px per side", xlabel="Refresh budget K", ylabel="Paired pipeline speedup")
        ax.set_xticks([1, 4, 8])
        ax.grid(alpha=.2)
    fig.suptitle("Streaming latency after compatible filter-slot reuse")
    path = figures / "optimized_streaming_speedup_by_k_halo.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    outputs.append(_save_figure_meta(path, "optimized_streaming_speedup_by_k_halo", root, timing_summary, design, "EXPLORATORY_WDDM"))

    # Figure 2: matched quality-latency frontier by trajectory, with no perceptual gate.
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 7),
        constrained_layout=True,
        sharex=False,
        sharey=False,
    )
    scene_order = ["Arcade", "Bunny", "CornellBox"]
    for row_idx, scene in enumerate(scene_order):
        for col_idx, sequence_type in enumerate(("camera_cut", "lateral_pan")):
            ax = axes[col_idx, row_idx]
            seq_rows = [r for r in timing_summary if r["scene_id"] == scene and
                        ("cut" in str(r["sequence_id"]).lower()) == (sequence_type == "camera_cut")]
            for t in seq_rows:
                if t["policy"] not in ("AgeMotion", "FeaturePredictor"):
                    continue
                key = (
                    t["dataset_id"], t["scene_id"], t["sequence_id"], t["policy"],
                    t["budget_regions"], t["halo_each_side_pixels"]
                )
                q = qmap.get(key)

                if not q:
                    continue
                x = t.get("regional_pipeline_p50_across_process_medians_ms")
                y = q.get("delta_sequence_rmse_median")

                if x is None or y is None:
                    continue
                label = f"{t['policy']} K{t['budget_regions']} h{t['halo_each_side_pixels']}"
                ax.scatter([x], [y], s=38, alpha=.8, label=label)
            ax.axhline(0.0, color="0.4", linestyle="--", linewidth=.8)
            ax.set_title(f"{scene} — {sequence_type.replace('_', ' ')}")
            ax.set_xlabel("Regional pipeline median (ms)")
            ax.set_ylabel("Sequence RMSE change vs FullRUN")
            ax.grid(alpha=.2)
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=6, ncol=2, loc="best")
    path = figures / "optimized_quality_latency_by_trajectory.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    outputs.append(
        _save_figure_meta(
            path,
            "optimized_quality_latency_by_trajectory",
            root,
            quality_summary,
            design,
            "EXPLORATORY_WDDM_AND_VALIDATED_REFERENCE",
        ),
    )

    # Figure 3: temporal RMSE around cuts, with a FullRUN line and one halo to
    # keep scene-wise curves legible. Repeated process outputs are summarized
    # by frame; adjacent frames are not independent observations.
    cut_q = [r for r in quality_frames if "cut" in str(r["sequence_id"]).lower()]
    if cut_q:
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True, sharex=True)
        for ax, scene in zip(axes, scene_order):
            scene_rows = [r for r in cut_q if r["scene_id"] == scene]
            trajectory = sorted({r["sequence_id"] for r in scene_rows})

            if not trajectory:
                continue
            trajectory = trajectory[0]
            full_by_frame = {}
            for r in scene_rows:
                full_by_frame.setdefault(int(r["frame"]), float(r["fullrun_rmse"]))
            frames = sorted(full_by_frame)
            if frames:
                ax.plot(frames, [full_by_frame[f] for f in frames], color='#222222', marker='o', linewidth=1.7, label='FullRUN')

            for policy, budget, halo, color, style in (
                    ("AgeMotion", 1, 96, "#1f77b4", "-"),
                    ("AgeMotion", 4, 96, "#ff7f0e", "-"),
                    ("AgeMotion", 8, 96, "#2ca02c", "-"),
                    ("FeaturePredictor", 4, 96, "#9467bd", "--")
            ):
                values_by_frame = defaultdict(list)
                for r in scene_rows:
                    if (r["sequence_id"] == trajectory and r["policy"] == policy
                        and int(r["budget_regions"]) == budget
                        and int(r["halo_each_side_pixels"]) == halo):
                        values_by_frame[int(r["frame"])].append(float(r["regional_rmse"]))

                if not values_by_frame:
                    continue
                x = sorted(values_by_frame)
                y = [median(values_by_frame[f]) for f in x]
                ax.plot(x, y, color=color, linestyle=style, marker=".", linewidth=1.35, label=f"{policy} K={budget}, h=96")
            ax.axvline(33, color='#8c2d40', linestyle=':', linewidth=1.2, label='camera cut (frame 33)' if scene == scene_order[0] else None)
            ax.set(title=f"{scene}: camera-cut trajectory", xlabel="Frame", ylabel="Global HDR RMSE")
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=7, ncol=3)
        path = figures / "quality_over_time_camera_cut.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(_save_figure_meta(path, "quality_over_time_camera_cut", root, quality_frames, design, "VALIDATED_REFERENCE"))

    # Figure 4: lifecycle counts aggregated by policy/configuration.
    life_rows = [r for r in process_rows if r.get("filter_lifecycle")]
    if life_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        groups = defaultdict(list)
        for row in life_rows:
            groups[(row["policy"], int(row["budget_regions"]))].append(row["filter_lifecycle"])
        labels, created, reused = [], [], []
        for key, values in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
            labels.append(f"{key[0]} K{key[1]}")
            created.append(median(int(v.get("filter_slots_created", 0)) for v in values))
            reused.append(median(int(v.get("filter_slot_reuses", 0)) for v in values))
        x = np.arange(len(labels))
        ax.bar(x, created, label="new compatible slots")
        ax.bar(x, reused, bottom=created, label="slot reuses")
        ax.set_ylabel("Median OIDN filter slot events per process")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        path = figures / "filter_slot_lifecycle_counts.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(_save_figure_meta(path, "filter_slot_lifecycle_counts", root, process_rows, design, "IMPLEMENTATION_DIAGNOSTIC"))

    # Figure 5: startup, one warm-up group, and steady per-frame latency for
    # the matched FullRUN path. Distributions are process-level and nested by
    # six trajectories; they do not form 60 independent scene replications.
    full_first = [r for r in first_frame_rows if r["policy"] == "FullRUN"]
    full_warm = [r for r in warmup_rows if r["policy"] == "FullRUN"]
    full_steady = [r for r in timing_summary if r["policy"] == "FullRUN"]

    if full_first and full_steady:
        fig, ax = plt.subplots(figsize=(8, 4.3), constrained_layout=True)
        series = [
            (
                "First frame pipeline", [float(r["first_frame_pipeline_ms"]) for r in full_first
                                         if r.get("first_frame_pipeline_ms") is not None]
            ),
            (
                "First frame incl. device/stream setup", [float(r["first_frame_total_with_device_setup_ms"]) for r in full_first
                                                          if r.get("first_frame_total_with_device_setup_ms") is not None]
            ),
            ("Warm-up group", [float(r["warmup_wall_ms"]) for r in full_warm if r.get("warmup_wall_ms") is not None]),
            (
                "Steady FullRUN frame p50", [float(r["regional_pipeline_p50_across_process_medians_ms"]) for r in full_steady
                                             if r.get("regional_pipeline_p50_across_process_medians_ms") is not None]
            ),
        ]
        clean = [vals for _, vals in series if vals]
        labels = [name for name, vals in series if vals]
        ax.boxplot(clean, tick_labels=labels, showfliers=False, whis=(10, 90))
        ax.set_ylabel("Pipeline wall latency (ms)")
        ax.set_title("FullRUN startup and steady streaming latency")
        ax.tick_params(axis="x", labelrotation=18)
        ax.grid(axis="y", alpha=.2)
        path = figures / "fullrun_startup_warmup_steady_latency.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        outputs.append(
            _save_figure_meta(
                path,
                "fullrun_startup_warmup_steady_latency",
                root,
                full_first + full_warm + full_steady,
                design,
                "EXPLORATORY_WDDM",
            ),
        )
    return outputs


def _save_figure_meta(
    path: Path,
    name: str,
    root: Path,
    rows: list[dict],
    design: dict,
    validity: str,
) -> dict:
    table_root = root / "tables"
    candidates = sorted(p for p in table_root.glob("*.csv"))
    metadata = {
        "figure": name, "figure_path": str(path.resolve()),
        "figure_sha256": sha256_file(path), "design_fingerprint": design["design_fingerprint"],
        "validity": validity, "source_tables": [str(p.resolve()) for p in candidates],
        "source_sha256": {str(p.resolve()): sha256_file(p) for p in candidates},
        "experiment_unit_count": len(rows),
        "experimental_unit_keys": [
            "dataset_id",
            "scene_id",
            "sequence_id",
            "frame",
            "replicate",
            "runner",
            "policy",
            "budget_regions",
            "halo_each_side_pixels",
        ],
        "created_utc": utc_now()
    }
    meta_path = root / "metadata" / f"{name}.json"
    atomic_write_json(meta_path, metadata)
    return metadata


def _scene_quality_latency_summary(
    timing_summary: list[dict],
    quality_summary: list[dict],
) -> list[dict]:
    """Summarize within each scene, taking trajectory medians before scene summaries."""
    joined = _join_quality_latency(timing_summary, quality_summary)
    output = []
    scene_ids = sorted({str(r["scene_id"]) for r in timing_summary})
    for scene in scene_ids:
        scene_timing = [r for r in timing_summary if r["scene_id"] == scene]
        scene_quality = [r for r in quality_summary if r["scene_id"] == scene]
        trajectories = sorted({(r["dataset_id"], r["sequence_id"]) for r in scene_timing})
        # FullRUN reference row, deduplicated across policies/halos.
        fullrun_rows = []
        for dataset_id, sequence_id in trajectories:
            t = next(
                (
                    row
                    for row in scene_timing
                    if row["dataset_id"] == dataset_id
                    and row["sequence_id"] == sequence_id
                    and row["policy"] == "FullRUN"
                ),
                None,
            )
            q = next(
                (
                    row
                    for row in scene_quality
                    if row["dataset_id"] == dataset_id
                ),
                None,
            )

            if t and q:
                fullrun_rows.append((t, q))

        if fullrun_rows:
            fullrun_rmse = [
                float(quality["fullrun_sequence_rmse_median"])
                for _, quality in fullrun_rows
            ]
            fullrun_latency = [
                float(timing["regional_pipeline_p50_across_process_medians_ms"])
                for timing, _ in fullrun_rows
            ]
            output.append(
                {
                    "scene_id": scene,
                    "trajectory_count": len(fullrun_rows),
                    "policy": "FullRUN",
                    "budget_regions": "",
                    "halo_each_side_pixels": "",
                    "process_repetitions_per_trajectory": min(
                        int(timing["process_repetitions"])
                        for timing, _ in fullrun_rows
                    ),
                    "regional_sequence_rmse_median_over_trajectory_medians": (
                        _median_or_none(fullrun_rmse)
                    ),
                    "fullrun_sequence_rmse_median_over_trajectory_medians": (
                        _median_or_none(fullrun_rmse)
                    ),
                    "delta_sequence_rmse_median_over_trajectory_medians": 0.0,
                    "pipeline_latency_p50_median_over_trajectory_p50s_ms": (
                        _median_or_none(fullrun_latency)
                    ),
                    "paired_speedup_median_over_trajectory_process_medians": 1.0,
                    "trajectory_speedup_min": 1.0,
                    "trajectory_speedup_max": 1.0,
                    "quality_validity": "VALIDATED_REFERENCE",
                    "timing_validity": "EXPLORATORY_WDDM",
                },
            )
        groups = defaultdict(list)
        for row in joined:
            if row["scene_id"] == scene:
                group = (
                    row["policy"],
                    int(row["budget_regions"]),
                    int(row["halo_each_side_pixels"]),
                )
                groups[group].append(row)

        for (policy, budget, halo), rows in sorted(groups.items()):
            speedups = [
                float(row["paired_speedup_median_of_process_medians"])
                for row in rows
                if row.get("paired_speedup_median_of_process_medians") is not None
            ]
            regional_rmse = [
                float(row["regional_sequence_rmse_median"])
                for row in rows
            ]
            fullrun_rmse = [
                float(row["fullrun_sequence_rmse_median"])
                for row in rows
            ]
            delta_rmse = [
                float(row["delta_sequence_rmse_median"])
                for row in rows
            ]
            regional_latency = [
                float(row["regional_pipeline_p50_across_process_medians_ms"])
                for row in rows
            ]
            output.append(
                {
                    "scene_id": scene,
                    "trajectory_count": len(rows),
                    "policy": policy,
                    "budget_regions": budget,
                    "halo_each_side_pixels": halo,
                    "process_repetitions_per_trajectory": min(
                        int(row["process_repetitions"])
                        for row in rows
                    ),
                    "regional_sequence_rmse_median_over_trajectory_medians": (
                        _median_or_none(regional_rmse)
                    ),
                    "fullrun_sequence_rmse_median_over_trajectory_medians": (
                        _median_or_none(fullrun_rmse)
                    ),
                    "delta_sequence_rmse_median_over_trajectory_medians": (
                        _median_or_none(delta_rmse)
                    ),
                    "pipeline_latency_p50_median_over_trajectory_p50s_ms": (
                        _median_or_none(regional_latency)
                    ),
                    "paired_speedup_median_over_trajectory_process_medians": (
                        _median_or_none(speedups)
                    ),
                    "trajectory_speedup_min": min(speedups) if speedups else None,
                    "trajectory_speedup_max": max(speedups) if speedups else None,
                    "quality_validity": "VALIDATED_REFERENCE",
                    "timing_validity": "EXPLORATORY_WDDM",
                },
            )
    return output


def _reference_seed_sensitivity(
    records: list[tuple[str, dict, dict]],
    design: dict,
) -> tuple[list[dict], dict]:
    """Re-evaluate saved representative streaming outputs against each raw reference seed."""

    trajectories = {str(x["dataset_id"]): x for x in design.get("trajectory_design", [])}
    raw_rows = []
    reference_hashes, output_hashes = {}, {}
    unavailable = []
    # The same raw reference frames and representative outputs are shared by many
    # report rows. Decode/hash each immutable source once; this changes report
    # generation cost only and does not alter any saved measurement.
    decoded_references: dict[tuple[str, int], tuple[list, list, object, float, object, Path]] = {}
    file_hashes: dict[str, str] = {}

    def cached_hash(path: Path) -> str:
        key = str(path.resolve())
        if key not in file_hashes:
            file_hashes[key] = sha256_file(path)
        return file_hashes[key]

    for _, record, _ in records:
        if int(record.get("replicate", 0)) != 1:
            continue
        trajectory = trajectories.get(str(record.get("dataset_id")))
        if not trajectory:
            unavailable.append(
                {
                    "dataset_id": record.get("dataset_id"),
                    "reason": "trajectory missing from frozen design",
                },
            )
            continue
        input_dir = Path(trajectory["input_dir"])
        raw_dir = input_dir.parent / "raw_reference"

        if not raw_dir.is_dir():
            unavailable.append(
                {
                    "dataset_id": trajectory["dataset_id"],
                    "reason": f"raw reference directory missing: {raw_dir}",
                },
            )
            continue
        seed_images = []
        for seed_dir in sorted(raw_dir.glob("seed_*")):
            capture_path = seed_dir / "capture_validation.json"
            images_dir = seed_dir / "images"

            if not capture_path.is_file() or not images_dir.is_dir():
                continue
            capture = json.loads(capture_path.read_text(encoding="utf-8"))
            if capture.get("returncode") != 0 or int(capture.get("samples_per_pixel", 0)) != 64:
                continue
            seed_images.append(
                (
                    int(capture["fixed_seed"]),
                    images_dir,
                    capture_path,
                    set(map(int, capture.get("frames", []))),
                    capture,
                ),
            )

        if len(seed_images) != 2:
            unavailable.append(
                {
                    "dataset_id": trajectory["dataset_id"],
                    "reason": (
                        "expected exactly two valid 64-SPP seeds, "
                        f"found {len(seed_images)}"
                    ),
                },
            )
            continue

        for sample_path_text in record.get("sample_outputs", []):
            sample_path = Path(sample_path_text)
            name = sample_path.name
            match = re.fullmatch(
                r"(?P<policy>FullRUN|AgeMotion|FeaturePredictor)_h"
                r"(?P<halo>full|48|96)_frame(?P<frame>\d+)\.pfm",
                name,
            )
            if not match or not sample_path.is_file():
                continue
            frame = int(match.group("frame"))
            if frame == min(map(int, trajectory.get("frames", []))):
                # Initial FullRUN cache is a common state, not a policy refresh output.
                continue
            width, height = map(int, trajectory["resolution"])
            ref_key = (str(trajectory["dataset_id"]), frame)

            if ref_key not in decoded_references:
                refs = []
                row_sources = []
                for fixed_seed, images_dir, capture_path, frames, capture in seed_images:
                    if frame not in frames or list(map(int, capture.get("resolution", []))) != [width, height]:
                        refs = []
                        break
                    candidates = list(images_dir.glob(f"*PathTracer.color.{frame}.exr"))
                    if len(candidates) != 1:
                        refs = []
                        break
                    reference_path = candidates[0]
                    arr = read_exr_rgb(reference_path, width, height)
                    refs.append(arr)
                    row_sources.append((fixed_seed, reference_path, capture_path))

                if len(refs) != 2:
                    decoded_references[ref_key] = ([], [], None, float("nan"), None, Path())
                else:
                    registered_path = input_dir / str(trajectory["reference_pattern"]).format(frame=frame)
                    registered = read_pfm(registered_path)
                    mean_ref = (
                        (refs[0].astype(np.float64) + refs[1].astype(np.float64))
                        * 0.5
                    ).astype(np.float32)
                    mean_max_abs = float(
                        np.max(
                            np.abs(
                                mean_ref.astype(np.float64)
                                - registered.astype(np.float64)
                            )
                        )
                    )
                    decoded_references[ref_key] = (
                        refs,
                        row_sources,
                        mean_ref,
                        mean_max_abs,
                        registered,
                        registered_path,
                    )
            (
                refs,
                row_sources,
                mean_ref,
                mean_max_abs,
                registered,
                registered_path,
            ) = decoded_references[ref_key]
            if len(refs) != 2:
                unavailable.append({
                    "dataset_id": trajectory["dataset_id"], "frame": frame,
                    "sample": str(sample_path), "reason": "a seed image was missing or mismatched"
                })
                continue
            output = read_pfm(sample_path)
            if output.shape != refs[0].shape:
                unavailable.append({
                    "dataset_id": trajectory["dataset_id"], "frame": frame,
                    "sample": str(sample_path), "reason": "sample/reference dimensions differ"
                })
                continue

            if mean_max_abs > 1e-6:
                unavailable.append({
                    "dataset_id": trajectory["dataset_id"], "frame": frame,
                    "sample": str(sample_path), "reason": f"raw-reference mean mismatch {mean_max_abs:g}"
                })
                continue
            refs_by_id = [
                (f"seed_{row_sources[i][0]}", refs[i], row_sources[i][1], row_sources[i][2])
                for i in range(2)
            ]
            refs_by_id.append(("mean_of_two_seeds", mean_ref, None, None))
            policy = match.group("policy")
            halo_text = match.group("halo")
            halo = "all" if halo_text == "full" else halo_text
            for ref_id, reference, source_path, capture_path in refs_by_id:
                diff = output.astype(np.float64) - reference.astype(np.float64)
                mse = float(np.mean(diff * diff))
                raw_rows.append({
                    "dataset_id": trajectory["dataset_id"], "scene_id": trajectory["scene_id"],
                    "sequence_id": trajectory["sequence_id"], "frame": frame,
                    "policy": policy, "budget_regions": int(record.get("budget_regions", 1)),
                    "halo_each_side_pixels": halo, "replicate": 1,
                    "reference_variant": ref_id, "mse": mse, "rmse": math.sqrt(max(mse, 0.0)),
                    "sample_output_path": str(sample_path.resolve()),
                    "sample_output_sha256": cached_hash(sample_path),
                    "reference_path": str(source_path.resolve()) if source_path else "derived mean",
                    "reference_sha256": cached_hash(source_path) if source_path else cached_hash(registered_path),
                    "capture_validation_sha256": cached_hash(capture_path) if capture_path else "",
                    "registered_mean_reference_path": str(registered_path.resolve()),
                    "registered_mean_reference_sha256": cached_hash(registered_path),
                    "raw_reference_mean_max_abs_mismatch": mean_max_abs,
                    "validity": "VALIDATED_REFERENCE_SENSITIVITY_DIAGNOSTIC"
                })
                if source_path:
                    reference_hashes[str(source_path.resolve())] = cached_hash(source_path)
                output_hashes[str(sample_path.resolve())] = cached_hash(sample_path)
    full = {(r["dataset_id"], int(r["frame"]), r["reference_variant"]): r
            for r in raw_rows if r["policy"] == "FullRUN"}
    for row in raw_rows:
        key = (row["dataset_id"], int(row["frame"]), row["reference_variant"])
        base = full.get(key)

        if base and row["policy"] != "FullRUN":
            row["delta_rmse_vs_fullrun"] = float(row["rmse"]) - float(base["rmse"])
            row["delta_mse_vs_fullrun"] = float(row["mse"]) - float(base["mse"])
        else:
            row["delta_rmse_vs_fullrun"] = 0.0 if row["policy"] == "FullRUN" else None
            row["delta_mse_vs_fullrun"] = 0.0 if row["policy"] == "FullRUN" else None
    sign_groups = defaultdict(dict)
    for row in raw_rows:
        if row["policy"] == "FullRUN" or row.get("delta_rmse_vs_fullrun") is None:
            continue
        key = (
            row["dataset_id"], row["sequence_id"], row["frame"], row["policy"],
            row["budget_regions"], row["halo_each_side_pixels"]
        )
        sign_groups[key][row["reference_variant"]] = float(row["delta_rmse_vs_fullrun"])
    complete_signs = []
    for values in sign_groups.values():
        if all(key in values for key in ("mean_of_two_seeds",)) and sum(key.startswith("seed_") for key in values) == 2:
            signs = [0 if abs(values[k]) <= 1e-12 else (1 if values[k] > 0 else -1)
                     for k in values]
            complete_signs.append(len(set(signs)) == 1)
    seed_pairs_by_trajectory = {}
    for trajectory in trajectories.values():
        raw_dir = Path(trajectory["input_dir"]).parent / "raw_reference"
        fixed_seeds = []

        for seed_dir in sorted(raw_dir.glob("seed_*")):
            capture_path = seed_dir / "capture_validation.json"

            if not capture_path.is_file():
                continue

            capture = json.loads(capture_path.read_text(encoding="utf-8"))
            fixed_seeds.append(int(capture["fixed_seed"]))

        seed_pairs_by_trajectory[trajectory["dataset_id"]] = sorted(fixed_seeds)

    metadata = {
        "schema": "reference_seed_sensitivity_v1",
        "design_fingerprint": design["design_fingerprint"],
        "primary_reference": "registered mean of two independent 64-SPP PathTracer renders",
        "seed_pairs_by_trajectory": seed_pairs_by_trajectory,
        "row_count": len(raw_rows), "unavailable_count": len(unavailable),
        "reference_file_hashes": reference_hashes, "sample_output_hashes": output_hashes,
        "mean_reference_pair_exact_or_within_1e-6": not any("mean mismatch" in x.get("reason", "") for x in unavailable),
        "paired_delta_sign_same_for_seed_a_seed_b_and_mean_count": sum(complete_signs),
        "paired_delta_sign_checked_count": len(complete_signs),
        "unavailable": unavailable, "report_generator_sha256": sha256_file(Path(__file__).resolve()),
        "created_utc": utc_now()
    }
    return raw_rows, metadata


def build_streaming_final_validation_report(exp_dir: Path, design: dict | None = None) -> dict:
    design_path = exp_dir / "checkpoints" / "streaming_final_validation_design.json"
    if design is None:
        if not design_path.is_file():
            raise FileNotFoundError(design_path)
        design = json.loads(design_path.read_text(encoding="utf-8"))
    records = _latest_final_records(exp_dir, design["design_fingerprint"])
    root = exp_dir / "reports" / "streaming_final_validation"
    root.mkdir(parents=True, exist_ok=True)
    flattened = _process_table(records)
    paired, process_timing, timing_summary, quality_summary, quality_frames, quality_process = (
        _compute_paired_metrics(flattened["timing"], flattened["quality"])
    )
    tables = root / "tables"
    _write_csv(tables / "process_units.csv", flattened["processes"])
    _write_csv(tables / "timing_raw.csv", flattened["timing"])
    _write_csv(tables / "quality_raw.csv", flattened["quality"])
    _write_csv(tables / "actions_raw.csv", flattened["actions"])
    _write_csv(tables / "paired_frame_latency.csv", paired)
    _write_csv(tables / "process_level_latency.csv", process_timing)
    _write_csv(tables / "quality_latency_by_trajectory.csv", _join_quality_latency(timing_summary, quality_summary))
    _write_csv(tables / "timing_by_trajectory.csv", timing_summary)
    _write_csv(tables / "quality_by_trajectory.csv", quality_summary)
    _write_csv(tables / "quality_over_time.csv", quality_frames)
    _write_csv(tables / "quality_by_process.csv", quality_process)
    _write_csv(tables / "first_frame_startup.csv", flattened["first_frames"])
    _write_csv(tables / "warmup_groups.csv", flattened["warmups"])
    scene_table = _scene_quality_latency_summary(timing_summary, quality_summary)
    _write_csv(tables / "scene_quality_latency_summary.csv", scene_table)
    sensitivity_rows, sensitivity_meta = _reference_seed_sensitivity(records, design)
    _write_csv(tables / "reference_seed_sensitivity.csv", sensitivity_rows)
    atomic_write_json(root / "metadata" / "reference_seed_sensitivity.json", sensitivity_meta)
    historical = _historical_runner_rows(exp_dir)
    _write_csv(tables / "historical_runner_measurements.csv", historical)
    figures = _figure_outputs(
        root,
        design,
        timing_summary,
        quality_summary,
        quality_frames,
        flattened["processes"],
        flattened["first_frames"],
        flattened["warmups"],
    )
    accepted_parity_statuses = (
        "PASS",
        "MATCHES_AUDITED_DEFAULT_RUNNER_BY_IMPLEMENTATION",
    )
    parity_failures = [
        row
        for row in flattened["processes"]
        if row.get("parity_status") not in accepted_parity_statuses
    ]
    contexts = [r for r in flattened["processes"] if r.get("other_gpu_contexts_observed")]
    six_trajectories = len({(r.get("scene_id"), r.get("sequence_id")) for r in flattened["processes"]})
    independent_runs = len(records)
    expected = (
        int(design.get('configuration', {}).get('execution', {}).get('process_repetitions', 0))
        * six_trajectories
        * len(design.get('configuration', {}).get('execution', {}).get('policies', []))
    )
    complete = independent_runs >= expected if expected else False
    summary = {
        "schema": "research_streaming_final_validation_report_v1",
        "experiment_id": exp_dir.name,
        "design_fingerprint": design["design_fingerprint"],
        "process_units": independent_runs, "planned_process_units": expected,
        "complete": complete, "trajectory_count": six_trajectories,
        "scene_count": len({r.get("scene_id") for r in flattened["processes"]}),
        "timing_validity": "EXPLORATORY_WDDM", "quality_validity": "VALIDATED_REFERENCE" if not parity_failures else "INCONCLUSIVE",
        "parity_failures": len(parity_failures), "processes_with_other_gpu_contexts": len(contexts),
        "reference_sensitivity_rows": len(sensitivity_rows),
        "reference_sensitivity_unavailable": sensitivity_meta["unavailable_count"],
        "reference_seed_pairs_by_trajectory": sensitivity_meta["seed_pairs_by_trajectory"],
        "report_generator_sha256": sha256_file(Path(__file__).resolve()),
        "tables": [str(p.resolve()) for p in sorted(tables.glob("*.csv"))],
        "figures": figures, "created_utc": utc_now()
    }
    atomic_write_json(root / "summary.json", summary)
    _write_csv(root / "metadata" / "summary_metadata.json.csv", [
        {
            "design_fingerprint": design["design_fingerprint"],
            "process_units": independent_runs,
            "planned_process_units": expected,
            "complete": complete,
            "timing_validity": summary["timing_validity"],
            "quality_validity": summary["quality_validity"]
        }
    ])
    return summary


def _join_quality_latency(timing_summary: list[dict], quality_summary: list[dict]) -> list[dict]:
    qmap = {(
                r["dataset_id"], r["scene_id"], r["sequence_id"], r["policy"], r["budget_regions"],
                r["halo_each_side_pixels"], r["runner"], r["implementation_variant"]
            ): r for r in quality_summary}
    result = []
    for timing in timing_summary:
        key = (
            timing["dataset_id"], timing["scene_id"], timing["sequence_id"], timing["policy"],
            timing["budget_regions"], timing["halo_each_side_pixels"], timing["runner"], timing["implementation_variant"]
        )
        quality = qmap.get(key)

        if quality:
            result.append({**timing, **quality, "joint_status": "VALIDATED_REFERENCE_QUALITY_AND_EXPLORATORY_WDDM_TIMING"})
    return result


def regenerate_final_validation_report(exp_dir: Path) -> dict | None:
    design_path = exp_dir / "checkpoints" / "streaming_final_validation_design.json"
    if not design_path.is_file():
        return None
    return build_streaming_final_validation_report(exp_dir)
