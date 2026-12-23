import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ...core.dataset_validation import resolve_valid_dataset_attempt as _resolve_valid_dataset_attempt
from ...data.catalog import resolve_path
from ...denoising.native_runtime import read_pfm
from ...workers.sequence import detect_input_change_cut
from ...core.io import (
    sha256_file,
    canonical_digest,
    read_csv_dicts as _read_csv,
    atomic_write_json_sorted as _atomic_json,
    write_csv_dicts_atomic as _write_csv,
)


ROOT = Path(__file__).resolve().parents[4]
STAGE_B_ARCHIVE_ROOT = ROOT / "results" / "targeted_diagnostics"
STAGE_B_ROOT = ROOT / "runs/targeted_diagnostics/stage_b_targeted_20261111"
REPORTS = ROOT / "runs/targeted_diagnostics/stage_b_targeted_20261111/reports"
STAGE_A_JSON = REPORTS / "publication_numbers.json"
PROTOCOL_JSON = STAGE_B_ARCHIVE_ROOT / "protocol_lock.json"
VALIDATION_ROOT = STAGE_B_ROOT / "threshold_validation"
CUT_ROOT = STAGE_B_ROOT / "cut_triggered_full_refresh"
EXTENSION_ROOT = ROOT / "results" / "six_scene_cohort"
EXTENSION_QUALITY = EXTENSION_ROOT / "tables" / "quality_frame_samples.csv"
EXTENSION_TIMING = EXTENSION_ROOT / "tables" / "streaming_timing_samples.csv"
EXTENSION_SUMMARY = EXTENSION_ROOT / "tables" / "quality_latency_by_trajectory.csv"

CALIBRATION_DATASETS = (
    "arcade_camera_cut_independent_128spp",
    "arcade_lateral_pan_independent_128spp",
    "bunny_camera_cut_independent_128spp",
    "bunny_lateral_pan_independent_128spp",
    "cornell_box_camera_cut_independent_128spp",
    "cornell_box_lateral_pan_independent_128spp",
)
MULTIPLIER_GRID = (0.75, 1.0, 1.1, 1.2, 1.25, 1.5, 2.0, 3.0, 5.0)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()



def _stage_a_input_path() -> Path:
    if STAGE_A_JSON.is_file():
        return STAGE_A_JSON

    raise FileNotFoundError(f"Stage A input is missing from this run directory: {STAGE_A_JSON}")


def _stage_a_source_path(identity: str) -> Path:
    candidate = Path(identity)

    if candidate.is_absolute():
        raise FileNotFoundError(f"Frozen source is not a repository input: {identity}")

    return resolve_path(ROOT, identity)


def _load_manifest() -> dict:
    path = ROOT / "datasets" / "manifest.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["datasets"]


def _input_change_rows(entry: dict) -> list[dict]:
    input_dir = Path(entry["input_dir"])
    frames = list(map(int, entry["frames"]))
    pattern = entry["inputs"]["color"]
    previous = read_pfm(input_dir / pattern.format(frame=frames[0]))
    rows = []

    for frame in frames[1:]:
        current = read_pfm(input_dir / pattern.format(frame=frame))

        if current.shape != previous.shape or current.ndim != 3 or current.shape[2] != 3:
            raise ValueError(f"Calibration input dimensions changed in {entry['dataset_id']} at frame {frame}")

        change = float(np.mean(np.abs(current.astype(np.float64) - previous.astype(np.float64))))
        rows.append({
            "dataset_id": entry["dataset_id"], "scene_id": entry.get("scene", entry.get("scene_id")),
            "frame": frame, "input_change_mean": change
        })
        previous = current

    return rows


def _capture_motion(entry: dict) -> dict:
    input_dir = Path(entry["input_dir"])
    candidates = sorted((input_dir.parent / "raw_reference").glob("seed_*/capture_config.json"))

    for path in candidates:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue

        motion = payload.get("camera_motion", payload.get("motion", {})) or {}

        if motion:
            return {**motion, "metadata_path": str(path.resolve()), "metadata_sha256": sha256_file(path)}

    raise FileNotFoundError(
        f"No camera trajectory metadata for {entry.get('dataset_id')}: {input_dir.parent / 'raw_reference'}",
    )


def _detect_sequence(
    rows: list[dict],
    multiplier: float,
    *,
    window: int = 3,
    floor: float = 1e-6,
) -> list[dict]:
    history: list[float] = []
    result = []

    for row in rows:
        change = float(row["input_change_mean"])
        detected, threshold = detect_input_change_cut(history, change, window, multiplier, floor)
        result.append(
            {**row, "detected": detected, "threshold": threshold, "detector_multiplier": multiplier},
        )
        history.append(change)

    return result


def _calibrate_threshold() -> tuple[float, list[dict], list[dict], dict]:
    """Choose the smallest locked cut-detector multiplier with perfect validation.

    Calibration uses adjacent noisy-color input differences from six predeclared
    validation trajectories. It requires all three metadata-defined cut transitions
    and zero false alarms; references and Stage B test captures are not detector inputs.
    """

    raw_datasets = _load_manifest()
    validation_sequences: list[dict] = []
    delta_rows: list[dict] = []

    for dataset_id in CALIBRATION_DATASETS:
        raw = raw_datasets[dataset_id]
        resolved, validation = _resolve_valid_dataset_attempt(dataset_id, raw, list(map(int, raw["frames"])))
        entry = {**raw, **resolved, "dataset_id": dataset_id, "scene_id": raw.get("scene_id", dataset_id.split("_")[0])}
        motion = _capture_motion(entry)
        is_cut = motion.get("sequence") == "camera_cut"

        if motion.get("sequence") not in {"camera_cut", "lateral_pan"}:
            raise ValueError(f"Unexpected calibration sequence type: {dataset_id}: {motion}")

        target = int(motion["cut_frame"]) + 1 if is_cut else None
        changes = _input_change_rows(entry)

        if is_cut and not any(int(row["frame"]) == target and float(row["input_change_mean"]) > 0 for row in changes):
            raise ValueError(f"Metadata cut frame has no corresponding changed input in {dataset_id}: {target}")

        sequence = {
            "dataset_id": dataset_id, "scene_id": raw.get("scene_id", dataset_id.split("_")[0]),
            "sequence_type": motion["sequence"], "cut_event_frame": target,
            "input_manifest": str(Path(entry["input_manifest"]).resolve()),
            "input_manifest_sha256": sha256_file(Path(entry["input_manifest"])),
            "input_resolution": list(map(int, entry["resolution"])),
            "validation_status": validation.get("status", "VALIDATED_REFERENCE"),
            "trajectory_metadata_path": motion["metadata_path"],
            "trajectory_metadata_sha256": motion["metadata_sha256"],
            "input_change_rows": changes
        }
        validation_sequences.append(sequence)

        for row in changes:
            delta_rows.append({
                "dataset_id": dataset_id, "scene_id": sequence["scene_id"],
                "sequence_type": motion["sequence"], "cut_event_frame": target,
                **row
            })

    grid_rows = []
    selected = None

    for multiplier in MULTIPLIER_GRID:
        tp = fp = fn = 0

        for sequence in validation_sequences:
            evaluated = _detect_sequence(sequence["input_change_rows"], multiplier)

            for row in evaluated:
                label = int(
                    sequence["cut_event_frame"] is not None and int(row["frame"]) == int(sequence["cut_event_frame"]),
                )
                decision = int(bool(row["detected"]))
                tp += int(label == 1 and decision == 1)
                fn += int(label == 1 and decision == 0)
                fp += int(label == 0 and decision == 1)

        qualifies = tp == 3 and fn == 0 and fp == 0
        grid_rows.append({
            "threshold_multiplier": multiplier, "history_frames": 3,
            "threshold_floor": 1e-6, "validation_tp": tp, "validation_fp": fp,
            "validation_fn": fn, "selected_by_predeclared_rule": qualifies and selected is None
        })

        if qualifies and selected is None:
            selected = float(multiplier)

    if selected is None:
        raise RuntimeError("No validation-only detector multiplier detects all cut events without false alarms")

    return selected, delta_rows, grid_rows, {
        "sequences": validation_sequences,
        'rule': (
            'Choose the smallest multiplier in the locked grid that detects all three metadata-defined '
            'first changed cut frames and produces zero false alarms on all negative validation '
            'transitions.'
        ),
        "candidate_grid": list(MULTIPLIER_GRID), "selected_multiplier": selected,
        "input_change_definition": "Mean absolute difference between adjacent 1-SPP linear HDR RGB color frames; input data only.",
        "selection_data": (
            "Six trajectory-level validation captures from the original "
            "three-scene cohort; separate input manifests from Stage B test captures."
        ),
    }


def lock_stage_b_protocol() -> dict:
    stage_a_path = _stage_a_input_path()

    if not stage_a_path.is_file():
        raise FileNotFoundError(f"Stage A provisional publication evidence is required: {stage_a_path}")

    evidence = json.loads(stage_a_path.read_text(encoding="utf-8"))

    if evidence.get("status") != "PROVISIONAL":
        raise ValueError("Stage B protocol expects Stage A publication numbers to remain PROVISIONAL")

    multiplier, delta_rows, grid_rows, calibration = _calibrate_threshold()
    VALIDATION_ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(VALIDATION_ROOT / "input_change_samples.csv", delta_rows)
    _write_csv(VALIDATION_ROOT / "threshold_grid.csv", grid_rows)
    config = json.loads(json.dumps({
        "schema": "targeted_stage_b_protocol_v1",
        "parent_evidence_fingerprint": evidence.get("design_fingerprint"),
        "cut_detector": {
            "history_frames": 3, "threshold_multiplier": multiplier,
            "threshold_floor": 1e-6, "decision": "current_delta > max(multiplier * median(previous three deltas), floor)"
        },
        "threshold_selection": calibration["rule"],
        "threshold_validation": [{k: v for k, v in item.items() if k != "input_change_rows"}
                                 for item in calibration["sequences"]],
        "validation_input_samples_sha256": sha256_file(VALIDATION_ROOT / "input_change_samples.csv"),
        "validation_threshold_grid_sha256": sha256_file(VALIDATION_ROOT / "threshold_grid.csv"),
        'test_cohort': (
            'The 11 validated short trajectories in the six-scene extension; 6 cuts, 5 lateral pans. '
            'The incomplete DynamicOcclusion lateral-pan is excluded. Static 64-frame control is '
            'detector-only.'
        ),
        "primary_configuration": {
            "backend": "OIDN 2.5.1 CUDA persistent slots", "quality_mode": "HIGH",
            "normal_policy": "AgeMotion", "regional_budget": 1,
            "regional_halo_each_side_pixels": 48,
            "on_cut_action": "FullRUN current input then replace entire cache; continue AgeMotion K=1 thereafter"
        },
        "baseline_comparators": ["FullRUN", "AgeMotion K=1", "AgeMotion K=4", "FeaturePredictor K=4"],
        "process_repetitions": 10, "hdr_flip_replicate": 1,
        "timing_validity": "EXPLORATORY_WDDM",
        "cut_event_label": (
            "camera-motion metadata cut frame plus one: first input image after "
            "the prescribed camera transition; used only by offline evaluator, "
            "never by detector"
        ),
    }))
    fingerprint = canonical_digest(config)
    lock = {
        "schema": "stage_b_targeted_protocol_lock_v1", "status": "LOCKED_BEFORE_TEST_EVALUATION",
        "created_utc": _now(), "design_fingerprint": fingerprint,
        "design": config, "calibration_rule": calibration["rule"]
    }

    if PROTOCOL_JSON.exists():
        old = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))

        if old.get("design_fingerprint") != fingerprint:
            raise ValueError(
                "Stage B protocol lock already exists with a different design; preserve and version rather than overwrite",
            )
    else:
        _atomic_json(PROTOCOL_JSON, lock)

    return {
        "status": lock["status"], "threshold_multiplier": multiplier,
        "design_fingerprint": fingerprint, "validation_trajectories": len(calibration["sequences"])
    }


def _extension_entries() -> tuple[dict, dict, dict]:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    from ..six_scene.confirmatory import all_experiment_entries, base_runtime, load_config

    config = load_config()
    entries, _ = all_experiment_entries(config)
    runtime = base_runtime()
    return config, entries, runtime


def _valid_worker_summary(path: Path, fingerprint: str) -> bool:
    if not path.is_file():
        return False

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if data.get("status") != "COMPLETE" or data.get("unit_fingerprint") != fingerprint:
            return False

        if data.get("parity_validation", {}).get("status") != "PASS" or int(data.get("parity_failure_count", 1)) != 0:
            return False

        for artifact, digest in data.get("artifact_sha256", {}).items():
            if not Path(artifact).is_file() or sha256_file(Path(artifact)) != digest:
                return False

        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _run_stream_worker(job_path: Path, log_path: Path) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["PYTHONIOENCODING"] = "utf-8"

    with Path(log_path).open("w", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, "-m", "src.research_pipeline.workers.streaming", "--job", str(job_path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            timeout=1800, check=False)

    return proc.returncode


def run_cut_triggered_baseline(*, pilot_only: bool = False) -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("Lock the Stage B protocol before running test trajectories")

    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))

    if lock.get("status") != "LOCKED_BEFORE_TEST_EVALUATION":
        raise ValueError("Stage B protocol is not locked")

    design = lock["design"]

    config, entries, runtime = _extension_entries()
    from ..six_scene import confirmatory as final_extension

    test_entries = {key: entry for key, entry in entries.items()
                    if key != config["scenes"]["long_control"]["dataset_id"]}

    if len(test_entries) != 11:
        raise ValueError(f"Expected 11 valid test trajectories, found {len(test_entries)}")

    state_path = CUT_ROOT / "checkpoints" / "cut_triggered_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
        "schema": "stage_b_cut_triggered_state_v1", "design_fingerprint": lock["design_fingerprint"],
        "status": "RUNNING", "units": {}
    }

    if state.get("design_fingerprint") != lock["design_fingerprint"]:
        raise ValueError("Cut baseline checkpoint belongs to another locked design")

    CUT_ROOT.mkdir(parents=True, exist_ok=True)
    units = []
    pairs = [(dataset_id, replicate) for dataset_id in sorted(test_entries)
             for replicate in range(1, 11)]

    if pilot_only:
        pairs = [("extension_hf_geometry_camera_cut", 1), ("extension_hf_geometry_lateral_pan", 1)]

    for dataset_id, replicate in pairs:
        entry = test_entries[dataset_id]
        unit_key = f"{dataset_id}__rep{replicate}"
        old = state["units"].get(unit_key, {})
        # Compute the expected fingerprint before considering a resume. This
        # prevents a valid old summary from being reused after worker/source
        # changes (for example, a corrected timing boundary).
        attempt = CUT_ROOT / "measurements" / unit_key / "fingerprint_placeholder"
        job = final_extension.build_worker_job(
            config,
            entry,
            runtime,
            'AgeMotion',
            1,
            'HIGH',
            replicate,
            attempt,
            [],
            None,
            compute_hdr_flip=replicate == 1,
            analysis_only_quality=False,
        )
        width, height = map(int, entry["resolution"])
        job["regions_by_halo"] = {"48": final_extension.regions_payload(width, height, 48)}
        job["budgets_regions"] = [1]
        job["camera_cut_invalidation"] = True
        job["camera_cut_detector"] = {
            "history_frames": 3,
            "threshold_multiplier": float(design["cut_detector"]["threshold_multiplier"]),
            "threshold_floor": 1e-6
        }
        job["method_variant"] = "CutTriggeredFullRefresh"
        job["protocol_fingerprint"] = lock["design_fingerprint"]
        stable_job = {key: value for key, value in job.items() if key not in {"out_dir", "design_fingerprint"}}
        unit_fingerprint = canonical_digest({
            "locked_design": lock["design_fingerprint"],
            "job": stable_job, "runtime_hashes": runtime["runtime_hashes"],
            "worker_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "workers/streaming.py"),
            "stage_module_sha256": sha256_file(Path(__file__))
        })

        if (old.get("status") == "COMPLETE" and old.get("unit_fingerprint") == unit_fingerprint
            and _valid_worker_summary(Path(old["summary_path"]), unit_fingerprint)):
            units.append({"unit_key": unit_key, "status": "REUSED", "summary_path": old["summary_path"]})
            continue

        attempt_name = datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S%fZ")
        attempt = CUT_ROOT / "measurements" / unit_key / attempt_name
        attempt.mkdir(parents=True, exist_ok=False)
        job["out_dir"] = str(attempt.resolve())
        job["unit_fingerprint"] = unit_fingerprint
        job_path = attempt / "job.json"
        _atomic_json(job_path, job)
        log_path = attempt / "worker.log"

        try:
            return_code = _run_stream_worker(job_path, log_path)
            summary_path = attempt / "summary.json"
            valid = return_code == 0 and _valid_worker_summary(summary_path, unit_fingerprint)
            status = "COMPLETE" if valid else "INVALID"
            err = None if valid else f"worker_return_code={return_code}; summary/parity/hash validation failed"
        except Exception as exc:
            status, err, return_code = "FAILED", f"{type(exc).__name__}: {exc}", None
            summary_path = attempt / "summary.json"

        unit_record = {
            "status": status, "dataset_id": dataset_id, "replicate": replicate,
            "unit_fingerprint": unit_fingerprint, "job_path": str(job_path.resolve()),
            "job_sha256": sha256_file(job_path), "summary_path": str(summary_path.resolve()),
            "log_path": str(log_path.resolve()), "return_code": return_code,
            "error": err, "completed_utc": _now()
        }

        if old:
            state.setdefault("superseded_unit_records", []).append(old)

        state["units"][unit_key] = unit_record
        state["status"] = "RUNNING"
        state["updated_utc"] = _now()
        _atomic_json(state_path, state)
        units.append(
            {"unit_key": unit_key, "status": status, "summary_path": str(summary_path.resolve()), "error": err},
        )

    all_units_complete = all(
        item.get("status") == "COMPLETE"
        for item in state["units"].values()
    )
    if pilot_only and all_units_complete:
        state["status"] = "PILOT_COMPLETE"
    elif not pilot_only and len(state["units"]) == 110 and all_units_complete:
        state["status"] = "COMPLETE"
    else:
        state["status"] = "PARTIAL"
    state["updated_utc"] = _now()
    _atomic_json(state_path, state)

    if not pilot_only and state["status"] == "COMPLETE":
        aggregate_cut_baseline()

    return {
        "status": state["status"],
        "units_this_call": units,
        "completed_units": sum(
            item.get("status") == "COMPLETE"
            for item in state["units"].values()
        ),
        "expected_units": 110 if not pilot_only else 2,
        "checkpoint": str(state_path.resolve())
    }


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


def _cut_frame_from_metadata(entry: dict) -> int | None:
    if "cut" not in str(entry.get("sequence_id", "")).lower():
        return None

    motion = _capture_motion(entry)

    if motion.get("sequence") != "camera_cut" or "cut_frame" not in motion:
        raise ValueError(f"Camera-cut metadata is incomplete for {entry['dataset_id']}")

    return int(motion["cut_frame"]) + 1


def _read_valid_baseline_rows(state: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    timing_rows, quality_rows, action_rows = [], [], []
    units: dict[str, dict[str, Any]] = state.get("units", {})

    for key, record in sorted(units.items(), key=lambda item: str(item[0])):
        if record.get("status") != "COMPLETE" or not _valid_worker_summary(Path(record["summary_path"]), record["unit_fingerprint"]):
            continue

        root = Path(record["summary_path"]).parent
        summary = json.loads(Path(record["summary_path"]).read_text(encoding="utf-8"))
        context = {
            "dataset_id": summary["dataset_id"], "scene_id": summary["scene_id"],
            "sequence_id": summary["sequence_id"], "sequence_type": summary["sequence_type"],
            "quality_mode": summary.get("quality_name"),
            "analysis_only_quality": str(bool(summary.get("analysis_only_quality", False))).lower()
        }

        for filename, target in (
                ("streaming_timings.csv", timing_rows),
                ("streaming_quality.csv", quality_rows),
                ("streaming_actions.csv", action_rows)
        ):
            target.extend({**context, **row} for row in _read_csv(root / filename))

    return timing_rows, quality_rows, action_rows


def _preferred_quality_rows(
    rows: list[dict],
    *,
    dataset_id: str,
    method: str,
    budget: str,
    halo: str,
) -> dict[int, dict]:
    candidates: dict[int, list[dict]] = defaultdict(list)
    flip_overrides: dict[int, str] = {}

    for row in rows:
        if (row.get("dataset_id") != dataset_id or row.get("quality_mode") != "HIGH"
            or row.get("validity") != "VALIDATED_REFERENCE" or row.get("replicate") != "1"):
            continue

        if row.get("policy") != method or row.get("budget_regions") != budget:
            continue

        if row.get("halo_each_side_pixels") != halo:
            continue

        if row.get("analysis_only_quality", "False").lower() == "true":
            if row.get("hdr_flip_mean") not in (None, ""):
                flip_overrides[int(row["frame"])] = row["hdr_flip_mean"]

            continue

        candidates[int(row["frame"])].append(row)

    result = {}

    for frame, variants in candidates.items():
        complete = [row for row in variants if row.get("hdr_flip_mean") not in (None, "")]
        chosen = complete[0] if complete else variants[0]

        for other in variants:
            for key in ("mse", "rmse"):
                if abs(float(other[key]) - float(chosen[key])) > max(1e-10, abs(float(chosen[key])) * 1e-8):
                    raise ValueError(f"Conflicting duplicate quality records for {dataset_id}/{method}/f{frame}/{key}")

        if chosen.get("hdr_flip_mean") in (None, "") and frame in flip_overrides:
            chosen = {
                **chosen, "hdr_flip_mean": flip_overrides[frame],
                "hdr_flip_source": "matched analysis-only quality replay; same frame/output/config"
            }

        result[frame] = chosen

    return result


def _trajectory_quality_summary(
    method_rows: dict[int, dict],
    full_rows: dict[int, dict],
    cut_frame: int | None,
) -> dict:
    common = sorted(set(method_rows) & set(full_rows))

    if not common:
        return {}

    cut_frame = int(cut_frame) if cut_frame is not None else None
    first = common[0]
    pre = [frame for frame in common if cut_frame is not None and frame < cut_frame]
    post = [frame for frame in common if cut_frame is not None and frame >= cut_frame]

    if not pre:
        pre = [frame for frame in common if frame < common[min(8, len(common) - 1)]]

    baseline_rmses = [float(method_rows[f]["rmse"]) for f in common]
    full_rmses = [float(full_rows[f]["rmse"]) for f in common]
    baseline_flips = [
        float(method_rows[frame]["hdr_flip_mean"])
        for frame in common
        if method_rows[frame].get("hdr_flip_mean") not in (None, "")
    ]
    full_flips = [
        float(full_rows[frame]["hdr_flip_mean"])
        for frame in common
        if full_rows[frame].get("hdr_flip_mean") not in (None, "")
    ]

    def median_metric(frames: list[int], metric: str, source: dict[int, dict]) -> float | None:
        vals = [float(source[f][metric]) for f in frames if source[f].get(metric) not in (None, "")]
        return _median(vals)

    return {
        "compared_frame_count": len(common),
        "first_evaluated_frame": first,
        "mean_rmse": float(np.mean(baseline_rmses)),
        "mean_fullrun_rmse": float(np.mean(full_rmses)),
        "mean_rmse_delta_vs_fullrun": float(
            np.mean(np.asarray(baseline_rmses) - np.asarray(full_rmses)),
        ),
        "mean_hdr_flip": float(np.mean(baseline_flips)) if baseline_flips else None,
        "mean_fullrun_hdr_flip": float(np.mean(full_flips)) if full_flips else None,
        "mean_hdr_flip_delta_vs_fullrun": (
            float(np.mean(baseline_flips) - np.mean(full_flips))
            if baseline_flips and full_flips
            else None
        ),
        "pre_cut_rmse": median_metric(pre, "rmse", method_rows),
        "pre_cut_hdr_flip": median_metric(pre, "hdr_flip_mean", method_rows),
        "first_post_cut_rmse": method_rows.get(cut_frame, {}).get("rmse") if cut_frame is not None else None,
        "first_post_cut_fullrun_rmse": full_rows.get(cut_frame, {}).get("rmse") if cut_frame is not None else None,
        "first_post_cut_hdr_flip": method_rows.get(cut_frame, {}).get("hdr_flip_mean") if cut_frame is not None else None,
        "max_post_cut_rmse": max((float(method_rows[f]["rmse"]) for f in post), default=None),
        "max_post_cut_hdr_flip": max(
            (
                float(method_rows[frame]["hdr_flip_mean"])
                for frame in post
                if method_rows[frame].get("hdr_flip_mean") not in (None, "")
            ),
            default=None,
        ),
    }


def _recovery(
    policy: dict[int, dict],
    full: dict[int, dict],
    cut_frame: int | None,
    threshold: float,
) -> dict:
    if cut_frame is None:
        return {"recovery_status": "NOT_APPLICABLE", "recovery_frames": None, "threshold_ratio": threshold}

    seq = sorted(frame for frame in set(policy) & set(full) if frame >= cut_frame)

    for a, b in zip(seq, seq[1:]):
        if b != a + 1:
            continue

        first_frame_below_limit = (
            float(policy[a]["rmse"]) <= threshold * float(full[a]["rmse"])
        )
        second_frame_below_limit = (
            float(policy[b]["rmse"]) <= threshold * float(full[b]["rmse"])
        )
        if first_frame_below_limit and second_frame_below_limit:
            return {
                "recovery_status": "RECOVERED", "recovery_frames": a - cut_frame,
                "recovery_start_frame": a, "threshold_ratio": threshold
            }

    return {
        "recovery_status": "RIGHT_CENSORED", "recovery_frames": None,
        "observed_post_cut_frames": len(seq), "threshold_ratio": threshold
    }


def _unique_detector_rows(process_rows: list[dict], dataset_id: str) -> list[dict]:
    """Collapse deterministic detector repeats to one decision per frame."""
    by_frame: dict[int, list[dict]] = defaultdict(list)

    for row in process_rows:
        by_frame[int(row["frame"])].append(row)

    result = []

    for frame, repeated in sorted(by_frame.items()):
        decisions = {
            str(row.get("camera_cut_detected", "False")).lower() in {"true", "1"}
            for row in repeated
        }

        if len(decisions) != 1:
            raise ValueError(f"Cut detector decisions vary across repetitions for {dataset_id}, frame {frame}")

        result.append(
            {
                **repeated[0],
                "camera_cut_detected": next(iter(decisions)),
                "detector_process_repetitions": len(repeated),
            },
        )

    return result


def _detector_metrics(
    entries: dict,
    action_rows: list[dict],
) -> tuple[list[dict], dict]:
    action_by_dataset: dict[str, list[dict]] = defaultdict(list)

    for row in action_rows:
        if row.get("replay_mode") == "actual_streaming" and row.get("halo_each_side_pixels") == "48":
            action_by_dataset[row["dataset_id"]].append(row)

    per_trajectory = []
    short_counts: dict[str, int | float | None] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    static_counts: dict[str, int | float | None] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    for dataset_id, entry in sorted(entries.items()):
        if dataset_id == "extension_hf_geometry_static_64f":
            input_dir = Path(entry["input_dir"])
            frames = list(map(int, entry["frames"]))
            prior = read_pfm(input_dir / entry["inputs"]["color"].format(frame=frames[0]))
            changes = []

            for frame in frames[1:]:
                curr = read_pfm(input_dir / entry["inputs"]["color"].format(frame=frame))
                changes.append(
                    {"frame": frame, "input_change_mean": float(np.mean(np.abs(curr.astype(np.float64) - prior.astype(np.float64))))},
                )
                prior = curr

            _, protocol = _load_locked_detector()
            detected_rows = _detect_sequence(changes, float(protocol["threshold_multiplier"]))
            target = None
            seq_rows = detected_rows
            source = "CPU replay over existing verified static-control noisy input; no GPU denoising"
        else:
            # The input-only detector is deterministic. Repeated process runs are
            # latency replicates, not new frame-level detector observations. Keep
            # one decision per (frame, trajectory), and reject any disagreement.
            seq_rows = _unique_detector_rows(action_by_dataset.get(dataset_id, []), dataset_id)
            target = _cut_frame_from_metadata(entry)
            source = "online decisions from the cut-triggered streaming worker"

        tp = fp = fn = tn = 0
        trigger_frames = []

        for row in seq_rows:
            frame = int(row["frame"])
            observed = str(row.get("camera_cut_detected", "False")).lower() == "true" or str(row.get("camera_cut_detected", "0")) == "1"
            positive = target is not None and frame == target

            if observed:
                trigger_frames.append(frame)

            if positive and observed:
                tp += 1
            elif positive and not observed:
                fn += 1
            elif not positive and observed:
                fp += 1
            else:
                tn += 1

        counts = static_counts if dataset_id == "extension_hf_geometry_static_64f" else short_counts
        counts["tp"] = int(counts["tp"] or 0) + tp
        counts["fp"] = int(counts["fp"] or 0) + fp
        counts["fn"] = int(counts["fn"] or 0) + fn
        counts["tn"] = int(counts["tn"] or 0) + tn
        per_trajectory.append({
            "dataset_id": dataset_id, "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"],
            "sequence_type": (
                "static"
                if "static" in entry["sequence_id"].lower()
                else "camera_cut" if target is not None else "lateral_pan"
            ),
            "event_frame_from_metadata": target, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "detected_frames": ";".join(map(str, trigger_frames)),
            "false_alarms_per_trajectory": fp if target is None else max(0, fp),
            "detector_process_repetitions": (max((int(row.get("detector_process_repetitions", 1)) for row in seq_rows), default=1)
                                             if dataset_id != "extension_hf_geometry_static_64f" else 1),
            "detector_evidence": source,
            "detector_validity": "VALIDATED_INPUT_ONLY"
        })

    for counts in (short_counts, static_counts):
        true_positives = int(counts["tp"] or 0)
        false_positives = int(counts["fp"] or 0)
        false_negatives = int(counts["fn"] or 0)
        counts["precision"] = (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else None
        )
        counts["recall"] = (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives
            else None
        )

    metrics = {
        "short_trajectory_test": short_counts, "static_control_detector_only": static_counts,
        "trajectory_count_short_test": sum(row["sequence_type"] != "static" for row in per_trajectory),
        "trajectory_count_including_static_control": len(per_trajectory)
    }
    return per_trajectory, metrics


def _load_locked_detector() -> tuple[dict, dict]:
    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))

    if lock.get("status") != "LOCKED_BEFORE_TEST_EVALUATION":
        raise ValueError("No locked Stage B detector configuration")

    return lock, lock["design"]["cut_detector"]


def aggregate_cut_baseline() -> dict:
    state_path = CUT_ROOT / "checkpoints" / "cut_triggered_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    lock, detector = _load_locked_detector()
    timing, quality, actions = _read_valid_baseline_rows(state)

    if not timing:
        raise ValueError("No valid cut-triggered baseline timing samples were found")

    table_dir = CUT_ROOT / "tables"
    _write_csv(table_dir / "cut_triggered_timing_samples.csv", timing)
    _write_csv(table_dir / "cut_triggered_quality_samples.csv", quality)
    _write_csv(table_dir / "cut_triggered_action_samples.csv", actions)

    ext_quality = _read_csv(EXTENSION_QUALITY)
    ext_timing = _read_csv(EXTENSION_TIMING)
    _, entries, _ = _extension_entries()
    entries = {key: value for key, value in entries.items() if key != "extension_hf_geometry_static_64f"}
    per_method = []
    comparisons = []
    quality_by_method: dict[tuple[str, str], dict[int, dict]] = {}
    method_specs = [
        ("FullRUN", "1", "all"),
        ("AgeMotion K=1", "1", "48"),
        ("AgeMotion K=4", "4", "48"),
        ("FeaturePredictor K=4", "4", "48"),
    ]

    for dataset_id, entry in sorted(entries.items()):
        cut_frame = _cut_frame_from_metadata(entry)

        for label, budget, halo in method_specs:
            if label == "FullRUN":
                source_policy = "FullRUN"
            elif label.startswith("AgeMotion"):
                source_policy = "AgeMotion"
            else:
                source_policy = "FeaturePredictor"
            actual_halo = "all" if label == "FullRUN" else halo
            rows = _preferred_quality_rows(
                ext_quality,
                dataset_id=dataset_id,
                method=source_policy,
                budget=budget,
                halo=actual_halo,
            )
            quality_by_method[(dataset_id, label)] = rows
            process_values: dict[int, list[float]] = defaultdict(list)

            for row in ext_timing:
                is_matching_trajectory = row.get("dataset_id") == dataset_id
                is_valid_quality = (
                    row.get("quality_mode") == "HIGH"
                    and row.get("validity") == "VALIDATED_REFERENCE"
                    and row.get("analysis_only_quality", "False").lower() != "true"
                )
                is_matching_configuration = (
                    row.get("policy") == source_policy
                    and row.get("budget_regions") == budget
                    and row.get("halo_each_side_pixels") == actual_halo
                    and row.get("replay_mode") == "actual_streaming"
                )
                if (
                    is_matching_trajectory
                    and is_valid_quality
                    and is_matching_configuration
                ):
                    process_values[int(row["replicate"])].append(float(row["pipeline_latency_ms"]))

            process_medians = [
                float(np.median(values))
                for _rep, values in sorted(process_values.items())
                if values
            ]
            sequence_type = (
                "camera_cut" if cut_frame is not None else "lateral_pan"
            )
            initial_frame = min(rows) if rows else None
            post_initial_rmse = [
                float(row["rmse"])
                for frame, row in rows.items()
                if initial_frame is not None and frame > initial_frame
            ]
            post_initial_flips = [
                float(row["hdr_flip_mean"])
                for frame, row in rows.items()
                if initial_frame is not None
                and frame > initial_frame
                and row.get("hdr_flip_mean") not in (None, "")
            ]
            per_method.append(
                {
                    "dataset_id": dataset_id,
                    "scene_id": entry["scene_id"],
                    "sequence_id": entry["sequence_id"],
                    "sequence_type": sequence_type,
                    "method": label,
                    "quality_mode": "HIGH",
                    "budget_regions": budget,
                    "halo_each_side_pixels": actual_halo,
                    "mean_rmse_frames25_39": (
                        float(np.mean(post_initial_rmse))
                        if len(rows) > 1
                        else None
                    ),
                    "mean_hdr_flip_frames25_39": (
                        float(np.mean(post_initial_flips))
                        if len(rows) > 1
                        else None
                    ),
                    "process_replicates": len(process_medians),
                    "median_process_latency_ms": _median(process_medians),
                    "process_latency_p10_ms": _percentile(process_medians, 10),
                    "process_latency_p90_ms": _percentile(process_medians, 90),
                    "timing_validity": "EXPLORATORY_WDDM",
                    "quality_validity": "VALIDATED_REFERENCE",
                },
            )

        base_method = "CutTriggeredFullRefresh"
        base_rows = {
            int(row["frame"]): row
            for row in quality
            if row.get("dataset_id") == dataset_id
            and row.get("quality_mode") == "HIGH"
            and row.get("replicate") == "1"
            and row.get("halo_each_side_pixels") == "48"
            and row.get("analysis_only_quality", "false").lower() != "true"
        }
        base_proc: dict[int, list[float]] = defaultdict(list)

        for row in timing:
            if row.get("dataset_id") == dataset_id and row.get("halo_each_side_pixels") == "48":
                base_proc[int(row["replicate"])].append(float(row["pipeline_latency_ms"]))

        process_medians = [float(np.median(values)) for _rep, values in sorted(base_proc.items()) if values]
        per_method.append({
            "dataset_id": dataset_id, "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"], "sequence_type": "camera_cut" if cut_frame is not None else "lateral_pan",
            "method": base_method, "quality_mode": "HIGH", "budget_regions": 1,
            "halo_each_side_pixels": 48,
            "mean_rmse_frames25_39": (float(np.mean([float(v["rmse"]) for f, v in base_rows.items() if f > min(base_rows)]))
                                      if len(base_rows) > 1 else None),
            'mean_hdr_flip_frames25_39': (
                float(
                    np.mean(
                        [
                            float(v['hdr_flip_mean'])
                            for f, v in base_rows.items()
                            if f > min(base_rows) and v.get('hdr_flip_mean') not in (None, '')
                        ]
                    )
                )
                if len(base_rows) > 1
                else None
            ),
            "process_replicates": len(process_medians), "median_process_latency_ms": _median(process_medians),
            "process_latency_p10_ms": _percentile(process_medians, 10),
            "process_latency_p90_ms": _percentile(process_medians, 90),
            "timing_validity": "EXPLORATORY_WDDM", "quality_validity": "VALIDATED_REFERENCE"
        })
        all_methods = [label for label, _b, _h in method_specs]
        method_maps = {label: quality_by_method[(dataset_id, label)] for label in all_methods}
        full_rows = method_maps["FullRUN"]
        base_summary = _trajectory_quality_summary(base_rows, full_rows, cut_frame)
        base_ten = _recovery(
            base_rows,
            full_rows,
            cut_frame,
            1.10,
        )
        base_twentyfive = _recovery(
            base_rows,
            full_rows,
            cut_frame,
            1.25,
        )
        comparisons.append({
            "dataset_id": dataset_id, "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"], "sequence_type": "camera_cut" if cut_frame is not None else "lateral_pan",
            "metadata_cut_event_frame": cut_frame, "method": "CutTriggeredFullRefresh", **base_summary,
            **{f"recovery_1_10_{key}": value for key, value in base_ten.items()},
            **{f"recovery_1_25_{key}": value for key, value in base_twentyfive.items()}
        })

        for label, rows in [(name, method_maps[name]) for name in all_methods if name != "FullRUN"]:
            summary = _trajectory_quality_summary(rows, full_rows, cut_frame)
            comparisons.append({
                "dataset_id": dataset_id, "scene_id": entry["scene_id"],
                "sequence_id": entry["sequence_id"], "sequence_type": "camera_cut" if cut_frame is not None else "lateral_pan",
                "metadata_cut_event_frame": cut_frame, "method": label, **summary,
                **{
                    f"recovery_1_10_{key}": value
                    for key, value in _recovery(
                        rows,
                        full_rows,
                        cut_frame,
                        1.10,
                    ).items()
                },
                **{
                    f"recovery_1_25_{key}": value
                    for key, value in _recovery(
                        rows,
                        full_rows,
                        cut_frame,
                        1.25,
                    ).items()
                }
            })

        for competitor in ["AgeMotion K=1", "AgeMotion K=4", "FeaturePredictor K=4", "FullRUN"]:
            base_frames = sorted(set(base_rows) & set(method_maps[competitor]))
            comparisons.append({
                "dataset_id": dataset_id, "scene_id": entry["scene_id"], "sequence_id": entry["sequence_id"],
                "sequence_type": "camera_cut" if cut_frame is not None else "lateral_pan",
                "method": "CutTriggeredFullRefresh_vs_" + competitor,
                "mean_rmse_delta": (
                    float(
                        np.mean(
                            [
                                float(base_rows[f]["rmse"]) - float(method_maps[competitor][f]["rmse"])
                                for f in base_frames
                            ]
                        )
                    )
                    if base_frames
                    else None
                ),
                "mean_hdr_flip_delta": (
                    float(np.mean([
                        float(base_rows[f]["hdr_flip_mean"]) - float(method_maps[competitor][f]["hdr_flip_mean"])
                        for f in base_frames
                        if base_rows[f].get('hdr_flip_mean') not in (None, '')
                        and method_maps[competitor][f].get('hdr_flip_mean') not in (None, '')
                    ]))
                    if base_frames
                    else None
                ),
                "compared_frames": len(base_frames)
            })

    detector_rows, detector_summary = _detector_metrics(
        {**entries, 'extension_hf_geometry_static_64f': _extension_entries()[1]['extension_hf_geometry_static_64f']},
        actions,
    )
    # The static record is included only in detector metrics, not in quality or latency pools.
    _write_csv(table_dir / "cut_detector_by_trajectory.csv", detector_rows)
    _write_csv(table_dir / "cut_baseline_method_by_trajectory.csv", per_method)
    _write_csv(table_dir / "cut_baseline_quality_recovery.csv", comparisons)
    _write_csv(table_dir / "cut_detector_confusion.csv", [detector_summary])
    # False-trigger cost uses independent per-frame process medians; it is a descriptive cost estimate.
    trigger_cost_rows = []
    am_by_frame: dict[tuple[str, int], list[float]] = defaultdict(list)

    for row in ext_timing:
        if (row.get("quality_mode") == "HIGH" and row.get("validity") == "VALIDATED_REFERENCE"
            and row.get("policy") == "AgeMotion" and row.get("budget_regions") == "1"
            and row.get("halo_each_side_pixels") == "48" and row.get("replay_mode") == "actual_streaming"
            and row.get("analysis_only_quality", "False").lower() != "true"):
            am_by_frame[(row["dataset_id"], int(row["frame"]))].append(float(row["pipeline_latency_ms"]))

    for row in timing:
        if str(row.get("camera_cut_detected", "False")).lower() == "true":
            true_cut_frame = _cut_frame_from_metadata(entries[row["dataset_id"]])

            if true_cut_frame is not None and int(row["frame"]) == true_cut_frame:
                continue

            key = (row["dataset_id"], int(row["frame"]))
            am = _median(am_by_frame.get(key, []))
            trigger_cost_rows.append({
                "dataset_id": key[0], "frame": key[1], "trigger_kind": "false_alarm",
                "baseline_cut_refresh_pipeline_ms": float(row["pipeline_latency_ms"]),
                "age_motion_k1_pipeline_median_ms": am,
                "estimated_extra_latency_ms": (float(row["pipeline_latency_ms"]) - am) if am is not None else None,
                "pairing": "independent process medians; descriptive only", "timing_validity": "EXPLORATORY_WDDM"
            })

    _write_csv(table_dir / "cut_false_trigger_cost.csv", trigger_cost_rows)
    return {
        "status": "COMPLETE", "valid_timing_rows": len(timing),
        "quality_rows": len(quality), "detector": detector_summary,
        "cut_triggered_units": len({r["dataset_id"] for r in actions})
    }


def _valid_optix_breakdown_summary(path: Path, fingerprint: str) -> bool:
    from .stage_b_optix import _valid_optix_breakdown_summary as implementation
    return implementation(path, fingerprint)


def run_optix_latency_breakdown(source_root: Path) -> dict:
    from .stage_b_optix import run_optix_latency_breakdown as implementation
    return implementation(source_root)


def aggregate_optix_breakdown() -> dict:
    from .stage_b_optix import aggregate_optix_breakdown as implementation
    return implementation()


def _state_status(path: Path, expected_units: int) -> dict:
    if not path.is_file():
        return {"status": "NOT_STARTED", "completed_units": 0, "expected_units": expected_units}

    value = json.loads(path.read_text(encoding="utf-8"))
    units = value.get("units", {})
    completed = 0
    invalid = []

    for key, record in units.items():
        summary = Path(record.get("summary_path", ""))
        valid = record.get("status") == "COMPLETE"

        if valid and path.name == "cut_triggered_state.json":
            valid = _valid_worker_summary(summary, record.get("unit_fingerprint", ""))
        elif valid:
            valid = _valid_optix_breakdown_summary(summary, record.get("unit_fingerprint", ""))

        if valid:
            completed += 1
        else:
            invalid.append(key)

    return {
        "status": value.get("status", "UNKNOWN"), "completed_units": completed,
        "recorded_units": len(units), "expected_units": expected_units,
        "invalid_or_incomplete_units": invalid,
        "design_fingerprint": value.get("design_fingerprint")
    }


def stage_b_status() -> dict:
    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8")) if PROTOCOL_JSON.is_file() else None
    cut = _state_status(CUT_ROOT / "checkpoints" / "cut_triggered_state.json", 110)
    optix = _state_status(
        STAGE_B_ROOT / "optix_latency_breakdown" / "checkpoints" / "optix_breakdown_state.json",
        3,
    )

    try:
        stage_a_path = _stage_a_input_path()
        evidence = json.loads(stage_a_path.read_text(encoding="utf-8")) if stage_a_path.is_file() else None
    except FileNotFoundError:
        evidence = None

    return {
        "protocol": lock.get("status") if lock else "MISSING",
        "design_fingerprint": lock.get("design_fingerprint") if lock else None,
        "cut_triggered_baseline": cut, "optix_latency_breakdown": optix,
        "publication_numbers_status": evidence.get("status") if evidence else "MISSING",
        "stage_b_root": str(STAGE_B_ROOT.resolve())
    }


def _stage_b_ready() -> tuple[dict, dict]:
    cut_path = CUT_ROOT / "checkpoints" / "cut_triggered_state.json"
    optix_path = STAGE_B_ROOT / "optix_latency_breakdown" / "checkpoints" / "optix_breakdown_state.json"
    cut_state = json.loads(cut_path.read_text(encoding="utf-8")) if cut_path.is_file() else {}
    optix_state = json.loads(optix_path.read_text(encoding="utf-8")) if optix_path.is_file() else {}

    if cut_state.get("status") != "COMPLETE" or len(cut_state.get("units", {})) != 110:
        raise ValueError("CutTriggeredFullRefresh requires 110 valid process units before Stage B can complete")

    if optix_state.get("status") != "COMPLETE" or len(optix_state.get("units", {})) != 3:
        raise ValueError("OptiX latency breakdown requires all three representative worker processes")

    for record in cut_state["units"].values():
        if record.get("status") != "COMPLETE" or not _valid_worker_summary(Path(record["summary_path"]), record["unit_fingerprint"]):
            raise ValueError("Cut baseline contains an invalid, stale, or hash-mismatched process unit")

    for record in optix_state["units"].values():
        if record.get("status") != "COMPLETE" or not _valid_optix_breakdown_summary(Path(record["summary_path"]), record["unit_fingerprint"]):
            raise ValueError("OptiX timing contains an invalid, stale, or hash-mismatched process unit")

    return cut_state, optix_state


def generate_stage_b_report() -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("The Stage B protocol lock is missing")

    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))
    cut_path = CUT_ROOT / "checkpoints" / "cut_triggered_state.json"
    optix_path = STAGE_B_ROOT / "optix_latency_breakdown" / "checkpoints" / "optix_breakdown_state.json"
    cut_status = _state_status(cut_path, 110)
    optix_status = _state_status(optix_path, 3)
    complete = cut_status["completed_units"] == 110 and optix_status["completed_units"] == 3

    if cut_status["completed_units"] == 110:
        aggregate_cut_baseline()

    if optix_status["completed_units"] == 3:
        aggregate_optix_breakdown()

    return {
        "status": "COMPLETE" if complete else "PARTIAL",
        "design_fingerprint": lock["design_fingerprint"],
        "cut_baseline": cut_status,
        "optix_breakdown": optix_status,
    }


def _source_record(path: Path, role: str) -> dict:
    absolute = path.resolve()

    try:
        relative = absolute.relative_to(ROOT).as_posix()
    except ValueError:
        relative = str(absolute)

    record = {"path": relative, "sha256": sha256_file(absolute), "role": role, "bytes": absolute.stat().st_size}

    if absolute.suffix.lower() == ".csv":
        record["row_count"] = len(_read_csv(absolute))

    return record


def _stage_b_sources(cut_state: dict, optix_state: dict) -> list[dict]:
    records: dict[str, dict] = {}
    native_dir = ROOT / "src" / "native"
    paths: list[tuple[Path, str]] = [
        (PROTOCOL_JSON, "locked_protocol"),
        (VALIDATION_ROOT / "input_change_samples.csv", "threshold_validation_signal"),
        (VALIDATION_ROOT / "threshold_grid.csv", "threshold_selection_grid"),
        (ROOT / "src" / "research_pipeline" / "experiments/diagnostics/stage_b.py", "aggregation_and_orchestration_code"),
        (ROOT / "src" / "research_pipeline" / "experiments/diagnostics/stage_b_optix.py", "optix_breakdown_analysis_code"),
        (ROOT / "src" / "research_pipeline" / "workers/streaming.py", "cut_baseline_worker_code"),
        (ROOT / "src" / "research_pipeline" / "workers/optix_cross.py", "instrumented_optix_worker_code"),
        (ROOT / "src" / "research_pipeline" / "denoising/backends.py", "backend_timing_wrapper_code"),
        (ROOT / "tmp" / "optix_standalone" / "research_optix_backend.dll", "instrumented_optix_library"),
    ]
    native_sources: list[Path] = sorted(native_dir.rglob("*"))
    paths.extend(
        (path, "instrumented_optix_native_source")
        for path in native_sources
        if path.is_file() and path.suffix.lower() in {".cpp", ".h", ".hpp"}
    )
    paths.append((native_dir / "CMakeLists.txt", "instrumented_optix_native_build_definition"))

    for directory, role in (
            (CUT_ROOT / "tables", "cut_baseline_aggregate"),
            (STAGE_B_ROOT / "optix_latency_breakdown" / "tables", "optix_latency_aggregate")
    ):
        if directory.is_dir():
            aggregate_csvs: list[Path] = sorted(directory.glob("*.csv"))
            paths.extend((csv_path, role) for csv_path in aggregate_csvs)

    historical_optix = STAGE_B_ROOT / "optix_latency_breakdown" / "historical_before_cache_guard_fix"

    if historical_optix.is_dir():
        paths.extend((p, "optix_pre_fix_historical_measurement") for p in sorted(historical_optix.rglob("*")) if p.is_file())

    for state, role in (
            (cut_state, "cut_baseline_process_evidence"),
            (optix_state, "optix_process_evidence")
    ):
        state_records = list(state.get("units", {}).values()) + list(state.get("superseded_unit_records", []))

        for rec in state_records:
            if rec.get("status") != "COMPLETE":
                continue

            for key, item_role in (("job_path", f"{role}_job"), ("summary_path", f"{role}_summary")):
                if rec.get(key):
                    paths.append((Path(rec[key]), item_role))

            summary_path = Path(rec["summary_path"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            for artifact in summary.get("artifacts", []):
                paths.append((Path(artifact["path"]), f"{role}_artifact"))

            for artifact_path, artifact_hash in summary.get("artifact_sha256", {}).items():
                artifact_path = Path(artifact_path)

                if not artifact_path.is_file() or sha256_file(artifact_path) != artifact_hash:
                    raise ValueError(f"Artifact hash mismatch in process summary: {artifact_path}")

                paths.append((artifact_path, f"{role}_artifact"))

    for path, role in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required Stage B evidence source is missing: {path}")

        record = _source_record(path, role)
        old = records.get(record["path"])

        if old and old["sha256"] != record["sha256"]:
            raise ValueError(f"Source changed while assembling Stage B freeze: {record['path']}")

        records[record["path"]] = record

    return [records[key] for key in sorted(records)]


def freeze_publication_numbers() -> dict:
    stage_a_path = _stage_a_input_path()
    existing = json.loads(stage_a_path.read_text(encoding="utf-8"))

    if existing.get("status") == "FROZEN_FOR_MANUSCRIPT":
        freeze = existing.get("freeze_record", {})

        for source in freeze.get("source_inventory", []):
            path = _stage_a_source_path(source["path"])

            if not path.is_file() or sha256_file(path) != source["sha256"]:
                raise ValueError(f"Frozen publication evidence source changed: {source['path']}")

        return {
            "status": "FROZEN_FOR_MANUSCRIPT", "design_fingerprint": existing.get("design_fingerprint"),
            "idempotent": True, "path": str(stage_a_path.resolve())
        }

    if existing.get("status") != "PROVISIONAL" or existing.get("stage") != "A":
        raise ValueError("Freeze requires the unmodified Stage A PROVISIONAL publication dataset")

    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))

    if lock.get("status") != "LOCKED_BEFORE_TEST_EVALUATION":
        raise ValueError("The locked Stage B protocol is required")

    cut_state, optix_state = _stage_b_ready()
    aggregate_result = generate_stage_b_report()

    if aggregate_result["status"] != "COMPLETE":
        raise ValueError("Stage B aggregate data are incomplete")

    # Revalidate every Stage A source before carrying its numbers forward.
    for source in existing.get("source_inventory", []):
        path = _stage_a_source_path(source["path"])

        if not path.is_file() or sha256_file(path) != source["sha256"]:
            raise ValueError(f"Stage A source changed after its provisional audit: {source['path']}")

    cut_root = CUT_ROOT / "tables"
    optix_root = STAGE_B_ROOT / "optix_latency_breakdown" / "tables"
    detector = _read_csv(cut_root / "cut_detector_confusion.csv")
    methods = _read_csv(cut_root / "cut_baseline_method_by_trajectory.csv")
    recoveries = _read_csv(cut_root / "cut_baseline_quality_recovery.csv")
    false_cost = _read_csv(cut_root / "cut_false_trigger_cost.csv")
    optix_samples = _read_csv(optix_root / "optix_timing_breakdown_samples.csv")
    optix_components = _read_csv(optix_root / "optix_component_summary.csv")
    optix_pairs = _read_csv(optix_root / "optix_paired_latency_summary.csv")

    if not (len(detector) == 1 and len(methods) == 55 and len(optix_samples) == 180
            and len(optix_components) == 12 and len(optix_pairs) == 9):
        raise ValueError("Aggregated Stage B CSV row counts do not match the locked design")

    sources = _stage_b_sources(cut_state, optix_state)
    source_hashes = {record["path"]: record["sha256"] for record in sources}

    # Attach the exact table and provenance hashes to every derived Stage B result.
    def sourced(rows: list[dict], path: Path, evidence: str) -> list[dict]:
        rel = path.relative_to(ROOT).as_posix()
        table_sha = source_hashes[rel]
        return [{**row, "source_path": rel, "source_sha256": table_sha, "evidence_status": evidence} for row in rows]

    stage_b_data = {
        "protocol": {
            "path": PROTOCOL_JSON.relative_to(ROOT).as_posix(),
            "sha256": source_hashes[PROTOCOL_JSON.relative_to(ROOT).as_posix()],
            "design_fingerprint": lock["design_fingerprint"],
            "cut_detector": lock["design"]["cut_detector"],
            "test_cohort": lock["design"]["test_cohort"]
        },
        "cut_triggered_full_refresh": {
            "detector_confusion": sourced(detector, cut_root / "cut_detector_confusion.csv", "VALIDATED_INPUT_ONLY"),
            "method_by_trajectory": sourced(
                methods,
                cut_root / "cut_baseline_method_by_trajectory.csv",
                "QUALITY_VALIDATED_REFERENCE; TIMING_EXPLORATORY_WDDM",
            ),
            "quality_recovery_by_trajectory": sourced(recoveries, cut_root / "cut_baseline_quality_recovery.csv", "VALIDATED_REFERENCE"),
            "false_trigger_cost": sourced(false_cost, cut_root / "cut_false_trigger_cost.csv", "EXPLORATORY_WDDM"),
            "valid_process_unit_count": 110, "timing_sample_count": len(_read_csv(cut_root / "cut_triggered_timing_samples.csv")),
            "quality_sample_count": len(_read_csv(cut_root / "cut_triggered_quality_samples.csv")),
            "action_sample_count": len(_read_csv(cut_root / "cut_triggered_action_samples.csv")),
            "timing_status": "EXPLORATORY_WDDM", "quality_status": "VALIDATED_REFERENCE",
        },
        "optix_latency_breakdown": {
            "component_summary": sourced(optix_components, optix_root / "optix_component_summary.csv", "EXPLORATORY_WDDM"),
            "paired_trajectory_comparisons": sourced(optix_pairs, optix_root / "optix_paired_latency_summary.csv", "EXPLORATORY_WDDM"),
            "timing_samples": sourced(optix_samples, optix_root / "optix_timing_breakdown_samples.csv", "EXPLORATORY_WDDM"),
            "trajectory_count": 3, "process_repetitions_per_trajectory": 1,
            "method_frame_sample_count": 180, "timing_status": "EXPLORATORY_WDDM",
        },
        "source_inventory": sources,
        "failures_and_exclusions": {
            "cut_superseded_attempt_count": len(cut_state.get("superseded_unit_records", [])),
            "cut_noncomplete_unit_records": [key for key, value in cut_state.get("units", {}).items() if value.get("status") != "COMPLETE"],
            "optix_noncomplete_unit_records": [key for key, value in optix_state.get("units", {}).items() if value.get("status") != "COMPLETE"],
        },
    }
    generator = Path(__file__).resolve()
    fingerprint_payload = {
        "stage_a_fingerprint": existing["design_fingerprint"],
        "stage_b_design_fingerprint": lock["design_fingerprint"],
        "stage_b_generator_sha256": sha256_file(generator),
        "source_sha256": source_hashes,
        "algorithm": "publication_numbers_stage_a_plus_targeted_stage_b_v1"
    }
    fingerprint = canonical_digest(fingerprint_payload)
    frozen = dict(existing)
    frozen["stage"] = "A+B"
    frozen["status"] = "FROZEN_FOR_MANUSCRIPT"
    frozen["design_fingerprint"] = fingerprint
    frozen["stage_a_provisional_fingerprint"] = existing["design_fingerprint"]
    frozen["stage_b"] = stage_b_data
    frozen["freeze_record"] = {
        "frozen_utc": _now(), "design_fingerprint": fingerprint,
        "source_inventory": sources, "source_inventory_sha256": canonical_digest(source_hashes),
        "fingerprint_payload": fingerprint_payload,
        "exclusions": stage_b_data["failures_and_exclusions"],
        # This repository exports scientific numbers only; the public workflow
        # does not authorize or implement manuscript-file generation.
        "manuscript_generation_allowed": False
    }
    frozen["measurement_records"].extend([
        {
            "metric": "cut_trigger_detector_confusion", "value": detector[0], "unit": "frame counts/rates",
            "cohort": "six-scene extension, 11 trajectories plus static detector-only sequence",
            "n_scenes": 6, "n_trajectories": 11,
            "source_paths": ["runs/targeted_diagnostics/cut_triggered_full_refresh/tables/cut_detector_confusion.csv"],
            'source_sha256': {
                'runs/targeted_diagnostics/cut_triggered_full_refresh/tables/cut_detector_confusion.csv':
                    source_hashes['runs/targeted_diagnostics/cut_triggered_full_refresh/tables/cut_detector_confusion.csv'],
            },
            "evidence_status": "VALIDATED_INPUT_ONLY"
        },
        {
            "metric": "optix_latency_decomposition", "value": stage_b_data["optix_latency_breakdown"]["component_summary"], "unit": "milliseconds",
            "cohort": "three selected existing trajectories, one process each, 15 evaluated frames per method",
            "n_scenes": 3, "n_trajectories": 3,
            "source_paths": ["runs/targeted_diagnostics/optix_latency_breakdown/tables/optix_component_summary.csv"],
            'source_sha256': {
                'runs/targeted_diagnostics/optix_latency_breakdown/tables/optix_component_summary.csv':
                    source_hashes['runs/targeted_diagnostics/optix_latency_breakdown/tables/optix_component_summary.csv'],
            },
            "evidence_status": "EXPLORATORY_WDDM"
        },
    ])
    _atomic_json(STAGE_A_JSON, frozen)
    return {
        "status": "FROZEN_FOR_MANUSCRIPT", "design_fingerprint": fingerprint,
        "stage_b_source_count": len(sources), "cut_process_units": 110,
        "optix_trajectory_processes": 3, "publication_numbers": str(STAGE_A_JSON.resolve())
    }
