import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yaml

from ...core.hardware import probe_nvidia_devices, validate_gpu_policy
from ...denoising.backends import BackendConfig, OptixDirectBackend, build_optix_native_backend

from ..six_scene.confirmatory import all_experiment_entries, load_config
import numpy as np
from ...core.io import (
    read_csv_dicts as _read_csv,
    atomic_write_json_sorted as _atomic_json,
    write_csv_dicts_atomic as _write_csv,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[4]
EXTENSION_ROOT = ROOT / "results" / "six_scene_cohort"
EXPERIMENT_ID = "denoising_cross_denoiser_confirmatory_20261110"
CROSS_ROOT = ROOT / "runs/cross_denoiser_pilot"
STATE_PATH = CROSS_ROOT / "checkpoints" / "cross_denoiser_state.json"
REPORTS = CROSS_ROOT / "reports"
PROTOCOL_PATH = REPORTS / "design_manifest.json"
TABLES = CROSS_ROOT / "tables"
FIGURES = CROSS_ROOT / "figures"
QUALITY_CSV_SOURCE = EXTENSION_ROOT / "tables" / "quality_frame_samples.csv"
TIMING_CSV_SOURCE = EXTENSION_ROOT / "tables" / "streaming_timing_samples.csv"
CROSS_CONFIG_PATH = ROOT / "configs" / "experiments" / "cross_denoiser.yaml"


def _validate_cross_replay_hardware() -> dict:
    config = yaml.safe_load(CROSS_CONFIG_PATH.read_text(encoding="utf-8"))
    declared = config["hardware"]
    expected_gpu = str(declared["required_gpu"]).removesuffix(" 16 GB").strip()
    policy = {
        "device_policy": "strict_identity", "expected_device": expected_gpu,
        "expected_driver": str(declared["driver"]), "forbid_other_gpus": False
    }
    return validate_gpu_policy(policy, probe_nvidia_devices())



def _entries() -> dict[str, dict]:
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    config = load_config()
    entries, _ = all_experiment_entries(config)
    return {key: value for key, value in entries.items()
            if key != config["scenes"]["long_control"]["dataset_id"]}


def _verify_dataset_inventory(entries: dict[str, dict]) -> list[dict]:
    inventory = []

    for dataset_id, entry in sorted(entries.items()):
        manifest_path = Path(entry["input_manifest"])

        if not manifest_path.is_file() or sha256_file(manifest_path) != entry.get("input_manifest_sha256"):
            raise ValueError(f"Input manifest failed hash validation for {dataset_id}: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if (manifest.get("reference_kind") != "independent_pathtracer_monte_carlo_mean"
            or manifest.get("independent_reference_available") is not True):
            raise ValueError(f"Dataset {dataset_id} does not have an independent PathTracer reference")

        if manifest.get("aov_alignment_verified") is False:
            raise ValueError(f"Dataset {dataset_id} does not have validated AOV alignment")

        verified = 0

        for frame in map(int, entry["frames"]):
            record = manifest.get("frames", {}).get(str(frame))
            if not record:
                raise ValueError(f"Dataset {dataset_id} is missing frame {frame}")

            for channel in ("color", "albedo", "normal", "reference"):
                item = record.get("outputs", {}).get(channel)
                if not item:
                    raise ValueError(f"Dataset {dataset_id} frame {frame} is missing {channel}")

                path = Path(item["path"])
                if not path.is_file() or sha256_file(path) != item.get("sha256"):
                    raise ValueError(f"Dataset {dataset_id} frame {frame} {channel} hash mismatch: {path}")

            motion_path = Path(record.get("source_file_paths", {}).get("motion", ""))
            motion_sha = record.get("source_files_sha256", {}).get("motion")

            if not motion_path.is_file() or not motion_sha or sha256_file(motion_path) != motion_sha:
                raise ValueError(f"Dataset {dataset_id} frame {frame} motion-vector hash mismatch: {motion_path}")

            verified += 1

        inventory.append({
            "dataset_id": dataset_id, "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"], "resolution": entry["resolution"],
            "frame_count": verified, "manifest_path": str(manifest_path.resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "reference_kind": manifest.get("reference_kind"),
            "independent_reference_available": manifest.get("independent_reference_available"),
            "aov_alignment_verified": manifest.get("aov_alignment_verified"),
            "validity": "VALIDATED_REFERENCE"
        })

    if len(inventory) != 11:
        raise ValueError(f"Expected the 11 already-validated short trajectories, got {len(inventory)}")

    return inventory


def _design(backend_build: dict, entries: dict[str, dict], inventory: list[dict]) -> dict:
    return {
        "schema": "cross_denoiser_optix_confirmatory_v1",
        "experiment_id": EXPERIMENT_ID,
        "parent_experiment_id": "denoising_extension_six_scene_20261107",
        "scenes": sorted({str(entry["scene_id"]) for entry in entries.values()}),
        "dataset_ids": sorted(entries),
        "trajectory_count": 11,
        "frames_per_trajectory": 16,
        "initialization_frame_in_timing": False,
        "process_repetitions": 10,
        "policies": [
            {"name": "FullRUN", "budget": "all"},
            {"name": "AgeMotion", "budget": 1},
            {"name": "AgeMotion", "budget": 4},
            {"name": "AgeMotion", "budget": 8},
        ],
        "candidate_geometry": {
            "core_width": 160,
            "core_height": 160,
            "grid": "row-major full-frame core grid; edge cores clipped",
        },
        "optix": {
            "model": "spatial AOV",
            "guides": ["albedo", "world-space normal"],
            "sdk_overlap_pixels": int(backend_build["overlap_pixels"]),
            "input_normalization": "whole-frame HDR intensity per input image; no independent per-tile exposure",
        },
        "quality_metrics": [
            "linear HDR MSE",
            "linear HDR RMSE",
            "official NVIDIA HDR-FLIP v1.7",
        ],
        "comparison_modes": [
            "within-backend regional versus own FullRUN",
            "cross-backend absolute quality and latency points",
        ],
        "timing_validity": "EXPLORATORY_WDDM; process snapshots retained; no exclusivity claim",
        "generalization_unit": (
            "scene; trajectories are nested in scenes; frames are repeated measurements, "
            "not independent scenes"
        ),
        "data_inventory": inventory,
        "oidn_source_tables": {
            "quality_path": str(QUALITY_CSV_SOURCE.resolve()),
            "quality_sha256": sha256_file(QUALITY_CSV_SOURCE),
            "timing_path": str(TIMING_CSV_SOURCE.resolve()),
            "timing_sha256": sha256_file(TIMING_CSV_SOURCE),
        },
        "source_fingerprints": {
            "optix_cpp_sha256": backend_build["source_sha256"],
            "optix_dll_sha256": backend_build["shared_library_sha256"],
            "python_backend_sha256": sha256_file(
                ROOT / "src" / "research_pipeline" / "denoising/backends.py",
            ),
            "worker_sha256": sha256_file(
                ROOT / "src" / "research_pipeline" / "workers/optix_cross.py",
            ),
            "study_sha256": sha256_file(Path(__file__)),
        },
    }


def lock_protocol(*, force: bool = False) -> dict:
    _validate_cross_replay_hardware()
    entries = _entries()
    inventory = _verify_dataset_inventory(entries)
    build = build_optix_native_backend()
    # Initialize the compiled backend to read the native overlap and enforce the GPU pin.
    width, height = map(int, entries["extension_hf_geometry_lateral_pan"]["resolution"])
    probe = OptixDirectBackend(Path(build["shared_library"]))

    try:
        probe.initialize(BackendConfig(width, height, 160, 160))

        if probe.metadata["device"] != "NVIDIA GeForce RTX 5060 Ti":
            raise RuntimeError(f"Protocol requires RTX 5060 Ti, found {probe.metadata['device']}")

        build["overlap_pixels"] = int(probe.metadata["region_overlap_pixels"])
        build["device"] = probe.metadata["device"]
        build["driver_runtime"] = probe.metadata
    finally:
        probe.close()

    if not QUALITY_CSV_SOURCE.is_file() or not TIMING_CSV_SOURCE.is_file():
        raise FileNotFoundError("The completed OIDN source tables are missing")

    design = _design(build, entries, inventory)
    design_hash = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    lock_path = CROSS_ROOT / "protocol_lock.json"
    CROSS_ROOT.mkdir(parents=True, exist_ok=True)

    if lock_path.is_file() and not force:
        previous = json.loads(lock_path.read_text(encoding="utf-8"))

        if previous.get("design_fingerprint") != design_hash:
            old_design = json.loads(json.dumps(previous.get("design", {})))
            new_design = json.loads(json.dumps(design))
            old_sources = old_design.get("source_fingerprints", {})
            new_sources = new_design.get("source_fingerprints", {})
            # Ignore this file's own hash so implementation-only edits do not look like a design change.
            old_sources.pop("study_sha256", None)
            new_sources.pop("study_sha256", None)

            if old_design != new_design:
                raise ValueError(
                    "Existing confirmatory OptiX protocol fingerprint differs from the locked design; preserve and version instead of overwriting",
                )

        return {
            "status": "LOCKED", "design_fingerprint": previous.get("design_fingerprint", design_hash),
            "protocol": str(PROTOCOL_PATH.resolve()), "lock": str(lock_path.resolve()),
            "inventory_count": len(inventory), "backend": previous.get("backend_build", build)
        }

    if lock_path.exists():
        raise FileExistsError("Refusing to replace an existing OptiX protocol lock")

    lock = {
        "schema": "optix_cross_protocol_lock_v1", "status": "LOCKED_BEFORE_CONFIRMATORY_OPTIX_PROCESS_MATRIX",
        "experiment_id": EXPERIMENT_ID, "design": design, "design_fingerprint": design_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(), "backend_build": build
    }
    _atomic_json(lock_path, lock)
    _atomic_json(CROSS_ROOT / "design_manifest.json", lock)
    return {
        "status": "LOCKED", "design_fingerprint": design_hash,
        "protocol": str(PROTOCOL_PATH.resolve()), "lock": str(lock_path.resolve()),
        "inventory_count": len(inventory), "backend": build
    }


def _unit_valid(
    summary_path: Path,
    expected_fingerprint: str,
    expected_summary_sha256: str | None = None,
) -> bool:
    if not summary_path.is_file():
        return False

    try:
        if expected_summary_sha256 and sha256_file(summary_path) != expected_summary_sha256:
            return False

        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        if summary.get("status") != "COMPLETE" or summary.get("unit_fingerprint") != expected_fingerprint:
            return False

        return all(
            Path(item["path"]).is_file()
            and sha256_file(Path(item["path"])) == item["sha256"]
            for item in summary.get("artifacts", [])
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _load_state() -> dict:
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))

    return {
        "schema": "optix_cross_denoiser_state_v1",
        "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": None,
        "units": {},
        "attempts": [],
        "status": "NOT_STARTED",
    }


def run_optix_cross_confirmatory(
    *,
    smoke_only: bool = False,
    force: bool = False,
) -> tuple[int, dict]:
    locked = lock_protocol()
    lock = json.loads(Path(locked["lock"]).read_text(encoding="utf-8"))
    build = lock["backend_build"]
    entries = _entries()
    inventory = lock["design"]["data_inventory"]
    data_by_id = {row["dataset_id"]: row for row in inventory}
    design_fingerprint = lock["design_fingerprint"]

    state = _load_state()
    if state.get("design_fingerprint") not in (None, design_fingerprint):
        raise ValueError("Cross-denoiser state has a different locked design fingerprint")

    state["design_fingerprint"] = design_fingerprint
    state["status"] = "RUNNING"
    tasks = []
    dataset_ids = ["extension_hf_geometry_lateral_pan"] if smoke_only else sorted(entries)
    repetitions = [1] if smoke_only else list(range(1, 11))

    for dataset_id in dataset_ids:
        for replicate in repetitions:
            key = f"{dataset_id}__rep{replicate}"
            tasks.append((dataset_id, replicate, key))

    random.Random(20261110).shuffle(tasks)

    if smoke_only:
        tasks = [("extension_hf_geometry_lateral_pan", 1, "pilot_extension_hf_geometry_lateral_pan__rep1")]

    successful = 0
    failures = []

    for index, (dataset_id, replicate, key) in enumerate(tasks, start=1):
        _validate_cross_replay_hardware()
        entry = entries[dataset_id]
        manifest_path = Path(entry["input_manifest"])
        base_job = {
            "schema": "optix_cross_denoiser_process_job_v1",
            "experiment_id": EXPERIMENT_ID,
            "design_fingerprint": design_fingerprint,
            "dataset_id": dataset_id,
            "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"],
            "sequence_type": (
                "camera_cut"
                if "cut" in str(entry["sequence_id"]).lower()
                else "lateral_pan"
            ),
            "frames": list(map(int, entry["frames"])),
            "resolution": list(map(int, entry["resolution"])),
            "input_manifest": str(manifest_path.resolve()),
            "input_manifest_sha256": entry["input_manifest_sha256"],
            "input_patterns": entry["inputs"],
            "reference_pattern": entry["reference_pattern"],
            "motion_vector_pattern": entry["motion_vector_pattern"],
            "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
            "reference_kind": "independent_pathtracer_monte_carlo_mean",
            "shared_library": build["shared_library"],
            "region_overlap_pixels": int(build["overlap_pixels"]),
            "replicate": replicate,
            "measurement_order_seed": 20261110 + 7919 * replicate,
            "hdr_flip_ppd": 67.0,
            "unit_key": key,
        }
        fingerprint_payload = {
            "job": base_job,
            "worker_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "workers/optix_cross.py"),
            "native_source_sha256": build["source_sha256"],
            "shared_library_sha256": build["shared_library_sha256"],
            "input_manifest_sha256": data_by_id[dataset_id]["manifest_sha256"],
        }
        unit_fingerprint = hashlib.sha256(
            json.dumps(
                fingerprint_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode(),
        ).hexdigest()
        base_job["unit_fingerprint"] = unit_fingerprint
        unit_state = state["units"].setdefault(key, {"attempts": []})

        # Reuse an attempt only when its input fingerprint and artifact hashes still match.
        if not force:
            existing = None
            for item in reversed(unit_state["attempts"]):
                if item.get("unit_fingerprint") != unit_fingerprint:
                    continue

                summary_path = Path(item.get("summary_path", ""))
                if _unit_valid(summary_path, unit_fingerprint, item.get("summary_sha256")):
                    existing = item
                    break

            if existing:
                successful += 1
                continue

        attempt_id = "attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = CROSS_ROOT / ("pilot" if smoke_only else "processes") / key / attempt_id
        out.mkdir(parents=True, exist_ok=False)
        base_job["out_dir"] = str(out.resolve())
        job_path = out / "job.json"
        _atomic_json(job_path, base_job)
        env = os.environ.copy()
        env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        stdout_path, stderr_path = out / "worker.stdout.log", out / "worker.stderr.log"
        command = [
            sys.executable,
            "-m",
            "src.research_pipeline.workers.optix_cross",
            "--job",
            str(job_path),
        ]
        started = datetime.now(timezone.utc).isoformat()

        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

            try:
                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=1800,
                    check=False,
                    creationflags=creationflags,
                )
                returncode = int(proc.returncode)
                failure = None if returncode == 0 else f"worker exit code {returncode}"
            except subprocess.TimeoutExpired:
                returncode, failure = None, "worker timeout after 1800 seconds"
            except Exception as exc:
                returncode, failure = None, f"{type(exc).__name__}: {exc}"

        summary_path = out / "summary.json"
        status_value = "FAILED"
        if returncode == 0 and _unit_valid(summary_path, unit_fingerprint):
            status_value = "COMPLETE"

        attempt = {
            "unit_key": key,
            "unit_fingerprint": unit_fingerprint,
            "attempt_id": attempt_id,
            "attempt_dir": str(out.resolve()),
            "summary_path": str(summary_path.resolve()),
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "returncode": returncode,
            "failure": failure,
            "summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
            "job_sha256": sha256_file(job_path),
            "status": status_value,
        }
        unit_state["attempts"].append(attempt)
        unit_state["status"] = attempt["status"]
        state["progress"] = {
            "completed": index,
            "total": len(tasks),
            "successful": successful + int(attempt["status"] == "COMPLETE"),
            "current_unit": key,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_json(STATE_PATH, state)

        if attempt["status"] == "COMPLETE":
            successful += 1
        else:
            failures.append({
                "unit_key": key,
                "attempt_dir": str(out.resolve()),
                "failure": failure,
                "summary": (
                    json.loads(summary_path.read_text(encoding="utf-8"))
                    if summary_path.is_file()
                    else None
                ),
            })

        if smoke_only:
            break

    if smoke_only:
        state["pilot_status"] = "COMPLETE" if successful == 1 and not failures else "INCONCLUSIVE"
        state["pilot_unit_count"] = successful
        state["status"] = "PILOT_ONLY"
    else:
        all_expected = len(entries) * 10
        valid_units = _valid_optix_units(state)
        valid_count = len(valid_units)
        repetition_counts = {}

        for unit in valid_units:
            summary = unit["summary"]
            repetition_counts[summary["dataset_id"]] = repetition_counts.get(summary["dataset_id"], 0) + 1

        complete_sequences = sum(
            repetition_counts.get(dataset_id, 0) == 10
            for dataset_id in entries
        )
        state["status"] = (
            "COMPLETE"
            if valid_count == all_expected and complete_sequences == len(entries)
            else "INCOMPLETE"
        )
        state["expected_process_units"] = all_expected
        state["valid_process_units"] = valid_count
        state["complete_trajectory_count"] = complete_sequences

    _atomic_json(STATE_PATH, state)
    result = {
        "status": state["status"],
        "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": design_fingerprint,
        "processed_units": successful,
        "task_count": len(tasks),
        "failed_units": failures,
        "state_path": str(STATE_PATH.resolve()),
        "protocol": str(PROTOCOL_PATH.resolve()),
        "smoke_only": smoke_only,
    }
    return (0 if state["status"] in ("COMPLETE", "PILOT_ONLY") else 2), result


def _median(values: list[float]) -> float | None:
    if not values:
        return None

    return float(np.median(np.asarray(values, dtype=float)))


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None

    return float(np.quantile(np.asarray(values, dtype=float), q))


def _valid_optix_units(state: dict) -> list[dict]:
    rows = []
    for key, unit in state.get("units", {}).items():
        if key.startswith("pilot_"):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if attempt.get("status") != "COMPLETE":
                continue

            summary_path = Path(attempt.get("summary_path", ""))
            if not _unit_valid(summary_path, attempt.get("unit_fingerprint", ""), attempt.get("summary_sha256")):
                continue

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append(
                {"unit_key": key, "summary_path": str(summary_path.resolve()), "summary": summary, "attempt": attempt},
            )
            break

    return rows


def _load_optix_tables(units: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    timings, qualities, actions = [], [], []

    for unit in units:
        summary = unit["summary"]

        for filename, destination in (
                ("streaming_timings.csv", timings),
                ("sequence_quality.csv", qualities),
                ("policy_actions.csv", actions)
        ):
            path = Path(unit["summary_path"]).parent / filename
            if not path.is_file():
                continue

            for row in _read_csv(path):
                row["backend"] = "OptiX"
                row["process_summary_sha256"] = sha256_file(Path(unit["summary_path"]))

                if destination is qualities:
                    row["process_summary"] = unit["summary_path"]

                row["timing_validity"] = summary.get("timing_validity", "EXPLORATORY_WDDM")
                destination.append(row)

    return timings, qualities, actions


def _oidn_tables(dataset_ids: set[str]) -> tuple[list[dict], list[dict]]:
    timings_raw, quality_raw = _read_csv(TIMING_CSV_SOURCE), _read_csv(QUALITY_CSV_SOURCE)
    timings = [row for row in timings_raw if row.get("dataset_id") in dataset_ids
               and row.get("policy") in ("FullRUN", "AgeMotion")
               and row.get("replay_mode") == "actual_streaming"
               and row.get("lifecycle") == "persistent_slots"
               and row.get("validity") == "VALIDATED_REFERENCE"
               and row.get("timing_validity") == "EXPLORATORY_WDDM"
               and str(row.get("analysis_only_quality", "False")).lower() != "true"
               and int(float(row.get("frame") or -1)) > 24
               and (row.get("policy") == "FullRUN" or int(float(row.get("budget_regions") or 0)) in (1, 4, 8))
               and (row.get("policy") == "FullRUN" or int(float(row.get("halo_each_side_pixels") or 0)) in (48, 96))]
    quality: list[dict[str, Any]] = [row for row in quality_raw if row.get("dataset_id") in dataset_ids
               and row.get("policy") in ("FullRUN", "AgeMotion")
               and row.get("replay_mode") == "actual_streaming"
               and row.get("lifecycle") == "persistent_slots"
               and row.get("validity") == "VALIDATED_REFERENCE"
               and str(row.get("analysis_only_quality", "False")).lower() != "true"
               and row.get("hdr_flip_mean") not in (None, "")
               and int(float(row.get("frame") or -1)) > 24
               and (row.get("policy") == "FullRUN" or int(float(row.get("budget_regions") or 0)) in (1, 4, 8))
               and (row.get("policy") == "FullRUN" or int(float(row.get("halo_each_side_pixels") or 0)) in (48, 96))]

    # A pre-existing quality-only HDR-FLIP repair may fill metrics that were
    # absent from the original quality export. Keep these rows as a separate
    # provenance class; they never enter the timing table. Verify every
    # checkpoint artifact before using its metric rows.
    extension_root = QUALITY_CSV_SOURCE.parents[1]
    repair_state_path = extension_root / "checkpoints" / "extension_state.json"

    if repair_state_path.is_file():
        repair_state = json.loads(repair_state_path.read_text(encoding="utf-8"))
        repair_stage = repair_state.get("stages", {}).get("hdr_flip_repair", {})

        for repaired in repair_stage.get("repaired_units", []):
            summary_path = Path(repaired.get("summary_path", ""))

            if not summary_path.is_file():
                raise FileNotFoundError(f"Missing HDR-FLIP repair checkpoint: {summary_path}")

            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if (summary.get("status") != "COMPLETE" or
                summary.get("analysis_only_quality") is not True or
                repaired.get("analysis_only_quality") is not True):
                raise ValueError(f"Invalid quality-only HDR-FLIP checkpoint: {summary_path}")

            for artifact_path, expected_hash in summary.get("artifact_sha256", {}).items():
                artifact = Path(artifact_path)

                if not artifact.is_file() or sha256_file(artifact) != expected_hash:
                    raise ValueError(f"HDR-FLIP repair artifact failed SHA-256 validation: {artifact}")

            if summary.get("dataset_id") not in dataset_ids:
                continue

            unit_key = str(repaired.get("unit_key", ""))
            unit_attempts = repair_state.get("units", {}).get("streaming", {}).get(unit_key, {}).get("attempts", [])
            base_summary = None

            for attempt in reversed(unit_attempts):
                candidate_path = Path(attempt.get("summary_path", ""))

                if not candidate_path.is_file():
                    continue

                candidate = json.loads(candidate_path.read_text(encoding="utf-8"))

                if candidate.get("status") == "COMPLETE" and not candidate.get("analysis_only_quality", False):
                    base_summary = candidate
                    break

            if base_summary is None:
                raise ValueError(f"Quality-only replay has no valid original OIDN run for comparison: {unit_key}")

            source_mismatch = (
                summary.get("input_source_manifest_sha256")
                != base_summary.get("input_source_manifest_sha256")
                or summary.get("reference_source_manifest_sha256")
                != base_summary.get("reference_source_manifest_sha256")
            )
            configuration_mismatch = (
                summary.get("quality_name")
                != base_summary.get("quality_name", base_summary.get("quality_mode"))
                or summary.get("policy") != base_summary.get("policy")
                or summary.get("replicate") != base_summary.get("replicate")
            )

            if source_mismatch or configuration_mismatch:
                raise ValueError(
                    "Quality-only replay does not match its original OIDN "
                    f"inputs/configuration: {unit_key}"
                )

            quality_path = Path(summary.get("quality_log", ""))

            if not quality_path.is_file():
                raise FileNotFoundError(f"Missing HDR-FLIP quality log: {quality_path}")

            for row in _read_csv(quality_path):
                if int(float(row.get("frame") or -1)) <= 24 or row.get("hdr_flip_mean") in (None, ""):
                    continue

                base_key = (
                    str(summary["dataset_id"]), str(summary["quality_name"]),
                    str(row.get("policy")), str(row.get("budget_regions")),
                    str(row.get("halo_each_side_pixels")), str(row.get("frame"))
                )
                base_matches = [source for source in quality_raw
                                if str(source.get("dataset_id")) == base_key[0]
                                and str(source.get("quality_mode")) == base_key[1]
                                and str(source.get("policy")) == base_key[2]
                                and str(source.get("budget_regions")) == base_key[3]
                                and str(source.get("halo_each_side_pixels")) == base_key[4]
                                and str(source.get("frame")) == base_key[5]
                                and str(source.get("replicate")) == "1"
                                and str(source.get("analysis_only_quality", "False")).lower() != "true"]

                if len(base_matches) != 1:
                    raise ValueError(
                        "Expected one original OIDN quality row for repaired metric "
                        f"{base_key}, found {len(base_matches)}",
                    )

                original_row = base_matches[0]

                if (float(row["rmse"]) != float(original_row["rmse"]) or
                    float(row["mse"]) != float(original_row["mse"])):
                    raise ValueError(f"Quality-only replay changed OIDN RMSE/MSE for {base_key}")

                quality.append({
                    **row,
                    "dataset_id": summary["dataset_id"],
                    "quality_mode": summary["quality_name"],
                    "reference_kind": summary.get("reference_kind", "independent_pathtracer_monte_carlo_mean"),
                    "validity": "VALIDATED_REFERENCE",
                    "timing_validity": "EXPLORATORY_WDDM",
                                    "analysis_only_quality": "True",
                    "quality_provenance": "ANALYSIS_ONLY_HDR_FLIP_REPAIR",
                    "quality_replay_rmse_mse_parity": "EXACT",
                    "source_summary": str(summary_path),
                    "source_summary_sha256": sha256_file(summary_path)
                })

    # Pairing must be unique after combining the frozen source table and
    # separately checkpointed quality-only repairs.
    seen_quality_keys: set[tuple[str, ...]] = set()
    unique_quality = []

    for row in quality:
        key = (
            str(row.get("dataset_id")), str(row.get("quality_mode")),
            str(row.get("policy")), str(row.get("budget_regions")),
            str(row.get("halo_each_side_pixels")), str(row.get("frame"))
        )

        if key in seen_quality_keys:
            raise ValueError(f"Duplicate OIDN quality observation after HDR-FLIP repair merge: {key}")

        seen_quality_keys.add(key)
        row.setdefault("quality_provenance", "ORIGINAL_VALIDATED_QUALITY_CAPTURE")
        unique_quality.append(row)

    return timings, unique_quality


def _make_summary_tables(optix_timing: list[dict], optix_quality: list[dict],
                         oidn_timing: list[dict], oidn_quality: list[dict]) -> dict:
    # within-backend frame pairing for regional speedup, reduced first per process
    # and only then across process repetitions.
    process_ratio_rows = []
    method_sets = [("OptiX", optix_timing), ("OIDN", oidn_timing)]

    for backend, rows in method_sets:
        for dataset_id in sorted({str(r["dataset_id"]) for r in rows}):
            if backend == "OptiX":
                qualities = ["OptiX"]
                halos = [128]
            else:
                qualities = [
                    quality
                    for quality in ("HIGH", "BALANCED")
                    if any(
                        row.get("quality_mode") == quality
                        for row in rows
                        if row["dataset_id"] == dataset_id
                    )
                ]
                halos = [48, 96]

            for quality_mode in qualities:
                for halo in halos:
                    for k in (1, 4, 8):
                        config_rows = [
                            row
                            for row in rows
                            if row["dataset_id"] == dataset_id
                            and (backend == "OptiX" or row.get("quality_mode") == quality_mode)
                            and row.get("policy") == "AgeMotion"
                            and int(float(row.get("budget_regions") or 0)) == k
                            and (
                                backend == "OptiX"
                                or int(float(row.get("halo_each_side_pixels") or 0)) == halo
                            )
                        ]

                        if not config_rows:
                            continue

                        full_rows = [
                            row
                            for row in rows
                            if row["dataset_id"] == dataset_id
                            and (backend == "OptiX" or row.get("quality_mode") == quality_mode)
                            and row.get("policy") == "FullRUN"
                        ]

                        if backend == "OptiX":
                            full_map = {}

                            for r in full_rows:
                                pair_key = (int(float(r["replicate"])), int(float(r["frame"])))

                                if pair_key in full_map:
                                    raise ValueError(
                                        "Duplicate FullRUN timing pair for "
                                        f"{backend}/{dataset_id}/{pair_key}"
                                    )

                                full_map[pair_key] = float(r["pipeline_latency_ms"])

                            ratios: dict[int, list[float]] = {}
                            regional_pairs = set()

                            for row in config_rows:
                                key = (
                                    int(float(row["replicate"])),
                                    int(float(row["frame"])),
                                )

                                if key in regional_pairs:
                                    raise ValueError(
                                        "Duplicate regional timing pair for "
                                        f"{backend}/{dataset_id}/{quality_mode}/K{k}/halo{halo}/{key}",
                                    )

                                regional_pairs.add(key)
                                denominator = float(row["pipeline_latency_ms"])
                                numerator_value = full_map.get(key)

                                if isinstance(numerator_value, (float, int)) and numerator_value > 0 and denominator > 0:
                                    ratios.setdefault(key[0], []).append(float(numerator_value) / denominator)

                            for replicate, values in sorted(ratios.items()):
                                process_ratio_rows.append({
                                    "backend": backend,
                                    "dataset_id": dataset_id,
                                    "scene_id": config_rows[0].get("scene_id"),
                                    "sequence_id": config_rows[0].get("sequence_id"),
                                    "quality_mode": quality_mode,
                                    "budget_regions": k,
                                    "halo_or_overlap_pixels": halo,
                                    "replicate": replicate,
                                    "frame_count": len(values),
                                    "median_frame_paired_speedup": _median(values),
                                    "pairing_unit": "process; same frames in a shared OptiX replay",
                                    "timing_validity": "EXPLORATORY_WDDM",
                                })
                        else:
                            full_by_frame: dict[int, list[float]] = {}
                            regional_by_frame: dict[int, list[float]] = {}

                            for row in full_rows:
                                frame = int(float(row["frame"]))
                                full_by_frame.setdefault(frame, []).append(
                                    float(row["pipeline_latency_ms"]),
                                )

                            for row in config_rows:
                                frame = int(float(row["frame"]))
                                regional_by_frame.setdefault(frame, []).append(
                                    float(row["pipeline_latency_ms"]),
                                )

                            paired_frames = sorted(set(full_by_frame) & set(regional_by_frame))

                            for frame in paired_frames:
                                full_median = _median(full_by_frame[frame])
                                regional_median = _median(regional_by_frame[frame])

                                if full_median and regional_median and regional_median > 0:
                                    process_ratio_rows.append({
                                        "backend": backend,
                                        "dataset_id": dataset_id,
                                        "scene_id": config_rows[0].get("scene_id"),
                                        "sequence_id": config_rows[0].get("sequence_id"),
                                        "quality_mode": quality_mode,
                                        "budget_regions": k,
                                        "halo_or_overlap_pixels": halo,
                                        "replicate": "frame_median_across_processes",
                                        "frame": frame,
                                        "frame_count": 1,
                                        "median_frame_paired_speedup": full_median / regional_median,
                                        "fullrun_process_repetitions": len(full_by_frame[frame]),
                                        "regional_process_repetitions": len(regional_by_frame[frame]),
                                        "pairing_unit": "same frame; independent configuration process medians",
                                        "timing_validity": "EXPLORATORY_WDDM",
                                    })

    speed_summary = []
    key_groups = {}

    for row in process_ratio_rows:
        key = (
            row["backend"],
            row["dataset_id"],
            row["quality_mode"],
            row["budget_regions"],
            row["halo_or_overlap_pixels"],
        )
        key_groups.setdefault(key, []).append(row)

    for key, group in key_groups.items():
        backend, dataset_id, quality_mode, budget, halo = key
        vals = [float(row["median_frame_paired_speedup"]) for row in group]
        speed_summary.append({
            "backend": backend,
            "dataset_id": dataset_id,
            "scene_id": group[0]["scene_id"],
            "sequence_id": group[0]["sequence_id"],
            "quality_mode": quality_mode,
            "budget_regions": budget,
            "halo_or_overlap_pixels": halo,
            "process_repetitions": (
                min(
                    [
                        int(float(row.get("fullrun_process_repetitions", 0)))
                        for row in group
                    ]
                    + [
                        int(float(row.get("regional_process_repetitions", 0)))
                        for row in group
                    ],
                )
                if backend == "OIDN"
                else len(vals)
            ),
            "paired_observation_count": len(vals),
            "pairing_unit": group[0].get("pairing_unit"),
            "median_paired_speedup": _median(vals),
            "p10_paired_observation_speedup": _quantile(vals, .1),
            "p90_paired_observation_speedup": _quantile(vals, .9),
            "timing_validity": "EXPLORATORY_WDDM",
        })

    latency_summary = []

    for backend, rows in (("OptiX", optix_timing), ("OIDN", oidn_timing)):
        group_map = {}

        for row in rows:
            method = row["policy"]
            k = "all" if method == "FullRUN" else int(float(row["budget_regions"]))
            quality_mode = "OptiX" if backend == "OptiX" else row["quality_mode"]
            if method == "FullRUN":
                halo = "all"
            elif backend == "OptiX":
                halo = 128
            else:
                halo = int(float(row["halo_each_side_pixels"]))
            key = (
                row["dataset_id"],
                quality_mode,
                method,
                k,
                halo,
                int(float(row["replicate"])),
            )
            group_map.setdefault(key, []).append(float(row["pipeline_latency_ms"]))

        for key, values in group_map.items():
            dataset_id, qmode, method, k, halo, replicate = key
            latency_summary.append({
                "backend": backend,
                "dataset_id": dataset_id,
                "quality_mode": qmode,
                "policy": method,
                "budget_regions": k,
                "halo_or_overlap_pixels": halo,
                "replicate": replicate,
                "frame_count": len(values),
                "median_pipeline_latency_ms": _median(values),
                "p95_frame_latency_ms": _quantile(values, .95),
                "timing_validity": "EXPLORATORY_WDDM"
            })

    quality_by_frame = {}

    for backend, rows in (("OptiX", optix_quality), ("OIDN", oidn_quality)):
        for row in rows:
            # Frame 24 initializes the shared cache and is intentionally outside
            # the streaming comparison, which covers frames 25--39.
            if int(float(row.get("frame") or -1)) <= 24:
                continue

            if int(float(row.get("replicate") or 1)) != 1:
                continue

            method = row["policy"]
            k = "all" if method == "FullRUN" else int(float(row["budget_regions"]))
            qmode = "OptiX" if backend == "OptiX" else row.get("quality_mode")
            if method == "FullRUN":
                halo = "all"
            elif backend == "OptiX":
                halo = 128
            else:
                halo = int(float(row.get("region_overlap_pixels", row.get("halo_each_side_pixels", 0))))
            key = (backend, row["dataset_id"], int(float(row["frame"])), qmode, method, k, halo)
            enriched = dict(row)
            enriched["backend"] = backend
            quality_by_frame[key] = enriched

    quality_delta_rows = []

    for key, row in quality_by_frame.items():
        backend, dataset, frame, qmode, method, k, halo = key

        if method != "AgeMotion":
            continue

        baseline = quality_by_frame.get((backend, dataset, frame, qmode, "FullRUN", "all", "all"))

        if baseline is None:
            continue

        quality_delta_rows.append({
            "backend": backend,
            "dataset_id": dataset,
            "scene_id": row.get("scene_id"),
            "sequence_id": row.get("sequence_id"),
            "frame": frame,
            "quality_mode": qmode,
            "policy": method,
            "budget_regions": k, "halo_or_overlap_pixels": halo,
            "rmse": float(row["hdr_rmse"] if backend == "OptiX" else row["rmse"]),
            "fullrun_rmse": float(baseline["hdr_rmse"] if backend == "OptiX" else baseline["rmse"]),
            "delta_rmse_vs_own_fullrun": (
                float(row["hdr_rmse"] if backend == "OptiX" else row["rmse"])
                - float(baseline["hdr_rmse"] if backend == "OptiX" else baseline["rmse"])
            ),
            "hdr_flip": float(row["hdr_flip_mean"]),
            "fullrun_hdr_flip": float(baseline["hdr_flip_mean"]),
            "delta_hdr_flip_vs_own_fullrun": float(row["hdr_flip_mean"]) - float(baseline["hdr_flip_mean"]),
            "quality_validity": "VALIDATED_REFERENCE",
        })

    quality_summary = []
    quality_groups = {}

    for row in quality_by_frame.values():
        backend = row["backend"]
        budget = "all" if row["policy"] == "FullRUN" else str(int(float(row["budget_regions"])))
        if row["policy"] == "FullRUN":
            halo = "all"
        else:
            overlap = row.get(
                "region_overlap_pixels",
                row.get("halo_each_side_pixels", 0),
            )
            halo = str(int(float(overlap)))
        key = (
            backend,
            row["dataset_id"],
            row.get("quality_mode", "OptiX" if backend == "OptiX" else ""),
            row["policy"],
            budget,
            halo,
        )
        quality_groups.setdefault(key, []).append(row)

    for key, rows in sorted(quality_groups.items()):
        backend, dataset_id, qmode, policy, budget, halo = key
        rmse_field = "hdr_rmse" if backend == "OptiX" else "rmse"
        quality_summary.append({
            "backend": backend,
            "dataset_id": dataset_id,
            "scene_id": rows[0].get("scene_id"),
            "sequence_id": rows[0].get("sequence_id"),
            "quality_mode": qmode,
            "policy": policy,
            "budget_regions": budget,
            "halo_or_overlap_pixels": halo, "quality_frame_count": len(rows),
            "median_hdr_rmse": _median([float(r[rmse_field]) for r in rows]),
            "median_hdr_flip": _median([float(r["hdr_flip_mean"]) for r in rows]),
            "quality_validity": "VALIDATED_REFERENCE",
        })

    return {
        "process_speedups": process_ratio_rows,
        "speedup_summary": speed_summary,
        "latency_by_process": latency_summary,
        "quality_by_frame": list(quality_by_frame.values()),
        "quality_deltas_by_frame": quality_delta_rows,
        "quality_summary": quality_summary,
    }


def _write_figures() -> list[dict]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    metadata_rows = []

    def save(fig, name: str, source_csv: Path, status: str):
        outputs = []

        for suffix, kwargs in (
                (".pdf", {"metadata": {"Creator": "research.py"}}),
                (".svg", {"metadata": {"Date": None, "Creator": "research.py"}}),
                (".png", {"dpi": 300}),
        ):
            target = FIGURES / f"{name}{suffix}"
            tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")

            fig.savefig(tmp, format=suffix[1:], bbox_inches="tight", **kwargs)
            os.replace(tmp, target)
            outputs.append({
                "path": str(target.resolve()),
                "sha256": sha256_file(target),
            })

        plt.close(fig)
        protocol_lock = json.loads(
            (CROSS_ROOT / "protocol_lock.json").read_text(encoding="utf-8")
        )
        meta = {
            "figure": name,
            "status": status,
            "source_csv": str(source_csv.resolve()),
            "source_csv_sha256": sha256_file(source_csv),
            "figure_files": outputs,
            "design_fingerprint": protocol_lock["design_fingerprint"],
        }
        meta_path = FIGURES / f"{name}.metadata.json"
        _atomic_json(meta_path, meta)
        metadata_rows.append(meta)

    speed_path = TABLES / "cross_denoiser_speedup_by_trajectory.csv"
    speed_rows = _read_csv(speed_path) if speed_path.is_file() else []

    if speed_rows:
        scenes = sorted({row["scene_id"] for row in speed_rows})
        fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.2), sharey=True, squeeze=False)
        series = [
            ("OIDN HIGH halo 48", "OIDN", "HIGH", 48, "s", "#2166ac", -0.18),
            ("OIDN HIGH halo 96", "OIDN", "HIGH", 96, "o", "#2166ac", -0.09),
            ("OIDN BALANCED halo 48", "OIDN", "BALANCED", 48, "^", "#d95f02", 0.00),
            ("OIDN BALANCED halo 96", "OIDN", "BALANCED", 96, "v", "#d95f02", 0.09),
            ("OptiX spatial AOV overlap 128", "OptiX", "OptiX", 128, "D", "#1b7837", 0.18),
        ]

        for index, scene in enumerate(scenes):
            axis = axes.flat[index]
            scene_rows = [r for r in speed_rows if r["scene_id"] == scene]

            for label, backend, quality_mode, context, marker, color, offset in series:
                for k in (1, 4, 8):
                    points = [r for r in scene_rows if r["backend"] == backend
                              and r["quality_mode"] == quality_mode
                              and int(float(r["halo_or_overlap_pixels"])) == context
                              and int(float(r["budget_regions"])) == k]

                    if points:
                        axis.scatter([k + offset] * len(points),
                                     [float(r["median_paired_speedup"]) for r in points],
                                     marker=marker, color=color, s=31, alpha=.82,
                                     label=label if index == 0 and k == 1 else "_nolegend_")

            axis.axhline(1.0, color="black", linestyle="--", linewidth=.9)
            axis.set_title(scene, fontsize=10)
            axis.set_xticks((1, 4, 8))
            axis.grid(alpha=.22)
            axis.set_xlim(.45, 8.55)

            if index // 2 == 2:
                axis.set_xlabel("Updated cores K")

            if index % 2 == 0:
                axis.set_ylabel("FullRUN / regional latency")

        for axis in axes.flat[len(scenes):]:
            axis.set_visible(False)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle("Regional latency relative to each backend's FullRUN", y=.99, fontsize=13)
        fig.text(
            .5,
            .955,
            "Above 1 is faster regionally; timing remains EXPLORATORY_WDDM",
            ha="center",
            fontsize=9,
        )
        fig.subplots_adjust(top=.91, bottom=.13, hspace=.32, wspace=.22)

        save(fig, "cross_denoiser_speedup", speed_path, "EXPLORATORY_WDDM")

    quality_path = TABLES / "cross_denoiser_quality_latency_points.csv"
    quality_rows = _read_csv(quality_path) if quality_path.is_file() else []

    if quality_rows:
        scenes = sorted({r["scene_id"] for r in quality_rows})
        fig, axes = plt.subplots(3, 2, figsize=(10.5, 8.5), squeeze=False)
        colors = {
            ("OIDN", "HIGH"): "#2166ac",
            ("OIDN", "BALANCED"): "#d95f02",
            ("OptiX", "OptiX"): "#1b7837",
        }
        method_markers = {"FullRUN": "*", "1": "o", "4": "s", "8": "^"}

        for index, scene in enumerate(scenes):
            axis = axes.flat[index]
            scene_rows = [r for r in quality_rows if r["scene_id"] == scene]
            groups = sorted({
                (
                    row["backend"],
                    row["quality_mode"],
                    row["policy"],
                    str(row["budget_regions"]),
                    str(row["halo_or_overlap_pixels"]),
                )
                for row in scene_rows
            })

            for backend, quality_mode, policy, budget, context in groups:
                points = [
                    row
                    for row in scene_rows
                    if (
                        row["backend"],
                        row["quality_mode"],
                        row["policy"],
                        str(row["budget_regions"]),
                        str(row["halo_or_overlap_pixels"]),
                    ) == (backend, quality_mode, policy, budget, context)
                    and row.get("median_process_latency_ms") not in (None, "")
                ]

                if not points:
                    continue

                color = colors[(backend, quality_mode)]
                marker = method_markers.get(budget, "o")
                hollow = backend == "OIDN" and context == "96"
                axis.scatter(
                    [float(row["median_process_latency_ms"]) for row in points],
                    [float(row["median_hdr_rmse"]) for row in points],
                    label="_nolegend_",
                    marker=marker,
                    s=28,
                    alpha=.7,
                    facecolors="none" if hollow else color,
                    edgecolors=color,
                    linewidths=.8,
                )

            axis.set_title(scene, fontsize=10)
            axis.set_xlabel("Median host pipeline latency (ms)")
            axis.set_ylabel("Linear HDR RMSE vs PathTracer")
            axis.grid(alpha=.22)

        for axis in axes.flat[len(scenes):]:
            axis.set_visible(False)

        color_handles = [
            Line2D([], [], color=color, marker="o", linestyle="None", label=label)
            for label, color in (
                ("OIDN HIGH", "#2166ac"),
                ("OIDN BALANCED", "#d95f02"),
                ("OptiX spatial AOV", "#1b7837"),
            )
        ]
        method_handles = [
            Line2D([], [], color="black", marker=marker, linestyle="None", label=label)
            for label, marker in (("FullRUN", "*"), ("K=1", "o"), ("K=4", "s"), ("K=8", "^"))
        ]
        context_handles = [
            Line2D([], [], color="black", marker="o", linestyle="None", markerfacecolor=face, label=label)
            for label, face in (("OIDN halo 48 / OptiX overlap 128", "black"), ("OIDN halo 96", "none"))
        ]
        handles = color_handles + method_handles + context_handles
        fig.legend(
            handles,
            [str(handle.get_label()) for handle in handles],
            loc="lower center",
            ncol=3,
            fontsize=8,
            frameon=False,
        )
        fig.suptitle("Quality-latency operating points against independent references", y=.99, fontsize=13)
        fig.text(
            .5,
            .955,
            "Each point is one trajectory/configuration; denoiser quality modes are not equivalent",
            ha="center",
            fontsize=9,
        )
        fig.subplots_adjust(top=.91, bottom=.18, hspace=.34, wspace=.28)

        save(fig, "cross_denoiser_quality_latency", quality_path, "VALIDATED_REFERENCE_EXPLORATORY_WDDM")

    quality_delta_path = TABLES / "cross_denoiser_quality_delta_by_trajectory.csv"
    quality_delta_rows = _read_csv(quality_delta_path) if quality_delta_path.is_file() else []

    if quality_delta_rows:
        scenes = sorted({r["scene_id"] for r in quality_delta_rows})
        fig, axes = plt.subplots(len(scenes), 2, figsize=(12.2, 2.05 * len(scenes)), squeeze=False)
        context_positions = {"48": 0, "96": 1, "128": 2}
        colors = {
            ("OIDN", "HIGH"): "#2166ac",
            ("OIDN", "BALANCED"): "#d95f02",
            ("OptiX", "OptiX"): "#1b7837",
        }
        markers = {"1": "o", "4": "s", "8": "^"}

        for row_index, scene in enumerate(scenes):
            scene_rows = [r for r in quality_delta_rows if r["scene_id"] == scene]

            for metric_index, (metric, ylabel) in enumerate(
                (
                        ('median_delta_rmse_vs_own_fullrun', 'Regional minus FullRUN HDR RMSE'),
                        ('median_delta_hdr_flip_vs_own_fullrun', 'Regional minus FullRUN HDR-FLIP'),
                )
            ):
                axis = axes[row_index][metric_index]
                groups = sorted({
                    (
                        row["backend"],
                        row["quality_mode"],
                        str(row["budget_regions"]),
                        str(row["halo_or_overlap_pixels"]),
                    )
                    for row in scene_rows
                })

                for backend, quality_mode, budget, context in groups:
                    points = [
                        row
                        for row in scene_rows
                        if (
                            row["backend"],
                            row["quality_mode"],
                            str(row["budget_regions"]),
                            str(row["halo_or_overlap_pixels"]),
                        ) == (backend, quality_mode, budget, context)
                    ]
                    base = context_positions[context]
                    k_offset = {"1": -.11, "4": 0.0, "8": .11}[budget]
                    q_offset = -.018 if quality_mode == "HIGH" else .018 if quality_mode == "BALANCED" else 0.0
                    color = colors[(backend, quality_mode)]
                    dataset_order = {
                        dataset_id: index
                        for index, dataset_id in enumerate(sorted({
                            row["dataset_id"] for row in points
                        }))
                    }
                    xs = [
                        base
                        + k_offset
                        + q_offset
                        + (
                            dataset_order[row["dataset_id"]]
                            - (len(dataset_order) - 1) / 2
                        ) * .018
                        for row in points
                    ]
                    axis.scatter(
                        xs,
                        [float(row[metric]) for row in points],
                        marker=markers[budget],
                        color=color,
                        s=24,
                        alpha=.72,
                        edgecolors="white",
                        linewidths=.35,
                        label="_nolegend_",
                    )

                axis.axhline(0, color="black", linestyle="--", linewidth=.8)
                axis.set_xticks((0, 1, 2), ("h=48", "h=96", "overlap=128"))
                axis.tick_params(axis="x", labelbottom=(row_index == len(scenes) - 1), labelsize=8)
                metric_short = "RMSE" if metric_index == 0 else "HDR-FLIP"
                axis.set_title(f"{scene} / {metric_short}", fontsize=9)
                axis.set_ylabel(
                    "ΔRMSE" if metric_index == 0 else "ΔHDR-FLIP",
                    fontsize=8,
                )
                axis.grid(axis="y", alpha=.2)

                if row_index == len(scenes) - 1:
                    axis.set_xlabel("Context in pixels (h = OIDN halo per side; overlap = OptiX SDK)", fontsize=8)

        color_handles = [
            Line2D([], [], color=color, marker="o", linestyle="None", label=label)
            for label, color in (
                ("OIDN HIGH", "#2166ac"),
                ("OIDN BALANCED", "#d95f02"),
                ("OptiX spatial AOV", "#1b7837"),
            )
        ]
        k_handles = [
            Line2D([], [], color="black", marker=marker, linestyle="None", label=label)
            for label, marker in (("K=1", "o"), ("K=4", "s"), ("K=8", "^"))
        ]
        handles = color_handles + k_handles
        fig.legend(
            handles,
            [str(handle.get_label()) for handle in handles],
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(.5, .985),
            fontsize=8,
            frameon=False,
        )
        fig.suptitle("Regional quality change versus each backend's FullRUN", y=.998, fontsize=13)
        fig.subplots_adjust(top=.94, bottom=.055, left=.08, right=.99, hspace=.48, wspace=.25)

        save(fig, "cross_denoiser_regional_error", quality_delta_path, "VALIDATED_REFERENCE")

    return metadata_rows


def generate_cross_denoiser_report() -> dict:
    if not STATE_PATH.is_file() or not (CROSS_ROOT / "protocol_lock.json").is_file():
        return {"status": "BLOCKED", "reason": "No locked OptiX confirmatory experiment state is present"}

    state = _load_state()
    units = _valid_optix_units(state)
    optix_timing, optix_quality, optix_actions = _load_optix_tables(units)
    entries = _entries()
    oidn_timing, oidn_quality = _oidn_tables(set(entries))
    TABLES.mkdir(parents=True, exist_ok=True)
    tables = _make_summary_tables(optix_timing, optix_quality, oidn_timing, oidn_quality)
    quality_frame = tables["quality_by_frame"]

    for row in optix_timing + optix_actions:
        row.pop("process_summary", None)

    for row in quality_frame:
        row.pop("process_summary", None)

    for row in oidn_timing + oidn_quality + quality_frame:
        row.pop("source_summary", None)

    _write_csv(TABLES / "optix_streaming_timing_samples.csv", optix_timing)
    _write_csv(TABLES / "optix_sequence_quality_samples.csv", optix_quality)
    _write_csv(TABLES / "optix_policy_actions.csv", optix_actions)
    _write_csv(TABLES / "oidn_source_timing_samples.csv", oidn_timing)
    _write_csv(TABLES / "oidn_source_quality_samples.csv", oidn_quality)
    speed_summary = tables["speedup_summary"]
    _write_csv(TABLES / "cross_denoiser_process_speedups.csv", tables["process_speedups"])
    speed_path = TABLES / "cross_denoiser_speedup_by_trajectory.csv"
    _write_csv(speed_path, speed_summary)
    _write_csv(TABLES / "cross_denoiser_latency_by_process.csv", tables["latency_by_process"])
    _write_csv(TABLES / "cross_denoiser_paired_frame_quality.csv", quality_frame)
    delta_rows = tables["quality_deltas_by_frame"]
    delta_path = TABLES / "cross_denoiser_regional_error_deltas.csv"
    _write_csv(delta_path, delta_rows)

    # First summarize paired per-frame quality differences within each
    # trajectory. Keep scene and trajectory identifiers so HDR scores are not
    # pooled across scenes with different radiometric ranges.
    quality_delta_groups: dict[tuple[str, ...], list[dict]] = {}

    for row in delta_rows:
        key = (
            str(row["backend"]), str(row["dataset_id"]), str(row["scene_id"]),
            str(row["quality_mode"]), str(row["budget_regions"]),
            str(row["halo_or_overlap_pixels"])
        )
        quality_delta_groups.setdefault(key, []).append(row)

    quality_delta_by_trajectory = []

    for key, rows in sorted(quality_delta_groups.items()):
        backend, dataset_id, scene_id, quality_mode, budget, halo = key
        quality_delta_by_trajectory.append({
            "backend": backend, "dataset_id": dataset_id, "scene_id": scene_id,
            "sequence_id": rows[0]["sequence_id"], "quality_mode": quality_mode,
            "budget_regions": budget, "halo_or_overlap_pixels": halo,
            "paired_quality_frames": len(rows),
            "median_delta_rmse_vs_own_fullrun": _median([float(r["delta_rmse_vs_own_fullrun"]) for r in rows]),
            "median_delta_hdr_flip_vs_own_fullrun": _median([float(r["delta_hdr_flip_vs_own_fullrun"]) for r in rows]),
            "quality_validity": "VALIDATED_REFERENCE"
        })

    quality_delta_trajectory_path = TABLES / "cross_denoiser_quality_delta_by_trajectory.csv"
    _write_csv(quality_delta_trajectory_path, quality_delta_by_trajectory)

    # Reduce quality first per trajectory; do not pool absolute HDR error across scenes.
    latency_by_sequence = {}

    for row in tables["latency_by_process"]:
        key = (
            row["backend"], row["dataset_id"], row["quality_mode"], row["policy"],
            str(row["budget_regions"]), str(row["halo_or_overlap_pixels"])
        )
        latency_by_sequence.setdefault(key, []).append(float(row["median_pipeline_latency_ms"]))

    quality_by_sequence = {}

    for row in quality_frame:
        quality_mode = row.get("quality_mode") or ("OptiX" if row["backend"] == "OptiX" else "")
        key = (
            row["backend"], row["dataset_id"], quality_mode, row["policy"],
            str(row["budget_regions"]), str(row["halo_each_side_pixels"])
        )
        quality_by_sequence.setdefault(key, []).append(row)

    operating_points = []

    for key, rows in sorted(quality_by_sequence.items()):
        backend, dataset_id, quality_mode, policy, budget, halo = key

        if not rows:
            continue

        matching_latency = latency_by_sequence.get((backend, dataset_id, quality_mode, policy, budget, halo), [])
        lat = _median(matching_latency)
        rmse_field = "hdr_rmse" if backend == "OptiX" else "rmse"
        scene = rows[0]["scene_id"]
        operating_points.append({
            "backend": backend, "dataset_id": dataset_id, "scene_id": scene,
            "sequence_id": rows[0]["sequence_id"], "quality_mode": quality_mode,
            "policy": policy, "budget_regions": budget, "halo_or_overlap_pixels": halo,
            "median_hdr_rmse": _median([float(r[rmse_field]) for r in rows]),
            "median_hdr_flip": _median([float(r["hdr_flip_mean"]) for r in rows]),
            "median_process_latency_ms": lat,
            "quality_frames": len(rows), "timing_process_repetitions": len(matching_latency),
            "quality_validity": "VALIDATED_REFERENCE",
            "timing_validity": "EXPLORATORY_WDDM"
        })

    quality_latency_path = TABLES / "cross_denoiser_quality_latency_points.csv"
    _write_csv(quality_latency_path, operating_points)

    figure_metadata = _write_figures()
    protocol_lock = json.loads(
        (CROSS_ROOT / "protocol_lock.json").read_text(encoding="utf-8"),
    )
    valid_sequences = sorted(
        row["dataset_id"]
        for row in protocol_lock["design"]["data_inventory"]
    )
    completed_reps = {}

    for unit in units:
        completed_reps.setdefault(unit["summary"]["dataset_id"], set()).add(
            int(unit["summary"]["replicate"]),
        )

    complete_sequence_count = sum(
        len(completed_reps.get(dataset_id, set())) >= 10
        for dataset_id in valid_sequences
    )
    backend_pilot_valid = state.get("pilot_status") == "COMPLETE"
    required_oidn = {
        (dataset_id, quality_mode, policy, budget, halo)
        for dataset_id in valid_sequences
        for quality_mode in ("HIGH", "BALANCED")
        for policy, budget in (
            ("FullRUN", 1),
            ("AgeMotion", 1),
            ("AgeMotion", 4),
            ("AgeMotion", 8),
        )
        for halo in (("all",) if policy == "FullRUN" else (48, 96))
    }
    oidn_quality_groups = {
        (
            str(row["dataset_id"]),
            str(row["quality_mode"]),
            str(row["policy"]),
            int(float(row["budget_regions"])),
            (
                "all"
                if row["policy"] == "FullRUN"
                else int(float(row["halo_each_side_pixels"]))
            ),
        )
        for row in oidn_quality
    }
    missing_oidn_quality = sorted(required_oidn - oidn_quality_groups)
    oidn_quality_trajectory_count = len({str(r["dataset_id"]) for r in oidn_quality})
    optix_quality_trajectory_count = len({str(r["dataset_id"]) for r in optix_quality})
    quality_complete = (
        not missing_oidn_quality
        and oidn_quality_trajectory_count == 11
        and optix_quality_trajectory_count == 11
    )
    if len(units) == 110 and complete_sequence_count == 11 and quality_complete:
        overall_status = "CROSS_DENOISER_VALIDATED"
    elif units or backend_pilot_valid:
        overall_status = "CROSS_DENOISER_PARTIALLY_VALIDATED"
    else:
        overall_status = "BLOCKED_BY_BACKEND_INTEGRATION"

    oidn_config_count = len(
        {
            (
                row["dataset_id"],
                row["quality_mode"],
                row["policy"],
                (
                    "all"
                    if row["policy"] == "FullRUN"
                    else int(float(row["budget_regions"]))
                ),
                (
                    "all"
                    if row["policy"] == "FullRUN"
                    else int(float(row["halo_each_side_pixels"]))
                ),
            )
            for row in oidn_timing
        }
    )
    missing_optix = [
        dataset_id
        for dataset_id in valid_sequences
        if len(completed_reps.get(dataset_id, set())) < 10
    ]
    quality_repair_count = sum(
        row.get("quality_provenance") == "ANALYSIS_ONLY_HDR_FLIP_REPAIR"
        for row in oidn_quality
    )
    quality_repair_exact_parity = sum(
        row.get("quality_provenance") == "ANALYSIS_ONLY_HDR_FLIP_REPAIR"
        and row.get("quality_replay_rmse_mse_parity") == "EXACT"
        for row in oidn_quality
    )
    historical_quality_snapshot = TABLES / "historical" / "oidn_quality_frame_samples_pre_hf_hdr_flip_repair.csv"
    historical_quality_metadata = historical_quality_snapshot.with_suffix(".metadata.json")
    historical_quality_info = None

    if historical_quality_snapshot.is_file():
        historical_quality_info = {
            "original_source": str(QUALITY_CSV_SOURCE.resolve()),
            "snapshot_path": str(historical_quality_snapshot.resolve()),
            "snapshot_sha256": sha256_file(historical_quality_snapshot),
            "source_sha256_at_snapshot": sha256_file(historical_quality_snapshot),
            "timing_unchanged": True,
            "design_fingerprint_unchanged": state.get("design_fingerprint")
        }
        _atomic_json(historical_quality_metadata, historical_quality_info)

    manifest: dict[str, Any] = {
        "schema": "cross_denoiser_experiment_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "status": overall_status,
        "design_fingerprint": state.get("design_fingerprint"),
        "report_generator_sha256": sha256_file(Path(__file__)),
        "optix_valid_process_unit_count": len(units), "target_process_unit_count": 110,
        "complete_trajectory_count": complete_sequence_count, "scene_count": 6,
        "optix_timing_row_count": len(optix_timing), "optix_quality_row_count": len(optix_quality),
        "oidn_timing_row_count": len(oidn_timing), "oidn_quality_row_count": len(oidn_quality),
        "oidn_configuration_count": oidn_config_count,
        "optix_trajectories_below_target_replicates": missing_optix,
        "oidn_analysis_only_hdr_flip_row_count": quality_repair_count,
        "oidn_analysis_only_hdr_flip_exact_parity_row_count": quality_repair_exact_parity,
        "timing_validity": "EXPLORATORY_WDDM", "quality_validity": "VALIDATED_REFERENCE",
        "historical_source_snapshots": (
            [
                {
                    **historical_quality_info,
                    "metadata_path": str(historical_quality_metadata.resolve()),
                    "metadata_sha256": sha256_file(historical_quality_metadata),
                }
            ]
            if historical_quality_info
            else []
        ),
        "tables": [],
        "figures": figure_metadata,
    }

    for path in sorted(TABLES.glob("*.csv")):
        row_count = max(
            0,
            sum(1 for _ in path.open(encoding="utf-8-sig")) - 1,
        )
        manifest["tables"].append(
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "rows": row_count,
            },
        )

    _atomic_json(CROSS_ROOT / "reports" / "experiment_manifest.json", manifest)
    return {
        "status": overall_status, "valid_optix_units": len(units),
        "target_optix_units": 110, "complete_trajectories": complete_sequence_count,
        "optix_timing_rows": len(optix_timing), "optix_quality_rows": len(optix_quality),
        "oidn_timing_rows": len(oidn_timing), "oidn_quality_rows": len(oidn_quality),
        "experiment_root": str(CROSS_ROOT.resolve())
    }


def status() -> dict:
    state = _load_state()
    valid_units = _valid_optix_units(state)
    return {
        "status": state.get("status", "NOT_STARTED"),
        "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": state.get("design_fingerprint"),
        "unit_count": len(state.get("units", {})),
        "progress": state.get("progress", {}),
        "valid_process_units": len(valid_units),
        "state_path": str(STATE_PATH.resolve()),
    }
