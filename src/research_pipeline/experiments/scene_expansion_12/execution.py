import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ...core.io import atomic_write_json, sha256_file


ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "configs/benchmark/dataset.yaml"
JOBS = ROOT / "datasets/protocols/generation_jobs.yaml"
from ...data.scene_expansion_protocol import (
    canonical_state_fingerprint, capture_file_to_animation_time_code,
    capture_file_to_callback_frame, frame_state,
)

from ...data.generation import write_pfm_atomic
from ...data.animation import prepare
from ..diagnostics.targeted import capture_accumulated_reference_poses
from ...data.generation import capture_one_seed, read_exr_raw, read_exr_rgb
from ..six_scene.confirmatory import runtime_paths as _runtime_paths
from ..diagnostics.targeted_reference import load_valid_accumulated_capture



def _load_jobs(
    config_path: Path = CONFIG,
    jobs_path: Path = JOBS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    jobs = yaml.safe_load(jobs_path.read_text(encoding="utf-8"))
    return cfg, jobs


def _write_pfm(path: Path, array: np.ndarray) -> None:
    write_pfm_atomic(path, np.asarray(array, dtype=np.float32))


def _prepared_animation_path(dataset_dir: Path, configured_reference: str | Path) -> Path:
    """Return an experiment-local path for the clock-aligned USD derivative."""
    configured = Path(configured_reference)
    return (dataset_dir / "prepared_assets" /
            f"{configured.stem}_capture_frame_clock_v2{configured.suffix}")


def _capture_attempt_root(experiment_output_root: Path, attempt_id: int) -> Path:
    """Use a compact isolated retry path to keep Windows EXR paths below MAX_PATH guards."""

    if int(attempt_id) < 2:
        raise ValueError("Only retry attempts (ID >= 2) have a separate capture root")

    return Path(experiment_output_root) / "retry" / f"a{int(attempt_id)}"


def _valid_complete(dataset_dir: Path, expected_fingerprint: str) -> dict | None:
    complete_path = dataset_dir / "generation_complete.json"
    manifest_path = dataset_dir / "input_manifest.json"

    if not complete_path.is_file() or not manifest_path.is_file():
        return None

    try:
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if (complete.get("status") != "COMPLETE"
            or complete.get("generation_fingerprint") != expected_fingerprint
            or complete.get("input_manifest_sha256") != sha256_file(manifest_path)):
            return None

        for filename, expected in complete.get("artifact_sha256", {}).items():
            path = Path(filename)

            if not path.is_file() or sha256_file(path) != expected:
                return None

        return {
            "status": "REUSED", "dataset_id": manifest.get("dataset_id"),
            "input_manifest": str(manifest_path.resolve()),
            "input_manifest_sha256": sha256_file(manifest_path),
            "frame_count": len(manifest.get("frames", {}))
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _reuse_source_capture(dataset_dir: Path, input_seed: int,
                          frames: list[int], scene_path: Path, motion: dict,
                          lighting: dict, animation_config: dict,
                          width: int, height: int) -> dict | None:
    run_dir = dataset_dir / "source_input" / f"seed_{input_seed}"
    config_path, validation_path = run_dir / "capture_config.json", run_dir / "capture_validation.json"

    if not config_path.is_file() or not validation_path.is_file():
        return None

    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))

        if (validation.get("returncode") != 0 or validation.get("capture_role") != "denoiser_input"
            or validation.get("samples_per_pixel") != 1
            or validation.get("frames") != frames
            or validation.get("resolution") != [width, height]
            or validation.get("camera_motion") != motion
            or validation.get("lighting_change") != lighting
            or validation.get("callback_frame_mapping", {}).get("status") != "PASS"
            or validation.get("source_scene_sha256") != sha256_file(scene_path)
            or cfg.get("scene_path") != str(scene_path.resolve())
            or cfg.get("fixed_seed") != input_seed
            or bool(cfg.get("scene_animation_enabled")) != bool(animation_config.get("scene_animation_enabled"))
            or cfg.get("scene_animation_usda") != animation_config.get("scene_animation_usda")
            or cfg.get("reference_animation_usda") != animation_config.get("reference_animation_usda")
            or cfg.get("clock") != animation_config.get("clock")):
            return None

        callback_mapping = validation.get("callback_frame_mapping", {})
        trace_path = Path(callback_mapping.get("trace_path", ""))

        if (not trace_path.is_file() or callback_mapping.get("status") != "PASS"
            or sha256_file(trace_path) != callback_mapping.get("trace_sha256")):
            return None

        if animation_config.get("scene_animation_usda"):
            asset_path = Path(cfg["scene_animation_usda"])
            if not asset_path.is_file() or sha256_file(asset_path) != animation_config.get("scene_animation_usda_sha256"):
                return None

        rows = validation.get("files", [])
        if len(rows) != len(frames) * 4:
            return None

        for row in rows:
            path = Path(row["path"])

            if not path.is_file() or sha256_file(path) != row.get("sha256"):
                return None

        return {
            "run_id": validation["run_id"], "run_dir": str(run_dir.resolve()),
            "images_dir": str((run_dir / "images").resolve()), "prefix": cfg["capture_prefix"],
            "seed": input_seed, "samples_per_pixel": 1, "capture_role": "denoiser_input",
            "capture_guides": True, "optix_capture": False,
            "capture_validation": str(validation_path.resolve()),
            "capture_validation_sha256": sha256_file(validation_path), "files": rows,
            "reused": True
        }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _capture_animated_reference_poses_isolated(*, unit_id: str, scene_path: Path,
                                               source_capture_config: dict, poses: list[dict], frames_per_batch: int,
                                               output_dir: Path, experiment_id: str, animation_source: Path) -> dict:
    """Capture each animated pose in its own Mogwai process.

    The full-sequence animated capture repeatedly corrupted the Mogwai heap
    after six poses. A single-pose capture completes, so this bounded change
    preserves the same two 16-pass AccumulatePass realizations per pose while
    restarting Mogwai between poses. FrameCount ranges are disjoint for A/B
    within each pose; the per-pose offset avoids reusing those RNG IDs across
    different trajectory frames.
    """

    if frames_per_batch != 16:
        raise ValueError("Animated isolated captures preserve the established 16-pass batches")

    output_dir.mkdir(parents=True, exist_ok=False)
    pose_root = output_dir / "pose_runs"
    pose_root.mkdir()
    captures: dict[str, dict] = {}
    pose_assets: dict[str, dict] = {}
    elapsed = 0.0
    warning = False
    pose_span = 2 + 2 * frames_per_batch

    for pose_index, pose in enumerate(poses):
        frame = int(pose["frame"])
        schedule_frame = int(pose.get("schedule_frame", frame))
        # Each process renders the skipped offset frames with accumulation
        # disabled, then accumulates two batches. This advances PathTracer's
        # frameCount RNG without changing the captured camera or geometry pose.
        warmup_frames = pose_index * pose_span + 2
        asset_path = output_dir / "animation_assets" / f"pose_{frame:04d}_timecode_{capture_file_to_animation_time_code(frame):04d}.usda"
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_manifest = prepare(
            animation_source,
            asset_path,
            [capture_file_to_animation_time_code(frame)],
            warmup_frames=warmup_frames,
            spp_passes_per_batch=frames_per_batch,
        )
        per_pose_config = dict(source_capture_config)
        per_pose_config["reference_animation_usda"] = str(asset_path.resolve())
        per_pose_config["animated_reference_warmup_frames"] = warmup_frames
        per_pose_dir = pose_root / f"frame_{frame:04d}"
        capture_result = capture_accumulated_reference_poses(
            unit_id=f"{unit_id}_frame{frame:04d}", scene_path=scene_path,
            source_capture_config=per_pose_config,
            poses=[{"frame": frame, "schedule_frame": schedule_frame}],
            frames_per_batch=frames_per_batch, output_dir=per_pose_dir,
            experiment_id=experiment_id)
        per_pose_validation_path = Path(capture_result["capture_validation"])
        per_pose_validation = json.loads(per_pose_validation_path.read_text(encoding="utf-8"))

        if per_pose_validation.get("status") != "COMPLETE":
            raise ValueError(f"Isolated reference capture did not validate at frame {frame}")

        row = per_pose_validation["captures"].get(str(frame))

        if row is None:
            raise ValueError(f"Isolated reference capture omitted frame {frame}")

        expected_start = warmup_frames
        expected_ranges = {
            "batch_a": list(range(expected_start, expected_start + frames_per_batch)),
            "batch_b": list(range(expected_start + frames_per_batch, expected_start + 2 * frames_per_batch)),
        }

        for batch in ("batch_a", "batch_b"):
            if row[batch]["pathtracer_framecount_seeds"] != expected_ranges[batch]:
                raise ValueError(f"FrameCount seed range mismatch at frame {frame}/{batch}")

        captures[str(frame)] = row
        pose_assets[str(frame)] = {
            "path": str(asset_path.resolve()), "sha256": sha256_file(asset_path),
            "manifest_path": str(Path(asset_manifest["manifest_path"]).resolve()),
            "manifest_sha256": asset_manifest["manifest_sha256"],
            "animation_time_code": capture_file_to_animation_time_code(frame),
            "reference_capture_validation": str(per_pose_validation_path.resolve()),
            "reference_capture_validation_sha256": sha256_file(per_pose_validation_path),
        }
        elapsed += float(capture_result["elapsed_seconds"])
        warning = warning or bool(per_pose_validation.get("log_spp_clamp_warning"))

    aggregate_config = {
        "schema": "scene_expansion_12_isolated_animated_reference_aggregate_v1",
        "run_id": f"{experiment_id}_{unit_id}_isolated_poses",
        "scene_path": str(scene_path.resolve()), "scene_animation_enabled": True,
        "camera_motion": source_capture_config.get("camera_motion"),
        "lighting_change": source_capture_config.get("lighting_change"),
        "clock": source_capture_config.get("clock"),
        "width": int(source_capture_config["width"]),
        "height": int(source_capture_config["height"]),
        "samples_per_pixel": 16,
        "capture_strategy": "one_Mogwai_process_per_fixed_animated_pose",
        "pose_count": len(poses),
        "per_pose_animation_assets": pose_assets,
    }
    config_path = output_dir / "capture_config.json"

    atomic_write_json(config_path, aggregate_config)
    outputs = {}

    for image in output_dir.rglob("*.exr"):
        outputs[str(image.resolve())] = sha256_file(image)

    validation = {
        "schema": "targeted_accumulated_reference_validation_v1",
        "status": "COMPLETE", "run_id": aggregate_config["run_id"],
        "config_path": str(config_path.resolve()), "config_sha256": sha256_file(config_path),
        "scene_path": str(scene_path.resolve()), "scene_sha256": sha256_file(scene_path),
        "pathtracer_spp_per_frame": 16,
        "accumulation_pass": "Falcor AccumulatePass, SingleCompensated, fixed pose per batch",
        "animated_scene_pose_freeze": True,
        "reference_capture_strategy": "one_Mogwai_process_per_fixed_animated_pose",
        "scene_animation_usda_sha256": None,
        "per_pose_animation_assets": pose_assets,
        "captures": captures, "elapsed_seconds": elapsed,
        "log_spp_clamp_warning": warning, "outputs_sha256": outputs,
        "framecount_scope": "disjoint A/B seed ranges within each pose; distinct non-overlapping ranges across poses",
    }
    validation_path = output_dir / "capture_validation.json"

    atomic_write_json(validation_path, validation)
    return {
        "status": "COMPLETE", "run_id": validation["run_id"],
        "capture_validation": str(validation_path.resolve()),
        "capture_validation_sha256": sha256_file(validation_path), "captures": captures,
        "elapsed_seconds": elapsed, "config_sha256": sha256_file(config_path)
    }


def execute_trajectory(
    trajectory_id: str,
    config_path: Path = CONFIG,
    jobs_path: Path = JOBS,
    attempt_id: int = 1,
) -> dict[str, Any]:
    """Capture one declared trajectory and assemble a research-pipeline dataset."""

    config, job_spec = _load_jobs(config_path, jobs_path)

    if int(attempt_id) < 1:
        raise ValueError("attempt_id must be a positive integer")

    rows = [row for row in job_spec["jobs"] if str(row["trajectory_id"]) == trajectory_id]

    if len(rows) != 1:
        raise ValueError(f"Expected exactly one registered trajectory, found {len(rows)}: {trajectory_id}")

    job_row = rows[0]
    optional = job_row.get("status") == "optional_authorized_backfill_only"

    if job_row.get("output_root_override"):
        # Some Windows capture paths exceed the legacy MAX_PATH limit when
        # nested under the cohort-wide result root. Keep this optional backfill
        # isolated under its own short, versioned root without moving any
        # existing cohort artifacts.
        override = Path(str(job_row["output_root_override"]))

        if override.is_absolute():
            raise ValueError("Per-trajectory output_root_override must be project-relative")

        override_root = (ROOT / override).resolve()

        if not override_root.is_relative_to((ROOT / "runs").resolve()):
            raise ValueError("Per-trajectory output_root_override must remain under runs/")

        job_spec["renderer"]["output_root"] = str((override_root / "datasets").relative_to(ROOT))
        job_spec["renderer"]["manifest_output"] = str((override_root / "render_units.json").relative_to(ROOT))
        config["experiment"]["output_root"] = str(override_root.relative_to(ROOT))

    if int(attempt_id) > 1:
        # A retry after an incomplete native capture gets a distinct directory;
        # previous partial artifacts remain available for diagnosis.
        attempt_root = (ROOT / _capture_attempt_root(Path(config["experiment"]["output_root"]), int(attempt_id))).resolve()
        job_spec["renderer"]["output_root"] = str((attempt_root / "datasets").relative_to(ROOT))
        job_spec["renderer"]["manifest_output"] = str((attempt_root / "render_units.json").relative_to(ROOT))
        config["experiment"]["output_root"] = str(attempt_root.relative_to(ROOT))

    dataset_dir = ROOT / job_spec["renderer"]["output_root"] / trajectory_id

    if not dataset_dir.resolve().is_relative_to((ROOT / config["experiment"]["output_root"]).resolve()):
        raise ValueError("Trajectory output path escaped the new experiment directory")

    fingerprint_payload = {
        "experiment_id": config["experiment"]["id"], "job": job_row,
        "frames": job_spec["defaults"]["frames"], "resolution": job_spec["renderer"]["resolution_default"],
        "scene_sha256": sha256_file(ROOT / job_row["scene_path"]),
        "reference_protocol": job_spec["defaults"]["reference"],
        "capture_script_sha256": sha256_file(ROOT / "src/research_pipeline/data/falcor_capture.py")
    }
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
    reusable = _valid_complete(dataset_dir, fingerprint)

    if reusable:
        return reusable

    progress_path = dataset_dir / "trajectory_progress.json"

    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        if not progress_path.is_file():
            raise FileExistsError(
                f"Existing incomplete trajectory output is preserved; inspect before retry: {dataset_dir}",
            )

        progress = json.loads(progress_path.read_text(encoding="utf-8"))

        if progress.get("generation_fingerprint") != fingerprint:
            raise ValueError("Trajectory progress fingerprint differs; refusing to resume this directory")
    else:
        dataset_dir.mkdir(parents=True, exist_ok=True)

        atomic_write_json(progress_path, {
            "schema": "scene_expansion_12_trajectory_progress_v1",
            "experiment_id": config["experiment"]["id"], "trajectory_id": trajectory_id,
            "generation_fingerprint": fingerprint, "status": "STARTED_NOT_COMPLETE",
            "completed_stages": [], "optional_backfill": optional
        })

    frames = list(map(int, job_spec["defaults"]["frames"]))
    width, height = map(int, job_spec["renderer"]["resolution_default"])
    scene_path = (ROOT / job_row["scene_path"]).resolve()

    if not scene_path.is_file() and os.environ.get("RESEARCH_SCENE_ASSET_ROOT"):
        scene_path = (Path(os.environ["RESEARCH_SCENE_ASSET_ROOT"]).expanduser() / str(job_row["scene_path"]).replace("\\", "/")).resolve()

    if not scene_path.is_file():
        raise FileNotFoundError(
            f"Scene asset is missing from the checkout and RESEARCH_SCENE_ASSET_ROOT: {scene_path}",
        )

    runtime_bin, mogwai, native_script = _runtime_paths()
    animation = job_row.get("animation")
    animation_source = None
    animation_reference = None

    if animation and animation.get("enabled"):
        animation_source = (ROOT / animation["source_animation_usda"]).resolve()

        if not animation_source.is_file() and os.environ.get("RESEARCH_SCENE_ASSET_ROOT"):
            asset_root = Path(
                os.environ["RESEARCH_SCENE_ASSET_ROOT"],
            ).expanduser()
            animation_relative_path = str(
                animation["source_animation_usda"],
            ).replace("\\", "/")
            animation_source = (asset_root / animation_relative_path).resolve()

        if not animation_source.is_file():
            raise FileNotFoundError(
                f"Animation asset is missing from the checkout and RESEARCH_SCENE_ASSET_ROOT: {animation_source}",
            )
        # The source registry path records the earlier callback-clock hold
        # asset. Use a versioned output name for the empirically aligned USD
        # capture-file clock so an obsolete generated hold is never overwritten.
        # Generated clock-aligned USD is experiment output, not a shared asset.
        # Keep it under this trajectory's versioned dataset directory so two
        # trajectories (or experiment variants) cannot race to overwrite the
        # same prepared file with different time-code schedules.
        animation_reference = _prepared_animation_path(dataset_dir, animation["reference_hold_animation_usda"])
        # Camera/lighting schedules use zero-based callback IDs. Falcor's USD
        # animation evaluation is one tick ahead at render time: the 1-SPP
        # AOV alignment probe established that output frame 33 (callback 32)
        # matches a held USD pose at timeCode 33. Keep the two clocks explicit.
        animation_time_codes = [capture_file_to_animation_time_code(frame) for frame in frames]
        prepare(
            animation_source,
            animation_reference,
            animation_time_codes,
            warmup_frames=2,
            spp_passes_per_batch=16,
        )

    input_spec: dict[str, Any] = {
        "camera_motion": dict(job_row["input_motion"]),
        "lighting_change": dict(job_row["lighting"]),
        "clock": dict(animation["clock"] if animation else job_spec["renderer"]["clock"]),
        "scene_animation_enabled": bool(animation and animation.get("enabled")),
        "scene_animation_usda": str(animation_source) if animation_source else None,
        "reference_animation_usda": str(animation_reference) if animation_reference else None
    }
    capture_job = {
        "dataset_id": trajectory_id,
        "run_id": f"{config['experiment']['id']}_{trajectory_id}_input",
        "output_dir": str(dataset_dir.resolve()), "samples_per_pixel_per_seed": 1,
        "mogwai_executable": str(mogwai.resolve()), "native_timeout_seconds": 14400,
        "frame_spp_schedule": {}, "allow_noncontiguous_frames": False,
        "record_scene_expansion_frame_trace": bool(job_row.get("record_scene_expansion_frame_trace", True))
    }
    source_record = _reuse_source_capture(dataset_dir, int(job_row["input_seed"]),
        frames, scene_path, input_spec["camera_motion"], input_spec["lighting_change"],
        {
            "scene_animation_enabled": input_spec["scene_animation_enabled"],
            "scene_animation_usda": input_spec["scene_animation_usda"],
            "scene_animation_usda_sha256": sha256_file(animation_source) if animation_source else None,
            "reference_animation_usda": input_spec["reference_animation_usda"],
            "clock": input_spec["clock"]
        }, width, height)

    if source_record is None:
        source_run_dir = dataset_dir / "source_input" / f"seed_{job_row['input_seed']}"

        if source_run_dir.exists():
            raise FileExistsError(f"Unvalidated source capture is preserved; inspect before retry: {source_run_dir}")

        source_record = capture_one_seed(capture_job, int(job_row["input_seed"]), True,
            input_spec, scene_path, runtime_bin, native_script, frames, width, height,
            capture_role="denoiser_input", capture_group="source_input", optix_capture=False)

    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    progress["completed_stages"] = ["one_spp_input_capture"]
    progress["source_capture_validation_sha256"] = source_record["capture_validation_sha256"]

    atomic_write_json(progress_path, progress)
    source_config_path = Path(source_record["run_dir"]) / "capture_config.json"
    source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
    source_validation_path = Path(source_record["capture_validation"])
    capture_by_key = {(int(row["frame"]), row["node"], row["output"]): Path(row["path"])
                      for row in source_record["files"]}

    reference_dir = dataset_dir / "reference_capture"
    poses = [{"frame": frame, "schedule_frame": capture_file_to_callback_frame(frame)} for frame in frames]
    existing_capture = load_valid_accumulated_capture(reference_dir, scene_path, 16, poses)

    if existing_capture is None:
        if reference_dir.exists():
            raise FileExistsError(f"Incomplete reference capture is preserved; inspect before retry: {reference_dir}")

        if animation_source:
            capture_record = _capture_animated_reference_poses_isolated(
                unit_id=trajectory_id, scene_path=scene_path,
                source_capture_config=source_config, poses=poses,
                frames_per_batch=16, output_dir=reference_dir,
                experiment_id=config["experiment"]["id"],
                animation_source=animation_source)
        else:
            capture_record = capture_accumulated_reference_poses(
                unit_id=trajectory_id, scene_path=scene_path, source_capture_config=source_config,
                poses=poses, frames_per_batch=16, output_dir=reference_dir,
                experiment_id=config["experiment"]["id"])

        capture_validation_path = Path(capture_record["capture_validation"])
        capture = json.loads(capture_validation_path.read_text(encoding="utf-8"))
    else:
        capture_validation_path = reference_dir / "capture_validation.json"
        capture = existing_capture

    if int(capture.get("pathtracer_spp_per_frame", -1)) != 16:
        raise ValueError("Accumulated reference did not use the declared 16-SPP PathTracer pass")

    reference_capture_config = json.loads((reference_dir / "capture_config.json").read_text(encoding="utf-8"))

    if (reference_capture_config.get("camera_motion") != source_config.get("camera_motion")
        or reference_capture_config.get("lighting_change") != source_config.get("lighting_change")
        or reference_capture_config.get("clock") != source_config.get("clock")
        or [int(reference_capture_config.get("width", -1)), int(reference_capture_config.get("height", -1))] != [width, height]):
        raise ValueError("Reference camera, lighting, clock, or resolution differs from the 1-SPP input capture")

    if animation_reference:
        if capture.get("reference_capture_strategy") == "one_Mogwai_process_per_fixed_animated_pose":
            per_pose_assets = capture.get("per_pose_animation_assets", {})

            if set(per_pose_assets) != {str(frame) for frame in frames}:
                raise ValueError("Isolated animated reference lacks a pose asset for every captured frame")

            for frame in frames:
                asset = per_pose_assets[str(frame)]
                path = Path(asset.get("path", ""))

                if (not path.is_file() or sha256_file(path) != asset.get("sha256")
                    or int(asset.get("animation_time_code", -1)) != capture_file_to_animation_time_code(frame)):
                    raise ValueError(f"Isolated animated reference pose asset failed validation at frame {frame}")
        elif capture.get("scene_animation_usda_sha256") != sha256_file(animation_reference):
            raise ValueError("Reference capture did not use the prepared reference-only held-pose USD asset")
    elif capture.get("animated_scene_pose_freeze"):
        raise ValueError("Reference capture unexpectedly used animated-pose freezing for a static scene")

    for frame in frames:
        realization_rows = capture["captures"][str(frame)]
        seeds_a = list(map(int, realization_rows["batch_a"]["pathtracer_framecount_seeds"]))
        seeds_b = list(map(int, realization_rows["batch_b"]["pathtracer_framecount_seeds"]))

        if (len(seeds_a) != 16 or len(seeds_b) != 16 or set(seeds_a) & set(seeds_b)
            or int(realization_rows["batch_a"]["samples_per_pixel"]) != 256
            or int(realization_rows["batch_b"]["samples_per_pixel"]) != 256):
            raise ValueError(f"Reference A/B pass count or frameCount range is invalid at {trajectory_id}/f{frame}")

    progress["completed_stages"] = ["one_spp_input_capture", "two_256spp_reference_realizations"]
    progress["reference_capture_validation_sha256"] = sha256_file(capture_validation_path)

    atomic_write_json(progress_path, progress)

    inputs_dir = dataset_dir / "inputs"
    refs_a_dir = dataset_dir / "references/reference_A_256spp"
    refs_b_dir = dataset_dir / "references/reference_B_256spp"

    for directory in (inputs_dir, refs_a_dir, refs_b_dir):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Partial normalized package is preserved; inspect before retry: {directory}")

        directory.mkdir(parents=True, exist_ok=True)

    source_capture_validation = json.loads(source_validation_path.read_text(encoding="utf-8"))
    source_artifacts = [
        source_config_path, source_validation_path, Path(source_record["started"])
        if source_record.get("started") else None
    ]
    callback_mapping = source_capture_validation.get("callback_frame_mapping") or {}
    callback_trace_path = Path(callback_mapping.get("trace_path", ""))

    if callback_trace_path.is_file():
        source_artifacts.append(callback_trace_path)

    artifact_hashes: dict[str, str] = {}
    frame_records: dict[str, dict] = {}
    alignment_rows = []
    split_rmse = []

    for frame in frames:
        source = {
            "color": capture_by_key[(frame, "PathTracer", "color")],
            "albedo": capture_by_key[(frame, "GBufferRT", "diffuseOpacity")],
            "normal": capture_by_key[(frame, "GBufferRT", "guideNormalW")],
            "motion": capture_by_key[(frame, "GBufferRT", "mvec")],
        }
        ref = capture["captures"][str(frame)]
        # Albedo and normal are state guides and must match the source capture.
        # Motion vectors remain sourced from the original 1-SPP sequence: an
        # accumulated reference holds one pose for many frames, so its final
        # diagnostic motion AOV is not the trajectory motion signal.
        for role, guide_name in (("albedo", "albedo"), ("normal", "normal")):
            original = read_exr_raw(source[role], width, height)

            for batch in ("batch_a", "batch_b"):
                guide_path = Path(ref["guides"][guide_name][batch]["path"])
                guide = read_exr_raw(guide_path, width, height)
                exact = original.shape == guide.shape and np.array_equal(original, guide)

                if not exact:
                    maximum = float(np.max(np.abs(original.astype(np.float64) - guide.astype(np.float64))))
                    raise ValueError(f"AOV alignment failed for {trajectory_id}/f{frame}/{role}/{batch}: {maximum}")

                alignment_rows.append({
                    "frame": frame, "aov": role, "batch": batch,
                    "exact_pixel_match": True, "input_sha256": sha256_file(source[role]),
                    "reference_guide_path": str(guide_path.resolve()),
                    "reference_guide_sha256": sha256_file(guide_path)
                })

        output_info = {}

        for role in ("color", "albedo", "normal"):
            image = read_exr_rgb(source[role], width, height).astype(np.float32, copy=False)

            if not np.isfinite(image).all():
                raise ValueError(f"Non-finite input AOV: {trajectory_id}/f{frame}/{role}")

            output = inputs_dir / f"frame{int(frame):04d}_{role}.pfm"
            _write_pfm(output, image)
            artifact_hashes[str(output.resolve())] = sha256_file(output)
            output_info[role] = {
                "path": str(output.resolve()), "sha256": sha256_file(output),
                "resolution": [width, height], "channels": 3, "dtype": "float32", "finite": True
            }

        refs = []

        for batch, destination in (
                ("batch_a", refs_a_dir / f"frame{int(frame):04d}.pfm"),
                ("batch_b", refs_b_dir / f"frame{int(frame):04d}.pfm")
        ):
            exr = Path(ref[batch]["path"])
            values = read_exr_rgb(exr, width, height).astype(np.float32, copy=False)

            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite PathTracer reference: {trajectory_id}/f{frame}/{batch}")

            _write_pfm(destination, values)
            artifact_hashes[str(destination.resolve())] = sha256_file(destination)
            refs.append(values)

        if np.array_equal(refs[0], refs[1]):
            raise ValueError(f"Two reference batches are exactly identical: {trajectory_id}/f{frame}")

        reference = ((refs[0].astype(np.float64) + refs[1].astype(np.float64)) * 0.5).astype(np.float32)
        combined_path = inputs_dir / f"frame{int(frame):04d}_reference.pfm"
        _write_pfm(combined_path, reference)
        artifact_hashes[str(combined_path.resolve())] = sha256_file(combined_path)
        delta = refs[0].astype(np.float64) - refs[1].astype(np.float64)
        split_rmse.append(float(np.sqrt(np.mean(delta * delta))))
        output_info["reference"] = {
            "path": str(combined_path.resolve()),
            "sha256": sha256_file(combined_path), "resolution": [width, height],
            "channels": 3, "dtype": "float32", "finite": True
        }

        for role, path in source.items():
            artifact_hashes[str(path.resolve())] = sha256_file(path)

        for batch in ("batch_a", "batch_b"):
            reference_path = Path(ref[batch]["path"])
            artifact_hashes[str(reference_path.resolve())] = sha256_file(reference_path)

            for guide in ref["guides"].values():
                guide_path = Path(guide[batch]["path"])
                artifact_hashes[str(guide_path.resolve())] = sha256_file(guide_path)

        identity = frame_state(str(job_row["scene_id"]), trajectory_id, frame)
        state_descriptor = {
            **identity,
            "scene_asset_sha256": sha256_file(scene_path),
            "camera_state": {"schedule": job_row["input_motion"], "schedule_frame": capture_file_to_callback_frame(frame)},
            "lighting_state": {"schedule": job_row["lighting"], "schedule_frame": capture_file_to_callback_frame(frame)},
            "geometry_state": {
                "scene_asset_sha256": sha256_file(scene_path),
                "animation_asset_sha256": sha256_file(animation_source) if animation_source else None,
                "animation_pose_time_code": capture_file_to_animation_time_code(frame) if animation_source else "static",
                "animation_time_mapping": "capture_file_frame" if animation_source else "static"
            },
            "resolution": [width, height],
            "clock": {**input_spec["clock"], "callback_frame": capture_file_to_callback_frame(frame)},
            "renderer_config": {
                "renderer": "Falcor PathTracer", "reference_realization_spp": 256,
                "combined_nominal_spp": 512, "spp_per_pass": 16, "passes_per_realization": 16,
                "accumulation": "linear_hdr_arithmetic_mean",
                "sample_ranges": {batch: ref[batch]["pathtracer_framecount_seeds"]
                                  for batch in ("batch_a", "batch_b")}
            },
        }
        input_manifest_frame = {
            "frame_state_id": identity["frame_state_id"],
            "callback_frame": identity["callback_frame"],
            "state_fingerprint": canonical_state_fingerprint(state_descriptor),
            "state_identity": state_descriptor,
            "source_files_sha256": {role: sha256_file(path) for role, path in source.items()},
            "source_file_paths": {role: str(path.resolve()) for role, path in source.items()},
            "outputs": output_info,
            "motion_vector": {
                "path": str(source["motion"].resolve()),
                "sha256": sha256_file(source["motion"]), "resolution": [width, height],
                "channels": int(read_exr_raw(source["motion"], width, height).shape[2]), "finite": True
            },
            "reference": {
                "kind": "independent_pathtracer_monte_carlo_mean",
                "samples_per_pixel": 512, "realization_a_spp": 256, "realization_b_spp": 256,
                "sample_ranges": {batch: ref[batch]["pathtracer_framecount_seeds"] for batch in ("batch_a", "batch_b")},
                "split_rmse": split_rmse[-1],
            },
        }
        frame_records[str(frame)] = input_manifest_frame

    reference_validation = json.loads(capture_validation_path.read_text(encoding="utf-8"))
    all_metadata = [
        *filter(None, source_artifacts), source_validation_path, capture_validation_path,
        Path(source_record["run_dir"]) / "started.json", Path(source_record["run_dir"]) / "finished.json",
        Path(source_record["run_dir"]) / "capture_started.json",
        Path(source_record["run_dir"]) / "logs" / "mogwai.stdout.log",
        Path(source_record["run_dir"]) / "logs" / "mogwai.stderr.log",
        Path(source_record["run_dir"]) / "logs" / "mogwai.falcor.log",
        reference_dir / "capture_config.json", reference_dir / "started.json",
        reference_dir / "finished.json", reference_dir / "capture_started.json",
        reference_dir / "logs" / "mogwai.stdout.log",
        reference_dir / "logs" / "mogwai.stderr.log", reference_dir / "logs" / "mogwai.falcor.log"
    ]

    for path in all_metadata:
        if path.is_file():
            artifact_hashes[str(path.resolve())] = sha256_file(path)

    for filename, digest in reference_validation.get("outputs_sha256", {}).items():
        path = Path(filename)

        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Reference capture output hash mismatch: {path}")

        artifact_hashes[str(path.resolve())] = digest

    manifest = {
        "schema": "research_dataset_manifest_v2", "dataset_id": trajectory_id,
        "scene_id": job_row["scene_id"], "sequence_id": trajectory_id,
        "split": "test", "frames": frame_records, "resolution": [width, height],
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "independent_reference_available": True,
        "reference_provenance": {
            "renderer": "Falcor Mogwai PathTracer", "denoiser_in_reference_path": False,
            "low_spp_input_samples_per_pixel": 1, "high_spp_reference_samples_per_pixel": 512,
            "reference_batches": [
                {
                    "samples_per_pixel": 256, "pathtracer_framecount_seed_policy": "see per-frame sample_ranges",
                    "capture_validation": str(capture_validation_path.resolve()),
                    "capture_validation_sha256": sha256_file(capture_validation_path),
                    "realization": label
                }
                for label in ("A", "B")],
            "input_fixed_seed": int(job_row["input_seed"]),
            "scene_sha256": sha256_file(scene_path), "camera_motion": job_row["input_motion"],
            "lighting_change": job_row["lighting"],
            "clock": input_spec["clock"],
            "scene_animation_usda": str(animation_source) if animation_source else None,
            "scene_animation_usda_sha256": sha256_file(animation_source) if animation_source else None,
            "reference_hold_animation_usda": str(animation_reference) if animation_reference else None,
            "reference_hold_animation_usda_sha256": sha256_file(animation_reference) if animation_reference else None,
            "aov_alignment_verified": all(row["exact_pixel_match"] for row in alignment_rows),
            "aov_alignment_records": alignment_rows,
            "reference_split_rmse_mean": float(np.mean(split_rmse)),
            "reference_split_rmse_p95": float(np.percentile(split_rmse, 95)),
            'reference_independence_scope': (
                'A/B use disjoint recorded PathTracer frameCount ranges within a pose; cross-trajectory '
                'RNG independence is not claimed without runtime audit.'
            ),
        },
    }
    manifest_path = dataset_dir / "input_manifest.json"

    atomic_write_json(manifest_path, manifest)
    artifact_hashes[str(manifest_path.resolve())] = sha256_file(manifest_path)
    complete = {
        "schema": "scene_expansion_12_generation_complete_v1", "status": "COMPLETE",
        "experiment_id": config["experiment"]["id"], "dataset_id": trajectory_id,
        "generation_fingerprint": fingerprint, "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path), "artifact_sha256": artifact_hashes,
        "source_input_started_sha256": sha256_file(Path(source_record["run_dir"]) / "started.json"),
        "source_input_capture_validation_sha256": sha256_file(source_validation_path),
        "reference_capture_validation_sha256": sha256_file(capture_validation_path),
        "source_capture_returncode": source_capture_validation.get("returncode"),
        "reference_capture_status": reference_validation.get("status"),
        "scene_animation_enabled": bool(animation and animation.get("enabled")),
        "optional_backfill": optional
    }
    complete_path = dataset_dir / "generation_complete.json"

    atomic_write_json(complete_path, complete)
    progress["completed_stages"] = [
        "one_spp_input_capture", "two_256spp_reference_realizations",
        "aov_and_reference_validation", "dataset_manifest_and_hashes"
    ]
    progress["status"] = "COMPLETE"
    progress["generation_complete_sha256"] = sha256_file(complete_path)

    atomic_write_json(progress_path, progress)
    fragment = ROOT / job_spec["renderer"]["output_root"] / "dataset_manifest_fragment.yaml"
    _write_manifest_fragment(fragment, job_spec["jobs"], config["experiment"]["output_root"])
    return {
        "status": "COMPLETE", "trajectory_id": trajectory_id,
        "frame_count": len(frames), "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path), "generation_complete": str(complete_path.resolve()),
        "generation_complete_sha256": sha256_file(complete_path), "reference_aov_alignment_rows": len(alignment_rows),
        "reference_spp_per_realization": 256, "combined_nominal_spp": 512,
        "experiment_id": config["experiment"]["id"]
    }


def _write_manifest_fragment(path: Path, jobs: list[dict], experiment_output: str) -> None:
    datasets = []

    for job in jobs:
        tid, seed = str(job["trajectory_id"]), int(job["input_seed"])
        base = Path(experiment_output) / "datasets" / tid
        complete_path = ROOT / base / "generation_complete.json"
        manifest_path = ROOT / base / "input_manifest.json"

        if not complete_path.is_file() or not manifest_path.is_file():
            continue

        try:
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            if (complete.get("status") != "COMPLETE"
                or complete.get("input_manifest_sha256") != sha256_file(manifest_path)
                or manifest.get("dataset_id") != tid):
                continue

            if any(
                not Path(file).is_file() or sha256_file(Path(file)) != digest
                for file, digest in complete.get("artifact_sha256", {}).items()
            ):
                continue
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue

        datasets.append({
            "dataset_id": tid, "scene_id": job["scene_id"], "sequence_id": tid,
            "split": "test", "frames": list(range(24, 40)), "resolution": [960, 540],
            "input_dir": (base / "inputs").as_posix(),
            "input_manifest": (base / "input_manifest.json").as_posix(),
            "inputs": {
                "color": "frame{frame:04d}_color.pfm", "albedo": "frame{frame:04d}_albedo.pfm",
                "normal": "frame{frame:04d}_normal.pfm"
            },
            "reference_pattern": "frame{frame:04d}_reference.pfm",
            "motion_vector_pattern": (
                base
                / "source_input"
                / f"seed_{seed}"
                / "images"
                / f"input_{tid}_{seed}.GBufferRT.mvec.{{frame}}.exr"
            ).as_posix(),
            "motion_vector_channels": [0, 1],
            "reference_kind": "independent_pathtracer_monte_carlo_mean",
            "independent_reference_available": True,
        })

    status = "COMPLETE" if len(datasets) == len(jobs) else "PARTIAL_VALIDATED_DATASETS"
    document = {
        "schema": "research_dataset_manifest_fragment_v1",
        "experiment_id": "denoising_scene_expansion_12_preparation_20261114",
        "status": status, "completed_dataset_count": len(datasets),
        "expected_dataset_count": len(jobs), "datasets": datasets
    }
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8", newline="\n")
