import json
import re
from pathlib import Path

import numpy as np

from ...core.io import atomic_write_json, sha256_file, utc_now
from .runner import (
    EXPECTED_FRAMES, NEW_SCENE_IDS, UNIT_SCHEMA, _all_manifest_rows, _experiment_root,
    _asset_path, _load_documents, _read_unit_state, _rooted, _write_unit_state,
    load_configuration,
)

from ...data.generation import capture_one_seed, read_exr_raw
from ..six_scene.confirmatory import runtime_paths as _runtime_paths


def run_scene_smoke(
    config_path: Path,
    trajectory_id: str,
    capture_file_frame: int = 33,
    retry_failed: bool = False,
    include_optional_backfill: bool = False,
) -> dict:
    """Capture the previous and selected frame at 1 SPP, including guide AOVs."""
    config, config_path_on_disk = load_configuration(config_path)
    documents = _load_documents(config)

    runtime_bin, mogwai, native_script = _runtime_paths()
    trajectories = {str(row["dataset_id"]): row for row in
                    _all_manifest_rows(
                        documents["combined_trajectory_manifest"],
                        include_optional=include_optional_backfill,
                    )}

    if trajectory_id not in trajectories:
        raise KeyError(f"Unknown primary scene-expansion trajectory: {trajectory_id}")

    trajectory = trajectories[trajectory_id]
    allowed_scenes = set(NEW_SCENE_IDS)

    if include_optional_backfill:
        allowed_scenes.add("DynamicOcclusion")

    if trajectory.get("scene_id") not in allowed_scenes:
        raise ValueError(
            "Scene smoke accepts prepared new scenes or an explicitly opted-in DynamicOcclusion backfill",
        )

    target_frame = int(capture_file_frame)

    if target_frame not in EXPECTED_FRAMES or target_frame <= EXPECTED_FRAMES[0]:
        raise ValueError("Smoke frame must be in 25..39 so a preceding capture frame is available")

    frames = [target_frame - 1, target_frame]
    generation_jobs = {str(row["trajectory_id"]): row for row in
                       documents["generation_jobs"].get("jobs", [])}
    job = generation_jobs.get(trajectory_id)

    if not job:
        raise ValueError(f"No generation job exists for trajectory {trajectory_id}")

    scene_path = _asset_path(job["scene_path"]).resolve(strict=True)
    width, height = map(int, trajectory["resolution"])
    animation = job.get("animation") or {}
    animation_source = None

    if animation.get("enabled"):
        animation_source = _asset_path(animation["source_animation_usda"]).resolve(strict=True)

    current_source_hashes = {
        "scene_smoke_helper": sha256_file(Path(__file__).resolve()),
        "runner": sha256_file(_rooted("src/research_pipeline/experiments/scene_expansion_12/runner.py")),
        "dataset_generation": sha256_file(_rooted("src/research_pipeline/data/generation.py")),
        "falcor_capture_script": sha256_file(native_script),
        "mogwai_executable": sha256_file(mogwai),
        "runner_configuration": sha256_file(config_path_on_disk),
        "scene": sha256_file(scene_path),
        "animation": sha256_file(animation_source) if animation_source else None,
    }

    smoke_root = config.get("runtime", {}).get("runtime_smoke_root")
    root_base = _rooted(smoke_root) if smoke_root else _experiment_root(config) / "runner" / "runtime_smoke"
    root = root_base / trajectory_id
    state_path = root / "unit_state.json"
    state = _read_unit_state(state_path) if state_path.is_file() else None

    if state and state.get("status") == "VALIDATED":
        summary_path = Path(state["summary_path"])

        if not summary_path.is_file() or sha256_file(summary_path) != state.get("summary_sha256"):
            raise ValueError("Previously validated scene-smoke summary is missing or hash-invalid")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        if summary.get("source_sha256") == current_source_hashes:
            for path_value, expected_hash in summary.get("artifact_sha256", {}).items():
                path = Path(path_value)

                if not path.is_file() or sha256_file(path) != expected_hash:
                    raise ValueError(f"Previously validated smoke artifact changed: {path}")

            return {
                "status": "REUSED_VALIDATED_SMOKE",
                "trajectory_id": trajectory_id,
                "summary": str(summary_path.resolve()),
            }

    if state and state.get("status") == "RUNNING":
        raise RuntimeError("Scene-smoke unit is RUNNING; inspect the native process before recovery")

    if state and state.get("status") == "FAILED" and not retry_failed:
        raise RuntimeError("Failed scene-smoke attempt is preserved; pass --retry-failed to retry")

    attempts = list(state.get("attempts", [])) if state else []
    # Preserve an orphan attempt directory if a process was interrupted after
    # allocating its output path but before checkpointing. Never reuse it.
    existing_attempt_numbers = []

    for path in root.glob("attempt_*"):
        match = re.fullmatch(r"attempt_(\d{3,})", path.name)

        if path.is_dir() and match:
            existing_attempt_numbers.append(int(match.group(1)))

    attempt_number = max([len(attempts), *existing_attempt_numbers], default=0) + 1
    attempt_root = root / f"attempt_{attempt_number:03d}"
    attempt_root.mkdir(parents=True, exist_ok=False)
    output_root = attempt_root / "capture"
    smoke_seed = int(job["input_seed"]) + 900_000 + attempt_number
    input_motion = dict(job["input_motion"])
    capture_spec = {
        "camera_motion": input_motion,
        "lighting_change": dict(job.get("lighting", {"sequence": "static"})),
        "clock": dict(animation.get("clock", documents["generation_jobs"].get("renderer", {}).get("clock", {}))),
        "scene_animation_enabled": bool(animation.get("enabled")),
        "scene_animation_usda": str(animation_source) if animation_source else None,
        "reference_animation_usda": None,
    }
    capture_job = {
        "dataset_id": f"smoke_{trajectory_id}_frame{target_frame:04d}",
        "run_id": f"{config['experiments']['input_and_reference']}_smoke_{trajectory_id}_frame{target_frame:04d}",
        "output_dir": str(output_root.resolve()), "samples_per_pixel_per_seed": 1,
        "mogwai_executable": str(mogwai.resolve()), "native_timeout_seconds": 1200,
        "frame_spp_schedule": {}, "allow_noncontiguous_frames": False,
        "record_scene_expansion_frame_trace": True,
    }
    attempt = {
        "attempt": attempt_number, "status": "RUNNING", "started_utc": utc_now(),
        "target_capture_file_frame": target_frame, "requested_frames": frames
    }
    attempts.append(attempt)
    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "RUNNING",
        "unit_key": f"scene_smoke__{trajectory_id}__frame{target_frame:04d}",
        "experiment_id": str(config["experiments"]["input_and_reference"]),
        "trajectory_id": trajectory_id, "scene_id": trajectory["scene_id"], "attempts": attempts
    })

    try:
        result = capture_one_seed(
            capture_job,
            smoke_seed,
            True,
            capture_spec,
            scene_path,
            runtime_bin,
            native_script,
            frames,
            width,
            height,
            capture_role="denoiser_input",
            capture_group="smoke_capture",
            optix_capture=False,
        )
        validation_path = Path(result["capture_validation"])
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        expected_outputs = {(frame, node, output) for frame in frames for node, output in (
            ("PathTracer", "color"), ("GBufferRT", "diffuseOpacity"),
            ("GBufferRT", "guideNormalW"), ("GBufferRT", "mvec")
        )}
        actual_outputs = {(int(row["frame"]), str(row["node"]), str(row["output"]))
                          for row in validation.get("files", [])}

        if (validation.get("returncode") != 0 or validation.get("samples_per_pixel") != 1
            or validation.get("frames") != frames or validation.get("resolution") != [width, height]
            or actual_outputs != expected_outputs
            or validation.get("callback_frame_mapping", {}).get("status") != "PASS"):
            raise ValueError("Scene smoke did not validate the requested 1-SPP color/AOV/frame mapping outputs")

        expected_callback = target_frame - 1
        trace_records = validation["callback_frame_mapping"]["records"]
        observed = {(int(row["capture_file_frame"]), int(row["callback_frame"]))
                    for row in trace_records}

        if (target_frame, expected_callback) not in observed:
            raise ValueError("Scene smoke callback trace does not confirm the requested frame mapping")

        records_by_frame = {int(row["capture_file_frame"]): row for row in trace_records}
        previous_pose = records_by_frame.get(target_frame - 1)
        current_pose = records_by_frame.get(target_frame)

        if not previous_pose or not current_pose:
            raise ValueError("Scene smoke callback trace is missing camera-pose records for the adjacent frames")

        for pose in (previous_pose, current_pose):
            if len(pose.get("camera_position", [])) != 3 or len(pose.get("camera_target", [])) != 3:
                raise ValueError("Falcor trace does not include the scheduled camera pose")

            pose_values = np.asarray(pose["camera_position"] + pose["camera_target"], dtype=np.float64)

            if not np.isfinite(pose_values).all():
                raise ValueError("Falcor camera trace contains a non-finite pose")

        position_delta = float(
            np.linalg.norm(
                np.asarray(current_pose["camera_position"]) - np.asarray(previous_pose["camera_position"]),
            ),
        )
        target_delta = float(
            np.linalg.norm(
                np.asarray(current_pose["camera_target"]) - np.asarray(previous_pose["camera_target"]),
            ),
        )
        camera_delta = max(position_delta, target_delta)
        motion_cfg = job.get("input_motion", {})

        if job.get("kind") == "camera_cut":
            required_delta = 0.9 * float(motion_cfg.get("amplitude_m", 0.0))

            if camera_delta < required_delta:
                raise ValueError(
                    f"Camera-cut smoke did not apply its declared displacement: {camera_delta} < {required_delta}",
                )
        elif job.get("kind") == "lateral_pan" and camera_delta <= 1e-6:
            raise ValueError("Lateral-pan smoke produced no camera displacement between the captured frames")

        if animation.get("enabled") and not all(
            bool(row.get("scene_animated")) and int(row.get("animation_count", 0)) > 0
            for row in (previous_pose, current_pose)
        ):
            raise ValueError("Animated-scene smoke did not confirm an active imported Falcor animation")

        target_files = {(str(row["node"]), str(row["output"])): Path(row["path"])
                        for row in validation["files"] if int(row["frame"]) == target_frame}
        color = read_exr_raw(target_files[("PathTracer", "color")], width, height)

        if not np.isfinite(color).all() or not np.any(np.abs(color) > 0):
            raise ValueError("Scene smoke color output is empty or non-finite")

        motion = read_exr_raw(target_files[("GBufferRT", "mvec")], width, height)
        motion_max = float(np.max(np.abs(motion))) if np.isfinite(motion).all() else float("nan")

        if not np.isfinite(motion_max) or motion_max <= 1e-8:
            raise ValueError("Scene smoke motion-vector AOV is empty, non-finite, or all zero")

        artifacts = {str(Path(row["path"]).resolve()): str(row["sha256"])
                     for row in validation["files"]}
        artifacts[str(validation_path.resolve())] = sha256_file(validation_path)
        config_path_on_disk = Path(result["run_dir"]) / "capture_config.json"
        artifacts[str(config_path_on_disk.resolve())] = sha256_file(config_path_on_disk)
        summary_path = attempt_root / "scene_smoke_summary.json"
        summary = {
            "schema": "scene_expansion_12_smoke_summary_v1",
            "status": "SMOKE_COMPLETE_NOT_EXPERIMENTAL_DATA", "trajectory_id": trajectory_id,
            "scene_id": trajectory["scene_id"], "resolution": list(map(int, trajectory["resolution"])),
            "frames": frames, "target_capture_file_frame": target_frame,
            "target_callback_frame": expected_callback, "spp": 1,
            "camera_delta_m": camera_delta, "target_motion_aov_max_abs": motion_max,
            "camera_pose_trace": trace_records,
            "aovs": [
                "PathTracer.color", "GBufferRT.diffuseOpacity",
                "GBufferRT.guideNormalW", "GBufferRT.mvec"
            ],
            "scene_sha256": sha256_file(scene_path),
            "animation_source_sha256": sha256_file(animation_source) if animation_source else None,
            "source_sha256": current_source_hashes,
            "capture_validation": str(validation_path.resolve()),
            "capture_validation_sha256": sha256_file(validation_path), "artifact_sha256": artifacts,
            "quality_metrics_computed": False, "reference_rendered": False,
            "denoiser_inference_performed": False, "latency_measured": False,
            "created_utc": utc_now()
        }
        atomic_write_json(summary_path, summary)
        attempt.update({
            "status": "VALIDATED", "summary_path": str(summary_path.resolve()),
            "summary_sha256": sha256_file(summary_path), "capture_validation_sha256": sha256_file(validation_path)
        })
        attempts[-1] = attempt
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "VALIDATED",
            "unit_key": f"scene_smoke__{trajectory_id}__frame{target_frame:04d}",
            "experiment_id": str(config["experiments"]["input_and_reference"]),
            "trajectory_id": trajectory_id, "scene_id": trajectory["scene_id"],
            "summary_path": str(summary_path.resolve()), "summary_sha256": sha256_file(summary_path),
            "attempts": attempts, "validated_utc": utc_now()
        })
        return {
            "status": "VALIDATED_STAGE_TWO_SMOKE_ONLY", "trajectory_id": trajectory_id,
            "summary": str(summary_path.resolve()), "capture_validation_sha256": sha256_file(validation_path)
        }
    except Exception as exc:
        attempt.update(
            {"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc), "failed_utc": utc_now()},
        )
        attempts[-1] = attempt
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "FAILED",
            "unit_key": f"scene_smoke__{trajectory_id}__frame{target_frame:04d}",
            "experiment_id": str(config["experiments"]["input_and_reference"]),
            "trajectory_id": trajectory_id, "scene_id": trajectory["scene_id"], "attempts": attempts
        })
        raise
