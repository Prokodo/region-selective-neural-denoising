import json
from pathlib import Path
from ...core.io import sha256_file, utc_now

import numpy as np

from ...core.io import atomic_write_json
from ...data.animation import prepare
from ...data.generation import read_exr_raw, read_exr_rgb, write_pfm_atomic
from ...denoising.native_runtime import read_pfm
from .runner import (
    NEW_SCENE_IDS,
    UNIT_SCHEMA,
    _experiment_root,
    _load_documents,
    _read_unit_state,
    _rooted,
    _write_unit_state,
    load_configuration,
)
from ...data.scene_expansion_protocol import (
    capture_file_to_animation_time_code, capture_file_to_callback_frame,
)


def run_reference_pilot(
    config_path: Path,
    trajectory_id: str = "irregular_atrium_cut",
    frame_id: int = 33,
) -> dict:
    """Render and validate A/B 256-SPP references for one smoke-tested frame."""
    config, config_path_on_disk = load_configuration(config_path)
    documents = _load_documents(config)
    jobs = {str(row["trajectory_id"]): row for row in documents["generation_jobs"].get("jobs", [])}

    if trajectory_id not in jobs:
        raise KeyError(f"Unknown prepared trajectory: {trajectory_id}")

    job = jobs[trajectory_id]

    if job.get("scene_id") not in NEW_SCENE_IDS:
        raise ValueError("Reference pilot is restricted to the six newly prepared scenes")

    frame = int(frame_id)
    expected_frame = int(frame)

    if expected_frame not in map(int, documents["generation_jobs"]["defaults"]["frames"]):
        raise ValueError(f"Frame {frame} is not part of the declared trajectory")

    root = _experiment_root(config) / "runner" / "reference_pilot" / trajectory_id / f"frame{frame:04d}"
    state_path = root / "unit_state.json"
    state = _read_unit_state(state_path) if state_path.is_file() else None

    if state and state.get("status") == "VALIDATED":
        report_path = Path(state["validation_path"])

        if report_path.is_file() and sha256_file(report_path) == state.get("validation_sha256"):
            report = json.loads(report_path.read_text(encoding="utf-8"))

            artifacts_valid = all(
                Path(path).is_file() and sha256_file(Path(path)) == digest
                for path, digest in report.get("artifact_sha256", {}).items()
            )
            if artifacts_valid:
                return {
                    "status": "REUSED_VALIDATED_REFERENCE_PILOT",
                    "validation": str(report_path),
                }

        raise ValueError("Prior validated reference-pilot output is missing or hash-invalid")

    if state and state.get("status") == "RUNNING":
        raise RuntimeError("Reference pilot is marked RUNNING; inspect Mogwai before recovery")

    if state and state.get("status") == "FAILED":
        raise RuntimeError("Failed reference-pilot attempt is preserved; inspect diagnostics before retry")

    smoke_root = _experiment_root(config) / "runner" / "runtime_smoke" / trajectory_id
    candidates = sorted(smoke_root.glob("attempt_*/scene_smoke_summary.json"), key=lambda p: p.parent.name)
    smoke = None
    smoke_path = None

    for candidate in reversed(candidates):
        try:
            value = json.loads(candidate.read_text(encoding="utf-8"))

            if (
                value.get("status") == "SMOKE_COMPLETE_NOT_EXPERIMENTAL_DATA"
                and value.get("target_capture_file_frame") == frame
                and value.get("scene_sha256") == sha256_file(_rooted(job["scene_path"]))
                and value.get("source_sha256", {}).get("runner_configuration")
                == sha256_file(config_path_on_disk)
            ):
                smoke, smoke_path = value, candidate
                break
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue

    if smoke is None or smoke_path is None:
        raise ValueError("No hash-valid, current-source 1-SPP smoke capture exists for the requested frame")

    capture_validation_path = Path(smoke["capture_validation"])

    if sha256_file(capture_validation_path) != smoke.get("capture_validation_sha256"):
        raise ValueError("Smoke capture validation hash mismatch")

    source_capture_config_path = capture_validation_path.parent / "capture_config.json"
    source_capture_config = json.loads(source_capture_config_path.read_text(encoding="utf-8"))

    if (
        source_capture_config.get("camera_motion") != job.get("input_motion")
        or source_capture_config.get("lighting_change") != job.get("lighting")
        or [source_capture_config.get("width"), source_capture_config.get("height")]
        != [960, 540]
    ):
        raise ValueError("Smoke capture state does not match the declared scene/trajectory configuration")

    artifact_root = root / "attempt_001"
    artifact_root.mkdir(parents=True, exist_ok=False)
    capture_root = artifact_root / "capture"
    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "RUNNING",
        "unit_key": f"reference_pilot__{trajectory_id}__frame{frame:04d}",
        "experiment_id": str(config["experiments"]["input_and_reference"]),
        "experiment_kind": "reference_pilot", "trajectory_id": trajectory_id,
        "scene_id": job["scene_id"], "frame_id": frame, "started_utc": utc_now(),
    })

    try:
        from ..diagnostics.targeted import capture_accumulated_reference_poses
        animation_asset = None
        animation = job.get("animation") or {}

        if animation.get("enabled"):
            animation_source = _rooted(animation["source_animation_usda"]).resolve(strict=True)
            animation_asset = artifact_root / f"reference_pose_frame{frame:04d}.usda"
            prepare(
                animation_source,
                animation_asset,
                [capture_file_to_animation_time_code(frame)],
                warmup_frames=2,
                spp_passes_per_batch=16,
            )
            source_capture_config["reference_animation_usda"] = str(animation_asset.resolve())

        scene_path = _rooted(job["scene_path"]).resolve(strict=True)
        result = capture_accumulated_reference_poses(
            unit_id=f"scene12_pilot_{trajectory_id}_f{frame:04d}",
            scene_path=scene_path,
            source_capture_config=source_capture_config,
            poses=[{"frame": frame, "schedule_frame": capture_file_to_callback_frame(frame)}],
            frames_per_batch=16,
            output_dir=capture_root,
            experiment_id=str(config["experiments"]["input_and_reference"]),
            validation_filename="capture_validation.json",
        )
        capture_doc = json.loads(Path(result["capture_validation"]).read_text(encoding="utf-8"))
        ref = capture_doc["captures"][str(frame)]
        a_seed = list(map(int, ref["batch_a"]["pathtracer_framecount_seeds"]))
        b_seed = list(map(int, ref["batch_b"]["pathtracer_framecount_seeds"]))

        if (
            capture_doc.get("status") != "COMPLETE"
            or capture_doc.get("log_spp_clamp_warning")
            or capture_doc.get("accumulation_pass") != "Falcor AccumulatePass, SingleCompensated, fixed pose per batch"
            or len(a_seed) != 16
            or len(b_seed) != 16
            or set(a_seed) & set(b_seed)
            or int(ref["batch_a"]["samples_per_pixel"]) != 256
            or int(ref["batch_b"]["samples_per_pixel"]) != 256
            or bool(capture_doc.get("animated_scene_pose_freeze"))
            != bool(animation.get("enabled"))
            or (
                animation_asset is not None
                and capture_doc.get("scene_animation_usda_sha256")
                != sha256_file(animation_asset)
            )
        ):
            raise ValueError("Reference pilot did not validate two unclamped 256-SPP accumulations")

        width, height = 960, 540
        a_path, b_path = Path(ref["batch_a"]["path"]), Path(ref["batch_b"]["path"])
        a = read_exr_rgb(a_path, width, height).astype(np.float32, copy=False)
        b = read_exr_rgb(b_path, width, height).astype(np.float32, copy=False)

        if np.array_equal(a, b):
            raise ValueError("A and B accumulated reference realizations are exactly identical")

        cpu_mean = ((a.astype(np.float64) + b.astype(np.float64)) * 0.5).astype(np.float32)
        mean_path = artifact_root / "reference_combined_512spp.pfm"
        write_pfm_atomic(mean_path, cpu_mean)
        roundtrip = read_pfm(mean_path)

        if not np.array_equal(roundtrip, cpu_mean):
            raise ValueError("Persisted 512-SPP CPU arithmetic mean differs from source A/B arrays")

        # Compare reference guide AOVs with the exact 1-SPP source frame used by
        # the smoke. Radiance is noisy and is intentionally not compared.
        smoke_capture = json.loads(capture_validation_path.read_text(encoding="utf-8"))
        source_rows = {(str(row["node"]), str(row["output"])): Path(row["path"])
                       for row in smoke_capture.get("files", []) if int(row["frame"]) == frame}

        for role, source_key, guide_key in (
                ("albedo", ("GBufferRT", "diffuseOpacity"), "albedo"),
                ("normal", ("GBufferRT", "guideNormalW"), "normal")
        ):
            source_image = read_exr_raw(source_rows[source_key], width, height)

            for batch in ("batch_a", "batch_b"):
                guide_image = read_exr_raw(Path(ref["guides"][guide_key][batch]["path"]), width, height)

                if source_image.shape != guide_image.shape or not np.array_equal(source_image, guide_image):
                    raise ValueError(f"Reference pilot {role} AOV does not match the 1-SPP camera/geometry state")

        if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(cpu_mean).all():
            raise ValueError("Reference pilot contains non-finite HDR values")

        split_difference = a.astype(np.float64) - b.astype(np.float64)
        split_rmse = float(np.sqrt(np.mean(split_difference ** 2)))
        source = {
            "runner": sha256_file(_rooted("src/research_pipeline/experiments/scene_expansion_12/runner.py")),
            "capture_script": sha256_file(_rooted("src/research_pipeline/data/falcor_capture.py")),
            "targeted_capture_helper": sha256_file(_rooted("src/research_pipeline/experiments/diagnostics/targeted.py")),
            "scene": sha256_file(scene_path), "configuration": sha256_file(config_path_on_disk),
            "smoke_summary": sha256_file(smoke_path), "smoke_capture_validation": sha256_file(capture_validation_path)
        }

        if animation_asset is not None:
            source["reference_pose_animation_asset"] = sha256_file(animation_asset)

        artifact_paths = (
            a_path,
            b_path,
            mean_path,
            capture_validation_path,
            source_capture_config_path,
            smoke_path,
            Path(result["capture_validation"]),
        )
        artifact_hashes = {
            str(path.resolve()): sha256_file(path)
            for path in artifact_paths
        }

        if animation_asset is not None:
            artifact_hashes[str(animation_asset.resolve())] = sha256_file(animation_asset)
            animation_manifest = animation_asset.with_suffix(animation_asset.suffix + ".manifest.json")
            artifact_hashes[str(animation_manifest.resolve())] = sha256_file(animation_manifest)

        summary_path = artifact_root / "reference_pilot_validation.json"
        summary = {
            "schema": "scene_expansion_12_reference_pilot_v1",
            "status": "VALIDATED_REFERENCE_PILOT_NOT_COHORT_DATA",
            "experiment_id": config["experiments"]["input_and_reference"],
            "scene_id": job["scene_id"], "trajectory_id": trajectory_id,
            "frame_id": frame, "callback_frame": capture_file_to_callback_frame(frame),
            "resolution": [width, height], "input_spp": 1,
            "reference_realizations_spp": {"A": 256, "B": 256},
            "combined_nominal_spp": 512, "pass_spp": 16,
            "passes_per_realization": 16, "accumulation_pass": capture_doc["accumulation_pass"],
            "sample_framecount_seeds": {"A": a_seed, "B": b_seed},
            "seed_ranges_disjoint": not bool(set(a_seed) & set(b_seed)),
            "batch_difference_rmse": split_rmse,
            "cpu_mean_roundtrip_max_abs": float(np.max(np.abs(roundtrip - cpu_mean))),
            "aov_alignment": {"albedo_exact": True, "normal_exact": True},
            "source_sha256": source, "artifact_sha256": artifact_hashes,
            "capture_elapsed_seconds": capture_doc.get("elapsed_seconds"),
            "gpu_before": json.loads((capture_root / "started.json").read_text(encoding="utf-8")).get("gpu_before"),
            "gpu_after": json.loads((capture_root / "finished.json").read_text(encoding="utf-8")).get("gpu_after"),
            "created_utc": utc_now(),
        }
        atomic_write_json(summary_path, summary)
        state = {
            "schema": UNIT_SCHEMA, "status": "VALIDATED",
            "unit_key": f"reference_pilot__{trajectory_id}__frame{frame:04d}",
            "experiment_id": str(config["experiments"]["input_and_reference"]),
            "experiment_kind": "reference_pilot", "trajectory_id": trajectory_id,
            "scene_id": job["scene_id"], "frame_id": frame,
            "validation_path": str(summary_path.resolve()),
            "validation_sha256": sha256_file(summary_path), "validated_utc": utc_now()
        }
        _write_unit_state(state_path, state)
        return {
            "status": "VALIDATED_REFERENCE_PILOT_NOT_COHORT_DATA",
            "validation": str(summary_path.resolve()), "split_rmse": split_rmse,
            "elapsed_seconds": capture_doc.get("elapsed_seconds")
        }
    except Exception as exc:
        _write_unit_state(state_path, {
            "schema": UNIT_SCHEMA, "status": "FAILED",
            "unit_key": f"reference_pilot__{trajectory_id}__frame{frame:04d}",
            "experiment_id": str(config["experiments"]["input_and_reference"]),
            "experiment_kind": "reference_pilot", "trajectory_id": trajectory_id,
            "scene_id": job["scene_id"], "frame_id": frame,
            "error_type": type(exc).__name__, "error": str(exc), "failed_utc": utc_now(),
        })
        raise
