import argparse
import json
from pathlib import Path

from .runner import _rooted, _sha, load_configuration
from ...data.scene_expansion_protocol import capture_file_to_callback_frame

from .runner import _load_documents
from ...data.animation import prepare
from ...data.generation import capture_one_seed, read_exr_raw
from ..six_scene.confirmatory import _runtime_paths
from ...core.io import atomic_write_json


def run_probe(
    config_path: Path,
    trajectory_id: str = "moving_gallery_cut",
    capture_file_frame: int = 33,
    candidate_animation_frame: int = 33,
) -> dict:
    config, _ = load_configuration(config_path)
    documents = _load_documents(config)
    jobs = {str(row["trajectory_id"]): row for row in documents["generation_jobs"]["jobs"]}
    job = jobs[trajectory_id]
    animation = job.get("animation") or {}

    if not animation.get("enabled"):
        raise ValueError("This diagnostic is restricted to a prepared animated scene")

    dataset_dir = _rooted(config["output_root"]) / "datasets" / trajectory_id
    input_validation_path = dataset_dir / "source_input" / f"seed_{int(job['input_seed'])}" / "capture_validation.json"
    input_validation = json.loads(input_validation_path.read_text(encoding="utf-8"))
    source_rows = {(int(row["frame"]), row["node"], row["output"]): Path(row["path"])
                   for row in input_validation["files"]}
    scene_path = _rooted(job["scene_path"]).resolve(strict=True)
    source_animation = _rooted(animation["source_animation_usda"]).resolve(strict=True)

    runtime_bin, mogwai, native_script = _runtime_paths()
    root = _rooted(config["output_root"]) / "runner" / "animation_alignment_probe" / trajectory_id
    root = root / f"output{capture_file_frame:04d}_candidate{candidate_animation_frame:04d}"
    if root.exists():
        raise FileExistsError(f"Diagnostic output already exists; preserve and inspect it first: {root}")

    root.mkdir(parents=True)
    animation_asset = root / "reference_pose.usda"
    animation_manifest = prepare(
        source_animation,
        animation_asset,
        [int(candidate_animation_frame)],
        warmup_frames=2,
        spp_passes_per_batch=16,
    )
    source_capture = {
        "camera_motion": dict(job["input_motion"]),
        "lighting_change": dict(job["lighting"]),
        "clock": dict(animation["clock"]),
        "scene_animation_enabled": True,
        "scene_animation_usda": str(animation_asset.resolve()),
        "reference_animation_usda": None,
    }
    capture_job = {
        "dataset_id": f"pose_probe_{trajectory_id}_f{capture_file_frame}",
        "run_id": f"scene12_pose_probe_{trajectory_id}_f{capture_file_frame}_anim{candidate_animation_frame}",
        "output_dir": str(root.resolve()), "samples_per_pixel_per_seed": 1,
        "mogwai_executable": str(mogwai.resolve()), "native_timeout_seconds": 1200,
        "frame_spp_schedule": {}, "allow_noncontiguous_frames": False,
        "record_scene_expansion_frame_trace": True,
    }
    result = capture_one_seed(
        capture_job, int(job["input_seed"]), True, source_capture,
        scene_path, runtime_bin, native_script,
        [int(capture_file_frame) - 1, int(capture_file_frame)], 960, 540,
        capture_role="denoiser_input", capture_group="capture", optix_capture=False
    )

    probe_validation = json.loads(Path(result["capture_validation"]).read_text(encoding="utf-8"))
    mapping = {(int(row["frame"]), row["node"], row["output"]): Path(row["path"]) for row in probe_validation["files"]}
    checks = {}

    for role, output in (("albedo", "diffuseOpacity"), ("normal", "guideNormalW")):
        source = read_exr_raw(source_rows[(int(capture_file_frame), "GBufferRT", output)], 960, 540)
        candidate = read_exr_raw(mapping[(int(capture_file_frame), "GBufferRT", output)], 960, 540)
        checks[role] = {
            "exact": bool(
                (source.shape == candidate.shape).all()
                if hasattr(source.shape == candidate.shape, "all")
                else source.shape == candidate.shape
            ) and bool((source == candidate).all()),
            "different_pixels": int(((source != candidate).any(axis=2)).sum()),
            "max_abs": float(abs(source.astype("float64") - candidate.astype("float64")).max())
        }

    report = {
        "schema": "scene_expansion_12_animation_alignment_probe_v1",
        "status": "ALIGNED" if all(row["exact"] for row in checks.values()) else "POSE_MISMATCH",
        "trajectory_id": trajectory_id, "scene_id": job["scene_id"],
        "capture_file_frame": int(capture_file_frame),
        "callback_frame": capture_file_to_callback_frame(capture_file_frame),
        "candidate_animation_frame": int(candidate_animation_frame),
        "candidate_animation_values": animation_manifest["moving_prims"],
        "camera_motion": job["input_motion"], "aov_checks": checks,
        "input_capture_validation_sha256": _sha(input_validation_path),
        "probe_capture_validation": result["capture_validation"],
        "probe_capture_validation_sha256": _sha(Path(result["capture_validation"])),
        "animation_asset_sha256": _sha(animation_asset),
        "animation_manifest_sha256": _sha(Path(animation_manifest["manifest_path"])),
        "probe_run_directory": str(Path(result["run_dir"]).resolve()),
        "runtime_returncode": probe_validation["returncode"],
    }
    report_path = root / "pose_alignment_probe.json"

    atomic_write_json(report_path, report)
    return {**report, "report_path": str(report_path.resolve())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trajectory-id", default="moving_gallery_cut")
    parser.add_argument("--frame-id", type=int, default=33)
    parser.add_argument("--candidate-animation-frame", type=int, required=True)
    parser.add_argument("--authorize-stage-two", action="store_true")

    args = parser.parse_args(argv)
    if not args.authorize_stage_two:
        raise PermissionError("Explicit stage-two authorization is required for the native pose probe")

    print(
        json.dumps(
            run_probe(args.config, args.trajectory_id, args.frame_id, args.candidate_animation_frame),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
