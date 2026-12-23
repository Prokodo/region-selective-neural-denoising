import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast


os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..core.io import atomic_write_json, sha256_file, stable_json_digest, utc_now
from ..denoising.native_runtime import nvidia_snapshot
from .catalog import resolve_path
from .scene_expansion_protocol import assert_capture_callback_mapping


MAX_DIRECT_REFERENCE_SPP = 16
GENERATION_MODULE = "src.research_pipeline.data.generation"


def generation_implementation(native_script: Path) -> dict:
    worker_path = Path(__file__).resolve()
    capture_path = Path(native_script).resolve(strict=True)
    def relative_or_absolute(path: Path) -> str:
        try:
            return path.relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)

    return {
        "worker_module": GENERATION_MODULE,
        "worker_path": relative_or_absolute(worker_path),
        "worker_sha256": sha256_file(worker_path),
        "native_capture_script_path": relative_or_absolute(capture_path),
        "native_capture_script_sha256": sha256_file(capture_path),
    }


def validate_reference_spp(samples_per_pixel_per_seed: int) -> None:
    samples = int(samples_per_pixel_per_seed)
    if samples > MAX_DIRECT_REFERENCE_SPP:
        raise ValueError(
            "The active Falcor capture path supports at most 16 spp per captured frame. "
            f"This job requests {samples} spp per reference batch and has no verified "
            "accumulated-reference protocol; no capture was started."
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate independent high-SPP Falcor references for the research pipeline.",
    )
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()

    job = json.loads(args.job.read_text(encoding="utf-8"))
    result = generate(job)

    if job.get("result_path"):
        atomic_write_json(Path(job["result_path"]), result)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def generate(job: dict) -> dict:
    """Build a provenance-locked dataset from noisy inputs and independent references.

    The noisy capture uses a seed distinct from the two reference seeds. Before a
    completion manifest is written, guide AOVs are checked against the source input
    and both reference runs are recorded with their hashes and split disagreement.
    Existing output is reused only when its saved generation identity validates.
    """
    validate_reference_spp(job["samples_per_pixel_per_seed"])
    output_dir = Path(job["output_dir"]).resolve()
    runtime_bin = Path(job["runtime_bin"]).resolve(strict=True)
    native_script = Path(job["native_capture_script"]).resolve(strict=True)
    mogwai = Path(job["mogwai_executable"]).resolve(strict=True)
    implementation = generation_implementation(native_script)
    declared_implementation = job.get("generation_implementation")

    if declared_implementation is not None and declared_implementation != implementation:
        raise ValueError("Generation job implementation hashes do not match the files being executed")

    job["generation_implementation"] = implementation
    frames = [int(x) for x in job["frames"]]
    width, height = map(int, job["resolution"])
    allow_noncontiguous = bool(job.get("allow_noncontiguous_frames", False))

    if not frames or frames != sorted(set(frames)):
        raise ValueError("Reference capture frames must be nonempty, unique, and ordered")

    if not allow_noncontiguous and frames != list(range(frames[0], frames[-1] + 1)):
        raise ValueError("Reference capture frames must be contiguous unless explicitly enabled")

    if len(job["reference_seeds"]) != 2 or len(set(map(int, job["reference_seeds"]))) != 2:
        raise ValueError("Two distinct reference seeds are required to estimate Monte Carlo split variability")

    source_record = None
    input_capture_fingerprint = None
    generated_input_source = not bool(job.get("source_capture_dir"))
    if not generated_input_source:
        source_capture_dir = Path(job["source_capture_dir"]).resolve(strict=True)
        source_config_path = source_capture_dir / "capture_config.json"
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
        scene_value = source_config.get("scene_path") or source_config["scene"]

        scene_path = resolve_path(ROOT, str(scene_value)).resolve(strict=True)
    else:
        capture_spec = job.get("input_capture")
        if not isinstance(capture_spec, dict):
            raise ValueError("Either source_capture_dir or input_capture settings are required")

        scene_value = capture_spec.get("scene_path") or capture_spec.get("scene")
        if not scene_value:
            raise ValueError("input_capture must specify scene_path")

        scene_path = resolve_path(ROOT, str(scene_value)).resolve(strict=True)

        input_seed = int(capture_spec.get("fixed_seed", 419))
        input_spp = int(capture_spec.get("samples_per_pixel", 1))
        if input_spp != 1 or input_seed in set(map(int, job["reference_seeds"])):
            raise ValueError("Input capture must use 1 spp and a seed distinct from both reference seeds")

        input_capture_fingerprint = stable_json_digest({
            "dataset_id": job["dataset_id"],
            "sequence_id": job.get("sequence_id"),
            "scene_sha256": sha256_file(scene_path),
            "input_capture": capture_spec,
            "frames": frames,
            "resolution": [width, height],
            "reference_spp_per_seed": int(job["samples_per_pixel_per_seed"]),
            "reference_seeds": list(map(int, job["reference_seeds"])),
            "allow_noncontiguous_frames": allow_noncontiguous,
            "native_executable_sha256": sha256_file(mogwai),
            "native_script_sha256": sha256_file(native_script),
            "generation_implementation": implementation,
        })

        if output_dir.exists():
            existing = validate_existing_dataset(output_dir)
            started_path = output_dir / "generation_started.json"
            if existing and started_path.is_file():
                started_data = json.loads(started_path.read_text(encoding="utf-8"))
                if started_data.get("input_capture_fingerprint") == input_capture_fingerprint:
                    return existing

                raise ValueError(f"Generated dataset exists but its input capture configuration differs: {output_dir}")

            if any(output_dir.iterdir()):
                raise FileExistsError(f"Incomplete generated dataset exists; refusing to overwrite: {output_dir}")
        else:
            output_dir.mkdir(parents=True, exist_ok=False)

        source_capture_job = {**job, "output_dir": str(output_dir), "samples_per_pixel_per_seed": input_spp}

        source_capture_spec = {
            "fixed_seed": input_seed,
            "camera_motion": capture_spec.get("camera_motion", {"sequence": "static"}),
            "lighting_change": capture_spec.get("lighting_change", {"sequence": "static"}),
            "clock": capture_spec.get("clock", {}),
            "scene_animation_enabled": bool(capture_spec.get("scene_animation_enabled", False)),
            "scene_animation_usda": capture_spec.get("scene_animation_usda"),
            "reference_animation_usda": capture_spec.get("reference_animation_usda"),
        }

        source_record = capture_one_seed(
            source_capture_job,
            input_seed,
            True,
            source_capture_spec,
            scene_path,
            runtime_bin,
            native_script,
            frames,
            width,
            height,
            capture_role="denoiser_input",
            capture_group="source_input",
        )

        source_capture_dir = Path(source_record["run_dir"])
        source_config_path = source_capture_dir / "capture_config.json"
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))

    source_images = Path(source_config["output_dir"]).resolve(strict=True)

    if [width, height] != [int(source_config["width"]), int(source_config["height"])]:
        raise ValueError("Reference resolution must match the original noisy capture")

    source_seed = int(source_config["fixed_seed"])
    if source_seed in set(map(int, job["reference_seeds"])):
        raise ValueError("Reference seeds must differ from the noisy input seed")

    for frame in frames:
        for node, output in (("PathTracer", "color"), ("GBufferRT", "diffuseOpacity"), ("GBufferRT", "guideNormalW"), ("GBufferRT", "mvec")):
            path = expected_exr(source_images, source_config["capture_prefix"], node, output, frame)

            if not path.is_file():
                raise FileNotFoundError(f"No matching noisy input/AOV capture for frame {frame}: {path}")

    source_input_paths = {
        str(expected_exr(source_images, source_config['capture_prefix'], node, output, frame).resolve()): expected_exr(
            source_images,
            source_config["capture_prefix"],
            node,
            output,
            frame,
        )

        for frame in frames for node, output in (
            ("PathTracer", "color"),
            ("GBufferRT", "diffuseOpacity"),
            ("GBufferRT", "guideNormalW"),
            ("GBufferRT", "mvec"),
        )
    }

    generation_spec = {
        key: job[key]
        for key in (
            "dataset_id", "frames", "resolution", "samples_per_pixel_per_seed", "reference_seeds",
            "source_capture_dir", "source_capture_config_sha256", "allow_noncontiguous_frames",
        )
        if key in job
    }

    if "frame_spp_schedule" in job:
        generation_spec["frame_spp_schedule"] = {str(int(k)): int(v) for k, v in job["frame_spp_schedule"].items()}

    generation_spec["scene_sha256"] = sha256_file(scene_path)
    generation_spec["source_capture_script_sha256"] = source_config.get("capture_script_sha256")
    generation_spec["native_executable_sha256"] = sha256_file(mogwai)
    generation_spec["native_reference_script_sha256"] = sha256_file(native_script)
    generation_spec["generation_implementation"] = implementation

    if "dataset_catalog" in job:
        generation_spec["dataset_catalog"] = job["dataset_catalog"]

    if input_capture_fingerprint:
        generation_spec["input_capture_fingerprint"] = input_capture_fingerprint

    generation_spec["source_input_files_sha256"] = {path: sha256_file(file) for path, file in source_input_paths.items()}
    generation_fingerprint = stable_json_digest(generation_spec)
    run_id = f"{job['dataset_id']}_{generation_fingerprint[:12]}"

    if output_dir.exists():
        existing = validate_existing_dataset(output_dir, generation_fingerprint)
        if existing:
            return existing

        if not generated_input_source and any(output_dir.iterdir()):
            raise FileExistsError(f"Incomplete output directory exists; refusing to overwrite: {output_dir}")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)

    started = {
        "schema": "independent_reference_generation_started_v2",
        "run_id": run_id,
        "started_utc": utc_now(),
        "generation_spec": generation_spec,
        "generation_fingerprint": generation_fingerprint,
        "input_capture_fingerprint": input_capture_fingerprint,
        "generation_implementation": implementation,
        "dataset_catalog": job.get("dataset_catalog"),
        "source_capture_config": str(source_config_path),
        "source_capture_config_sha256": sha256_file(source_config_path),
        "source_scene_sha256": sha256_file(scene_path),
        "source_capture_prefix": source_config["capture_prefix"],
        "source_input_seed": source_seed,
        "source_files_sha256": generation_spec["source_input_files_sha256"],
    }

    atomic_write_json(output_dir / "generation_started.json", started)

    reference_runs = []

    for index, seed in enumerate(map(int, job["reference_seeds"])):
        if index == 0:
            reference_runs.append(
                capture_one_seed(
                    job,
                    seed,
                    True,
                    source_config,
                    scene_path,
                    runtime_bin,
                    native_script,
                    frames,
                    width,
                    height,
                )
            )
        else:
            reference_runs.append(
                capture_one_seed(
                    job,
                    seed,
                    False,
                    source_config,
                    scene_path,
                    runtime_bin,
                    native_script,
                    frames,
                    width,
                    height,
                )
            )

    source_prefix = source_config["capture_prefix"]
    first_run = reference_runs[0]
    second_run = reference_runs[1]

    alignment_rows = []
    output_artifacts: dict[str, str] = {
        path: sha256_file(file) for path, file in source_input_paths.items()
    }

    if source_record:
        source_run_dir = Path(source_record["run_dir"])
        for filename in ("capture_config.json", "started.json", "finished.json", "capture_validation.json"):
            artifact = source_run_dir / filename
            if artifact.is_file():
                output_artifacts[str(artifact.resolve())] = sha256_file(artifact)

    for ref_run in reference_runs:
        for record in ref_run["files"]:
            output_artifacts[record["path"]] = record["sha256"]

        for filename in ("capture_config.json", "started.json", "finished.json", "capture_validation.json"):
            artifact = Path(ref_run["run_dir"]) / filename

            if artifact.is_file():
                output_artifacts[str(artifact.resolve())] = sha256_file(artifact)

    frame_manifest = {}
    split_rmse_values = []
    input_dir = output_dir / "inputs"
    input_dir.mkdir(parents=True, exist_ok=False)
    for frame in frames:
        source_paths = {
            "color": expected_exr(source_images, source_prefix, "PathTracer", "color", frame),
            "albedo": expected_exr(source_images, source_prefix, "GBufferRT", "diffuseOpacity", frame),
            "normal": expected_exr(source_images, source_prefix, "GBufferRT", "guideNormalW", frame),
            "motion": expected_exr(source_images, source_prefix, "GBufferRT", "mvec", frame),
        }

        generated_guides = {
            "albedo": expected_exr(
                Path(first_run["images_dir"]),
                first_run["prefix"],
                "GBufferRT",
                "diffuseOpacity",
                frame,
            ),
            "normal": expected_exr(Path(first_run["images_dir"]), first_run["prefix"], "GBufferRT", "guideNormalW", frame),
            "motion": expected_exr(Path(first_run["images_dir"]), first_run["prefix"], "GBufferRT", "mvec", frame),
        }

        for name, source_path in generated_guides.items():
            low = read_exr_raw(source_paths[name], width, height)
            high = read_exr_raw(source_path, width, height)

            exact = bool(np.array_equal(low, high))
            max_abs = float(np.max(np.abs(low.astype(np.float64) - high.astype(np.float64))))

            if not exact:
                raise ValueError(
                    "Reference capture AOV is not pixel-identical to noisy input "
                    f"{name} at frame {frame}; max_abs={max_abs}",
                )

            alignment_rows.append({
                "frame": frame,
                "aov": name,
                "exact_pixel_match": exact,
                "source_sha256": sha256_file(source_paths[name]),
                "reference_capture_sha256": sha256_file(source_path),
                "max_abs": max_abs,
            })

        src_values = {
            name: read_exr_rgb(source_paths[name], width, height)
            for name in ("color", "albedo", "normal")
        }

        for name, array in src_values.items():
            if name == "color" and float(array.min()) < 0.0:
                raise ValueError(f"Noisy HDR PathTracer color has negative samples at frame {frame}")

            if name == "albedo" and (float(array.min()) < -1e-6 or float(array.max()) > 1.0001):
                raise ValueError(f"Albedo is outside [0,1] at frame {frame}")

            if name == "normal" and (float(array.min()) < -1.0001 or float(array.max()) > 1.0001):
                raise ValueError(f"World-space normal is outside [-1,1] at frame {frame}")

            target = input_dir / f"frame{frame:04d}_{name}.pfm"
            write_pfm_atomic(target, array.astype(np.float32, copy=False))
            output_artifacts[str(target.resolve())] = sha256_file(target)

        ref_a_path = expected_exr(Path(first_run["images_dir"]), first_run["prefix"], "PathTracer", "color", frame)
        ref_b_path = expected_exr(Path(second_run["images_dir"]), second_run["prefix"], "PathTracer", "color", frame)

        ref_a = read_exr_rgb(ref_a_path, width, height)
        ref_b = read_exr_rgb(ref_b_path, width, height)
        if np.array_equal(ref_a, ref_b):
            raise ValueError(f"Distinct fixed seeds produced identical radiance arrays at frame {frame}")

        difference = ref_a.astype(np.float64) - ref_b.astype(np.float64)
        split_rmse = float(np.sqrt(np.mean(difference * difference)))
        split_rmse_values.append(split_rmse)

        reference = ((ref_a.astype(np.float64) + ref_b.astype(np.float64)) * 0.5).astype(np.float32)
        reference_path = input_dir / f"frame{frame:04d}_reference.pfm"
        write_pfm_atomic(reference_path, reference)
        output_artifacts[str(reference_path.resolve())] = sha256_file(reference_path)
        output_artifacts[str(ref_a_path.resolve())] = sha256_file(ref_a_path)
        output_artifacts[str(ref_b_path.resolve())] = sha256_file(ref_b_path)

        output_paths = {}

        for role, pattern_name in (("color", "color"), ("albedo", "albedo"), ("normal", "normal"), ("reference", "reference")):
            path = input_dir / f"frame{frame:04d}_{pattern_name}.pfm"
            output_paths[role] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "resolution": [width, height],
                "channels": 3,
                "dtype": "float32",
                "finite": True,
            }

        frame_manifest[str(frame)] = {
            "source_files_sha256": {role: sha256_file(path) for role, path in source_paths.items()},
            "source_file_paths": {role: str(path.resolve()) for role, path in source_paths.items()},
            "outputs": output_paths,
            "motion_vector": {
                "path": str(source_paths["motion"].resolve()),
                "sha256": sha256_file(source_paths["motion"]),
                "resolution": [width, height],
                "channels": int(read_exr_raw(source_paths["motion"], width, height).shape[2]),
                "finite": True,
            },
            "reference": {
                "kind": "independent_pathtracer_monte_carlo_mean",
                "samples_per_pixel": int(job["samples_per_pixel_per_seed"]) * 2,
                "seed_a": int(first_run["seed"]),
                "seed_b": int(second_run["seed"]),
                "independent_of_input_seed": True,
                "split_rmse": split_rmse,
            },
        }

    manifest = {
        "schema": "research_dataset_manifest_v2",
        "dataset_id": job["dataset_id"],
        "scene_id": job.get("scene_id", scene_path.stem),
        "sequence_id": job["sequence_id"],
        "split": job.get("split", "test"),
        "frames": frame_manifest,
        "resolution": [width, height],
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "independent_reference_available": True,
        "reference_provenance": {
            "renderer": "Falcor Mogwai PathTracer",
            "denoiser_in_reference_path": False,
            "generation_implementation": implementation,
            "dataset_catalog": job.get("dataset_catalog"),
            "low_spp_input_samples_per_pixel": int(source_config["samples_per_pixel"]),
            "high_spp_reference_samples_per_pixel": int(job["samples_per_pixel_per_seed"]) * 2,
            "reference_batches": [
                {
                    "samples_per_pixel": item["samples_per_pixel"],
                    "fixed_seed": item["seed"],
                    "run_id": item["run_id"],
                    "capture_validation": str(Path(item["capture_validation"]).resolve()),
                    "capture_validation_sha256": item["capture_validation_sha256"],
                }
                for item in reference_runs
            ],
            "input_fixed_seed": source_seed,
            "input_capture_config_sha256": sha256_file(source_config_path),
            "scene_sha256": sha256_file(scene_path),
            "motion_vectors_channels": [0, 1],
            "camera_motion": source_config.get("camera_motion", {"sequence": "static"}),
            "lighting_change": source_config.get("lighting_change", {"sequence": "static"}),
            "color_space": "linear RGB HDR float32; OpenCV BGR EXR converted to RGB PFM",
            "spatiotemporal_alignment": (
                "Exact pixel-array equality of diffuseOpacity, guideNormalW, and mvec for every frame "
                "against the source noisy capture."
            ),
            "aov_alignment_verified": all(row["exact_pixel_match"] for row in alignment_rows),
            "aov_alignment_records": alignment_rows,
            "reference_batch_disagreement_rmse_mean": float(np.mean(split_rmse_values)),
            "reference_batch_disagreement_rmse_p95": float(np.percentile(split_rmse_values, 95)),
        },
    }

    manifest_path = output_dir / "input_manifest.json"

    atomic_write_json(manifest_path, manifest)
    output_artifacts[str(manifest_path.resolve())] = sha256_file(manifest_path)
    complete = {
        "schema": "independent_reference_generation_complete_v1",
        "run_id": run_id,
        "finished_utc": utc_now(),
        "generation_fingerprint": generation_fingerprint,
        "generation_implementation": implementation,
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "reference_kind": manifest["reference_kind"],
        "independent_reference_available": True,
        "frames": frames,
        "reference_batch_count": 2,
        "aov_alignment_verified": manifest["reference_provenance"]["aov_alignment_verified"],
        "artifact_sha256": output_artifacts,
    }

    atomic_write_json(output_dir / "generation_complete.json", complete)
    return {
        "status": "COMPLETE",
        "run_id": run_id,
        "output_dir": str(output_dir.resolve()),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "reference_kind": manifest["reference_kind"],
        "independent_reference_available": True,
        "frames": frames,
        "reference_runs": reference_runs,
        "generation_implementation": implementation,
        "aov_alignment_verified": manifest["reference_provenance"]["aov_alignment_verified"],
        "reference_batch_disagreement_rmse_mean": manifest["reference_provenance"]["reference_batch_disagreement_rmse_mean"],
        "reference_batch_disagreement_rmse_p95": manifest["reference_provenance"]["reference_batch_disagreement_rmse_p95"],
    }


def capture_one_seed(
    job: dict,
    seed: int,
    capture_guides: bool,
    source_capture: dict,
    scene_path: Path,
    runtime_bin: Path,
    native_script: Path,
    frames: list[int],
    width: int,
    height: int,
    capture_role: str = "independent_reference",
    capture_group: str = "raw_reference",
    optix_capture: bool = False,
) -> dict:
    """Run one fixed-seed native capture and preserve its complete process record.

    ``capture_role`` distinguishes denoiser input from independent reference data;
    OptiX pilot output is accepted only for the input role. Each invocation gets a
    fresh run directory so its config, logs, validation, and image hashes stay paired.
    """
    if optix_capture and capture_role != "denoiser_input":
        raise ValueError(
            "OptiX pilot output must be captured alongside 1-SPP denoiser input, never as a reference",
        )

    seed_tag = f"seed_{seed}"
    run_dir = Path(job["output_dir"]) / capture_group / seed_tag
    images = run_dir / "images"
    run_id = f"{job['run_id']}_{seed_tag}"
    prefix = _capture_prefix(job, seed, capture_role, images, frames, capture_guides, optix_capture)
    config_path = run_dir / "capture_config.json"
    log_dir = run_dir / "logs"

    config_path.parent.mkdir(parents=True, exist_ok=False)
    images.mkdir(parents=True, exist_ok=False)
    log_dir.mkdir(parents=True, exist_ok=False)

    capture_cfg = {
        "run_id": run_id,
        "project_root": str(ROOT),
        "scene_path": str(scene_path),
        "scene": str(scene_path),
        "width": width,
        "height": height,
        "fixed_seed": int(seed),
        "samples_per_pixel": int(job["samples_per_pixel_per_seed"]),
        "capture_role": capture_role,
        "capture_frames": frames,
        "allow_noncontiguous_frames": bool(job.get("allow_noncontiguous_frames", False)),
        "frame_spp_schedule": {str(int(k)): int(v) for k, v in job.get("frame_spp_schedule", {}).items()},
        "capture_prefix": prefix,
        "output_dir": str(images.resolve()),
        "run_dir": str(run_dir.resolve()),
        "camera_motion": source_capture.get("camera_motion", {"sequence": "static"}),
        "lighting_change": source_capture.get("lighting_change", {"sequence": "static"}),
        "clock": source_capture.get("clock", {}),
        "scene_animation_enabled": bool(source_capture.get("scene_animation_enabled", False)),
        "scene_animation_usda": source_capture.get("scene_animation_usda"),
        "reference_animation_usda": source_capture.get("reference_animation_usda"),
        "capture_guides": capture_guides,
        "show_ui": False,
        "optix_capture": bool(optix_capture),
        "record_scene_expansion_frame_trace": bool(job.get("record_scene_expansion_frame_trace", False)),
        "drain_frames": 2,
    }

    falcor_config = {"schema": "falcor_denoising_capture_config_v2", **capture_cfg, "capture_guides": capture_guides}

    atomic_write_json(config_path, falcor_config)

    env = os.environ.copy()
    env["REGION_RESEARCH_FALCOR_CONFIG"] = str(config_path.resolve())
    animation_asset = source_capture.get("scene_animation_usda")
    if animation_asset:
        animation_asset_path = Path(cast(str, animation_asset))

        if not animation_asset_path.is_absolute():
            animation_asset_path = ROOT / animation_asset_path

        animation_asset_path = animation_asset_path.resolve(strict=True)
        env["REGION_RESEARCH_SCENE_ANIMATION_USDA"] = str(animation_asset_path)

    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["PATH"] = str(runtime_bin) + os.pathsep + env.get("PATH", "")
    stdout_path, stderr_path = log_dir / "mogwai.stdout.log", log_dir / "mogwai.stderr.log"
    falcor_log = log_dir / "mogwai.falcor.log"

    command = [
        str(job["mogwai_executable"]),
        "--device-type=d3d12",
        "--headless",
        "--verbosity=4",
        f"--logfile={falcor_log.resolve()}",
        f"--script={native_script.resolve()}",
        f"--width={width}",
        f"--height={height}",
    ]

    started = cast(dict[str, Any], {
        "schema": "falcor_reference_native_attempt_v1",
        "run_id": run_id,
        "command": command,
        "cwd": str(runtime_bin),
        "started_utc": utc_now(),
        "capture_config_sha256": sha256_file(config_path),
        "pid": None,
    })

    atomic_write_json(run_dir / "started.json", started)

    before = nvidia_snapshot()
    start_ns = time.perf_counter_ns()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            command,
            cwd=runtime_bin,
            env=env,
            stdout=stdout,
            stderr=stderr,
            creationflags=creationflags,
        )
        started["pid"] = process.pid

        atomic_write_json(run_dir / "started.json", started)
        timeout_seconds = int(job.get("native_timeout_seconds", 14400))

        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.terminate()

            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

            raise TimeoutError(f"Mogwai reference capture exceeded {timeout_seconds}s: {run_id}")

    elapsed_seconds = (time.perf_counter_ns() - start_ns) / 1e9
    after = nvidia_snapshot()
    finished = {
        "schema": "falcor_reference_native_finish_v1",
        "run_id": run_id,
        "pid": process.pid,
        "returncode": returncode,
        "elapsed_seconds": elapsed_seconds,
        "finished_utc": utc_now(),
        "gpu_before": before,
        "gpu_after": after,
    }

    atomic_write_json(run_dir / "finished.json", finished)
    if returncode != 0:
        raise RuntimeError(f"Mogwai exited {returncode} for {run_id}; see {stderr_path} and {falcor_log}")

    callback_trace = None
    if bool(capture_cfg.get("record_scene_expansion_frame_trace", False)):
        trace_path = run_dir / "scene_expansion_frame_trace.json"

        if not trace_path.is_file():
            raise RuntimeError(f"Falcor did not emit the declared callback-frame trace: {trace_path}")

        callback_trace = json.loads(trace_path.read_text(encoding="utf-8"))
        assert_capture_callback_mapping(callback_trace.get("records", []), frames)

    expected_outputs = [("PathTracer", "color")]

    if capture_guides:
        expected_outputs += [("GBufferRT", "diffuseOpacity"), ("GBufferRT", "guideNormalW"), ("GBufferRT", "mvec")]

    if optix_capture:
        expected_outputs.append(("OptixDenoiser", "output"))

    records = []

    for frame in frames:
        for node, output in expected_outputs:
            path = expected_exr(images, prefix, node, output, frame)

            if not path.is_file():
                raise FileNotFoundError(f"Mogwai exited without expected output: {path}")

            records.append({"frame": frame, "node": node, "output": output, **image_entry(path, width, height)})

    capture_record = {
        "schema": "falcor_denoising_capture_validation_v2",
        "capture_role": capture_role,
        "run_id": run_id,
        "returncode": returncode,
        "resolution": [width, height],
        "samples_per_pixel": int(cast(str | int, capture_cfg["samples_per_pixel"])),
        "frame_spp_schedule": capture_cfg["frame_spp_schedule"],
        "fixed_seed": int(seed),
        "frames": frames,
        "capture_guides": capture_guides,
        "elapsed_seconds": elapsed_seconds,
        "optix_capture": bool(optix_capture),
        "camera_motion": capture_cfg["camera_motion"],
        "lighting_change": capture_cfg["lighting_change"],
        "callback_frame_mapping": (
            {
                "status": "PASS",
                "file_frame_offset": 1,
                "trace_path": str((run_dir / "scene_expansion_frame_trace.json").resolve()),
                "trace_sha256": sha256_file(run_dir / "scene_expansion_frame_trace.json"),
                "records": callback_trace.get("records", []),
            }
            if callback_trace is not None
            else None
        ),
        "files": records,
        "source_scene_sha256": sha256_file(scene_path),
        "native_executable_sha256": sha256_file(Path(job["mogwai_executable"])),
        "native_script_sha256": sha256_file(native_script),
        "config_sha256": sha256_file(config_path),
    }

    atomic_write_json(run_dir / "capture_validation.json", capture_record)

    return {
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
        "images_dir": str(images.resolve()),
        "prefix": prefix,
        "seed": int(seed),
        "samples_per_pixel": int(cast(str | int, capture_cfg["samples_per_pixel"])),
        "capture_role": capture_role,
        "capture_guides": capture_guides,
        "optix_capture": bool(optix_capture),
        "elapsed_seconds": elapsed_seconds,
        "capture_validation": str((run_dir / "capture_validation.json").resolve()),
        "capture_validation_sha256": sha256_file(run_dir / "capture_validation.json"),
        "files": records,
        "environment_before": before,
        "environment_after": after,
    }


def validate_existing_dataset(
    output_dir: Path,
    expected_fingerprint: str | None = None,
) -> dict | None:
    manifest_path = output_dir / "input_manifest.json"
    complete_path = output_dir / "generation_complete.json"
    if not manifest_path.is_file() or not complete_path.is_file():
        return None

    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if expected_fingerprint and complete.get("generation_fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Existing generated dataset was built from a different capture configuration: {output_dir}",
        )

    if sha256_file(manifest_path) != complete.get("input_manifest_sha256"):
        raise ValueError(f"Existing generated dataset manifest hash mismatch: {manifest_path}")

    for file_path, expected in complete.get("artifact_sha256", {}).items():
        path = Path(file_path)

        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Existing generated dataset artifact failed its hash: {path}")

    return {
        "status": "REUSED",
        "output_dir": str(output_dir.resolve()),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "reference_kind": manifest.get("reference_kind"),
        "independent_reference_available": manifest.get("independent_reference_available"),
        "frames": sorted(map(int, manifest.get("frames", {}).keys())),
    }


def _capture_prefix(
    job: dict,
    seed: int,
    capture_role: str,
    images: Path,
    frames: list[int],
    capture_guides: bool,
    optix_capture: bool,
) -> str:
    """Build deterministic EXR names within Win32 path limits.

    Falcor writes each output as ``outputDir / (baseFilename + outputName + frame)``.
    Long experiment roots can exceed ``MAX_PATH``; use a stable short token when
    needed. Full run identity remains in capture_config.json and unit manifests.
    """
    is_input = capture_role == "denoiser_input"
    if is_input:
        prefix = f"input_{job['dataset_id']}_{seed}"
    else:
        run_id = f"{job['run_id']}_seed_{seed}"
        prefix = f"ref_{job['dataset_id']}_{seed}_{stable_json_digest({'run_id': run_id, 'frames': frames})[:10]}"

    output_names = [("PathTracer", "color")]
    if capture_guides:
        output_names.extend(("GBufferRT", output) for output in ("diffuseOpacity", "guideNormalW", "mvec"))

    if optix_capture:
        output_names.append(("OptixDenoiser", "output"))

    def longest_path(candidate: str) -> int:
        return max(
            (
                len(str(expected_exr(images, candidate, node, output, frame)))
                for frame in frames
                for node, output in output_names
            ),
            default=0,
        )

    # Keep a margin below MAX_PATH for native libraries that transiently append
    # a suffix or use an intermediate filename while exporting.
    if os.name == "nt" and longest_path(prefix) > 240:
        identity = stable_json_digest({"dataset_id": job["dataset_id"], "seed": seed, "capture_role": capture_role, "run_id": job["run_id"]})[:16]
        prefix = f"{'i' if is_input else 'r'}_{identity}"
        length = longest_path(prefix)

        if length > 240:
            raise ValueError(
                f"Capture EXR path remains too long ({length} characters) even with a compact basename; "
                "shorten the experiment output root before launching Mogwai."
            )

    return prefix


def expected_exr(images: Path, prefix: str, node: str, output: str, frame: int) -> Path:
    return images / f"{prefix}.{node}.{output}.{frame}.exr"


def image_entry(path: Path, width: int, height: int) -> dict:
    arr = read_exr_raw(path, width, height)
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "resolution": [width, height],
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite": True,
    }


def read_exr_rgb(path: Path, width: int, height: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None or image.dtype != np.float32 or image.shape != (height, width, 3):
        raise ValueError(
            f"Expected {width}x{height} float32 RGB EXR at {path}; "
            f"got {None if image is None else (image.shape, image.dtype)}",
        )

    if not np.isfinite(image).all():
        raise ValueError(f"Nonfinite values in EXR: {path}")

    return np.ascontiguousarray(image[..., ::-1])


def read_exr_raw(path: Path, width: int, height: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if (
        image is None
        or image.dtype != np.float32
        or image.shape[:2] != (height, width)
        or image.ndim != 3
    ):
        raise ValueError(
            f"Unexpected EXR layout at {path}: {None if image is None else (image.shape, image.dtype)}",
        )

    if not np.isfinite(image).all():
        raise ValueError(f"Nonfinite values in EXR: {path}")

    return np.asarray(image, dtype=np.float32)


def write_pfm_atomic(path: Path, image: np.ndarray) -> None:
    if (
        image.dtype != np.float32
        or image.ndim != 3
        or image.shape[2] != 3
        or not np.isfinite(image).all()
    ):
        raise ValueError(f"PFM requires finite HxWx3 float32 data: {image.shape}, {image.dtype}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    height, width = image.shape[:2]

    with tmp.open("wb") as stream:
        stream.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))
        stream.write(np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())
