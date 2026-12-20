import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data.catalog import load_yaml, resolve_path, validate_dataset
from .io import atomic_write_json, sha256_file
from .provenance import _fingerprint
from .runtime import DATASET_MANIFEST_PATH, ROOT

from ..data.generation import generation_implementation, validate_reference_spp


def _generation_worker_invocation(job_path: Path, worker_module: str) -> list[str]:
    return [sys.executable, "-B", "-m", worker_module, "--job", str(job_path)]


def generate_datasets(dataset_ids: list[str]) -> tuple[int, dict]:
    results = []
    failed = False
    manifest = load_yaml(DATASET_MANIFEST_PATH)

    for dataset_id in dataset_ids:
        if dataset_id not in manifest.get("datasets", {}):
            results.append({
                "dataset_id": dataset_id,
                "status": "BLOCKED",
                "detail": "Dataset ID is absent from datasets/manifest.yaml.",
            })
            failed = True
            continue

        dataset = manifest["datasets"][dataset_id]

        if not dataset.get("generation"):
            results.append({
                "dataset_id": dataset_id,
                "status": "SKIPPED",
                "detail": "No generation settings are registered.",
            })
            continue

        try:
            resolved, generation = _prepare_generated_dataset({"dataset_id": dataset_id}, dataset)
            frames = list(map(int, dataset["generation"]["frames"]))
            validation = validate_dataset(ROOT, resolved, frames)
            results.append({
                "dataset_id": dataset_id,
                "scene_id": validation["scene_id"],
                "sequence_id": validation["sequence_id"],
                "frames": len(frames),
                "reference_kind": validation["reference_kind"],
                "independent_reference_available": validation["independent_reference_available"],
                "aov_alignment_verified": (generation or {}).get("aov_alignment_verified"),
                "generation_implementation": (generation or {}).get("generation_implementation"),
                "status": (generation or {}).get("status", "VALIDATED"),
                "output_dir": (generation or {}).get("output_dir", str(resolve_path(ROOT, dataset["generation"]["output_dir"]))),
            })
        except Exception as exc:
            results.append({
                "dataset_id": dataset_id,
                "status": "FAILED",
                "detail": str(exc),
            })
            failed = True

    result = {
        "schema": "research_dataset_generation_summary_v1",
        "status": "FAILED" if failed else "COMPLETE",
        "datasets": results,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (2 if failed else 0), result


def _prepare_generated_dataset(
    config: dict[str, Any],
    dataset: dict[str, Any],
) -> tuple[dict, dict | None]:
    generation_value = dataset.get("generation")

    if not generation_value:
        return dataset, None

    if not isinstance(generation_value, dict):
        raise ValueError("Dataset generation settings must be a mapping")

    generation: dict[str, Any] = generation_value
    source_capture_value = generation.get("source_capture_dir")

    source_capture_dir = None

    if source_capture_value:
        if not isinstance(source_capture_value, (str, Path)):
            raise ValueError("source_capture_dir must be a path")

        source_capture_dir = resolve_path(ROOT, str(source_capture_value))

    if source_capture_dir is not None:
        source_config_path = source_capture_dir / "capture_config.json"
        if not source_config_path.is_file():
            raise FileNotFoundError(f"Reference generation source config missing: {source_config_path}")

    input_capture_value = generation.get("input_capture")
    if source_capture_dir is None and not input_capture_value:
        raise ValueError("Dataset generation requires source_capture_dir or input_capture settings")

    output_dir_value = generation.get("output_dir")
    if not isinstance(output_dir_value, (str, Path)):
        raise ValueError("Dataset generation requires an output_dir path")

    base_output = resolve_path(ROOT, str(output_dir_value))
    registered = _reuse_registered_generation(config["dataset_id"], dataset, generation, base_output)
    if registered:
        return registered

    validate_reference_spp(generation["samples_per_pixel_per_seed"])

    output_dir = base_output
    if output_dir.exists() and not ((output_dir / "input_manifest.json").is_file() and (output_dir / "generation_complete.json").is_file()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = base_output.with_name(f"{base_output.name}_attempt_{stamp}")

    native_script = ROOT / "src" / "research_pipeline" / "data" / "falcor_capture.py"
    worker = ROOT / "src" / "research_pipeline" / "data" / "generation.py"

    implementation = generation_implementation(native_script)
    runtime_bin = resolve_path(ROOT, generation["runtime_bin"])
    mogwai = resolve_path(ROOT, generation["mogwai_executable"])

    if not worker.is_file() or not native_script.is_file() or not runtime_bin.is_dir() or not mogwai.is_file():
        raise FileNotFoundError(
            "Current generation module, Falcor capture script, runtime, or Mogwai executable is missing",
        )

    job: dict[str, Any] = {
        "dataset_id": config["dataset_id"],
        "scene_id": dataset["scene_id"],
        "sequence_id": dataset["sequence_id"],
        "split": dataset.get("split", "test"),
        "frames": list(map(int, generation["frames"])),
        "resolution": list(map(int, generation["resolution"])),
        "samples_per_pixel_per_seed": int(generation["samples_per_pixel_per_seed"]),
        "reference_seeds": list(map(int, generation["reference_seeds"])),
        "output_dir": str(output_dir),
        "runtime_bin": str(runtime_bin),
        "mogwai_executable": str(mogwai),
        "native_capture_script": str(native_script),
        "generation_implementation": implementation,
        "dataset_catalog": {
            "path": DATASET_MANIFEST_PATH.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(DATASET_MANIFEST_PATH),
        },
        "native_timeout_seconds": int(generation.get("native_timeout_seconds", 14400)),
    }

    input_capture: dict[str, Any] | None = None
    if source_capture_dir is not None:
        job["source_capture_dir"] = str(source_capture_dir)
        job["source_capture_config_sha256"] = sha256_file(source_capture_dir / "capture_config.json")
    else:
        if not isinstance(input_capture_value, dict):
            raise ValueError("input_capture settings must be a mapping")

        capture_settings: dict[str, Any] = dict(input_capture_value)
        scene_value = capture_settings.get("scene_path", capture_settings.get("scene"))

        if scene_value:
            if not isinstance(scene_value, (str, Path)):
                raise ValueError("input_capture scene_path must be a path")

            capture_settings["scene_path"] = str(resolve_path(ROOT, str(scene_value)))

        input_capture = capture_settings
        job["input_capture"] = capture_settings

    cached_result = None
    if source_capture_dir is None:
        if input_capture is None:
            raise ValueError("Generated input capture settings are missing")

        scene_value = input_capture.get("scene_path")
        if not isinstance(scene_value, (str, Path)):
            raise ValueError("input_capture must specify scene_path")

        scene_path = Path(scene_value)
        input_capture_fingerprint = _fingerprint({
            "dataset_id": config["dataset_id"],
            "sequence_id": dataset.get("sequence_id"),
            "scene_sha256": sha256_file(scene_path),
            "input_capture": job["input_capture"],
            "frames": job["frames"],
            "resolution": job["resolution"],
            "reference_spp_per_seed": job["samples_per_pixel_per_seed"],
            "reference_seeds": job["reference_seeds"],
            "native_executable_sha256": sha256_file(mogwai),
            "native_script_sha256": sha256_file(native_script),
            "generation_implementation": implementation,
        })

        cached_result = _find_valid_generated_input_attempt(base_output, input_capture_fingerprint)

        if cached_result:
            output_dir = Path(cached_result["output_dir"])
            job["output_dir"] = str(output_dir)

    # The job identity is independent of the selected output attempt.
    job_fingerprint = _fingerprint({key: value for key, value in job.items() if key != "output_dir"})
    job["run_id"] = f"{config['dataset_id']}_{job_fingerprint[:12]}"

    jobs_dir = resolve_path(ROOT, "runs/generated_datasets/.jobs")
    logs_dir = resolve_path(ROOT, "runs/generated_datasets/generation_logs")

    jobs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    job_path = jobs_dir / f"{job['run_id']}.json"
    result_path = jobs_dir / f"{job['run_id']}.result.json"
    job["result_path"] = str(result_path)

    atomic_write_json(job_path, job)

    stdout_path, stderr_path = logs_dir / f"{job['run_id']}.stdout.log", logs_dir / f"{job['run_id']}.stderr.log"

    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    command = _generation_worker_invocation(job_path, implementation["worker_module"])
    if cached_result:
        result = cached_result
    else:
        with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
            returncode = process.wait()

        if returncode != 0 or not result_path.is_file():
            raise RuntimeError(
                f"Independent-reference generation failed (exit={returncode}); logs: {stdout_path}, {stderr_path}",
            )

        result = json.loads(result_path.read_text(encoding="utf-8"))

    resolved_dataset = dict(dataset)
    resolved_dataset["input_dir"] = str(Path(result["output_dir"]) / "inputs")
    resolved_dataset["input_manifest"] = result["input_manifest"]
    pattern = Path(dataset.get("motion_vector_pattern", ""))

    try:
        relative_pattern = pattern.relative_to(Path(generation["output_dir"]))
    except ValueError:
        relative_pattern = None

    if relative_pattern is not None:
        resolved_dataset["motion_vector_pattern"] = str(Path(result["output_dir"]) / relative_pattern)

    resolved_dataset["reference_generation"] = result
    return resolved_dataset, result


def _reuse_registered_generation(
    dataset_id: str,
    dataset: dict[str, Any],
    generation: dict[str, Any],
    base_output: Path,
) -> tuple[dict, dict] | None:
    manifest_path = base_output / "input_manifest.json"
    started_path = base_output / "generation_started.json"
    complete_path = base_output / "generation_complete.json"
    if not all(path.is_file() for path in (manifest_path, complete_path, started_path)):
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        started = json.loads(started_path.read_text(encoding="utf-8"))

        provenance = manifest.get("reference_provenance", {})
        expected_frames = list(map(int, generation["frames"]))

        if (
            manifest.get("dataset_id") != dataset_id
            or manifest.get("scene_id") != dataset.get("scene_id")
            or manifest.get("sequence_id") != dataset.get("sequence_id")
            or manifest.get("split") != dataset.get("split", "test")
            or sorted(map(int, manifest.get("frames", {}).keys())) != expected_frames
            or list(map(int, manifest.get("resolution", []))) != list(map(int, generation["resolution"]))
            or manifest.get("reference_kind") != "independent_pathtracer_monte_carlo_mean"
            or provenance.get("denoiser_in_reference_path") is not False
            or provenance.get("aov_alignment_verified") is not True
        ):
            return None

        expected_seeds = list(map(int, generation["reference_seeds"]))
        batches = provenance.get("reference_batches", [])

        if (
            [int(row.get("fixed_seed", -1)) for row in batches] != expected_seeds
            or int(provenance.get("high_spp_reference_samples_per_pixel", -1)) != 2 * int(generation["samples_per_pixel_per_seed"])
        ):
            return None

        source_config_path_text = started.get("source_capture_config")
        source_config_path = Path(source_config_path_text) if source_config_path_text else None
        if not source_config_path or not source_config_path.is_file():
            return None

        source_config_hash = sha256_file(source_config_path)
        if provenance.get("input_capture_config_sha256") != source_config_hash:
            return None

        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
        if int(source_config.get("samples_per_pixel", -1)) != int(generation.get("input_capture", {}).get("samples_per_pixel", 1)):
            return None

        if int(source_config.get("fixed_seed", -1)) != int(generation.get("input_capture", {}).get("fixed_seed", source_config.get("fixed_seed", -1))):
            return None

        expected_motion = generation.get("input_capture", {}).get("camera_motion")
        if expected_motion is not None and source_config.get("camera_motion") != expected_motion:
            return None

        if [int(source_config.get("width", -1)), int(source_config.get("height", -1))] != list(map(int, generation["resolution"])):
            return None

        scene_value = source_config.get("scene_path") or source_config.get("scene")
        scene_path = Path(scene_value)
        if not scene_path.is_absolute():
            scene_path = ROOT / scene_path

        if not scene_path.is_file() or sha256_file(scene_path) != provenance.get("scene_sha256"):
            return None

        if sha256_file(manifest_path) != complete.get("input_manifest_sha256"):
            return None

        if any(not Path(path).is_file() or sha256_file(Path(path)) != digest for path, digest in complete.get("artifact_sha256", {}).items()):
            return None

        resolved = dict(dataset)
        resolved["input_dir"] = str((base_output / "inputs").resolve())
        resolved["input_manifest"] = str(manifest_path.resolve())
        validation = validate_dataset(ROOT, resolved, expected_frames)

        result = {
            "status": "REUSED",
            "output_dir": str(base_output.resolve()),
            "input_manifest": str(manifest_path.resolve()),
            "input_manifest_sha256": sha256_file(manifest_path),
            "reference_kind": manifest["reference_kind"],
            "independent_reference_available": True,
            "frames": expected_frames,
            "aov_alignment_verified": provenance["aov_alignment_verified"],
            "reference_batch_disagreement_rmse_mean": provenance.get("reference_batch_disagreement_rmse_mean"),
            "reference_batch_disagreement_rmse_p95": provenance.get("reference_batch_disagreement_rmse_p95"),
            "validation_status": validation["status"],
        }

        return resolved, result

    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def _find_valid_generated_input_attempt(
    base_output: Path,
    expected_capture_fingerprint: str,
) -> dict | None:
    candidates = [base_output, *sorted(base_output.parent.glob(f"{base_output.name}_attempt_*"), reverse=True)]

    for candidate in candidates:
        manifest_path = candidate / "input_manifest.json"
        started_path = candidate / "generation_started.json"
        complete_path = candidate / "generation_complete.json"
        if not all(path.is_file() for path in (started_path, complete_path, manifest_path)):
            continue

        try:
            started = json.loads(started_path.read_text(encoding="utf-8"))
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if started.get("input_capture_fingerprint") != expected_capture_fingerprint:
                continue

            if sha256_file(manifest_path) != complete.get("input_manifest_sha256"):
                continue

            if any(
                not Path(path).is_file() or sha256_file(Path(path)) != digest
                for path, digest in complete.get("artifact_sha256", {}).items()
            ):
                continue

            return {
                "status": "REUSED",
                "output_dir": str(candidate.resolve()),
                "input_manifest": str(manifest_path.resolve()),
                "input_manifest_sha256": sha256_file(manifest_path),
                "reference_kind": complete.get("reference_kind"),
                "independent_reference_available": complete.get("independent_reference_available"),
                "frames": complete.get("frames", []),
                "aov_alignment_verified": complete.get("aov_alignment_verified"),
                "reference_batch_disagreement_rmse_mean": complete.get("reference_batch_disagreement_rmse_mean"),
                "reference_batch_disagreement_rmse_p95": complete.get("reference_batch_disagreement_rmse_p95"),
            }

        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue

    return None
