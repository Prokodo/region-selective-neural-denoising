import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from ..diagnostics.gpu_cost_study import cuda_runtime_path
from ...analysis.metrics import image_metrics
from ...core.dataset_validation import resolve_valid_dataset_attempt
from ...core.hardware import probe_nvidia_devices, validate_gpu_policy
from ...core.io import (
    atomic_write_json_sorted_newline as _atomic_json,
    sha256_file,
    utc_now,
    write_csv_dicts_atomic as _write_csv,
)
from ...data.catalog import resolve_path, validate_dataset
from ...data.generation import generate, generation_implementation, validate_reference_spp
from ...data.geometry import spatial_candidate_regions
from ...denoising.hdr_flip import evaluate_hdr_flip
from ...denoising.native_runtime import nvidia_snapshot, read_pfm
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...publication.reporting_common import collect_units
from ...scheduling.region_selection import RidgeFeaturePredictor, assert_scene_disjoint


ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = ROOT / "configs" / "experiments" / "six_scene_extension.yaml"
SCENE_ASSET_PATH = ROOT / "datasets" / "scenes" / "assets" / "procedural_environment.hdr"
STATE_SCHEMA = "final_extension_state_v1"




def _load_config() -> dict:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    if not isinstance(config, dict) or config.get("schema") != "final_extension_design_v1":
        raise ValueError(f"Unsupported final extension configuration: {CONFIG_PATH}")

    return config


def _validate_replay_hardware(config: dict, devices: list[dict[str, str]] | None = None) -> dict:
    """Require the GPU listed in the extension configuration."""
    declared = config.get("hardware", {})
    required_device = str(declared.get("required_device", "")).strip()

    if not required_device:
        return {"status": "NO_DEVICE_LOCK_DECLARED"}

    policy = {
        "device_policy": "strict_identity",
        "expected_device": required_device,
        "expected_driver": declared.get("required_driver", ""),
        "forbid_other_gpus": bool(declared.get("forbid_other_gpu_devices", False)),
    }
    return validate_gpu_policy(policy, devices if devices is not None else probe_nvidia_devices())


def _current_scene_source(scene: dict) -> Path:
    scene_name = str(scene["id"]).removeprefix("extension_")
    return ROOT / "datasets" / "scenes" / f"{scene_name}_original.pyscene"


def _rooted(value: str | Path) -> Path:
    return resolve_path(ROOT, str(value))


def _portable_registry_path(value: str | Path) -> str:
    """Store repository assets relatively and external inputs by their explicit path."""
    path = Path(value).expanduser().resolve()

    try:
        return path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _output_root(config: dict) -> Path:
    experiment_id = str(config["experiment"]["id"])

    if experiment_id != "denoising_extension_six_scene_20261107":
        raise ValueError(f"Unsupported six-scene extension experiment identity: {experiment_id}")

    return _rooted(str(config["experiment"]["output_root"]))


def _read_state(config: dict) -> dict:
    path = _output_root(config) / "checkpoints" / "extension_state.json"

    if path.is_file():
        value = json.loads(path.read_text(encoding="utf-8"))

        if value.get("schema") != STATE_SCHEMA:
            raise ValueError(f"Invalid extension state file: {path}")

        if value.get("design_fingerprint") != _design_fingerprint(config):
            raise ValueError(f"Extension state belongs to a different configuration: {path}")

        return value

    return {
        "schema": STATE_SCHEMA,
        "experiment_id": config["experiment"]["id"],
        "design_fingerprint": _design_fingerprint(config),
        "stages": {},
        "units": {},
    }


def _write_state(config: dict, state: dict) -> None:
    _atomic_json(_output_root(config) / "checkpoints" / "extension_state.json", state)


def _design_fingerprint(config: dict) -> str:
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Extension configuration is missing: {CONFIG_PATH}")

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _generated_environment_bytes() -> bytes:
    height, width = 64, 128
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    uu, vv = np.meshgrid(u, v)
    horizon = np.exp(-((vv - 0.53) / 0.24) ** 2)
    sky = np.stack((0.025 + 0.10 * horizon, 0.035 + 0.13 * horizon, 0.055 + 0.21 * horizon), axis=-1)

    def angular_lobe(
        center_u: float,
        center_v: float,
        scale_u: float,
        scale_v: float,
        intensity: tuple[float, float, float],
    ) -> np.ndarray:
        # Longitude wraps at the image seam, so use the shorter horizontal distance.
        du = np.minimum(np.abs(uu - center_u), 1.0 - np.abs(uu - center_u))
        lobe = np.exp(-0.5 * ((du / scale_u) ** 2 + ((vv - center_v) / scale_v) ** 2))
        return lobe[..., None] * np.asarray(intensity, dtype=np.float32)

    rgb = (
        sky
        + angular_lobe(0.24, 0.34, 0.025, 0.06, (18.0, 15.0, 11.0))
        + angular_lobe(0.72, 0.47, 0.07, 0.14, (2.0, 3.2, 6.0))
        + angular_lobe(0.51, 0.72, 0.08, 0.06, (3.5, 1.6, 0.7))
    )
    bgr = np.ascontiguousarray(rgb[..., ::-1], dtype=np.float32)
    ok, encoded = cv2.imencode(".hdr", bgr)

    if not ok:
        raise RuntimeError("OpenCV could not encode the deterministic Radiance HDR environment map")

    return encoded.tobytes()


def prepare_assets() -> dict:
    config = _load_config()
    design_fingerprint = _design_fingerprint(config)
    environment_path = SCENE_ASSET_PATH
    environment_path.parent.mkdir(parents=True, exist_ok=True)
    expected_env = _generated_environment_bytes()

    if environment_path.exists():
        if environment_path.read_bytes() != expected_env:
            raise FileExistsError(f"Refusing to overwrite a nonmatching scene asset: {environment_path}")
    else:
        tmp = environment_path.with_name(f".{environment_path.name}.{os.getpid()}.tmp")

        with tmp.open("wb") as stream:
            stream.write(expected_env)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(tmp, environment_path)

    asset_rows = []

    for scene in config["scenes"]["new"]:
        path = _current_scene_source(scene)

        if not path.is_file():
            raise FileNotFoundError(f"Predeclared procedural scene is missing: {path}")

        asset_rows.append({
            "scene_id": scene["scene_id"],
            "category": scene["design_category"],
            "source_path": str(path),
            "source_sha256": sha256_file(path),
            "asset_origin": scene["license"],
            "resolution": scene["resolution"],
        })

    environment = {
        "path": str(environment_path),
        "sha256": sha256_file(environment_path),
        "format": "Radiance HDR, deterministic project-authored lat-long RGB environment",
        "resolution": [128, 64],
    }
    asset_manifest = {
        "schema": "final_extension_procedural_assets_v1",
        "experiment_id": config["experiment"]["id"],
        "design_fingerprint": design_fingerprint,
        "created_utc": utc_now(),
        "scenes": asset_rows,
        "environment_map": environment,
        "redistribution": (
            "No third-party scene assets included; project has no root license declaration, "
            "so public redistribution license is unresolved."
        ),
    }
    manifest_path = _output_root(config) / "assets" / "asset_manifest.json"

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))

        if (
            existing.get("design_fingerprint") != design_fingerprint
            or existing.get("scenes") != asset_rows
            or existing.get("environment_map", {}).get("sha256") != environment["sha256"]
        ):
            raise FileExistsError(f"Refusing to replace mismatched extension asset manifest: {manifest_path}")

        asset_manifest = existing
    else:
        _atomic_json(manifest_path, asset_manifest)

    state = _read_state(config)
    state["stages"]["prepare_assets"] = {
        "status": "COMPLETE",
        "finished_utc": utc_now(),
        "asset_manifest": str(manifest_path),
        "asset_manifest_sha256": sha256_file(manifest_path),
    }
    _write_state(config, state)
    return asset_manifest


def _runtime_paths() -> tuple[Path, Path, Path]:
    source_manifest = yaml.safe_load((ROOT / "datasets" / "manifest.yaml").read_text(encoding="utf-8"))
    known = source_manifest["datasets"].get("sphere_array_lighting_pan_independent_64spp", {})
    generation = known.get("generation", {})
    runtime_bin = (
        Path(os.environ["FALCOR_BIN"]).expanduser().resolve()
        if os.environ.get("FALCOR_BIN")
        else _rooted(generation.get("runtime_bin", "vendor/Falcor/build/windows-vs2022/bin/Release"))
    )
    mogwai = (
        Path(os.environ["MOGWAI_EXE"]).expanduser().resolve()
        if os.environ.get("MOGWAI_EXE")
        else _rooted(
            generation.get("mogwai_executable", "vendor/Falcor/build/windows-vs2022/bin/Release/Mogwai.exe"),
        )
    )
    capture_script = ROOT / "src" / "research_pipeline" / "data" / "falcor_capture.py"

    for path in (runtime_bin, mogwai, capture_script):
        if not path.exists():
            raise FileNotFoundError(f"Required Falcor runtime item is missing: {path}")

    return runtime_bin, mogwai, capture_script


def _sequence_specs(config: dict) -> list[dict]:
    items = []

    for key, trajectory in config["scenes"]["trajectories"].items():
        scene = next(item for item in config["scenes"]["new"] if item["scene_id"] == trajectory["scene"])
        items.append(
            {
                "registry_key": key,
                "dataset_id": trajectory["dataset_id"],
                "scene_id": trajectory["scene"],
                "scene_path": str(_current_scene_source(scene)),
                "sequence_id": key + "_frames24_39",
                "split": "test",
                "frames": list(map(int, config["scenes"]["new_trajectory_frames"])),
                "resolution": list(map(int, scene["resolution"])),
                "samples_per_pixel_per_seed": int(config["generation"]["independent_reference_spp_per_seed"]),
                "reference_seeds": list(map(int, trajectory["reference_seeds"])),
                "input_capture": {
                    "samples_per_pixel": int(config["generation"]["input_spp"]),
                    "fixed_seed": int(trajectory["input_seed"]),
                    "camera_motion": trajectory["motion"],
                    "lighting_change": trajectory["lighting"],
                },
            }
        )

    long = config["scenes"]["long_control"]
    scene = next(item for item in config["scenes"]["new"] if item["scene_id"] == long["scene"])
    # Falcor's capture worker requires frame numbers >= 2 for its renderer
    # warm-up contract. The predeclared static control is still exactly 64
    # consecutive frames; it is numbered 2..65 to satisfy that contract.
    long_frames = (
        list(range(2, 66))
        if list(map(int, long["frames"])) == list(range(64))
        else list(map(int, long["frames"]))
    )
    items.append(
        {
            "registry_key": "long_control",
            "dataset_id": long["dataset_id"],
            "scene_id": long["scene"],
            "scene_path": str(_current_scene_source(scene)),
            "sequence_id": long["dataset_id"] + f"_frames{long_frames[0]}_{long_frames[-1]}",
            "split": "control",
            "frames": long_frames,
            "resolution": list(map(int, long["resolution"])),
            "samples_per_pixel_per_seed": int(config["generation"]["independent_reference_spp_per_seed"]),
            "reference_seeds": list(map(int, long["reference_seeds"])),
            "input_capture": {
                "samples_per_pixel": int(config["generation"]["input_spp"]),
                "fixed_seed": int(long["input_seed"]),
                "camera_motion": long["motion"],
                "lighting_change": long["lighting"],
            },
        }
    )
    return items


def _dataset_job(config: dict, spec: dict) -> dict:
    validate_reference_spp(spec["samples_per_pixel_per_seed"])
    runtime_bin, mogwai, capture_script = _runtime_paths()
    scene_path = _rooted(spec["scene_path"])
    implementation = generation_implementation(capture_script)
    return {
        "dataset_id": spec["dataset_id"],
        "run_id": f"{spec['dataset_id']}_{_design_fingerprint(config)[:12]}",
        "scene_id": spec["scene_id"],
        "sequence_id": spec["sequence_id"],
        "split": spec["split"],
        "frames": spec["frames"],
        "resolution": spec["resolution"],
        "samples_per_pixel_per_seed": spec["samples_per_pixel_per_seed"],
        "reference_seeds": spec["reference_seeds"],
        "output_dir": str(_output_root(config) / "datasets" / spec["dataset_id"]),
        "input_capture": {
            "scene_path": str(scene_path),
            **spec["input_capture"],
        },
        "native_capture_script": str(capture_script),
        "runtime_bin": str(runtime_bin),
        "generation_implementation": implementation,
        "dataset_catalog": {
            "path": "datasets/manifest.yaml",
            "sha256": sha256_file(ROOT / "datasets" / "manifest.yaml"),
        },
        "mogwai_executable": str(mogwai),
        "native_timeout_seconds": 14400,
        "result_path": str(_output_root(config) / "checkpoints" / "generations" / f"{spec['dataset_id']}.json"),
    }


def _registry_entry(spec: dict, output_dir: Path, generation_result: dict) -> dict:
    manifest_path = output_dir / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generation_complete_path = output_dir / "generation_complete.json"
    generation_complete = json.loads(generation_complete_path.read_text(encoding="utf-8"))
    first_frame = str(spec["frames"][0])
    motion_path = Path(manifest["frames"][first_frame]["motion_vector"]["path"])
    marker = f".{int(spec['frames'][0])}.exr"

    if not motion_path.name.endswith(marker):
        raise ValueError(f"Cannot form motion-vector frame pattern from {motion_path.name}")

    motion_pattern = str(motion_path)[:-len(marker)] + ".{frame}.exr"
    return {
        "dataset_id": spec["dataset_id"],
        "scene_id": spec["scene_id"],
        "sequence_id": spec["sequence_id"],
        "split": spec["split"],
        "frames": spec["frames"],
        "resolution": spec["resolution"],
        "input_dir": _portable_registry_path(output_dir / "inputs"),
        "input_manifest": _portable_registry_path(manifest_path),
        "inputs": {
            "color": "frame{frame:04d}_color.pfm",
            "albedo": "frame{frame:04d}_albedo.pfm",
            "normal": "frame{frame:04d}_normal.pfm",
        },
        "reference_pattern": "frame{frame:04d}_reference.pfm",
        "motion_vector_pattern": _portable_registry_path(motion_pattern),
        "motion_vector_channels": [0, 1],
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "independent_reference_available": True,
        "color_space": "linear_rgb_hdr",
        "generation_implementation": generation_result.get("generation_implementation"),
        "generation_complete_sha256": sha256_file(generation_complete_path),
        "input_manifest_sha256": sha256_file(manifest_path),
        "generation_fingerprint": generation_complete["generation_fingerprint"],
    }


def _registry(config: dict) -> dict:
    path = _output_root(config) / "datasets" / "dataset_registry.json"

    if not path.is_file():
        raise FileNotFoundError(f"No validated extension data registry: {path}")

    result = json.loads(path.read_text(encoding="utf-8"))

    if result.get("design_fingerprint") != _design_fingerprint(config):
        raise ValueError("Extension dataset registry uses a different design fingerprint")

    for entry in result.get("datasets", {}).values():
        for key in ("input_dir", "input_manifest", "motion_vector_pattern"):
            if entry.get(key):
                entry[key] = str(_rooted(entry[key]))

    return result


def _regions_payload(width: int, height: int, halo: int, core: int = 160) -> list[dict]:
    rows = []
    region_id = 0

    for y in range(0, height, core):
        for x in range(0, width, core):
            cw, ch = min(core, width - x), min(core, height - y)
            ix, iy = max(0, x - halo), max(0, y - halo)
            ir, ib = min(width, x + cw + halo), min(height, y + ch + halo)
            rows.append(
                {
                    "region_id": region_id,
                    "input_rect": [ix, iy, ir - ix, ib - iy],
                    "core_rect": [x, y, cw, ch],
                },
            )
            region_id += 1

    return rows


def _quality_enum(name: str) -> int:
    values = {"HIGH": 6, "BALANCED": 5}

    try:
        return values[name]
    except KeyError as exc:
        raise ValueError(f"Unknown OIDN quality mode: {name}") from exc


def _base_runtime() -> dict:
    base = yaml.safe_load((ROOT / "configs" / "base_runtime.yaml").read_text(encoding="utf-8"))
    binary_dir = resolve_oidn_binary_dir(base["oidn"].get("binary_dir"), ROOT)
    implementation = oidn_implementation_record()
    cuda_runtime = cuda_runtime_path()

    for path in (
        binary_dir / "OpenImageDenoise.dll",
        binary_dir / "OpenImageDenoise_device_cuda.dll",
        cuda_runtime,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"OIDN/CUDA runtime item is missing: {path}")

    return {
        "binary_dir": str(binary_dir),
        "oidn_implementation": implementation,
        "cudart_path": str(cuda_runtime),
        "input_scale": 1.0,
        "runtime_hashes": {
            str(path): sha256_file(path)
            for path in (
                binary_dir / "OpenImageDenoise.dll",
                binary_dir / "OpenImageDenoise_device_cuda.dll",
                cuda_runtime,
            )
        },
    }


def _worker_job(
    config: dict,
    entry: dict,
    runtime: dict,
    policy: str,
    budget: int,
    quality_name: str,
    replicate: int,
    attempt_out: Path,
    sample_frames: list[int],
    predictor_model: dict | None = None,
    compute_hdr_flip: bool = False,
    analysis_only_quality: bool = False,
) -> dict:
    width, height = map(int, entry["resolution"])
    regions_by_halo = {
        str(halo): _regions_payload(width, height, halo)
        for halo in config["oidn"]["regional_halo_each_side_pixels"]
    }
    frames = list(map(int, entry["frames"]))
    sequence_id = str(entry["sequence_id"])
    seq_lower = sequence_id.lower()
    seq_type = (
        "static" if "static" in seq_lower else "camera_cut" if "cut" in seq_lower else "lateral_pan"
    )
    manifest_hash = str(entry["input_manifest_sha256"])
    return {
        "schema": "research_streaming_worker_job_v1",
        "dataset_id": entry["dataset_id"],
        "scene_id": entry["scene_id"],
        "sequence_id": sequence_id,
        "sequence_type": seq_type,
        "frames": frames,
        "resolution": [width, height],
        "input_dir": entry["input_dir"],
        "input_patterns": dict(entry["inputs"]),
        "reference_pattern": entry["reference_pattern"],
        "reference_kind": entry["reference_kind"],
        "independent_reference_available": True,
        "motion_vector_pattern": entry["motion_vector_pattern"],
        "motion_vector_channels": entry["motion_vector_channels"],
        "regions_by_halo": regions_by_halo,
        "predictor_model": predictor_model,
        "predictor_model_sha256": (
            hashlib.sha256(
                json.dumps(
                    predictor_model,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if predictor_model
            else None
        ),
        "input_source_manifest_sha256": manifest_hash,
        "reference_source_manifest_sha256": manifest_hash,
        "oidn_implementation": runtime["oidn_implementation"],
        "binary_dir": runtime["binary_dir"],
        "cudart_path": runtime["cudart_path"],
        "quality": _quality_enum(quality_name),
        "quality_name": quality_name,
        "input_scale": runtime["input_scale"],
        "cuda_device_id": 0,
        "cuda_stream_flags": 1,
        "warmup_groups": int(config["oidn"]["warmup_groups"]),
        "budgets_regions": [1, 4, 8],
        "replicate": int(replicate),
        "seed": int(config["oidn"]["random_seed"]) + int(replicate) - 1,
        "measurement_order_seed": int(config["oidn"]["random_seed"]) + 971 * int(replicate),
        "sample_frames": sample_frames,
        "verify_frame": frames[min(len(frames) - 1, len(frames) // 2)],
        "compute_hdr_flip": bool(compute_hdr_flip),
        "analysis_only_quality": bool(analysis_only_quality),
        "hdr_flip_ppd": float(config["quality"]["hdr_flip"]["ppd"]),
        "replay_mode": "actual_streaming",
        "lifecycle": "persistent_slots",
        "filter_sharing_mode": "shape_slot",
        "implementation_variant": "persistent_shape_slot_reuse_v1",
        "policy": policy,
        "budget_regions": int(budget),
        "design_fingerprint": _design_fingerprint(config),
        "timeout_seconds": 1800,
        "out_dir": str(attempt_out.resolve()),
    }


def _unit_fingerprint(job: dict, config: dict, runtime: dict) -> str:
    stable_job = {key: value for key, value in job.items() if key not in {"out_dir", "design_fingerprint"}}
    payload = {
        "extension_design_fingerprint": _design_fingerprint(config),
        "job": stable_job,
        "runtime_hashes": runtime["runtime_hashes"],
        "worker_sha256": sha256_file(
            ROOT / "src" / "research_pipeline" / "workers/streaming.py",
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _streaming_worker_invocation(job_path: Path, env: dict[str, str]) -> list[str]:
    """Launch the worker as a package so its optional relative imports resolve."""
    source_root = str((ROOT / "src").resolve())
    env["PYTHONPATH"] = os.pathsep.join([source_root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    return [sys.executable, "-m", "src.research_pipeline.workers.streaming", "--job", str(job_path)]


def _valid_unit_record(record_path: Path, fingerprint: str) -> bool:
    if not record_path.is_file():
        return False

    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))

        if record.get("status") != "COMPLETE" or record.get("unit_fingerprint") != fingerprint:
            return False

        if (
            record.get("parity_failure_count", 1) != 0
            or record.get("parity_validation", {}).get("status") != "PASS"
        ):
            return False

        for artifact, digest in record.get("artifact_sha256", {}).items():
            path = Path(artifact)

            if not path.is_file() or sha256_file(path) != digest:
                return False

        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _find_matching_valid_attempt(attempts: list[dict], expected_fingerprint: str) -> dict | None:
    """Resume only an artifact from the exact requested worker configuration."""

    for attempt in reversed(attempts):
        if attempt.get("unit_fingerprint") != expected_fingerprint:
            continue

        summary_path = Path(attempt.get("summary_path", ""))

        if _valid_unit_record(summary_path, expected_fingerprint):
            return attempt

    return None


def _latest_valid_streaming_records(attempts: list[dict]) -> tuple[dict | None, dict | None]:
    """Return latest valid timed run and quality-only replay independently."""
    base = quality_only = None

    for attempt in reversed(attempts):
        summary_path = Path(attempt.get("summary_path", ""))
        fingerprint = str(attempt.get("unit_fingerprint", ""))

        if not _valid_unit_record(summary_path, fingerprint):
            continue

        record = json.loads(summary_path.read_text(encoding="utf-8"))

        if record.get("analysis_only_quality", False):
            if quality_only is None:
                quality_only = record
        elif base is None:
            base = record

        if base is not None and quality_only is not None:
            break

    return base, quality_only


def _run_worker_unit(
    config: dict,
    state: dict,
    entry: dict,
    runtime: dict,
    policy: str,
    budget: int,
    quality_name: str,
    replicate: int,
    *,
    sample_frames: list[int] | None = None,
    predictor_model: dict | None = None,
    compute_hdr_flip: bool = False,
    analysis_only_quality: bool = False,
) -> tuple[dict | None, dict]:
    unit_key = f"{entry['dataset_id']}__{quality_name}__{policy}_k{budget}__rep{replicate}"
    unit_rows = state["units"].setdefault("streaming", {})
    previous = unit_rows.get(unit_key, {})
    attempts = list(previous.get("attempts", []))
    base_dir = _output_root(config) / "measurements" / "streaming" / unit_key
    fingerprint_probe = _worker_job(
        config,
        entry,
        runtime,
        policy,
        budget,
        quality_name,
        replicate,
        base_dir / "__fingerprint_probe__",
        sample_frames or [],
        predictor_model,
        compute_hdr_flip,
        analysis_only_quality,
    )
    expected_fingerprint = _unit_fingerprint(fingerprint_probe, config, runtime)
    old_attempt = _find_matching_valid_attempt(attempts, expected_fingerprint)

    if old_attempt is not None:
        old_summary = Path(old_attempt["summary_path"])
        return json.loads(old_summary.read_text(encoding="utf-8")), {"reused": True, "attempt": old_attempt}

    attempt_dir = base_dir / f"attempt_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    job = _worker_job(
        config,
        entry,
        runtime,
        policy,
        budget,
        quality_name,
        replicate,
        attempt_dir,
        sample_frames or [],
        predictor_model,
        compute_hdr_flip,
        analysis_only_quality,
    )
    fingerprint = _unit_fingerprint(job, config, runtime)

    if fingerprint != expected_fingerprint:
        raise AssertionError("Fingerprint probe differs from the materialized streaming job")

    job["design_fingerprint"] = fingerprint
    job_path = attempt_dir / "job.json"
    _atomic_json(job_path, job)
    stdout_path, stderr_path = attempt_dir / "worker.stdout.log", attempt_dir / "worker.stderr.log"
    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["REGION_RESEARCH_PROJECT_ROOT"] = str(ROOT)
    env["PATH"] = str(Path(runtime["binary_dir"])) + os.pathsep + env.get("PATH", "")
    command = _streaming_worker_invocation(job_path, env)
    attempt: dict[str, Any] = {
        "unit_key": unit_key,
        "unit_fingerprint": fingerprint,
        "summary_path": str((attempt_dir / "summary.json").resolve()),
        "attempt_dir": str(attempt_dir.resolve()),
        "started_utc": utc_now(),
        "command": command,
        "quality_mode": quality_name,
        "gpu_before": nvidia_snapshot(),
    }

    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

        try:
            completed = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, timeout=int(
                job["timeout_seconds"]), check=False, creationflags=creationflags)
            attempt["returncode"] = int(completed.returncode)
        except subprocess.TimeoutExpired as exc:
            attempt["returncode"] = None
            attempt["failure"] = f"TimeoutExpired: {exc}"
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
            attempt["returncode"] = None
            attempt["failure"] = f"{type(exc).__name__}: {exc}"

    attempt["finished_utc"] = utc_now()
    attempt["gpu_after"] = nvidia_snapshot()
    attempt["stdout_path"] = str(stdout_path.resolve())
    attempt["stderr_path"] = str(stderr_path.resolve())
    summary_path = attempt_dir / "summary.json"

    if attempt.get("returncode") == 0 and _valid_unit_record_without_fingerprint(summary_path):
        record = json.loads(summary_path.read_text(encoding="utf-8"))
        record["unit_fingerprint"] = fingerprint
        record["quality_mode"] = quality_name
        # Keep both field names in new summaries.  Older valid summaries may
        # contain only quality_mode, so reporting accepts either below.
        record["quality_name"] = quality_name
        _atomic_json(summary_path, record)
        # The worker’s artifact map intentionally covers its three raw tables;
        # record metadata is independently hashed in the extension manifest.
        attempt.update({
            "status": "COMPLETE", "record_sha256": sha256_file(summary_path),
            "timing_samples": record.get("timing_samples"),
            "quality_samples": record.get("quality_samples"),
            "parity_status": record.get("parity_validation", {}).get("status")
        })
        unit_rows[unit_key] = {"status": "COMPLETE", "attempts": [*attempts, attempt]}
        state["stages"]["streaming"] = {"status": "RUNNING", "updated_utc": utc_now()}
        _write_state(config, state)
        return record, {"reused": False, "attempt": attempt}

    attempt["status"] = "FAILED"

    if attempt.get("returncode") == 0 and summary_path.is_file():
        try:
            record = json.loads(summary_path.read_text(encoding="utf-8"))
            attempt["failure"] = {
                "parity_status": record.get("parity_validation", {}).get("status"),
                "parity_failure_count": record.get("parity_failure_count"),
                "record_status": record.get("status")
            }
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            attempt["failure"] = f"Invalid worker summary: {exc}"

    unit_rows[unit_key] = {"status": "FAILED", "attempts": [*attempts, attempt]}
    _write_state(config, state)
    return None, {"reused": False, "attempt": attempt}


def _valid_unit_record_without_fingerprint(record_path: Path) -> bool:
    if not record_path.is_file():
        return False

    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))

        if (
            record.get("status") != "COMPLETE"
            or record.get("parity_failure_count", 1) != 0
            or record.get("parity_validation", {}).get("status") != "PASS"
        ):
            return False

        return all(
            Path(path).is_file() and sha256_file(Path(path)) == digest
            for path, digest in record.get("artifact_sha256", {}).items()
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _read_pfm(path: Path) -> np.ndarray:
    return read_pfm(path)


def run_pilot() -> tuple[int, dict]:
    config = _load_config()
    _validate_replay_hardware(config)
    _design_fingerprint(config)
    registry = _registry(config)
    dataset_id = "extension_hf_geometry_camera_cut"

    if dataset_id not in registry.get("datasets", {}):
        raise FileNotFoundError("The pilot dataset has not been generated and validated")

    entry = registry["datasets"][dataset_id]
    runtime = _base_runtime()
    state = _read_state(config)
    metrics_rows = []
    job_summaries = []
    # This is an implementation/metric smoke pilot. It is permanently excluded
    # from the confirmatory scene and timing summaries.
    for quality in ("HIGH", "BALANCED"):
        for policy, budget in (("FullRUN", 1), ("AgeMotion", 1)):
            record, info = _run_worker_unit(
                config,
                state,
                entry,
                runtime,
                policy,
                budget,
                quality,
                1,
                sample_frames=[25, 32, 33, 34, 39],
            )

            if record is None:
                raise RuntimeError(f"Streaming pilot failed for {quality}/{policy}: {info['attempt'].get('failure')}")

            job_summaries.append({
                "quality_mode": quality,
                "policy": policy,
                "budget_regions": budget,
                "summary_path": record["stage_log"].replace(
                    "streaming_timings.csv", "summary.json"
                ),
                "timing_samples": record.get("timing_samples"),
                "parity_status": record.get("parity_validation", {}).get("status"),
            })
            attempt_root = Path(record["stage_log"]).parent
            # Pair the tested policy and FullRUN on a frame after the prescribed cut.
            frame = 33
            ref_path = Path(entry["input_dir"]) / entry["reference_pattern"].format(frame=frame)
            reference = _read_pfm(ref_path)
            name = f"{policy}_h96_frame{frame:04d}.pfm"
            image_path = attempt_root / "samples" / name

            if not image_path.is_file():
                # FullRUN is shared across halo branches in output naming only;
                # accept its full branch if the worker emitted that label.
                alternate = attempt_root / "samples" / f"{policy}_hfull_frame{frame:04d}.pfm"

                if alternate.is_file():
                    image_path = alternate
                else:
                    raise FileNotFoundError(f"Pilot sample was not saved: {image_path}")

            image = _read_pfm(image_path)
            flip = evaluate_hdr_flip(reference, image, ppd=float(config["quality"]["hdr_flip"]["ppd"]))
            metrics_rows.append({
                "dataset_id": dataset_id, "scene_id": entry["scene_id"],
                "sequence_id": entry["sequence_id"], "frame": frame,
                "quality_mode": quality, "policy": policy, "budget_regions": budget,
                "halo_each_side_pixels": 96 if policy != "FullRUN" else "all",
                "rmse": image_metrics(image, reference)["rmse"],
                "hdr_flip_mean": flip["mean"],
                "hdr_flip_parameters": json.dumps(flip["parameters"], sort_keys=True),
                "validity": "EXPLORATORY_TECHNICAL_PILOT_EXCLUDED_FROM_CONFIRMATORY_ANALYSIS",
                "reference_path": str(ref_path), "image_path": str(image_path)
            })
            # Record the official metric's map and exposure parameters for the pilot only.
            maps_dir = _output_root(config) / "pilot" / "hdr_flip_maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                maps_dir / f"{quality}_{policy}_frame{frame:04d}.npz",
                error_map=flip["error_map"],
                parameters=json.dumps(flip["parameters"], sort_keys=True),
            )

    flip_record = Path(str(importlib.metadata.distribution("flip-evaluator").locate_file(
        "flip_evaluator-1.7.dist-info/RECORD"
    )))
    out_dir = _output_root(config) / "pilot"
    _write_csv(out_dir / "pilot_quality.csv", metrics_rows)
    _atomic_json(out_dir / "pilot_metadata.json", {
        "schema": "final_extension_technical_pilot_v1",
        "design_fingerprint": _design_fingerprint(config), "status": "COMPLETE",
        "confirmatory_inclusion": False,
        "dataset_id": dataset_id, "dataset_manifest_sha256": entry["input_manifest_sha256"],
        "process_units": job_summaries, "quality_rows": metrics_rows,
        "hdr_flip": {
            "implementation": "NVlabs/flip v1.7 / flip-evaluator==1.7",
            "wheel_sha256": sha256_file(flip_record) if flip_record.is_file() else None,
            "ppd": config["quality"]["hdr_flip"]["ppd"],
            "tone_mapper": "ACES", "exposure_policy": "reference_automatic_reused_per_comparison"
        },
        "gpu_snapshots": {"status": "WDDM_INTERFERENCE_OBSERVED_OR_NOT_EXCLUDED"},
        "finished_utc": utc_now()
    })
    state["stages"]["technical_pilot"] = {
        "status": "COMPLETE_EXCLUDED_FROM_CONFIRMATORY",
        "finished_utc": utc_now(),
        "quality_rows": len(metrics_rows),
        "timing_validity": "EXPLORATORY_WDDM"
    }
    state["stages"]["streaming"] = {
        "status": "PILOT_ONLY_EXCLUDED_FROM_CONFIRMATORY",
        "updated_utc": utc_now(), "pilot_process_units": len(job_summaries),
        "confirmatory_process_units": 0
    }
    _write_state(config, state)
    result = {
        "status": "COMPLETE_EXCLUDED_FROM_CONFIRMATORY",
        "dataset_id": dataset_id, "process_units": len(job_summaries),
        "quality_rows": len(metrics_rows), "timing_validity": "EXPLORATORY_WDDM",
        "pilot_csv": str((out_dir / "pilot_quality.csv").resolve())
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0, result


def _find_valid_partial_input_capture(config: dict, spec: dict) -> tuple[Path, str] | None:
    """Find a complete, hash-validated 1-SPP source capture from a failed generation attempt."""

    base = _output_root(config) / "datasets"
    expected_frames = list(map(int, spec["frames"]))
    expected_res = list(map(int, spec["resolution"]))
    expected_seed = int(spec["input_capture"]["fixed_seed"])
    expected_scene = Path(spec["scene_path"]).resolve(strict=True)
    expected_scene_hash = sha256_file(expected_scene)
    expected_motion = spec["input_capture"].get("camera_motion", {"sequence": "static"})
    expected_lighting = spec["input_capture"].get("lighting_change", {"sequence": "static"})
    expected_files = {(frame, node, output) for frame in expected_frames
                      for node, output in (
                          ("PathTracer", "color"),
                          ("GBufferRT", "diffuseOpacity"), ("GBufferRT", "guideNormalW"),
                          ("GBufferRT", "mvec")
                      )}
    candidates = []

    for dataset_dir in sorted(base.glob(f"{spec['dataset_id']}*")):
        if not dataset_dir.is_dir():
            continue

        for config_path in dataset_dir.glob(f"source_input/seed_{expected_seed}/capture_config.json"):
            run_dir = config_path.parent
            validation_path = run_dir / "capture_validation.json"

            if not validation_path.is_file():
                continue

            try:
                capture = json.loads(config_path.read_text(encoding="utf-8"))
                validation = json.loads(validation_path.read_text(encoding="utf-8"))

                if (capture.get("capture_role") != "denoiser_input" or
                    int(capture.get("samples_per_pixel", 0)) != 1 or
                    int(capture.get("fixed_seed", -1)) != expected_seed or
                    list(map(int, capture.get("capture_frames", []))) != expected_frames or
                    [int(capture["width"]), int(capture["height"])] != expected_res or
                    Path(capture["scene_path"]).resolve(strict=True) != expected_scene or
                    validation.get("source_scene_sha256") != expected_scene_hash or
                    validation.get("returncode") != 0 or
                    validation.get("camera_motion") != expected_motion or
                    validation.get("lighting_change") != expected_lighting or
                    validation.get("config_sha256") != sha256_file(config_path)):
                    continue

                file_rows = validation.get("files", [])
                file_keys = {(int(row["frame"]), row["node"], row["output"]) for row in file_rows}

                if file_keys != expected_files:
                    continue

                integrity_ok = True
                images_dir = Path(capture["output_dir"]).resolve(strict=True)

                for row in file_rows:
                    path = Path(row["path"]).resolve(strict=True)

                    if path.parent != images_dir or sha256_file(path) != row.get("sha256"):
                        integrity_ok = False
                        break

                if not integrity_ok:
                    continue

                candidates.append((validation_path.stat().st_mtime_ns, run_dir, sha256_file(validation_path)))
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue

    if not candidates:
        return None

    _mtime, run_dir, validation_hash = max(candidates, key=lambda item: item[0])
    return run_dir, validation_hash


def generate_data(
    dataset_ids: list[str] | None = None,
    *,
    retry_failed: bool = False,
) -> tuple[int, dict]:
    config = _load_config()
    _validate_replay_hardware(config)
    design_fingerprint = _design_fingerprint(config)
    prepare_assets()
    os.environ["REGION_RESEARCH_PROJECT_ROOT"] = str(ROOT)
    specs = _sequence_specs(config)
    requested = set(dataset_ids or [item["dataset_id"] for item in specs])
    known = {item["dataset_id"] for item in specs}
    unknown = requested - known

    if unknown:
        raise ValueError(f"Unknown extension dataset IDs: {sorted(unknown)}")

    state = _read_state(config)
    registry_path = _output_root(config) / "datasets" / "dataset_registry.json"
    registry: dict[str, Any] = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {
        "schema": "final_extension_dataset_registry_v1", "experiment_id": config["experiment"]["id"],
        "design_fingerprint": design_fingerprint, "datasets": {}
    }
    failures = []
    completed = 0

    for spec in specs:
        dataset_id = spec["dataset_id"]

        if dataset_id not in requested:
            continue

        attempts = list(state["units"].setdefault("dataset_generation", {}).get(dataset_id, {}).get("attempts", []))
        attempt: dict[str, Any] = {
            "started_utc": utc_now(),
            "output_dir": str(_output_root(config) / "datasets" / dataset_id),
        }

        try:
            if dataset_id in registry.get("datasets", {}):
                registered = registry["datasets"][dataset_id]
                registered_manifest_path = _rooted(registered["input_manifest"])
                complete_path = registered_manifest_path.parent / "generation_complete.json"

                if complete_path.is_file():
                    complete = json.loads(complete_path.read_text(encoding="utf-8"))

                    if registered.get("generation_fingerprint") != complete.get("generation_fingerprint"):
                        registered["generation_fingerprint"] = complete.get("generation_fingerprint")
                        registered["generation_complete_sha256"] = sha256_file(complete_path)
                        _atomic_json(registry_path, registry)

            existing_validation = validate_dataset(
                ROOT,
                registry["datasets"][dataset_id],
                list(map(int, spec["frames"])),
            )

            independent_reference_available = existing_validation.get("independent_reference_available") is True
            if independent_reference_available:
                completed += 1
                attempts.append(
                    {
                        "status": "REUSED_HASH_VALID_DATASET",
                        "finished_utc": utc_now(),
                        "output_dir": registry["datasets"][dataset_id]["input_dir"],
                        "input_manifest_sha256": registry["datasets"][dataset_id]["input_manifest_sha256"],
                    },
                )
                state["units"].setdefault("dataset_generation", {})[dataset_id] = {
                    "status": "VALIDATED_REFERENCE",
                    "reused": True,
                    "input_manifest_sha256": registry["datasets"][dataset_id]["input_manifest_sha256"],
                    "generation_complete_sha256": registry["datasets"][dataset_id]["generation_complete_sha256"],
                    "validated_frames": len(spec["frames"]),
                    "reference_spp": (
                        int(config["generation"]["independent_reference_spp_per_seed"])
                        * 2
                    ),
                    "attempts": attempts,
                }
                _write_state(config, state)
                continue

            failed_capture_attempts = sum(1 for row in attempts if row.get("status") == "FAILED")

            if failed_capture_attempts >= 3 and not retry_failed:
                message = (
                    "Stopped after three failed renderer attempts; failures are "
                    "preserved and no retry is scheduled automatically."
                )
                failures.append({"dataset_id": dataset_id, "error_type": "RetryLimitReached", "error": message})
                attempt.update({"status": "BLOCKED_RETRY_LIMIT", "finished_utc": utc_now(), "error": message})
                attempts.append(attempt)
                state["units"].setdefault("dataset_generation", {})[dataset_id] = {
                    "status": "BLOCKED",
                    "error_type": "RetryLimitReached",
                    "error": message,
                    "attempts": attempts,
                }
                _write_state(config, state)
                continue

            job = _dataset_job(config, spec)
            partial_source = _find_valid_partial_input_capture(config, spec) if retry_failed else None

            if partial_source is not None:
                partial_dir, partial_validation_sha256 = partial_source
                job["source_capture_dir"] = str(partial_dir.resolve())
                job["source_capture_config_sha256"] = sha256_file(partial_dir / "capture_config.json")
                attempt.update({
                    "retry_authorized": True,
                    "failed_attempt_count_before_retry": failed_capture_attempts,
                    "partial_input_capture_reused": str(partial_dir.resolve()),
                    "partial_input_validation_sha256": partial_validation_sha256
                })
            elif retry_failed:
                attempt.update({
                    "retry_authorized": True,
                    "failed_attempt_count_before_retry": failed_capture_attempts,
                    "partial_input_capture_reused": None
                })

            base_output = Path(job["output_dir"])

            if base_output.exists():
                attempt_number = 2

                while True:
                    candidate = base_output.with_name(f"{base_output.name}_attempt_{attempt_number:02d}")

                    if not candidate.exists():
                        job["output_dir"] = str(candidate.resolve())
                        attempt["output_dir"] = str(candidate.resolve())
                        break

                    attempt_number += 1

            generation_result = generate(job)
            output_dir = _rooted(job["output_dir"])
            entry = _registry_entry(spec, output_dir, generation_result)
            validation = validate_dataset(ROOT, entry, list(map(int, spec["frames"])))

            independent_reference_available = validation.get("independent_reference_available") is True
            if not independent_reference_available:
                raise ValueError("Independent PathTracer reference did not pass dataset validation")

            registry["datasets"][dataset_id] = entry
            _atomic_json(registry_path, registry)
            attempt.update({
                "status": "VALIDATED_REFERENCE", "finished_utc": utc_now(),
                "input_manifest_sha256": entry["input_manifest_sha256"],
                "generation_complete_sha256": entry["generation_complete_sha256"],
                "generation_fingerprint": entry["generation_fingerprint"],
                "generation_implementation": generation_result.get("generation_implementation"),
                "validated_frames": len(spec["frames"]),
                "reference_spp": int(config["generation"]["independent_reference_spp_per_seed"]) * 2
            })
            attempts.append(attempt)
            state["units"].setdefault("dataset_generation", {})[dataset_id] = {
                "status": "VALIDATED_REFERENCE", "finished_utc": utc_now(),
                "input_manifest_sha256": entry["input_manifest_sha256"],
                "generation_complete_sha256": entry["generation_complete_sha256"],
                "generation_fingerprint": entry["generation_fingerprint"],
                "generation_implementation": generation_result.get("generation_implementation"),
                "validated_frames": len(spec["frames"]),
                "reference_spp": int(config["generation"]["independent_reference_spp_per_seed"]) * 2,
                "attempts": attempts
            }
            completed += 1
            _write_state(config, state)
        except Exception as exc:
            failures.append({"dataset_id": dataset_id, "error_type": type(exc).__name__, "error": str(exc)})
            attempt.update(
                {"status": "FAILED", "finished_utc": utc_now(), "error_type": type(exc).__name__, "error": str(exc)},
            )
            attempts.append(attempt)
            state["units"].setdefault("dataset_generation", {})[dataset_id] = {
                "status": "BLOCKED",
                "finished_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "attempts": attempts,
            }
            _write_state(config, state)

    expected = len(requested)
    state["stages"]["dataset_generation"] = {
        "status": "VALIDATED_REFERENCE" if not failures and completed == expected else "INCOMPLETE",
        "finished_utc": utc_now(), "completed_datasets": completed,
        "requested_datasets": sorted(requested), "failures": failures,
        "dataset_registry": str(registry_path),
        "dataset_registry_sha256": sha256_file(registry_path) if registry_path.is_file() else None,
        "original_global_dataset_manifest_modified": False
    }
    _write_state(config, state)
    result = {
        "status": state["stages"]["dataset_generation"]["status"],
        "completed_datasets": completed, "expected_datasets": expected,
        "failures": failures, "registry": str(registry_path)
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if result["status"] == "VALIDATED_REFERENCE" else 2), result


def _entry_for_existing(dataset_id: str, raw: dict) -> dict:
    parent_split = raw.get("split")
    entry, _validation = resolve_valid_dataset_attempt(dataset_id, raw, list(map(int, raw["frames"])))
    entry["parent_manifest_split"] = parent_split
    entry["split"] = "test"

    for key in ("input_dir", "input_manifest", "motion_vector_pattern"):
        entry[key] = str(_rooted(entry[key]))

    entry["frames"] = list(map(int, entry["frames"]))
    entry["resolution"] = list(map(int, entry["resolution"]))
    entry["input_manifest_sha256"] = sha256_file(Path(entry["input_manifest"]))
    entry["dataset_id"] = dataset_id
    return entry


def _all_experiment_entries(config: dict) -> tuple[dict[str, dict], dict]:
    """Load the six immutable parent datasets and hash-validated extension datasets."""
    global_manifest = yaml.safe_load((ROOT / "datasets" / "manifest.yaml").read_text(encoding="utf-8"))
    expected_scenes = {"Arcade", "Bunny", "CornellBox"}
    entries: dict[str, dict] = {}

    for dataset_id, row in global_manifest["datasets"].items():
        if row.get("scene_id") in expected_scenes and row.get("independent_reference_available") is True:
            entries[dataset_id] = _entry_for_existing(dataset_id, row)

    registry = _registry(config)

    for dataset_id, row in registry.get("datasets", {}).items():
        if (
            dataset_id == config["scenes"]["long_control"]["dataset_id"]
            or row.get("scene_id") in {s["scene_id"] for s in config["scenes"]["new"]}
        ):
            entries[dataset_id] = row

    if len([row for row in entries.values() if row.get("scene_id") in expected_scenes]) != 6:
        raise ValueError(
            "The immutable parent dataset registry does not contain exactly six independent trajectories",
        )

    return entries, registry


def _run_predictor_oracle_labels(
    config: dict,
    state: dict,
    entry: dict,
    runtime: dict,
) -> tuple[dict | None, dict]:
    """Generate independent-reference region labels for a new scene trajectory."""

    dataset_id = str(entry["dataset_id"])
    key = f"predictor_oracle_labels:{dataset_id}"
    previous = state["units"].get(key, {})
    attempts = list(previous.get("attempts", []))
    worker = ROOT / "src" / "research_pipeline" / "workers/shared_state_oracle.py"
    oracle_config_path = ROOT / "configs" / "oracle" / "sweep.yaml"
    oracle_config = yaml.safe_load(oracle_config_path.read_text(encoding="utf-8"))
    width, height = map(int, entry["resolution"])
    crop = 256
    halo = 48
    columns = min(4, max(1, (width - crop) // 16 + 1))
    rows = min(4, max(1, (height - crop) // 16 + 1))
    # The oracle worker's fixed-cardinality selection assumes equal-area cores.
    # spatial_candidate_regions preserves the 160x160 core and only clips input
    # context at the image boundary, so every candidate still has equal weight.
    regions = spatial_candidate_regions(
        width,
        height,
        crop,
        crop,
        halo,
        16,
        columns=min(4, columns),
        rows=min(2, rows),
    )
    frame_ids = list(map(int, entry["frames"]))
    job = {
        "schema": "research_shared_state_oracle_job_v1",
        "oidn_implementation": runtime["oidn_implementation"],
        "binary_dir": runtime["binary_dir"],
        "input_dir": entry["input_dir"],
        "input_patterns": {
            **entry["inputs"],
            "reference": entry["reference_pattern"],
        },
        "motion_vector_pattern": entry["motion_vector_pattern"],
        "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
        "dataset_id": dataset_id,
        "scene_id": entry["scene_id"],
        "sequence_id": entry["sequence_id"],
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "independent_reference_available": True,
        "resolution": [width, height],
        "frames": frame_ids,
        "regions": [{
            "region_id": r.region_id,
            "input_rect": [
                r.input_rect.x, r.input_rect.y,
                r.input_rect.width, r.input_rect.height
            ],
            "core_rect": [
                r.core_rect.x, r.core_rect.y,
                r.core_rect.width, r.core_rect.height
            ]
        }
            for r in regions],
        "transition_frame": 32 if "cut" in str(entry["sequence_id"]).lower() else frame_ids[len(frame_ids) // 2],
        "budgets": [1, 4, 8], "random_replicates": 5,
        "random_seed": int(config["oidn"]["random_seed"]),
        "state_schedules": oracle_config["state_schedules"],
        "oracle_config_path": str(oracle_config_path.resolve()),
        "oracle_config_sha256": sha256_file(oracle_config_path),
        "out_dir": str((_output_root(config) / "measurements" / "predictor_oracle_labels" / dataset_id).resolve()),
    }
    fingerprint_payload = {
        "job": job,
        "input_manifest_sha256": entry["input_manifest_sha256"],
        "oidn_implementation_sha256": runtime["oidn_implementation"]["sha256"],
        "worker_sha256": sha256_file(worker),
    }
    fingerprint_json = json.dumps(
        fingerprint_payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    worker_fingerprint = hashlib.sha256(fingerprint_json.encode()).hexdigest()

    for previous_attempt in reversed(attempts):
        if previous_attempt.get("fingerprint") != worker_fingerprint:
            continue

        summary_path = Path(previous_attempt.get("summary_path", ""))

        if not summary_path.is_file() or sha256_file(summary_path) != previous_attempt.get("summary_sha256"):
            continue

        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if (
                summary.get("status") == "COMPLETE"
                and all(
                    Path(path).is_file() and sha256_file(Path(path)) == digest
                    for path, digest in summary.get("artifact_sha256", {}).items()
                )
            ):
                return summary, {"reused": True, "status": "COMPLETE"}
        except (OSError, json.JSONDecodeError):
            pass

    output_dir = job.get("out_dir")

    if not isinstance(output_dir, str):
        raise ValueError("Streaming job must specify an output directory")

    attempt_dir = Path(output_dir).parent / f"{dataset_id}_attempt_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    job["out_dir"] = str(attempt_dir.resolve())
    job["input_source_manifest_sha256"] = entry["input_manifest_sha256"]
    job_path = attempt_dir / "job.json"
    _atomic_json(job_path, job)
    stdout_path = attempt_dir / "worker.stdout.log"
    stderr_path = attempt_dir / "worker.stderr.log"
    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["REGION_RESEARCH_PROJECT_ROOT"] = str(ROOT)
    env["PATH"] = str(Path(runtime["binary_dir"])) + os.pathsep + env.get("PATH", "")
    # The worker implementation itself and its fingerprint are unchanged.
    command = _streaming_worker_invocation(job_path, env)

    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            timeout=7200,
            check=False,
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            ),
        )

    summary_path = attempt_dir / "summary.json"
    attempt = {
        "fingerprint": worker_fingerprint,
        "summary_path": str(summary_path.resolve()),
        "stdout_path": str(stdout_path.resolve()),
        "stderr_path": str(stderr_path.resolve()),
        "returncode": completed.returncode,
        "finished_utc": utc_now(),
    }

    if completed.returncode != 0 or not summary_path.is_file():
        attempt.update(
            {"status": "FAILED", "error": "Shared-state oracle worker failed; inspect stderr log."},
        )
        attempts.append(attempt)
        state["units"][key] = {"status": "BLOCKED", "attempts": attempts}
        _write_state(config, state)
        return None, attempt

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    if (
        summary.get("status") != "COMPLETE"
        or not all(
            Path(path).is_file() and sha256_file(Path(path)) == digest
            for path, digest in summary.get("artifact_sha256", {}).items()
        )
    ):
        attempt.update({"status": "INVALID", "error": "Oracle outputs failed hash/status validation."})
        attempts.append(attempt)
        state["units"][key] = {"status": "BLOCKED", "attempts": attempts}
        _write_state(config, state)
        return None, attempt

    attempt.update(
        {"status": "COMPLETE", "summary_sha256": sha256_file(summary_path), "artifact_sha256": summary.get("artifact_sha256")},
    )
    attempts.append(attempt)
    state["units"][key] = {"status": "COMPLETE", "attempts": attempts}
    _write_state(config, state)
    return summary, {"reused": False, "status": "COMPLETE"}


def _fit_extension_loso_models(
    config: dict,
    state: dict,
    oracle_summaries: list[dict],
) -> dict[str, dict]:
    parent_root = ROOT / "results" / config["experiment"]["parent_experiment_id"]
    _, _, parent_oracles, _, invalid = collect_units(parent_root)
    record_paths = []

    for record in parent_oracles:
        if record.get("reference_kind") == "independent_pathtracer_monte_carlo_mean":
            p = record.get("regions_csv")

            if isinstance(p, str) and p:
                record_paths.append(Path(p))

    for summary in oracle_summaries:
        p = summary.get("regions_csv")

        if isinstance(p, str) and p:
            record_paths.append(Path(p))

    deduped = list(dict.fromkeys(record_paths))
    label_rows = []

    for path in deduped:
        if not path.is_file():
            continue

        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("quality_target") != "independent_pathtracer_monte_carlo_mean":
                    continue

                label_rows.append({
                    "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
                    "sequence_id": row["sequence_id"], "state_schedule": row["state_schedule"],
                    "state_sha256": row["state_sha256"], "frame": int(row["frame"]),
                    "region_id": int(row["region_id"]), "age": float(row["cache_age"]),
                    "motion": float(row["motion_magnitude_mean"]),
                    "input_change": float(row["input_change_mean"]),
                    "gain_mse": float(row["gain_mse"]), "source_csv": str(path.resolve()),
                    "source_csv_sha256": sha256_file(path)
                })

    scenes = sorted({str(row["scene_id"]) for row in label_rows})
    required = {"Arcade", "Bunny", "CornellBox", *[x["scene_id"] for x in config["scenes"]["new"]]}
    missing = required - set(scenes)

    if missing:
        raise RuntimeError(f"Scene-disjoint FeaturePredictor labels are missing for {sorted(missing)}")

    model_dir = _output_root(config) / "checkpoints" / "feature_predictor_loso"
    model_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, dict] = {}
    fold_summary = []

    for test_scene in sorted(required):
        train_scenes = sorted(required - {test_scene})
        assert_scene_disjoint(train_scenes, [test_scene])
        fold_rows = [row for row in label_rows if row["scene_id"] in train_scenes]

        if not fold_rows or {row["scene_id"] for row in fold_rows} != set(train_scenes):
            raise RuntimeError(f"LOSO fold {test_scene} lacks labels from one or more training scenes")

        design_matrix = np.asarray([[r["age"], r["motion"], r["input_change"]] for r in fold_rows], dtype=float)
        y = np.asarray([r["gain_mse"] for r in fold_rows], dtype=float)
        predictor = RidgeFeaturePredictor.fit(design_matrix, y, alpha=1.0, feature_names=("age", "motion", "input_change"))
        label_hashes = sorted({row["source_csv_sha256"] for row in fold_rows})
        fold_fp = hashlib.sha256(json.dumps({
            "design": _design_fingerprint(config),
            "train_scenes": train_scenes, "test_scene": test_scene,
            "features": ["age", "motion", "input_change"], "alpha": 1.0,
            "training_label_source_sha256": label_hashes,
            "training_rows": len(fold_rows)
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        payload = {
            "schema": "final_extension_feature_predictor_loso_v1", "fold_fingerprint": fold_fp,
            "test_scene": test_scene, "training_scenes": train_scenes,
            "training_rows": len(fold_rows), "feature_names": ["age", "motion", "input_change"],
            "ridge_alpha": 1.0, "model": predictor.to_dict(),
            "training_label_csv_sha256": label_hashes,
            "parent_invalid_oracle_attempts_excluded": invalid
        }
        model_path = model_dir / f"test_{test_scene}.json"
        _atomic_json(model_path, payload)
        payload["path"] = str(model_path.resolve())
        payload["sha256"] = sha256_file(model_path)
        models[test_scene] = predictor.to_dict()
        fold_summary.append({
            "test_scene": test_scene, "training_scenes": train_scenes,
            "training_rows": len(fold_rows), "fingerprint": fold_fp,
            "model_path": str(model_path.resolve()), "model_sha256": sha256_file(model_path)
        })

    labels_path = model_dir / "training_labels_all_scenes.csv"
    _write_csv(labels_path, label_rows)
    manifest = {
        "schema": "final_extension_feature_predictor_loso_manifest_v1",
        "design_fingerprint": _design_fingerprint(config), "folds": fold_summary,
        "labels_csv": str(labels_path.resolve()), "labels_csv_sha256": sha256_file(labels_path),
        "scene_count": len(required)
    }
    _atomic_json(model_dir / "manifest.json", manifest)
    state["stages"]["feature_predictor_loso"] = {
        "status": "COMPLETE", "finished_utc": utc_now(),
        "fold_count": len(fold_summary), "training_scenes_per_fold": len(required) - 1,
        "labels_csv": str(labels_path.resolve()), "manifest": str((model_dir / "manifest.json").resolve())
    }
    _write_state(config, state)
    return models


def _verified_parent_high_units(
    config: dict,
    entries: dict[str, dict],
    state: dict,
) -> dict[tuple, dict]:
    parent_root = ROOT / "results" / config["experiment"]["parent_experiment_id"]
    state_path = parent_root / "checkpoints" / "run_state.json"

    if not state_path.is_file():
        return {}

    parent_state = json.loads(state_path.read_text(encoding="utf-8"))
    reused = {}
    wanted_scenes = {"Arcade", "Bunny", "CornellBox"}

    for dataset_id, entry in entries.items():
        if entry.get("scene_id") not in wanted_scenes:
            continue

        for policy, budget in (
                ("FullRUN", 1), ("AgeMotion", 1),
                ("AgeMotion", 4), ("AgeMotion", 8)
        ):
            for replicate in range(1, int(config["oidn"]["process_repetitions"]) + 1):
                unit_key = f"streaming_final_validation:{dataset_id}_{policy}_k{budget}_rep{replicate}"
                unit = parent_state.get("units", {}).get(unit_key, {})
                attempts = unit.get("attempts", [])
                latest_id = unit.get("latest_attempt_id")
                attempt = next((x for x in attempts if isinstance(x, dict) and x.get("attempt_id") == latest_id), None)

                if not isinstance(attempt, dict) or attempt.get("integrity_status") != "COMPLETE":
                    continue

                record_path = attempt.get("record_path")

                if not isinstance(record_path, str) or not record_path:
                    continue

                summary_path = Path(record_path)

                if not summary_path.is_file() or sha256_file(summary_path) != attempt.get("record_sha256"):
                    continue

                artifact_hashes = attempt.get("artifact_sha256", {})

                if not isinstance(artifact_hashes, dict):
                    continue

                if any(
                    not Path(path).is_file() or sha256_file(Path(path)) != digest
                    for path, digest in artifact_hashes.items()
                ):
                    continue

                try:
                    record = json.loads(summary_path.read_text(encoding="utf-8"))
                    job = json.loads((summary_path.parent / "job.json").read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue

                if (record.get("status") != "COMPLETE" or record.get("parity_validation", {}).get("status") != "PASS"
                    or record.get("implementation_variant") != "persistent_shape_slot_reuse_v1"
                    or job.get("quality") != _quality_enum("HIGH") or job.get("policy") != policy
                    or int(job.get("budget_regions", -1)) != budget or int(job.get("replicate", -1)) != replicate
                    or job.get("input_source_manifest_sha256") != entry["input_manifest_sha256"]
                    or list(map(int, job.get("frames", []))) != list(map(int, entry["frames"]))):
                    continue

                key = (dataset_id, "HIGH", policy, budget, replicate)
                reused[key] = {
                    "summary_path": str(summary_path.resolve()),
                    "summary_sha256": sha256_file(summary_path),
                    "artifact_sha256": artifact_hashes,
                    "job_sha256": sha256_file(summary_path.parent / "job.json"),
                    "status": "REUSED_VALID_PARENT_PROCESS_UNIT",
                    "timing_validity": "EXPLORATORY_WDDM",
                    "record": record
                }

    state["parent_reused"] = {
        "source_experiment": config["experiment"]["parent_experiment_id"],
        "status": "VALIDATED_BY_SUMMARY_AND_ARTIFACT_HASHES",
        "reuse_count": len(reused),
        "units": {"|".join(map(str, key)): {k: v for k, v in row.items() if k != "record"}
                  for key, row in reused.items()}
    }
    _write_state(config, state)
    return reused


def _extension_oracle_label_summaries(
    config: dict,
    state: dict,
    entries: dict[str, dict],
    runtime: dict,
) -> list[dict]:
    new_scenes = {row["scene_id"] for row in config["scenes"]["new"]}
    selected = [entry for entry in entries.values()
                if entry.get("scene_id") in new_scenes and entry.get("split") != "control"]
    summaries = []

    for entry in selected:
        summary, info = _run_predictor_oracle_labels(config, state, entry, runtime)

        if summary is None:
            raise RuntimeError(f"Predictor label generation failed for {entry['dataset_id']}: {info}")

        summaries.append(summary)
        state["progress"] = {
            "phase": "predictor_oracle_labels", "completed": len(summaries),
            "total": len(selected), "dataset_id": entry["dataset_id"],
            "updated_utc": utc_now()
        }
        _write_state(config, state)

    state["stages"]["predictor_oracle_labels"] = {
        "status": "COMPLETE", "finished_utc": utc_now(),
        "new_trajectory_count": len(summaries),
        "label_records": [x.get("regions_csv") for x in summaries]
    }
    _write_state(config, state)
    return summaries


def _frame_sample_set(entry: dict) -> list[int]:
    frames = list(map(int, entry["frames"]))

    if len(frames) > 20:
        return sorted({frames[0], 31, 32, 33, frames[-1]} & set(frames))

    return sorted({frames[0], 31, 32, 33, frames[-1]} & set(frames))


def repair_missing_hdr_flip(dataset_id: str | None = None) -> tuple[int, dict]:
    """Add missing official HDR-FLIP rows with a quality-only sequence replay.

    Existing timing records are preserved and remain the timing source.  The
    analysis-only replay is paired to the same sequence, policy, quality mode,
    seed and first process replicate; it is never counted as a timing run.
    """
    config = _load_config()
    _design_fingerprint(config)
    state = _read_state(config)
    previous_repair = state.get("stages", {}).get("hdr_flip_repair")
    repair_history = list(state.get("stages", {}).get("hdr_flip_repair_history", []))

    if previous_repair is not None:
        repair_history.append({
            **previous_repair,
        })

    entries, registry = _all_experiment_entries(config)
    available = {str(key): value for key, value in entries.items()}

    if dataset_id is None:
        target_ids = [key for key in available if "camera_cut" in key]
    else:
        target_ids = [str(dataset_id)]

    missing_ids = sorted(set(target_ids) - set(available))

    if missing_ids:
        raise FileNotFoundError(f"No validated dataset entries for HDR-FLIP repair: {missing_ids}")

    runtime = _base_runtime()
    repaired, already_complete, failures = [], [], []
    policies = [("FullRUN", 1), ("AgeMotion", 1)]
    for dsid in target_ids:
        entry = available[dsid]
        frames = list(map(int, entry["frames"]))

        for quality in map(str, config["oidn"]["quality_modes"]):
            for policy, budget in policies:
                unit_key = f"{dsid}__{quality}__{policy}_k{budget}__rep1"
                unit = state.get("units", {}).get("streaming", {}).get(unit_key, {})
                base_record = None

                for attempt in reversed(unit.get("attempts", [])):
                    summary_path = Path(attempt.get("summary_path", ""))

                    if not _valid_unit_record(summary_path, attempt.get("unit_fingerprint", "")):
                        continue

                    candidate = json.loads(summary_path.read_text(encoding="utf-8"))

                    if not candidate.get("analysis_only_quality", False):
                        base_record = candidate
                        break

                if not isinstance(base_record, dict):
                    failures.append({"unit_key": unit_key, "status": "BLOCKED_MISSING_VALID_BASE_RUN"})
                    continue

                from .reporting import _read_csv_rows

                quality_csv = Path(base_record["quality_log"])
                rows = _read_csv_rows(quality_csv) if quality_csv.is_file() else []

                if policy == "FullRUN":
                    complete = all(
                        any(
                            int(float(row.get("frame", -1))) == frame
                            and row.get("hdr_flip_mean") not in (None, "")
                            for row in rows
                        )
                        for frame in frames[1:]
                    )
                else:
                    complete = all(all(any(int(float(row.get("frame", -1))) == frame and
                                           str(row.get("halo_each_side_pixels")) == str(halo) and
                                           row.get("hdr_flip_mean") not in (None, "")
                                           for row in rows) for frame in frames[1:])
                                   for halo in config["oidn"]["regional_halo_each_side_pixels"])

                if complete:
                    already_complete.append(unit_key)
                    continue

                record, info = _run_worker_unit(
                    config,
                    state,
                    entry,
                    runtime,
                    policy,
                    budget,
                    quality,
                    1,
                    sample_frames=frames,
                    compute_hdr_flip=True,
                    analysis_only_quality=True,
                )

                if record is None:
                    failures.append(
                        {"unit_key": unit_key, "status": "FAILED_QUALITY_REPLAY", "failure": info.get("attempt", {}).get("failure")},
                    )
                else:
                    repaired.append({
                        "unit_key": unit_key,
                        "summary_path": record.get("stage_log", "").replace("streaming_timings.csv", "summary.json"),
                        "analysis_only_quality": True,
                        "timing_inclusion": "EXCLUDED"
                    })

    state["stages"]["hdr_flip_repair"] = {
        "status": "COMPLETE" if not failures else "INCOMPLETE",
        "finished_utc": utc_now(), "target_dataset_ids": target_ids,
        "quality_only_process_replays": len(repaired),
        "already_complete_units": already_complete,
        "repaired_units": repaired, "failures": failures,
        "metric": "NVIDIA HDR-FLIP v1.7; reference-derived exposure reused per comparison",
        "timing_policy": "analysis-only runs are excluded from timing summaries"
    }
    state["stages"]["hdr_flip_repair_history"] = repair_history
    _write_state(config, state)
    from .reporting import generate_extension_report
    report_code, report = generate_extension_report()
    result = {
        "status": "COMPLETE" if not failures and report_code == 0 else "INCOMPLETE",
        "target_dataset_ids": target_ids, "quality_only_process_replays": len(repaired),
        "already_complete_units": len(already_complete), "failures": failures,
        "report": report
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if result["status"] == "COMPLETE" else 2), result


def optix_doctor() -> dict:
    from .optix import optix_doctor as implementation
    return implementation()


def run_optix_technical_pilot(*, force: bool = False) -> tuple[int, dict]:
    from .optix import run_optix_technical_pilot as implementation
    return implementation(force=force)


def run_confirmatory_extension() -> tuple[int, dict]:
    config = _load_config()
    _validate_replay_hardware(config)
    design_fingerprint = _design_fingerprint(config)
    state = _read_state(config)
    entries, registry = _all_experiment_entries(config)
    required_ids = {item["dataset_id"] for item in _sequence_specs(config)}
    missing_dataset_ids = sorted(required_ids - set(registry.get("datasets", {})))
    state["stages"]["dataset_coverage"] = {
        "status": "COMPLETE" if not missing_dataset_ids else "INCOMPLETE",
        "expected_dataset_ids": sorted(required_ids), "validated_dataset_ids": sorted(registry.get("datasets", {})),
        "missing_dataset_ids": missing_dataset_ids, "updated_utc": utc_now()
    }
    _write_state(config, state)
    runtime = _base_runtime()
    oracle_summaries = _extension_oracle_label_summaries(config, state, entries, runtime)
    models = _fit_extension_loso_models(config, state, oracle_summaries)
    parent_reused = _verified_parent_high_units(config, entries, state)

    repetitions = int(config["oidn"]["process_repetitions"])
    quality_names = list(map(str, config["oidn"]["quality_modes"]))
    arm_defs = [
        ("FullRUN", 1), ("AgeMotion", 1), ("AgeMotion", 4),
        ("AgeMotion", 8), ("FeaturePredictor", 4)
    ]
    long_dataset_id = str(config["scenes"]["long_control"]["dataset_id"])
    short_entries = [row for key, row in entries.items() if key != long_dataset_id]
    long_entry = entries[long_dataset_id]
    work = []
    analysis_only = []

    for entry in short_entries:
        scene = str(entry["scene_id"])

        for quality_name in quality_names:
            for policy, budget in arm_defs:
                predictor_model = models.get(scene) if policy == "FeaturePredictor" else None

                if policy == "FeaturePredictor" and predictor_model is None:
                    raise RuntimeError(f"No scene-disjoint LOSO predictor model exists for {scene}")

                for replicate in range(1, repetitions + 1):
                    if (
                        quality_name == "HIGH"
                        and scene in {"Arcade", "Bunny", "CornellBox"}
                        and policy in {"FullRUN", "AgeMotion"}
                    ):
                        key = (entry["dataset_id"], quality_name, policy, budget, replicate)

                        if key in parent_reused:
                            if replicate == 1:
                                analysis_only.append((entry, policy, budget, quality_name, replicate, None, True))

                            continue

                    work.append((entry, policy, budget, quality_name, replicate, predictor_model, False))
    # The predeclared long control uses the same operating-point set but does
    # not enter the 16-frame cross-scene generalization summaries.
    for quality_name in quality_names:
        for policy, budget in arm_defs:
            predictor_model = models.get(str(long_entry["scene_id"])) if policy == "FeaturePredictor" else None

            if policy == "FeaturePredictor" and predictor_model is None:
                raise RuntimeError("The long control sequence has no scene-disjoint predictor model")

            for replicate in range(1, repetitions + 1):
                work.append((long_entry, policy, budget, quality_name, replicate, predictor_model, False))

    work.extend(analysis_only)
    random.Random(int(config["oidn"]["random_seed"])).shuffle(work)
    failures = []
    complete = 0

    for (
            index,
            (entry, policy, budget, quality_name, replicate, predictor_model, only_quality),
    ) in enumerate(work, start=1):
        compute_flip = replicate == 1
        sample_frames = _frame_sample_set(entry) if compute_flip else []
        record, info = _run_worker_unit(config, state, entry, runtime,
            policy, budget, quality_name, replicate,
            sample_frames=sample_frames, predictor_model=predictor_model,
            compute_hdr_flip=compute_flip, analysis_only_quality=only_quality)

        if record is None:
            failures.append({
                "dataset_id": entry["dataset_id"], "policy": policy,
                "budget": budget, "quality_mode": quality_name, "replicate": replicate,
                "analysis_only_quality": only_quality, "failure": info.get("attempt", {}).get("failure")
            })
        else:
            complete += 1

        if index == 1 or index % 10 == 0 or index == len(work):
            state["progress"] = {
                "phase": "streaming", "completed_units": index,
                "total_units": len(work), "successful_units": complete,
                "failed_units": len(failures), "last_unit": f"{entry['dataset_id']}:{quality_name}:{policy}:k{budget}:rep{replicate}",
                "updated_utc": utc_now()
            }
            _write_state(config, state)

            print(json.dumps(state["progress"], ensure_ascii=False), flush=True)

    state["stages"]["streaming"] = {
        "status": "COMPLETE" if not failures else "INCOMPLETE",
        "finished_utc": utc_now(), "scheduled_process_units": len(work),
        "successful_process_units": complete, "failed_process_units": failures,
        "parent_high_units_reused": len(parent_reused),
        "timing_validity": "EXPLORATORY_WDDM_OTHER_GPU_CONTEXTS_OBSERVED"
    }
    _write_state(config, state)
    from .reporting import generate_extension_report
    report_code, report_result = generate_extension_report()
    result = {
        "status": "COMPLETE" if not failures and report_code == 0 else "INCOMPLETE",
        "experiment_id": config["experiment"]["id"], "design_fingerprint": design_fingerprint,
        "fresh_process_units": len(work), "successful_process_units": complete,
        "failed_process_units": len(failures), "parent_high_units_reused": len(parent_reused),
        "feature_predictor_loso_folds": len(models), "timing_validity": "EXPLORATORY_WDDM",
        "report": report_result
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if result["status"] == "COMPLETE" else 2), result


def long_entry_id(config: dict) -> str:
    return str(config["scenes"]["long_control"]["dataset_id"])


def short_dataset_ids(config: dict) -> list[str]:
    return [item["dataset_id"] for item in _sequence_specs(config)]


def quality_names_from_config(config: dict) -> list[str]:
    return list(map(str, config["oidn"]["quality_modes"]))


def status() -> dict:
    config = _load_config()

    try:
        design_fingerprint = _design_fingerprint(config)
        state = _read_state(config)
        status_value = "READY" if not state.get("stages") else "IN_PROGRESS"
        result = {
            "status": status_value, "experiment_id": config["experiment"]["id"],
            "design_fingerprint": design_fingerprint,
            "stages": state.get("stages", {}), "units": state.get("units", {})
        }
    except Exception as exc:
        result = {"status": "BLOCKED", "error_type": type(exc).__name__, "error": str(exc)}

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research.py final-extension")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="Show extension run state and current design fingerprint")
    sub.add_parser("prepare-assets", help="Generate/check the project-authored extension assets")
    data = sub.add_parser(
        "data",
        help="Generate and validate extension datasets through the registered Falcor worker",
    )
    data.add_argument("--dataset-id", action="append")
    data.add_argument("--retry-failed", action="store_true",
        help="Explicitly retry a dataset after preserved failed attempts; reuse a fully validated partial 1-SPP input capture when possible")
    run = sub.add_parser("run", help="Run the configured six-scene extension")
    run.add_argument("--pilot-only", action="store_true")
    flip_repair = sub.add_parser(
        "repair-hdr-flip",
        help="Replay missing HDR-FLIP quality metrics; exclude these runs from timing summaries",
    )
    flip_repair.add_argument("--dataset-id", action="append")
    sub.add_parser(
        "optix-doctor",
        help="Inspect the installed OptiX SDK/runtime without changing the environment",
    )
    sub.add_parser(
        "optix-audit",
        help="Audit the existing OptiX integration and regenerate cross-denoiser status reports",
    )
    sub.add_parser(
        "optix-backend-doctor",
        help="Build and initialize the standalone OptiX backend without running a benchmark",
    )
    optix_pilot = sub.add_parser(
        "optix-pilot",
        help="Run the fixed full-frame OptiX technical pilot on existing inputs",
    )
    optix_pilot.add_argument(
        "--force",
        action="store_true",
        help="Repeat the pilot while retaining the prior attempt",
    )
    standalone_pilot = sub.add_parser(
        "optix-standalone-pilot",
        help="Run the hash-verified two-scene OptiX regional numerical pilot",
    )
    standalone_pilot.add_argument(
        "--force",
        action="store_true",
        help="Retain and repeat the pilot attempt",
    )
    standalone_pilot.add_argument("--strict-original-hardware", action="store_true",
        help="Require the reference RTX 5060 Ti, driver 617.42, and no other visible NVIDIA GPU")
    sub.add_parser(
        "cross-denoiser-report",
        help="Regenerate the cross-denoiser protocol, pairing table, and validation reports",
    )
    sub.add_parser("report", help="Regenerate extension tables and report from completed checkpoints")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = _load_config()
    _design_fingerprint(config)

    if args.action == "status":
        status()
        return 0

    if args.action == "prepare-assets":
        assets = prepare_assets()

        print(json.dumps({"status": "COMPLETE", "asset_manifest": assets}, indent=2, ensure_ascii=False))
        return 0

    if args.action == "data":
        return generate_data(args.dataset_id, retry_failed=args.retry_failed)[0]

    if args.action == "repair-hdr-flip":
        code = 0

        for item in args.dataset_id or [None]:
            item_code, _ = repair_missing_hdr_flip(item)
            code = max(code, item_code)

        return code

    if args.action == "optix-doctor":
        result = optix_doctor()

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] != "BLOCKED" else 2

    if args.action == "optix-backend-doctor":
        from ..denoiser_comparison.optix_study import backend_doctor
        result = backend_doctor()

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") == "READY" else 2

    if args.action == "optix-standalone-pilot":
        from ..denoiser_comparison.optix_study import run_optix_standalone_pilot
        code, result = run_optix_standalone_pilot(force=args.force,
            strict_original_hardware=args.strict_original_hardware)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return code

    if args.action == "optix-audit":
        from ..denoiser_comparison.reporting import generate_cross_denoiser_completion_reports
        result = generate_cross_denoiser_completion_reports()

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") != "BLOCKED_REPORT_GENERATION" else 2

    if args.action == "optix-pilot":
        code, result = run_optix_technical_pilot(force=args.force)

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return code

    if args.action == "cross-denoiser-report":
        from ..denoiser_comparison.reporting import generate_cross_denoiser_completion_reports
        result = generate_cross_denoiser_completion_reports()

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") != "BLOCKED_REPORT_GENERATION" else 2

    if args.action == "report":
        from .reporting import generate_extension_report
        code, extension_result = generate_extension_report()
        from ..denoiser_comparison.reporting import generate_cross_denoiser_completion_reports
        cross_result = generate_cross_denoiser_completion_reports()

        print(
            json.dumps(
                {"extension": extension_result, "cross_denoiser": cross_result},
                indent=2,
                ensure_ascii=False,
            ),
        )
        return code

    if args.action == "run":
        if args.pilot_only:
            specs = _sequence_specs(config)
            code, _ = generate_data([specs[0]["dataset_id"]])

            if code:
                return code

            return run_pilot()[0]

        code, generation = generate_data()

        if code:
            print(json.dumps({
                "notice": "Some predeclared input/reference units are blocked; continuing with hash-validated registered data.",
                "generation_status": generation.get("status"),
                "failures": generation.get("failures", [])
            }, indent=2, ensure_ascii=False), flush=True)

            try:
                registry = _registry(config)
            except (OSError, ValueError, TypeError, KeyError):
                return code

            if not registry.get("datasets"):
                return code
        # The full matrix requires the pilot; hash-valid dataset units
        # continue even if an independent trajectory is explicitly blocked.
        return run_confirmatory_extension()[0]

    return 2


# Public names are used by companion workflows that assemble these jobs.
all_experiment_entries = _all_experiment_entries
atomic_json = _atomic_json
base_runtime = _base_runtime
compute_design_fingerprint = _design_fingerprint
latest_valid_streaming_records = _latest_valid_streaming_records
load_config = _load_config
output_root = _output_root
read_state = _read_state
regions_payload = _regions_payload
load_registry = _registry
registry_entry = _registry_entry
run_worker_unit = _run_worker_unit
runtime_paths = _runtime_paths
sequence_specs = _sequence_specs
validate_replay_hardware = _validate_replay_hardware
build_worker_job = _worker_job
write_csv = _write_csv
write_state = _write_state
