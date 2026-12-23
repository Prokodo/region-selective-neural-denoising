import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from ...analysis.metrics import image_metrics
from ...core.io import atomic_write_json_sorted as _atomic_json, sha256_file
from ...core.hardware import (
    gpu_execution_fingerprint,
    probe_nvidia_devices,
    validate_gpu_policy,
)
from ...data.catalog import resolve_path
from ...data.generation import write_pfm_atomic
from ...data.geometry import Rect, Region
from ...denoising.backends import (
    BackendConfig,
    OptixStandaloneBackend,
    build_optix_native_backend,
)
from ...denoising.hdr_flip import evaluate_hdr_flip
from ...denoising.native_runtime import read_pfm


ROOT = Path(__file__).resolve().parents[4]
EXTENSION = ROOT / "results" / "six_scene_cohort"
REGISTRY_PATH = EXTENSION / "datasets" / "dataset_registry.json"
PILOT_ROOT = ROOT / "runs/benchmark/optix_study"


def _render_report(summary: dict) -> str:
    hardware = summary.get("hardware_identity") or {}
    devices = hardware.get("devices") if isinstance(hardware, dict) else None
    device_names = [
        str(device.get("name") or device.get("device_name") or "unknown")
        for device in devices or []
        if isinstance(device, dict)
    ]
    inventory = ", ".join(device_names) if device_names else "not recorded"

    backend = summary.get("backend")
    backend_name = "unknown"

    if isinstance(backend, dict):
        backend_name = str(backend.get("backend_id") or backend.get("name") or backend_name)

    return "\n".join(
        (
            "# OptiX standalone pilot",
            "",
            f"**Status:** `{summary.get('status', 'UNKNOWN')}`",
            f"**GPU inventory:** {inventory}",
            f"backend selected `{backend_name}`",
            "",
        )
    )



def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _load_registered_frame(dataset_id: str, frame: int) -> tuple[dict, dict, dict]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    entry = registry["datasets"][dataset_id]
    manifest_path = resolve_path(ROOT, entry["input_manifest"])
    if not manifest_path.is_file() or sha256_file(manifest_path) != entry.get("input_manifest_sha256"):
        raise ValueError(f"Input manifest hash mismatch for {dataset_id}: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame_record = manifest.get("frames", {}).get(str(frame))
    if not frame_record:
        raise ValueError(f"Frame {frame} is absent from the registered manifest for {dataset_id}")
    if (
        manifest.get("reference_kind") != "independent_pathtracer_monte_carlo_mean"
        or not manifest.get("independent_reference_available")
    ):
        raise ValueError(f"Dataset {dataset_id} has no registered independent PathTracer reference")
    arrays: dict[str, np.ndarray] = {}
    verified_files: dict[str, dict] = {}
    for channel in ("color", "albedo", "normal", "reference"):
        item = frame_record.get("outputs", {}).get(channel)
        if not item:
            raise ValueError(f"Missing registered {channel} output for {dataset_id} frame {frame}")
        path = resolve_path(ROOT, item["path"])
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Registered {channel} file is missing or has a hash mismatch: {path}")
        image = read_pfm(path)
        expected_shape = (int(entry["resolution"][1]), int(entry["resolution"][0]), 3)
        if image.shape != expected_shape or not np.isfinite(image).all():
            raise ValueError(
                f"Invalid {channel} shape or values in {path}: "
                f"{image.shape}, expected {expected_shape}"
            )
        arrays[channel] = image
        verified_files[channel] = {"path": str(path.resolve()), "sha256": item["sha256"]}
    return entry, arrays, {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "frame_record": frame_record,
        "files": verified_files,
    }


def _regions(width: int, height: int) -> list[Region]:
    regions = []
    for y in range(0, height, 160):
        for x in range(0, width, 160):
            region_id = len(regions)
            core = Rect(x, y, min(160, width - x), min(160, height - y))
            regions.append(Region(region_id, core, core))
    return regions


def _metric_record(image: np.ndarray, reference: np.ndarray, flip_parameters: dict | None = None) -> dict:
    result = image_metrics(image, reference)
    flip = evaluate_hdr_flip(reference, image, ppd=67.0, parameters=flip_parameters)
    return {
        "hdr_mse": result["mse"],
        "hdr_rmse": result["rmse"],
        "hdr_max_abs": result["max_abs"],
        "hdr_flip_mean": flip["mean"],
        "hdr_flip_parameters": flip["parameters"],
    }


def _artifacts(root: Path) -> list[dict]:
    excluded = {"optix_standalone_summary.json", "optix_standalone_validation.metadata.json"}
    return [
        {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in excluded
    ]


def _standalone_pilot_hardware_policy(*, strict_original_hardware: bool = False) -> dict:
    if not strict_original_hardware:
        return {"device_policy": "compatible_any"}
    runner_config = yaml.safe_load((ROOT / "configs/benchmark/runner.yaml").read_text(encoding="utf-8"))
    reference = runner_config["hardware"]
    return {
        "device_policy": "strict_identity",
        "expected_device": str(reference["reference_device"]),
        "expected_driver": str(reference["reference_driver"]),
        "forbid_other_gpus": True,
    }


def run_optix_standalone_pilot(*, force: bool = False, strict_original_hardware: bool = False) -> tuple[int, dict]:
    """Run small hash-verified, two-scene numerical validation on existing images."""
    devices = probe_nvidia_devices()
    hardware_policy = _standalone_pilot_hardware_policy(strict_original_hardware=strict_original_hardware)
    hardware_decision = validate_gpu_policy(hardware_policy, devices)
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected_device_ordinal = 0
    hardware_fingerprint = gpu_execution_fingerprint(
        devices,
        cuda_visible_devices=cuda_visible_devices,
        selected_device_ordinal=selected_device_ordinal,
    )
    backend_build = build_optix_native_backend()
    out_root = PILOT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    design = {
        "schema": "optix_standalone_pilot_v1",
        "datasets": [
            "extension_hf_geometry_lateral_pan", "extension_glossy_materials_lateral_pan"
        ],
        "frames": [24, 25],
        "core_size": [160, 160],
        "budgets": [1, 4],
        "core_ids_k1": [0],
        "core_ids_k4": [0, 5, 18, 23],
        "model": "OPTIX_DENOISER_MODEL_KIND_AOV", "guides": ["albedo", "world-space normal"],
        "context": "SDK overlapWindowSizeInPixels returned by ComputeMemoryResources",
        "timing": "not measured"
    }
    manifest_hashes = {}
    for dataset_id in design["datasets"]:
        entry, _, data_meta = _load_registered_frame(dataset_id, 24)
        manifest_hashes[dataset_id] = data_meta["manifest_sha256"]
    fingerprint_payload = {
        "design": design,
        "manifests": manifest_hashes,
        "hardware_identity": devices,
        "hardware_fingerprint": hardware_fingerprint,
        "hardware_policy": hardware_policy,
        "cuda_visible_devices": cuda_visible_devices,
        "selected_device_ordinal": selected_device_ordinal,
        "backend_source_sha256": backend_build["source_sha256"],
        "study_source_sha256": sha256_file(Path(__file__)),
        "backend_python_source_sha256": sha256_file(ROOT / "src/research_pipeline/denoising/backends.py"),
        "hdr_flip_source_sha256": sha256_file(ROOT / "src/research_pipeline/denoising/hdr_flip.py"),
        "backend_executable_sha256": backend_build["executable_sha256"],
        "optix_header_sha256": backend_build["optix_header_sha256"]
    }
    fingerprint_payload_json = json.dumps(
        fingerprint_payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(fingerprint_payload_json.encode()).hexdigest()
    if not force:
        for summary_path in sorted(out_root.glob("attempt_*/optix_standalone_summary.json"), reverse=True):
            try:
                previous = json.loads(summary_path.read_text(encoding="utf-8"))
                if (
                    previous.get('fingerprint') == fingerprint
                    and all(
                    Path(item['path']).is_file() and sha256_file(Path(item['path'])) == item['sha256']
                    for item in previous.get('artifacts', [])
                )
                ):
                    _atomic_json(
                        summary_path.parent / "optix_standalone_validation.metadata.json",
                        {
                            "status": previous["status"],
                            "fingerprint": fingerprint,
                            "summary_sha256": sha256_file(summary_path),
                            "artifacts": _artifacts(summary_path.parent),
                        },
                    )
                    return 0, {
                        "status": previous["status"],
                        "resumed": True,
                        "summary_path": str(summary_path.resolve()),
                        "fingerprint": fingerprint,
                        "unit_count": len(previous.get("units", [])),
                    }
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
    attempt = out_root / ("attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    attempt.mkdir(parents=True, exist_ok=False)
    (attempt / "outputs").mkdir()
    log_path = attempt / "optix_stderr.log"
    units: list[dict] = []
    full_rows: list[dict] = []
    core_rows: list[dict] = []
    core_details: list[dict] = []
    full_repeatability: list[dict] = []
    fresh_process_repeatability: list[dict] = []
    preserved_checks: list[dict] = []
    backend_meta = None
    failure = None
    backend: OptixStandaloneBackend | None = None
    try:
        backend = OptixStandaloneBackend(
            backend_build["executable"],
            stderr_log=log_path,
        )
        backend.initialize(BackendConfig(width=960, height=540, tile_width=160, tile_height=160))
        backend_meta = backend.metadata
        if not any(item["name"] == backend_meta.get("device") for item in devices):
            raise RuntimeError(f"OptiX selected a GPU outside the recorded inventory: {backend_meta.get('device')}")
        current_hardware_fingerprint = gpu_execution_fingerprint(
            probe_nvidia_devices(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            selected_device_ordinal=selected_device_ordinal,
        )
        if current_hardware_fingerprint != hardware_fingerprint:
            raise RuntimeError("GPU inventory changed after OptiX initialization")
        region_grid = _regions(960, 540)
        by_id = {region.region_id: region for region in region_grid}
        chosen = {
            1: [by_id[0]],
            4: [by_id[int(core_id)] for core_id in design["core_ids_k4"]],
        }
        for dataset_id in design["datasets"]:
            entry24, frame24, source24 = _load_registered_frame(dataset_id, 24)
            entry25, frame25, source25 = _load_registered_frame(dataset_id, 25)
            if entry24["input_manifest_sha256"] != entry25["input_manifest_sha256"]:
                raise ValueError(f"Manifest changed within dataset {dataset_id}")
            full24 = backend.denoise_full(
                frame24["color"], frame24["albedo"], frame24["normal"]
            )
            full25 = backend.denoise_full(
                frame25["color"], frame25["albedo"], frame25["normal"]
            )
            full25_repeat = backend.denoise_full(
                frame25["color"], frame25["albedo"], frame25["normal"]
            )
            repeat_delta = np.asarray(full25, np.float64) - np.asarray(full25_repeat, np.float64)
            repeat_row = {
                "dataset_id": dataset_id,
                "max_abs_repeat_difference": float(np.max(np.abs(repeat_delta))),
                "mse_repeat_difference": float(np.mean(np.square(repeat_delta))),
                "bitwise_equal": bool(np.array_equal(full25, full25_repeat)),
            }
            full_repeatability.append(repeat_row)
            scene_id = str(entry25["scene_id"])
            scene_dir = attempt / "outputs" / dataset_id
            scene_dir.mkdir(parents=True)
            full24_path = scene_dir / "frame0024_fullrun.pfm"
            full25_path = scene_dir / "frame0025_fullrun.pfm"
            write_pfm_atomic(full24_path, np.asarray(full24, dtype=np.float32))
            write_pfm_atomic(full25_path, np.asarray(full25, dtype=np.float32))
            flip_reference = evaluate_hdr_flip(
                frame25["reference"], frame25["reference"], ppd=67.0
            )
            flip_parameters = flip_reference["parameters"]
            full25_metrics = _metric_record(full25, frame25["reference"], flip_parameters)
            full_flip = evaluate_hdr_flip(
                frame25["reference"],
                full25,
                ppd=67.0,
                parameters=flip_parameters,
            )
            full_rows.append(
                {
                    "scene_id": scene_id,
                    "dataset_id": dataset_id,
                    "frame": 25,
                    **full25_metrics,
                    "status": "VALIDATED_REFERENCE",
                },
            )
            for budget, regions in chosen.items():
                regional = backend.denoise_regions(
                    frame25["color"],
                    frame25["albedo"],
                    frame25["normal"],
                    regions,
                    full24,
                )
                mask = np.zeros((540, 960), dtype=bool)
                for region in regions:
                    core = region.core_rect
                    mask[core.y:core.y + core.height, core.x:core.x + core.width] = True
                outside_equal = bool(np.array_equal(regional[~mask], full24[~mask]))
                if not outside_equal:
                    raise RuntimeError(
                        "Selected-core cache preservation failed for "
                        f"{dataset_id}, K={budget}"
                    )
                core_diff = np.asarray(regional[mask], np.float64) - np.asarray(full25[mask], np.float64)
                core_mse = float(np.mean(np.square(core_diff)))
                core_max = float(np.max(np.abs(core_diff)))
                metrics = _metric_record(regional, frame25["reference"], flip_parameters)
                regional_flip = evaluate_hdr_flip(
                    frame25["reference"],
                    regional,
                    ppd=67.0,
                    parameters=flip_parameters,
                )
                label = f"frame0025_regions_k{budget}"
                regional_path = scene_dir / f"{label}.pfm"
                write_pfm_atomic(regional_path, np.asarray(regional, dtype=np.float32))
                diff_map = np.zeros_like(regional, dtype=np.float32)
                diff_map[mask] = np.abs(regional[mask] - full25[mask])
                diff_path = scene_dir / f"{label}_vs_fullrun_core_absdiff.pfm"
                write_pfm_atomic(diff_path, diff_map)
                cache_diff = np.zeros_like(regional, dtype=np.float32)
                cache_diff[~mask] = np.abs(regional[~mask] - full24[~mask])
                cache_diff_path = scene_dir / f"{label}_unselected_cache_check.pfm"
                write_pfm_atomic(cache_diff_path, cache_diff)
                mask_rgb = np.repeat(mask[..., None].astype(np.float32), 3, axis=2)
                mask_path = scene_dir / f"{label}_selected_core_mask.pfm"
                write_pfm_atomic(mask_path, mask_rgb)
                for region in regions:
                    core = region.core_rect
                    ys = slice(core.y, core.y + core.height)
                    xs = slice(core.x, core.x + core.width)
                    delta = (
                        np.asarray(regional[ys, xs], np.float64)
                        - np.asarray(full25[ys, xs], np.float64)
                    )
                    core_mse_one = float(np.mean(np.square(delta)))
                    core_ref_metrics = image_metrics(regional[ys, xs], frame25["reference"][ys, xs])
                    full_core_ref_metrics = image_metrics(full25[ys, xs], frame25["reference"][ys, xs])
                    core_details.append({
                        "scene_id": scene_id,
                        "dataset_id": dataset_id,
                        "sequence_id": entry25["sequence_id"],
                        "frame": 25,
                        "budget_regions": budget,
                        "region_id": region.region_id,
                        "core_rect": json.dumps([core.x, core.y, core.width, core.height]),
                        "mse_vs_fullrun": core_mse_one,
                        "max_abs_vs_fullrun": float(np.max(np.abs(delta))),
                        "hdr_mse_vs_reference": core_ref_metrics["mse"],
                        "hdr_rmse_vs_reference": core_ref_metrics["rmse"],
                        "fullrun_hdr_mse_vs_reference": full_core_ref_metrics["mse"],
                        "fullrun_hdr_rmse_vs_reference": full_core_ref_metrics["rmse"],
                        "regional_minus_fullrun_core_hdr_rmse": (
                            core_ref_metrics["rmse"] - full_core_ref_metrics["rmse"]
                        ),
                        "hdr_flip_vs_reference": float(np.mean(regional_flip["error_map"][ys, xs])),
                        "fullrun_hdr_flip_vs_reference": float(np.mean(full_flip["error_map"][ys, xs])),
                        "reference_sha256": source25["files"]["reference"]["sha256"],
                        "quality_validity": "VALIDATED_REFERENCE",
                    })
                updated_pixels = int(mask.sum())
                row = {
                    "scene_id": scene_id,
                    "dataset_id": dataset_id,
                    "sequence_id": entry25["sequence_id"],
                    "frame": 25,
                    "budget_regions": budget,
                    "region_ids": ",".join(str(region.region_id) for region in regions),
                    "core_rects": json.dumps(
                        [
                            [
                                region.core_rect.x,
                                region.core_rect.y,
                                region.core_rect.width,
                                region.core_rect.height,
                            ]
                            for region in regions
                        ],
                    ),
                    "updated_pixels": updated_pixels,
                    "outside_core_cache_exact": outside_equal,
                    "core_mse_vs_fullrun": core_mse,
                    "core_rmse_vs_fullrun": float(np.sqrt(core_mse)),
                    "core_max_abs_vs_fullrun": core_max,
                    **metrics,
                    "reference_sha256": source25["files"]["reference"]["sha256"],
                    "input_manifest_sha256": source25["manifest_sha256"],
                    "quality_validity": "VALIDATED_REFERENCE",
                }
                units.append(row)
                core_rows.append(row)
                preserved_checks.append({
                    "dataset_id": dataset_id,
                    "budget_regions": budget,
                    "outside_core_cache_exact": outside_equal,
                    "unselected_changed_pixels": 0 if outside_equal else -1,
                    "updated_pixels": updated_pixels,
                })
        backend.synchronize()
        backend.close()
        for dataset_id in design["datasets"]:
            entry, frame25, _ = _load_registered_frame(dataset_id, 25)
            expected_path = attempt / "outputs" / dataset_id / "frame0025_fullrun.pfm"
            expected = read_pfm(expected_path)
            fresh = OptixStandaloneBackend(
                backend_build["executable"],
                stderr_log=attempt / f"fresh_{dataset_id}_stderr.log",
            )
            try:
                fresh.initialize(
                    BackendConfig(width=960, height=540, tile_width=160, tile_height=160)
                )
                actual = fresh.denoise_full(
                    frame25["color"], frame25["albedo"], frame25["normal"]
                )
                delta = np.asarray(expected, np.float64) - np.asarray(actual, np.float64)
                fresh_process_repeatability.append({
                    "dataset_id": dataset_id,
                    "scene_id": str(entry["scene_id"]),
                    "max_abs_fresh_process_difference": float(np.max(np.abs(delta))),
                    "mse_fresh_process_difference": float(np.mean(np.square(delta))),
                    "bitwise_equal": bool(np.array_equal(expected, actual)),
                    "validity": "NUMERICAL_TECHNICAL_VALIDATION"
                })
                fresh.synchronize()
            finally:
                fresh.close()
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        if backend is not None:
            try:
                backend.close()
            except (RuntimeError, OSError):
                pass

    repeatability_passed = (
        len(units) == 4
        and all(row["bitwise_equal"] for row in full_repeatability)
        and len(fresh_process_repeatability) == 2
        and all(row["bitwise_equal"] for row in fresh_process_repeatability)
    )
    status = "COMPLETE" if failure is None and repeatability_passed else "INCONCLUSIVE"
    if failure is not None:
        status = "BLOCKED"
    _write_csv(attempt / "optix_standalone_full_quality.csv", full_rows)
    _write_csv(attempt / "optix_standalone_region_quality.csv", core_rows)
    _write_csv(attempt / "optix_standalone_per_core.csv", core_details)
    _write_csv(attempt / "optix_standalone_repeatability.csv", full_repeatability)
    _write_csv(attempt / "optix_standalone_fresh_process_repeatability.csv", fresh_process_repeatability)
    _write_csv(attempt / "optix_standalone_cache_preservation.csv", preserved_checks)
    summary = {
        "schema": "optix_standalone_pilot_summary_v1", "status": status,
        "experiment_id": "denoising_extension_six_scene_20261107",
        "fingerprint": fingerprint, "design": design, "design_payload": fingerprint_payload,
        "hardware_identity": {
            "devices": devices, "fingerprint": hardware_fingerprint,
            "cuda_visible_devices": cuda_visible_devices,
            "decision": hardware_decision,
            "selected_device_ordinal": selected_device_ordinal
        },
        "hardware_policy": hardware_policy,
        "software_environment": {
            "python": sys.version.split()[0], "platform": sys.platform,
            "backend_source_sha256": backend_build["source_sha256"],
            "shared_library_sha256": backend_build["shared_library_sha256"],
            "executable_sha256": backend_build["executable_sha256"]
        },
        "backend_build": {key: value for key, value in backend_build.items()
                          if key not in ("configure_stdout", "build_stdout")},
        "backend": backend_meta, "units": units, "core_details": core_details,
        "full_frame_quality": full_rows,
        "full_repeatability": full_repeatability,
        "fresh_process_repeatability": fresh_process_repeatability,
        "cache_preservation": preserved_checks,
        "request_count": 12,
        "full_repeatability_count": len(full_repeatability),
        "full_repeatability_pass_count": sum(r["bitwise_equal"] for r in full_repeatability),
        "fresh_process_repeatability_count": len(fresh_process_repeatability),
        "fresh_process_repeatability_pass_count": sum(r["bitwise_equal"] for r in fresh_process_repeatability),
        "cache_preservation_count": len(preserved_checks),
        "cache_preservation_pass_count": sum(r["outside_core_cache_exact"] for r in preserved_checks),
        "timing_validity": "NOT_MEASURED", "error": failure,
        "created_utc": datetime.now(timezone.utc).isoformat()
    }
    summary_path = attempt / "optix_standalone_summary.json"
    _atomic_json(summary_path, summary)
    artifacts = _artifacts(attempt)
    summary["artifacts"] = artifacts
    _atomic_json(summary_path, summary)
    _atomic_json(attempt / "optix_standalone_validation.metadata.json", {
        "status": status, "fingerprint": fingerprint,
        "summary_sha256": sha256_file(summary_path), "artifacts": _artifacts(attempt)
    })
    return (0 if status == "COMPLETE" else 2), {
        "status": status, "attempt_dir": str(attempt.resolve()),
        "summary_path": str(summary_path.resolve()), "fingerprint": fingerprint,
        "unit_count": len(units), "error": failure
    }


def backend_doctor() -> dict:
    build = build_optix_native_backend()
    backend = OptixStandaloneBackend(build["executable"], stderr_log=ROOT / "tmp" / "optix_backend_doctor.log")
    backend.initialize(BackendConfig(960, 540, 160, 160))
    result = {
        "status": "READY", "backend": backend.metadata, "build": {
            key: value for key, value in build.items() if key not in ("configure_stdout", "build_stdout")}
    }
    backend.close()
    return result
