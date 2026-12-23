import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from ...core.io import sha256_file, utc_now

import cv2
import numpy as np

from .confirmatory import (
    ROOT,
    atomic_json as _atomic_json,
    compute_design_fingerprint as _design_fingerprint,
    load_config as _load_config,
    output_root as _output_root,
    read_state as _read_state,
    load_registry as _registry,
    runtime_paths as _runtime_paths,
    validate_replay_hardware as _validate_replay_hardware,
    write_csv as _write_csv,
    write_state as _write_state,
)
from ...denoising.native_runtime import nvidia_snapshot
from ...data.generation import capture_one_seed, read_exr_rgb
from ...denoising.hdr_flip import evaluate_hdr_flip
from ...denoising.native_runtime import read_pfm


def optix_doctor() -> dict:
    """Inspect the installed OptiX toolchain without changing drivers or SDKs."""

    config = _load_config()
    _validate_replay_hardware(config)
    out = _output_root(config)
    sdk_root = ROOT / "vendor" / "Falcor" / "external" / "packman" / "optix"
    header = sdk_root / "include" / "optix.h"
    plugin = (
        ROOT
        / "vendor"
        / "Falcor"
        / "build"
        / "windows-vs2022"
        / "bin"
        / "Release"
        / "plugins"
        / "OptixDenoiser.dll"
    )
    runtime_bin, mogwai, native_script = _runtime_paths()
    header_text = header.read_text(encoding="utf-8", errors="replace") if header.is_file() else ""
    version_match = re.search(r"#define\s+OPTIX_VERSION\s+(\d+)", header_text)
    optix_version = int(version_match.group(1)) if version_match else None
    nvcc = shutil.which("nvcc")
    nvcc_output = None

    if nvcc:
        result = subprocess.run(
            [nvcc, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        nvcc_output = (result.stdout + result.stderr).strip()

    windows_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    runtime_candidates = [windows_root / "System32" / "nvoptix.dll"]
    driver_store = windows_root / "System32" / "DriverStore" / "FileRepository"

    if driver_store.is_dir():
        runtime_candidates.extend(driver_store.glob("*/nvoptix.dll"))

    runtime_dll = next((path for path in runtime_candidates if path.is_file()), None)
    runtime_version = None

    if runtime_dll:
        escaped = str(runtime_dll).replace("'", "''")
        version_result = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                f"(Get-Item -LiteralPath '{escaped}').VersionInfo.ProductVersion"
            ],
            capture_output=True, text=True, timeout=30, check=False)
        runtime_version = version_result.stdout.strip() or None

    snapshot = nvidia_snapshot()
    sdk_license = sdk_root / "license_info.txt"
    sdk_eula = sdk_root / "OptiX_EndUserLicense.pdf"
    required_present = all(
        path.is_file()
        for path in (header, plugin, mogwai, native_script, runtime_dll or Path(""))
    )
    sdk_major_minor = (optix_version // 10000, (optix_version % 10000) // 100) if optix_version else None
    report = {
        "schema": "cross_denoiser_optix_doctor_v1",
        "experiment_id": config["experiment"]["id"],
        "status": "READY_FOR_FULLFRAME_TECHNICAL_PILOT" if required_present else "BLOCKED",
        "optix_sdk": {
            "root": str(sdk_root.resolve()), "header": str(header.resolve()) if header.exists() else None,
            "header_version_integer": optix_version,
            "version": (
                ".".join(map(str, sdk_major_minor))
                if sdk_major_minor
                else None
            ),
            "preferred_version": "9.1",
            "preferred_version_available": bool(sdk_major_minor == (9, 1)),
            "license_info_present": sdk_license.is_file(), "eula_present": sdk_eula.is_file(),
            "redistribution": "SDK files are local licensed dependencies and are not added to the reproduction package."
        },
        "cuda": {"nvcc": nvcc, "version_output": nvcc_output},
        "runtime": {
            "nvoptix_dll": str(runtime_dll.resolve()) if runtime_dll else None,
            "file_version": runtime_version, "sha256": sha256_file(runtime_dll) if runtime_dll else None
        },
        "driver_and_gpu_snapshot": snapshot,
        "falcor": {
            "mogwai": str(mogwai.resolve()), "mogwai_sha256": sha256_file(mogwai),
            "runtime_bin": str(runtime_bin.resolve()),
            "optix_plugin": str(plugin.resolve()) if plugin.is_file() else None,
            "optix_plugin_sha256": sha256_file(plugin) if plugin.is_file() else None,
            "capture_script": str(native_script.resolve()), "capture_script_sha256": sha256_file(native_script)
        },
        "timing_validity": "EXPLORATORY_WDDM",
    }
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    _atomic_json(reports / "optix_environment.json", report)
    return report


def run_optix_technical_pilot(*, force: bool = False) -> tuple[int, dict]:
    """Run a three-frame, full-frame OptiX diagnostic on an existing 1-SPP sequence."""

    config = _load_config()
    _validate_replay_hardware(config)
    design_fingerprint = _design_fingerprint(config)
    state = _read_state(config)
    out = _output_root(config)
    env_report = optix_doctor()

    if env_report["status"] != "READY_FOR_FULLFRAME_TECHNICAL_PILOT":
        return 2, {
            "status": "BLOCKED",
            "reason": "Required local OptiX/Falcor files are missing",
            "doctor": env_report,
        }

    registry = _registry(config)
    dataset_id = "extension_hf_geometry_lateral_pan"
    entry = registry.get("datasets", {}).get(dataset_id)

    if not entry or not entry.get("independent_reference_available"):
        return 2, {"status": "BLOCKED", "reason": f"No hash-validated independent-reference dataset {dataset_id}"}

    manifest_path = Path(entry["input_manifest"])

    if sha256_file(manifest_path) != entry.get("input_manifest_sha256"):
        raise ValueError(f"Input manifest hash mismatch: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames = [24, 25, 26]

    for frame in frames:
        if str(frame) not in manifest.get("frames", {}):
            raise ValueError(f"Pilot frame {frame} is absent from the validated input manifest")

    first_source = Path(manifest["frames"][str(frames[0])]["source_file_paths"]["color"])
    source_config_path = first_source.parents[1] / "capture_config.json"
    source_capture = json.loads(source_config_path.read_text(encoding="utf-8"))

    if (
        int(source_capture.get("samples_per_pixel", -1)) != 1
        or int(source_capture.get("width", 0)) != int(entry["resolution"][0])
        or int(source_capture.get("height", 0)) != int(entry["resolution"][1])
    ):
        raise ValueError("Source capture configuration does not match the registered 1-SPP input sequence")

    scene_path = Path(source_capture["scene_path"]).resolve(strict=True)
    expected_scene_hash = None
    generation_path = Path(entry.get("input_dir", "")).parent / "generation_complete.json"

    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        expected_scene_hash = generation.get("scene_sha256") or generation.get("source_scene_sha256")

    scene_hash = sha256_file(scene_path)

    if expected_scene_hash and scene_hash != expected_scene_hash:
        raise ValueError("Registered scene source hash differs from the pilot capture scene")

    runtime_bin, mogwai, native_script = _runtime_paths()
    payload = {
        "experiment_id": config["experiment"]["id"], "parent_design_fingerprint": design_fingerprint,
        "phase": "optix_fullframe_technical_pilot", "dataset_id": dataset_id, "frames": frames,
        "pilot_source_sha256": sha256_file(Path(__file__).resolve()),
        "input_manifest_sha256": sha256_file(manifest_path), "source_capture_config_sha256": sha256_file(source_config_path),
        "source_scene_sha256": scene_hash, "optix_sdk_version": env_report["optix_sdk"]["version"],
        "optix_plugin_sha256": env_report["falcor"]["optix_plugin_sha256"],
        "mogwai_sha256": env_report["falcor"]["mogwai_sha256"],
        "capture_script_sha256": sha256_file(native_script), "model": "HDR", "guides": ["albedo", "normal"],
        "temporal": False, "upscale2x": False, "regions": "full-frame only; no regional conclusions",
    }
    fingerprint_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(fingerprint_payload.encode("utf-8")).hexdigest()
    previous = state.get("stages", {}).get("optix_pilot", {})

    if not force and previous.get("status") == "COMPLETE" and previous.get("unit_fingerprint") == fingerprint:
        summary_path = Path(previous.get("summary_path", ""))

        if summary_path.is_file() and sha256_file(summary_path) == previous.get("summary_sha256"):
            result = json.loads(summary_path.read_text(encoding="utf-8"))
            capture_validation_path = Path(result.get("source_capture", {}).get("capture_validation", ""))
            artifacts_valid = all(
                Path(item["path"]).is_file()
                and sha256_file(Path(item["path"])) == item["sha256"]
                for item in result.get("artifacts", [])
            )
            capture_validation_valid = (
                capture_validation_path.is_file()
                and sha256_file(capture_validation_path) == result.get("capture_validation_sha256")
            )

            if artifacts_valid and capture_validation_valid:
                return 0, {
                    "status": "COMPLETE",
                    "resumed": True,
                    "summary_path": str(summary_path.resolve()),
                    "fingerprint": fingerprint, "frames": frames,
                    "validated_quality_frames": sum(
                        row.get("quality_validity") == "VALIDATED_REFERENCE"
                        for row in result.get("quality", [])
                    ),
                    "regional_status": result.get("regional_status"),
                    "timing_validity": "NOT_MEASURED"
                }

    attempt_id = datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S%fZ")
    attempt_dir = out / "pilot" / "optix_fullframe" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    state.setdefault("stages", {})["optix_pilot"] = {
        "status": "RUNNING", "unit_fingerprint": fingerprint, "started_utc": utc_now(),
        "attempt_dir": str(attempt_dir.resolve()), "dataset_id": dataset_id, "frames": frames,
        "payload": payload
    }
    _write_state(config, state)

    seed = int(source_capture["fixed_seed"])
    job = {
        "dataset_id": dataset_id, "run_id": f"{dataset_id}_optix_fullframe_pilot_{fingerprint[:10]}",
        "output_dir": str(attempt_dir.resolve()), "samples_per_pixel_per_seed": 1,
        "mogwai_executable": str(mogwai), "native_timeout_seconds": 1800
    }

    try:
        capture = capture_one_seed(
            job,
            seed,
            True,
            source_capture,
            scene_path,
            runtime_bin,
            native_script,
            frames,
            int(entry["resolution"][0]),
            int(entry["resolution"][1]),
            capture_role="denoiser_input",
            capture_group="optix_pilot",
            optix_capture=True,
        )
        capture_validation = json.loads(Path(capture["capture_validation"]).read_text(encoding="utf-8"))
        captured = {(int(row["frame"]), row["node"], row["output"]): row for row in capture_validation["files"]}
        quality_rows = []
        parity_rows = []
        capture_validation_path = Path(capture["capture_validation"])
        artifacts = [{"path": str(capture_validation_path.resolve()), "sha256": sha256_file(capture_validation_path)}]

        for row in capture_validation["files"]:
            path = Path(row["path"])
            artifacts.append({"path": str(path.resolve()), "sha256": sha256_file(path)})

        for frame in frames:
            reference_entry = manifest["frames"][str(frame)]
            source_files = reference_entry["source_file_paths"]
            parity = {}

            for key, graph_output in (
                ("color", ("PathTracer", "color")),
                ("albedo", ("GBufferRT", "diffuseOpacity")),
                ("normal", ("GBufferRT", "guideNormalW")),
                ("motion", ("GBufferRT", "mvec")),
            ):
                produced = Path(captured[(frame, graph_output[0], graph_output[1])]["path"])
                expected = Path(source_files[key])
                got = cv2.imread(str(produced), cv2.IMREAD_UNCHANGED)
                original = cv2.imread(str(expected), cv2.IMREAD_UNCHANGED)

                if (
                    got is None
                    or original is None
                    or got.shape != original.shape
                ):
                    raise ValueError(f"OptiX pilot AOV parity read/shape failure for frame={frame}, aov={key}")

                difference = np.asarray(got, np.float32) - np.asarray(original, np.float32)
                parity[key] = {
                    "exact_pixel_match": bool(np.array_equal(got, original)),
                    "max_absolute_difference": float(np.max(np.abs(difference))),
                    "mean_squared_difference": float(np.mean(np.square(difference))),
                    "source_sha256": sha256_file(expected),
                    "replayed_sha256": sha256_file(produced),
                }

            parity_rows.append(
                {
                    "frame": frame,
                    "aovs": parity,
                    "all_exact": all(
                        item["exact_pixel_match"] for item in parity.values()
                    ),
                },
            )
            denoised_path = Path(captured[(frame, "OptixDenoiser", "output")]["path"])
            denoised = read_exr_rgb(denoised_path, int(entry["resolution"][0]), int(entry["resolution"][1]))
            reference_path = Path(reference_entry["outputs"]["reference"]["path"])
            reference = read_pfm(reference_path)
            difference = denoised - reference
            flip = evaluate_hdr_flip(reference, denoised, ppd=float(config["quality"]["hdr_flip"].get("ppd", 67.0)))
            quality_rows.append({
                "experiment_id": config["experiment"]["id"], "backend": "OptiX",
                "denoiser_model": "HDR spatial", "denoiser_sdk": env_report["optix_sdk"]["version"],
                "dataset_id": dataset_id, "scene_id": entry["scene_id"], "sequence_id": entry["sequence_id"],
                "frame": frame, "reference_kind": "independent_pathtracer_monte_carlo_mean",
                "reference_sha256": sha256_file(reference_path), "denoised_sha256": sha256_file(denoised_path),
                "hdr_mse": float(np.mean(np.square(difference))),
                "hdr_rmse": float(np.sqrt(np.mean(np.square(difference)))),
                "hdr_flip_mean": flip["mean"], "hdr_flip_parameters": json.dumps(flip["parameters"], sort_keys=True),
                "input_aov_exact_match": parity_rows[-1]["all_exact"],
                "quality_validity": (
                    "VALIDATED_REFERENCE"
                    if parity_rows[-1]["all_exact"]
                    else "INCONCLUSIVE_INPUT_PARITY_MISMATCH"
                ),
            })

        _write_csv(attempt_dir / "optix_pilot_quality.csv", quality_rows)
        _write_csv(
            attempt_dir / "optix_pilot_input_parity.csv",
            [
                {
                    "frame": row["frame"],
                    "all_exact": row["all_exact"],
                    "color_exact": row["aovs"]["color"]["exact_pixel_match"],
                    "albedo_exact": row["aovs"]["albedo"]["exact_pixel_match"],
                    "normal_exact": row["aovs"]["normal"]["exact_pixel_match"],
                    "motion_exact": row["aovs"]["motion"]["exact_pixel_match"],
                    "max_absolute_difference": max(v["max_absolute_difference"] for v in row["aovs"].values()),
                }
                for row in parity_rows
            ],
        )

        for output_path in (
            attempt_dir / "optix_pilot_quality.csv",
            attempt_dir / "optix_pilot_input_parity.csv",
        ):
            artifacts.append({"path": str(output_path.resolve()), "sha256": sha256_file(output_path)})

        status_value = (
            "COMPLETE"
            if all(row["quality_validity"] == "VALIDATED_REFERENCE" for row in quality_rows)
            else "INCONCLUSIVE"
        )
        summary = {
            "schema": "optix_fullframe_technical_pilot_v1", "status": status_value,
            "unit_fingerprint": fingerprint, "payload": payload,
            "sdk_environment": env_report, "dataset_manifest_sha256": sha256_file(manifest_path),
            "source_scene_sha256": scene_hash, "source_capture": capture,
            "capture_validation_sha256": sha256_file(Path(capture["capture_validation"])),
            "input_aov_parity": parity_rows, "quality": quality_rows,
            "artifacts": artifacts,
            "regional_status": "NOT_RUN",
        }
        summary_path = attempt_dir / "summary.json"
        _atomic_json(summary_path, summary)
        stage_status = "COMPLETE" if status_value == "COMPLETE" else "INCONCLUSIVE"
        state = _read_state(config)
        state["stages"]["optix_pilot"] = {
            "status": stage_status, "finished_utc": utc_now(), "unit_fingerprint": fingerprint,
            "attempt_dir": str(attempt_dir.resolve()), "summary_path": str(summary_path.resolve()),
            "summary_sha256": sha256_file(summary_path), "frames": frames,
            "input_aov_exact_frames": sum(row["all_exact"] for row in parity_rows),
            "validated_quality_frames": sum(row["quality_validity"] == "VALIDATED_REFERENCE" for row in quality_rows),
            "regional_status": summary["regional_status"], "timing_validity": "EXPLORATORY_WDDM_NOT_USED_FOR_COMPARISON"
        }
        _write_state(config, state)
        result = {
            "status": stage_status, "summary_path": str(summary_path.resolve()),
            "quality_csv": str((attempt_dir / "optix_pilot_quality.csv").resolve()),
            "input_parity_csv": str((attempt_dir / "optix_pilot_input_parity.csv").resolve()),
            "fingerprint": fingerprint, "frames": frames,
            "validated_quality_frames": state["stages"]["optix_pilot"]["validated_quality_frames"],
            "regional_status": summary["regional_status"]
        }
        return (0 if stage_status == "COMPLETE" else 2), result
    except Exception as exc:
        state = _read_state(config)
        state.setdefault("stages", {})["optix_pilot"] = {
            "status": "BLOCKED", "finished_utc": utc_now(), "unit_fingerprint": fingerprint,
            "attempt_dir": str(attempt_dir.resolve()), "dataset_id": dataset_id, "frames": frames,
            "error_type": type(exc).__name__, "error": str(exc)
        }
        _write_state(config, state)
        error = {
            "schema": "optix_fullframe_technical_pilot_error_v1", "status": "BLOCKED",
            "unit_fingerprint": fingerprint, "error_type": type(exc).__name__,
            "error": str(exc), "attempt_dir": str(attempt_dir.resolve()),
            "doctor": env_report
        }
        _atomic_json(attempt_dir / "failure.json", error)
        return 2, error
