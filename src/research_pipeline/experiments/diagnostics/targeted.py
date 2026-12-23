import csv
import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import numpy as np
import yaml

import pandas as pd
from ...scheduling.region_selection import RidgeFeaturePredictor
from ...denoising.native_runtime import nvidia_snapshot
from ...data.generation import (
    capture_one_seed,
    read_exr_raw,
    read_exr_rgb,
    validate_existing_dataset,
    write_pfm_atomic,
)
from ..six_scene.confirmatory import (
    base_runtime,
    read_state,
    registry_entry,
    run_worker_unit,
    runtime_paths,
    write_state,
)


from ...core.io import (
    canonical_digest,
    sha256_file,
    utc_now,
    write_json,
)

ROOT = Path(__file__).resolve().parents[4]
RESEARCH_DATA_ROOT = Path(os.environ.get("RESEARCH_DATA_ROOT", ROOT)).expanduser().resolve()
FALCOR_MEDIA_ROOT = Path(os.environ.get("FALCOR_MEDIA_ROOT", ROOT / "vendor/Falcor/media")).expanduser().resolve()


def _media_scene(relative_path: str) -> str:
    return str((FALCOR_MEDIA_ROOT / relative_path).resolve())


EXPERIMENT_ID = "denoising_targeted_robustness_20261112"
OUT = ROOT / "runs/targeted_diagnostics" / EXPERIMENT_ID
META = OUT / "metadata"
PROTOCOL_PATH = META / "targeted_validation_protocol.json"
LOCK_PATH = META / "protocol_lock.json"
EXT_ROOT = RESEARCH_DATA_ROOT / "results" / "six_scene_cohort"
OLD_EXPERIMENT = RESEARCH_DATA_ROOT / "results" / "denoising_independent_pilot_79f6192b19f8"
PARENT_LABELS = ROOT / "results/feature_predictor/models/six_scene_transfer/training_labels_all_scenes.csv"
OLD_DATASETS = ROOT / "datasets" / "manifest.yaml"

HIGH_FRAMES = {
    "arcade_camera_cut_independent_128spp": [31, 33, 39],
    "arcade_lateral_pan_independent_128spp": [33],
    "bunny_camera_cut_independent_128spp": [31, 33, 39],
    "bunny_lateral_pan_independent_128spp": [33],
    "cornell_box_camera_cut_independent_128spp": [31, 33, 39],
    "cornell_box_lateral_pan_independent_128spp": [33],
}
HIGH_SEEDS = {
    f"{did}:f{frame}": [2026111201 + index * 2, 2026111202 + index * 2]
    for index, (did, frame) in enumerate(
        (
            item
            for did, frames in HIGH_FRAMES.items()
            for item in ((did, f) for f in frames)
        )
    )
}
HELDOUT = [
    {
        "dataset_id": "heldout_grey_room_camera_cut", "scene_id": "GreyRoom",
        "source_capture_dir": "results/generated_datasets/grey_room_camera_cut_independent_128spp/source_input/seed_542",
        "scene_path": _media_scene("test_scenes/grey_and_white_room/grey_and_white_room.pyscene"),
        "input_seed": 542, "motion": {"sequence": "camera_cut", "amplitude_m": 0.16, "cut_frame": 32},
        "frames": list(range(24, 40)), "references": [2026111301, 2026111302]
    },
    {
        "dataset_id": "heldout_grey_room_lateral_pan", "scene_id": "GreyRoom",
        "source_capture_dir": "results/generated_datasets/grey_room_lateral_pan_independent_128spp/source_input/seed_541",
        "scene_path": _media_scene("test_scenes/grey_and_white_room/grey_and_white_room.pyscene"),
        "input_seed": 541, "motion": {"sequence": "lateral_pan", "amplitude_m": 0.08, "period_frames": 80},
        "frames": list(range(24, 40)), "references": [2026111303, 2026111304]
    },
    {
        "dataset_id": "heldout_sphere_array_camera_cut", "scene_id": "SphereArray",
        "source_capture_dir": None,
        "scene_path": _media_scene("test_scenes/sphere_array.pyscene"),
        "input_seed": 2026111305, "motion": {"sequence": "camera_cut", "amplitude_m": 1.25, "cut_frame": 32},
        "frames": list(range(24, 40)), "references": [2026111306, 2026111307]
    },
    {
        "dataset_id": "heldout_sphere_array_lateral_pan", "scene_id": "SphereArray",
        "source_capture_dir": "results/generated_datasets/sphere_array_lighting_pan_independent_64spp/source_input/seed_561",
        "scene_path": _media_scene("test_scenes/sphere_array.pyscene"),
        "input_seed": 561, "motion": {"sequence": "lateral_pan", "amplitude_m": 0.35, "period_frames": 80},
        "frames": list(range(24, 40)), "references": [2026111308, 2026111309]
    },
]




def _dataset_root(dataset_id: str) -> Path:
    base = RESEARCH_DATA_ROOT / "results" / "generated_datasets" / dataset_id

    if (base / "input_manifest.json").is_file():
        return base

    attempts = sorted(base.parent.glob(base.name + "_attempt_*"))

    for candidate in reversed(attempts):
        if (candidate / "input_manifest.json").is_file():
            return candidate

    raise FileNotFoundError(f"No complete input manifest for original dataset {dataset_id}")


def _capture_source_dir(frame_record: dict) -> Path:
    color = Path(frame_record["source_file_paths"]["color"]).resolve(strict=True)
    source = color.parent.parent

    if not (source / "capture_config.json").is_file():
        raise FileNotFoundError(f"Source capture configuration is missing: {source}")

    return source


def _original_reference_paths(manifest: dict, frame: int) -> list[Path]:

    result = []

    for batch in manifest["reference_provenance"]["reference_batches"]:
        validation_path = Path(batch["capture_validation"]).resolve(strict=True)

        if sha256_file(validation_path) != batch["capture_validation_sha256"]:
            raise ValueError(f"Original reference capture record hash mismatch: {validation_path}")

        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        matches = [record for record in validation["files"]
                   if int(record["frame"]) == frame and record["node"] == "PathTracer"
                   and record["output"] == "color"]

        if len(matches) != 1:
            raise ValueError(f"Expected one original reference image for frame {frame}: {validation_path}")

        image_path = Path(matches[0]["path"]).resolve(strict=True)

        if sha256_file(image_path) != matches[0]["sha256"]:
            raise ValueError(f"Original reference image hash mismatch: {image_path}")

        result.append(image_path)

    if len(result) != 2:
        raise ValueError("Original cohort must have exactly two 64-SPP reference realizations")

    return result


def _streaming_sample(dataset_id: str, policy: str, frame: int) -> dict:
    if policy == "FullRUN":
        unit = f"{dataset_id}__HIGH__FullRUN_k1__rep1"
        filename = f"FullRUN_hfull_frame{frame:04d}.pfm"
    elif policy == "AgeMotion":
        unit = f"{dataset_id}__HIGH__AgeMotion_k4__rep1"
        filename = f"AgeMotion_h48_frame{frame:04d}.pfm"
    else:
        unit = f"{dataset_id}__HIGH__FeaturePredictor_k4__rep1"
        filename = f"FeaturePredictor_h48_frame{frame:04d}.pfm"

    root = EXT_ROOT / "measurements" / "streaming" / unit

    for attempt_dir in sorted(root.glob("attempt_*"), reverse=True):
        summary_path = attempt_dir / "summary.json"
        image_path = attempt_dir / "samples" / filename

        if not summary_path.is_file() or not image_path.is_file():
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        if summary.get("status") != "COMPLETE" or summary.get("parity_failure_count") != 0:
            continue

        digest = sha256_file(image_path)
        expected = summary.get("artifact_sha256", {}).get(str(image_path.resolve()))

        if expected and expected != digest:
            continue

        return {
            "path": str(image_path.resolve()), "sha256": digest,
            "unit_key": unit, "summary": str(summary_path.resolve()),
            "summary_sha256": sha256_file(summary_path)
        }

    raise FileNotFoundError(f"No valid saved streaming sample for {dataset_id}/{policy}/frame{frame}")


def _existing_seed_set() -> set[int]:
    result: set[int] = set()

    for capture_config in RESEARCH_DATA_ROOT.glob("results/**/capture_config.json"):
        try:
            result.add(int(json.loads(capture_config.read_text(encoding="utf-8")).get("fixed_seed")))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue

    return result


def _train_full_six_scene_predictor() -> dict:

    labels_sha = sha256_file(PARENT_LABELS)
    frame = pd.read_csv(PARENT_LABELS, encoding="utf-8-sig")
    scenes = sorted(map(str, frame["scene_id"].unique()))
    required = ["Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"]

    if scenes != required:
        raise ValueError(f"Held-out predictor training scenes differ from the six original scenes: {scenes}")

    columns = ["age", "motion", "input_change"]

    if any(column not in frame for column in columns + ["gain_mse"]):
        raise ValueError("Original six-scene predictor labels lack required features/target")

    model = RidgeFeaturePredictor.fit(
        frame[columns].to_numpy(float),
        frame["gain_mse"].to_numpy(float),
        alpha=1.0,
        feature_names=tuple(columns),
    )
    payload = {
        "schema": "targeted_validation_feature_predictor_v1",
        "training_scenes": scenes, "training_rows": int(len(frame)),
        "features": columns, "target": "gain_mse", "ridge_alpha": 1.0,
        "label_csv": str(PARENT_LABELS.resolve()), "label_csv_sha256": labels_sha,
        "model": model.to_dict(), "trained_utc": utc_now()
    }
    path = OUT / "checkpoints" / "feature_predictor_six_scene.json"
    write_json(path, payload)
    payload["model_path"] = str(path.resolve())
    payload["model_file_sha256"] = sha256_file(path)
    return payload


def _build_plan() -> dict:

    dataset_registry = yaml.safe_load(OLD_DATASETS.read_text(encoding="utf-8"))["datasets"]
    existing_seeds = _existing_seed_set()
    old_units = []

    for dataset_id, frames in HIGH_FRAMES.items():
        entry = dataset_registry[dataset_id]
        dataset_dir = _dataset_root(dataset_id)
        manifest_path = dataset_dir / "input_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if validate_existing_dataset(dataset_dir) is None:
            raise ValueError(f"Original dataset is incomplete or invalid: {dataset_dir}")

        expected_spp = int(manifest["reference_provenance"]["high_spp_reference_samples_per_pixel"])

        if expected_spp != 128:
            raise ValueError(f"Expected the original 2x64=128 SPP reference, got {expected_spp}: {dataset_id}")

        resolution = list(map(int, manifest["resolution"]))

        for frame in frames:
            record = manifest["frames"][str(frame)]

            for role in ("color", "albedo", "normal", "reference"):
                output = record["outputs"][role]
                path = Path(output["path"]).resolve(strict=True)

                if sha256_file(path) != output["sha256"]:
                    raise ValueError(f"Original image hash mismatch: {path}")

            old_refs = _original_reference_paths(manifest, frame)
            seeds = HIGH_SEEDS[f"{dataset_id}:f{frame}"]

            if len(set(seeds)) != 2 or set(seeds) & existing_seeds:
                raise ValueError(f"New high-SPP reference seeds are not globally distinct: {seeds}")

            samples = {
                method: _streaming_sample(dataset_id, method, frame)
                for method in ("FullRUN", "AgeMotion", "FeaturePredictor")
            }
            old_units.append({
                "dataset_id": dataset_id,
                "scene_id": str(entry["scene_id"]),
                "sequence_id": str(manifest["sequence_id"]),
                "sequence_type": (
                    "camera_cut" if "cut" in dataset_id else "lateral_pan"
                ),
                "frame": frame,
                "resolution": resolution,
                "input_manifest": str(manifest_path.resolve()),
                "input_manifest_sha256": sha256_file(manifest_path),
                "dataset_generation_complete_sha256": sha256_file(dataset_dir / "generation_complete.json"),
                "input_paths": {
                    key: {
                        "path": record["outputs"][key]["path"],
                        "sha256": record["outputs"][key]["sha256"],
                    }
                    for key in ("color", "albedo", "normal")
                },
                "old_mean_reference": record["outputs"]["reference"],
                "old_reference_seeds": [
                    int(record["reference"]["seed_a"]),
                    int(record["reference"]["seed_b"]),
                ],
                "old_reference_images": [str(x) for x in old_refs],
                "old_reference_sha256": [sha256_file(x) for x in old_refs],
                "new_reference_seeds": seeds, "new_spp_per_seed": 256,
                "new_reference_dataset_id": f"refrob_{dataset_id}_f{frame:04d}",
                "source_capture_dir": str(_capture_source_dir(record)),
                "source_capture_config_sha256": sha256_file(_capture_source_dir(record) / "capture_config.json"),
                "methods": samples
            })

    label_hash = sha256_file(PARENT_LABELS)
    heldout_specs = []
    heldout_seed_values = [int(seed) for spec in HELDOUT for seed in spec["references"]]
    heldout_seed_values += [int(spec["input_seed"]) for spec in HELDOUT if spec["source_capture_dir"] is None]
    collisions = set(heldout_seed_values) & existing_seeds

    if collisions:
        raise ValueError(f"Held-out seeds collide with an existing capture seed: {sorted(collisions)}")

    for spec in HELDOUT:
        scene_path = Path(spec["scene_path"]).resolve(strict=True)
        source = (
            None
            if spec["source_capture_dir"] is None
            else (RESEARCH_DATA_ROOT / spec["source_capture_dir"]).resolve(strict=True)
        )
        source_hash = None

        if source is not None:
            cfg_path = source / "capture_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

            if [int(x) for x in cfg.get("capture_frames", [])] != list(range(24, 40)):
                raise ValueError(f"Held-out source capture does not match selected frame window: {source}")

            source_hash = sha256_file(cfg_path)

        is_static_lighting = (
            spec["scene_id"] == "GreyRoom"
            or spec["dataset_id"] == "heldout_sphere_array_camera_cut"
        )
        lighting = (
            {"sequence": "static"}
            if is_static_lighting
            else {"sequence": "step", "start_frame": 32, "after_multiplier": 2.0}
        )
        heldout_specs.append({
            **spec,
            "scene_path": str(scene_path),
            "scene_sha256": sha256_file(scene_path),
            "source_capture_dir": str(source) if source else None,
            "source_capture_config_sha256": source_hash,
            "new_input_capture": source is None,
            "input_spp": 1, "reference_spp_per_seed": 64,
            "lighting": lighting,
            "output_dir": str((OUT / "datasets" / "heldout" / spec["dataset_id"]).resolve())
        })

    fp_payload = _train_full_six_scene_predictor()

    runtime_manifest = yaml.safe_load(OLD_DATASETS.read_text(encoding="utf-8"))["datasets"]
    renderer = runtime_manifest["sphere_array_lighting_pan_independent_64spp"]["generation"]
    renderer_paths = {
        "runtime_bin": renderer["runtime_bin"],
        "mogwai_executable": renderer["mogwai_executable"],
        "native_capture_script": renderer["native_capture_script"],
    }
    paths = {
        key: str((ROOT / value).resolve())
        for key, value in renderer_paths.items()
    }

    for path in paths.values():
        if not Path(path).exists():
            raise FileNotFoundError(f"Required renderer item is unavailable: {path}")

    protocol = {
        "schema": "targeted_validation_protocol_v1",
        "status": "LOCKED_BEFORE_NEW_REFERENCE_RENDERING",
        "experiment_id": EXPERIMENT_ID,
        "created_utc": utc_now(),
        "purpose": "Reference-noise sensitivity plus a two-scene held-out robustness check; no change to the original study.",
        "phase2": {
            "frames": old_units, "high_spp_per_seed": 256, "reference_batches": 2,
            "frame_spp_schedule": (
                "Only selected frames are rendered at 256 SPP; uncaptured "
                "timeline frames are advanced at 1 SPP to preserve the "
                "original camera/lighting path."
            ),
            "new_denoiser_inferences": 0,
            "metrics": ["linear HDR RMSE", "NVIDIA HDR-FLIP v1.7"],
            "reference_conditions": [
                "old A 64 SPP", "old B 64 SPP", "old 128 SPP mean",
                "new A 256 SPP", "new B 256 SPP", "new 512 SPP mean"
            ],
            'hdr_flip': {
                'ppd': 67, 'tone_mapper': 'ACES', 'parameters': (
                    'derived once from the new combined 512-SPP reference per frame, then fixed across all six '
                    'reference conditions and methods'
                )
            },
            'fixed_old_oracle': (
                'Original K=8, H48 actions at the original three-scene camera-cut frame 33 are kept fixed '
                'and scored against new 512-SPP references; no new oracle sweep.'
            )
        },
        "phase3": {
            "heldout_scenes": ["GreyRoom", "SphereArray"], "trajectories": heldout_specs,
            "frame_spp_schedule": (
                "For 64-SPP reference batches, frames 24-39 are rendered at "
                "64 SPP; uncaptured timeline frames are advanced at 1 SPP."
            ),
            "frames_per_trajectory": 16, "total_states": 64,
            "methods": ["OIDN HIGH FullRUN", "Age/Motion K=4 H48", "FeaturePredictor K=4 H48"],
            "process_repetitions": 10, "hardware": "existing RTX 5060 Ti only; report WDDM interference status",
            "feature_predictor": {
                "model": fp_payload["model_path"], "model_sha256": fp_payload["model_file_sha256"],
                "training_scenes": fp_payload["training_scenes"], "training_rows": fp_payload["training_rows"],
                "training_labels_sha256": label_hash,
                "features": fp_payload["features"],
                "alpha": fp_payload["ridge_alpha"],
            }
        },
        "render_totals_dry_run": {
            "high_spp_reference_frame_captures": 2 * len(old_units),
            "high_spp_per_seed": 256,
            "high_spp_spp_frames": 2 * len(old_units) * 256,
            "heldout_reference_frame_captures": sum(len(spec["frames"]) * 2 for spec in heldout_specs),
            "heldout_reference_spp_per_seed": 64,
            "heldout_reference_spp_frames": sum(len(spec["frames"]) * 2 * 64 for spec in heldout_specs),
            "new_1spp_input_frame_captures": sum(
                len(spec["frames"])
                for spec in heldout_specs
                if spec["new_input_capture"]
            ),
            "reused_original_1spp_frames": sum(
                len(spec["frames"])
                for spec in heldout_specs
                if not spec["new_input_capture"]
            ),
            "old_denoiser_outputs_reused_for_reference_check": len(old_units) * 3,
            "old_denoiser_gpu_inferences_for_reference_check": 0,
            "heldout_process_units": len(heldout_specs) * 3 * 10,
            "heldout_scored_frames": len(heldout_specs) * 3 * 10 * 16,
            'excluded': [
                'all original six-scene experiments',
                'all original oracle sweeps',
                'all OIDN/OptiX benchmarks',
                'all nonselected frames',
                'all other K/halo/quality modes',
            ]
        },
        "renderer_paths": paths,
        "data_rights": {
            "GreyRoom": (
                "Falcor media scene includes its LICENSE.txt (CC BY 3.0 "
                "attribution); verify any figure attribution before external publication."
            ),
            "SphereArray": (
                "NVIDIA Falcor test scene and an environment-map dependency; "
                "used locally only; public redistribution rights for all media "
                "assets not asserted."
            ),
        },
    }
    body = {
        key: value
        for key, value in protocol.items()
        if key != "protocol_body_sha256"
    }
    protocol["protocol_body_sha256"] = canonical_digest(body)
    return protocol


def write_plan() -> dict:
    if PROTOCOL_PATH.is_file() and LOCK_PATH.is_file():
        execution_path = OUT / "checkpoints" / "execution_started.json"

        if execution_path.is_file():
            execution_marker = json.loads(execution_path.read_text(encoding="utf-8"))

            if execution_marker.get("status") == "EXECUTION_FAILED":
                return _amend_protocol_after_failed_reference_attempt()

            if execution_marker.get("status") == "EXECUTION_READY_AFTER_FAILED_TECHNICAL_ATTEMPT":
                return _refresh_pre_result_protocol_lock(execution_marker)

        protocol, lock, _ = _load_locked()
        execution_marker = json.loads(execution_path.read_text(encoding="utf-8")) if execution_path.is_file() else {}
        preflight_only = execution_marker.get("status") == "FAILED_PREFLIGHT_NO_RENDER"

        if not execution_path.exists() or preflight_only:
            current_code_hashes = {
                "dataset_generation.py": sha256_file(ROOT / "src" / "research_pipeline" / "data/generation.py"),
                "falcor_reference_capture.py": sha256_file(ROOT / "src" / "research_pipeline" / "data/falcor_capture.py"),
                "streaming_worker.py": sha256_file(ROOT / "src" / "research_pipeline" / "workers/streaming.py"),
                "final_extension.py": sha256_file(
                    ROOT / "src" / "research_pipeline" / "experiments/six_scene/confirmatory.py"
                ),
                "scheduling.py": sha256_file(ROOT / "src" / "research_pipeline" / "scheduling/region_selection.py"),
                "targeted_validation.py": sha256_file(Path(__file__).resolve()),
                "targeted_analysis.py": sha256_file(
                    ROOT / "src" / "research_pipeline" / "experiments/diagnostics/targeted_analysis.py"
                ),
                "targeted_reporting.py": sha256_file(
                    ROOT / "src" / "research_pipeline" / "experiments/diagnostics/targeted_reporting.py"
                ),
                "targeted_reference.py": sha256_file(
                    ROOT / "src" / "research_pipeline" / "experiments/diagnostics/targeted_reference.py"
                ),
            }
            schedule_fields_missing = (
                "frame_spp_schedule" not in protocol["phase2"]
                or "frame_spp_schedule" not in protocol["phase3"]
            )

            if protocol.get("renderer_code_sha256") != current_code_hashes or schedule_fields_missing:
                protocol["phase2"]["frame_spp_schedule"] = (
                    "Only selected frames are rendered at 256 SPP; uncaptured timeline frames are advanced "
                    "at 1 SPP to preserve the original camera/lighting path."
                )
                protocol["phase3"]["frame_spp_schedule"] = (
                    "For 64-SPP reference batches, frames 24-39 are rendered "
                    "at 64 SPP; uncaptured timeline frames are advanced at 1 SPP."
                )
                protocol.setdefault("pre_execution_amendments", []).append({
                    "amended_utc": utc_now(),
                })
                protocol["renderer_code_sha256"] = current_code_hashes
                protocol["protocol_body_sha256"] = canonical_digest(
                    {k: v for k, v in protocol.items() if k not in {"protocol_body_sha256", "protocol_sha256"}},
                )
                protocol.pop("protocol_sha256", None)
                write_json(PROTOCOL_PATH, protocol)
                protocol_sha = sha256_file(PROTOCOL_PATH)
                history_path = META / "protocol_lock_history.json"
                history = (
                    json.loads(history_path.read_text(encoding="utf-8"))
                    if history_path.is_file()
                    else {"locks": []}
                )
                history["locks"].append({
                    "archived_utc": utc_now(),
                    "lock": lock,
                })
                write_json(history_path, history)
                lock.update({
                    "protocol_sha256": protocol_sha,
                    "protocol_body_sha256": protocol["protocol_body_sha256"],
                    "design_fingerprint": hashlib.sha256(
                        (protocol_sha + protocol["config_sha256"]).encode("ascii")
                    ).hexdigest(),
                    "amended_utc": utc_now(),
                    "amendment_before_any_experiment": True,
                })
                write_json(LOCK_PATH, lock)
                write_json(META / "targeted_plan_hashes.json", {
                    "protocol": sha256_file(PROTOCOL_PATH),
                    "config": sha256_file(Path(protocol["config_path"])), "lock": sha256_file(LOCK_PATH),
                    "feature_predictor_model": protocol["phase3"]["feature_predictor"]["model_sha256"],
                    "renderer_code": protocol["renderer_code_sha256"]
                })

        return {
            "status": "DRY_RUN_LOCKED", "experiment_id": EXPERIMENT_ID,
            "protocol": str(PROTOCOL_PATH.resolve()), "protocol_sha256": sha256_file(PROTOCOL_PATH),
            "design_fingerprint": lock["design_fingerprint"],
            "selected_high_spp_frames": len(protocol["phase2"]["frames"]),
            "heldout_states": protocol["phase3"]["total_states"],
            "dry_run": protocol["render_totals_dry_run"],
            "reused_locked_plan": True
        }

    protocol = _build_plan()
    config = yaml.safe_load(
        (ROOT / "configs" / "experiments" / "six_scene_extension.yaml").read_text(encoding="utf-8"),
    )
    config["experiment"]["id"] = EXPERIMENT_ID
    config["experiment"]["output_root"] = str(OUT.relative_to(ROOT)).replace("\\", "/")
    config["experiment"]["protocol"] = str(PROTOCOL_PATH.relative_to(ROOT)).replace("\\", "/")
    config["experiment"]["protocol_lock"] = str(LOCK_PATH.relative_to(ROOT)).replace("\\", "/")
    config["oidn"]["regional_halo_each_side_pixels"] = [48]
    config["oidn"]["process_repetitions"] = 10
    config_path = META / "targeted_validation_config.json"
    write_json(config_path, config)
    protocol["config_path"] = str(config_path.resolve())
    protocol["config_sha256"] = sha256_file(config_path)
    write_json(PROTOCOL_PATH, protocol)
    protocol_sha = sha256_file(PROTOCOL_PATH)
    lock = {
        "schema": "targeted_validation_protocol_lock_v1",
        "status": "LOCKED_BEFORE_NEW_REFERENCE_RENDERING",
        "experiment_id": EXPERIMENT_ID, "protocol_sha256": protocol_sha,
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "config_sha256": protocol["config_sha256"],
        "design_fingerprint": hashlib.sha256((protocol_sha + protocol["config_sha256"]).encode("ascii")).hexdigest(),
        "locked_utc": utc_now(), "original_results_modified": False
    }
    write_json(LOCK_PATH, lock)
    write_json(META / "targeted_plan_hashes.json", {
        "protocol": sha256_file(PROTOCOL_PATH),
        "config": sha256_file(config_path),
        "lock": sha256_file(LOCK_PATH),
        "feature_predictor_model": protocol["phase3"]["feature_predictor"]["model_sha256"],
    })
    return {
        "status": "DRY_RUN_LOCKED", "experiment_id": EXPERIMENT_ID,
        "protocol": str(PROTOCOL_PATH.resolve()), "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "design_fingerprint": lock["design_fingerprint"],
        "selected_high_spp_frames": len(protocol["phase2"]["frames"]),
        "heldout_states": protocol["phase3"]["total_states"],
        "dry_run": protocol["render_totals_dry_run"]
    }


def _refresh_pre_result_protocol_lock(marker: dict) -> dict:
    """Refresh implementation hashes only while no valid targeted result exists."""
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    if marker.get("status") != "EXECUTION_READY_AFTER_FAILED_TECHNICAL_ATTEMPT":
        raise RuntimeError("The targeted implementation lock can only be refreshed before valid results")

    for name in (
            "high_spp_reference_units.json", "heldout_dataset_units.json",
            "heldout_streaming_run.json"
    ):
        path = OUT / "checkpoints" / name

        if path.is_file():
            try:
                checkpoint = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raise RuntimeError(f"Cannot verify pre-result state: {path}")

            if checkpoint.get("units") or checkpoint.get("completed_or_reused"):
                raise RuntimeError("Cannot revise the protocol after a valid unit has completed")

    reference_output = OUT / "datasets" / "reference_robustness"
    reference_images = (
        reference_output.rglob("*.exr") if reference_output.exists() else ()
    )
    for path in reference_images:
        if "failed_preflight_attempts" not in path.parts:
            raise RuntimeError(f"A targeted EXR exists; do not refresh the protocol after result inspection: {path}")

    code_files = {
        "dataset_generation.py": "data/generation.py",
        "falcor_reference_capture.py": "data/falcor_capture.py",
        "streaming_worker.py": "workers/streaming.py",
        "final_extension.py": "experiments/six_scene/confirmatory.py",
        "scheduling.py": "scheduling/region_selection.py",
        "targeted_validation.py": "experiments/diagnostics/targeted.py",
        "targeted_analysis.py": "experiments/diagnostics/targeted_analysis.py",
        "targeted_reporting.py": "experiments/diagnostics/targeted_reporting.py",
        "targeted_reference.py": "experiments/diagnostics/targeted_reference.py",
        "cli.py": "cli.py",
        "core_checkpoints.py": "core/checkpoints.py",
        "core_dataset_generation.py": "core/dataset_generation.py",
        "core_dataset_validation.py": "core/dataset_validation.py",
        "core_environment.py": "core/environment.py",
        "core_provenance.py": "core/provenance.py",
        "core_regions.py": "core/regions.py",
        "core_reporting.py": "core/reporting.py",
        "core_runtime.py": "core/runtime.py",
        "core_worker_execution.py": "core/worker_execution.py",
    }
    current_hashes = {
        name: sha256_file(ROOT / "src" / "research_pipeline" / path)
        for name, path in code_files.items()
    }
    current_hashes["research.py"] = sha256_file(ROOT / "research.py")
    current_hashes["test_targeted_validation.py"] = sha256_file(ROOT / "tests" / "test_targeted_validation.py")
    protocol_changed = False
    required_status = "LOCKED_AFTER_FAILED_TECHNICAL_ATTEMPT_BEFORE_VALID_RESULTS"

    if protocol.get("status") != required_status or lock.get("status") != required_status:
        protocol["status"] = required_status
        protocol_changed = True

    for spec in protocol.get("phase3", {}).get("trajectories", []):
        if "references" in spec:
            spec["planned_seed_ids_not_used"] = spec.pop("references")
            spec["reference_rng_policy"] = (
                "PathTracer frameCount ranges are recorded per pose; planned "
                "fixed-seed IDs are not used by AccumulatePass capture."
            )
            protocol_changed = True

    if protocol.get("renderer_code_sha256") == current_hashes and not protocol_changed:
        return {
            "status": lock["status"], "experiment_id": EXPERIMENT_ID,
            "protocol_sha256": lock["protocol_sha256"], "design_fingerprint": lock["design_fingerprint"],
            "reused_locked_plan": True
        }

    history_path = META / "protocol_lock_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else {"locks": []}
    history.setdefault("locks", []).append({
        "archived_utc": utc_now(), "lock": lock,

    })
    protocol.setdefault("pre_execution_amendments", []).append({
        "amended_utc": utc_now(),
        "previous_renderer_code_sha256": protocol.get("renderer_code_sha256"),
        "renderer_code_sha256": current_hashes
    })
    protocol["renderer_code_sha256"] = current_hashes
    protocol["protocol_body_sha256"] = canonical_digest(
        {k: v for k, v in protocol.items() if k not in {"protocol_body_sha256", "protocol_sha256"}},
    )
    write_json(PROTOCOL_PATH, protocol)
    new_sha = sha256_file(PROTOCOL_PATH)
    new_lock = {
        **lock, "protocol_sha256": new_sha,
        "status": protocol["status"],
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "design_fingerprint": hashlib.sha256((new_sha + lock["config_sha256"]).encode("ascii")).hexdigest(),
        "amended_utc": utc_now()
    }
    write_json(LOCK_PATH, new_lock)
    marker["protocol_sha256"] = new_sha
    marker["design_fingerprint"] = new_lock["design_fingerprint"]
    marker.setdefault("protocol_amendments", []).append({
        "old_protocol_sha256": lock["protocol_sha256"],
        "new_protocol_sha256": new_sha, "amended_utc": utc_now()
    })
    write_json(OUT / "checkpoints" / "execution_started.json", marker)
    write_json(history_path, history)
    write_json(META / "targeted_plan_hashes.json", {
        "protocol": new_sha,
        "config": sha256_file(Path(protocol["config_path"])), "lock": sha256_file(LOCK_PATH),
        "feature_predictor_model": protocol["phase3"]["feature_predictor"]["model_sha256"],
        "renderer_code": current_hashes
    })
    return {
        "status": new_lock["status"], "experiment_id": EXPERIMENT_ID,
        "protocol_sha256": new_sha, "design_fingerprint": new_lock["design_fingerprint"],
        "renderer_code_sha256": current_hashes, "reused_locked_plan": False
    }


def _load_locked() -> tuple[dict, dict, dict]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    config_path = Path(protocol["config_path"])
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if sha256_file(PROTOCOL_PATH) != lock["protocol_sha256"] or sha256_file(config_path) != lock["config_sha256"]:
        raise ValueError("Targeted validation protocol or configuration hash changed after lock")

    allowed_status = {
        "LOCKED_BEFORE_NEW_REFERENCE_RENDERING",
        "LOCKED_AFTER_FAILED_TECHNICAL_ATTEMPT_BEFORE_VALID_RESULTS"
    }

    if protocol.get("status") not in allowed_status or lock.get("status") != protocol.get("status"):
        raise ValueError("Targeted validation protocol is not locked")

    return protocol, lock, config


def _mark_execution_started(stage: str) -> None:
    protocol, lock, _ = _load_locked()
    path = OUT / "checkpoints" / "execution_started.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "schema": "targeted_validation_execution_started_v1", "experiment_id": EXPERIMENT_ID,
        "started_utc": utc_now(), "protocol_sha256": lock["protocol_sha256"],
        "design_fingerprint": lock["design_fingerprint"], "stages": [], "status": "EXECUTION_STARTED"
    }

    if existing.get("status") in {"FAILED_PREFLIGHT_NO_RENDER", "EXECUTION_READY_AFTER_FAILED_TECHNICAL_ATTEMPT"}:
        prior = existing
        existing = {
            "schema": "targeted_validation_execution_started_v1", "experiment_id": EXPERIMENT_ID,
            "started_utc": utc_now(), "protocol_sha256": lock["protocol_sha256"],
            "design_fingerprint": lock["design_fingerprint"], "stages": [], "status": "EXECUTION_STARTED",
            "preflight_failures": prior.get("preflight_failures", []),
            "execution_failures": prior.get("execution_failures", []),
            "protocol_amendments": prior.get("protocol_amendments", [])
        }

    if existing.get("protocol_sha256") != lock["protocol_sha256"]:
        raise ValueError("Cannot change the protocol after any targeted experiment has started")

    stages = existing.get("stages")
    if not isinstance(stages, list):
        stages = []
        existing["stages"] = stages

    if stage not in stages:
        stages.append(stage)

    existing["last_stage_start_utc"] = utc_now()
    write_json(path, existing)


def _record_preflight_no_renderer(stage: str, unit_id: str, error: str) -> None:
    """Record a pre-launch failure without misclassifying it as a GPU execution failure."""
    path = OUT / "checkpoints" / "execution_started.json"
    marker = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
        "schema": "targeted_validation_execution_started_v1", "experiment_id": EXPERIMENT_ID,
        "started_utc": utc_now(), "stages": []
    }
    prior_failures = marker.get("preflight_failures", [])
    failures = [item for item in prior_failures if isinstance(item, dict)] if isinstance(prior_failures, list) else []

    if not any(item.get("unit_id") == unit_id and item.get("error") == error for item in failures):
        failures.append(
            {"time_utc": utc_now(), "stage": stage, "unit_id": unit_id, "error": error, "renderer_launched": False, "gpu_work_started": False},
        )

    marker.update(
        {"status": "EXECUTION_READY_AFTER_FAILED_TECHNICAL_ATTEMPT", "preflight_failures": failures},
    )
    write_json(path, marker)


def _record_execution_failure(stage: str, unit_id: str, error: str) -> None:
    path = OUT / "checkpoints" / "execution_started.json"
    marker = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    failures: list[dict[str, Any]] = list(marker.get("execution_failures", []))
    failures.append(
        {"time_utc": utc_now(), "stage": stage, "unit_id": unit_id, "error": error, "renderer_may_have_started": True},
    )
    marker.update({"status": "EXECUTION_FAILED", "execution_failures": failures})
    write_json(path, marker)


def _amend_protocol_after_failed_reference_attempt() -> dict:
    """Amend the failed, non-result-bearing capture plan to respect Falcor's real SPP cap.

    This is permitted only because the sole attempted renderer unit exited without
    producing any captured image.  The prior lock and all failure artifacts remain
    archived and are named in the new lock's amendment history.
    """
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    old_lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    marker_path = OUT / "checkpoints" / "execution_started.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    old_complete = OUT / "checkpoints" / "high_spp_reference_units.json"
    checkpoint_units = (
        json.loads(old_complete.read_text(encoding="utf-8")).get("units", {})
        if old_complete.is_file()
        else {}
    )

    if marker.get("status") != "EXECUTION_FAILED" or checkpoint_units:
        raise RuntimeError(
            "Protocol may be amended only after the failed pilot and before any valid reference unit",
        )
    # Verify that the failed run did not produce usable outputs.
    failed_units = marker.get("execution_failures", [])

    if len(failed_units) != 1 or not failed_units[0].get("renderer_may_have_started"):
        raise RuntimeError("Expected exactly one preserved failed native reference attempt")

    attempts = list(OUT.glob("datasets/reference_robustness/**/images/*.exr"))

    if attempts:
        raise RuntimeError("A reference image exists; do not amend the protocol after inspecting results")

    root_codes = {
        "dataset_generation.py": "data/generation.py",
        "falcor_reference_capture.py": "data/falcor_capture.py",
        "streaming_worker.py": "workers/streaming.py",
        "final_extension.py": "experiments/six_scene/confirmatory.py",
        "scheduling.py": "scheduling/region_selection.py",
        "targeted_validation.py": "experiments/diagnostics/targeted.py",
        "targeted_analysis.py": "experiments/diagnostics/targeted_analysis.py",
        "targeted_reporting.py": "experiments/diagnostics/targeted_reporting.py",
        "targeted_reference.py": "experiments/diagnostics/targeted_reference.py",
    }
    code_hashes = {name: sha256_file(ROOT / "src" / "research_pipeline" / path)
                   for name, path in root_codes.items()}
    protocol["phase2"]["samples_per_pathtracer_frame"] = 16
    protocol["phase2"]["frames_per_reference_batch"] = 16
    protocol["phase2"]["frames_per_pose"] = 32
    protocol["phase2"]["effective_reference_spp_per_seed"] = 256
    protocol["phase2"]["capture_method"] = (
        "AccumulatePass combines 16 distinct PathTracer frames at the supported maximum 16 spp/frame; "
        "the second independent batch uses the next 16 frameCount seeds. Camera/lighting pose remains fixed per batch pair.")
    protocol["phase2"]["historical_reference_spp_audit"] = {
        "requested_spp_per_original_batch": 64,
        "Falcor_supported_maximum_spp_per_frame": 16,
        "observed_original_log_clamp": True,
        "actual_original_spp_per_batch": 16,
        "actual_original_combined_reference_spp": 32,
        "treatment": "Preserve original image files; disclose actual rendered SPP and use them only as the historical reference condition."
    }

    for row in protocol["phase2"]["frames"]:
        row["original_planned_seed_ids_not_used"] = row.pop("new_reference_seeds", [])
        row["new_sample_seed_ranges"] = [[0, 15], [16, 31]]

    protocol["phase2"].pop("frame_spp_schedule", None)
    protocol["phase3"]["samples_per_pathtracer_frame"] = 16
    protocol["phase3"]["frames_per_reference_batch"] = 4
    protocol["phase3"]["frames_per_pose"] = 8
    protocol["phase3"]["effective_reference_spp_per_seed"] = 64
    protocol["phase3"]["capture_method"] = (
        "AccumulatePass combines four distinct PathTracer frames at 16 spp/frame per reference batch; "
        "pose is held fixed within each 8-frame pair of 64-spp batches.")

    for spec in protocol["phase3"]["trajectories"]:
        spec["sample_seed_ranges_by_frame"] = {
            str(frame): [[index * 8, index * 8 + 3], [index * 8 + 4, index * 8 + 7]]
            for index, frame in enumerate(spec["frames"])}

    protocol["phase3"].pop("frame_spp_schedule", None)
    totals = protocol["render_totals_dry_run"]
    totals["high_spp_reference_frame_captures"] = len(protocol["phase2"]["frames"]) * 2
    totals["high_spp_pathtracer_frames"] = len(protocol["phase2"]["frames"]) * 32
    totals["high_spp_spp_frames"] = len(protocol["phase2"]["frames"]) * 512
    totals["heldout_reference_frame_captures"] = 64 * 2
    totals["heldout_pathtracer_frames"] = 64 * 8
    totals["heldout_reference_spp_per_seed"] = 64
    totals["heldout_reference_spp_frames"] = 64 * 128
    protocol["renderer_code_sha256"] = code_hashes
    protocol.setdefault("pre_execution_amendments", []).append({
        "amended_utc": utc_now(),
        "prior_attempt": failed_units[0],
        "valid_new_images_before_amendment": 0,
        "original_files_modified": False
    })
    protocol["protocol_body_sha256"] = canonical_digest(
        {k: v for k, v in protocol.items() if k not in {"protocol_body_sha256", "protocol_sha256"}},
    )
    write_json(PROTOCOL_PATH, protocol)
    new_protocol_sha = sha256_file(PROTOCOL_PATH)
    history_path = META / "protocol_lock_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else {"locks": []}
    history.setdefault("locks", []).append({
        "archived_utc": utc_now(), "lock": old_lock,
    })
    write_json(history_path, history)
    new_lock = {
        **old_lock, "protocol_sha256": new_protocol_sha,
        "protocol_body_sha256": protocol["protocol_body_sha256"],
        "design_fingerprint": hashlib.sha256((new_protocol_sha + protocol["config_sha256"]).encode("ascii")).hexdigest(),
        "status": "LOCKED_AFTER_FAILED_TECHNICAL_ATTEMPT_BEFORE_VALID_RESULTS",
        "amended_utc": utc_now()
    }
    write_json(LOCK_PATH, new_lock)
    marker.setdefault("protocol_amendments", []).append({
        "old_protocol_sha256": old_lock["protocol_sha256"],
        "new_protocol_sha256": new_protocol_sha, "old_design_fingerprint": old_lock["design_fingerprint"],
        "new_design_fingerprint": new_lock["design_fingerprint"], "amended_utc": utc_now()
    })
    marker["protocol_sha256"] = new_protocol_sha
    marker["design_fingerprint"] = new_lock["design_fingerprint"]
    marker["status"] = "EXECUTION_READY_AFTER_FAILED_TECHNICAL_ATTEMPT"
    write_json(marker_path, marker)
    write_json(META / "targeted_plan_hashes.json", {
        "protocol": new_protocol_sha,
        "config": sha256_file(Path(protocol["config_path"])), "lock": sha256_file(LOCK_PATH),
        "feature_predictor_model": protocol["phase3"]["feature_predictor"]["model_sha256"],
        "renderer_code": code_hashes
    })
    return {
        "status": new_lock["status"], "old_protocol_sha256": old_lock["protocol_sha256"],
        "protocol_sha256": new_protocol_sha, "design_fingerprint": new_lock["design_fingerprint"],
        "actual_original_reference_spp_per_batch": 16, "new_batch_method": "16 x 16 spp with AccumulatePass"
    }


def _archive_incomplete_unit(output_dir: Path, unit_id: str) -> dict | None:
    if not output_dir.exists():
        return None


    if validate_existing_dataset(output_dir):
        return None

    if not any(output_dir.iterdir()):
        output_dir.rmdir()
        return None

    archive_root = OUT / "checkpoints" / "failed_preflight_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / f"{unit_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output_dir.rename(archive)
    archived_files: list[dict[str, Any]] = []
    record = {
        "unit_id": unit_id, "archived_path": str(archive.resolve()),
        "archived_utc": utc_now(),
        "files": archived_files
    }

    for path in archive.rglob("*"):
        if path.is_file():
            archived_files.append(
                {"path": str(path.resolve()), "sha256": sha256_file(path), "size": path.stat().st_size},
            )

    write_json(archive / "archive_manifest.json", record)
    return record


def _capture_accumulated_reference_poses(*, unit_id: str, scene_path: Path,
                                         source_capture_config: dict, poses: list[dict], frames_per_batch: int,
                                         output_dir: Path, experiment_id: str = EXPERIMENT_ID,
                                         validation_filename: str = "capture_validation.json") -> dict:
    """Capture two independent accumulated PathTracer batches for each fixed pose."""

    runtime_bin, mogwai, native_script = runtime_paths()
    width, height = int(source_capture_config["width"]), int(source_capture_config["height"])

    if width <= 0 or height <= 0:
        raise ValueError("Accumulated reference width and height must be positive integers")

    output_dir.mkdir(parents=True, exist_ok=False)
    images_dir = output_dir / "images"
    logs_dir = output_dir / "logs"
    images_dir.mkdir()
    logs_dir.mkdir()
    animated_pose_freeze = bool(source_capture_config.get("scene_animation_enabled", False))
    warmup_frames = (int(source_capture_config.get("animated_reference_warmup_frames", 2))
                     if animated_pose_freeze else 0)
    frames_per_pose = 2 * int(frames_per_batch)
    runtime_span = warmup_frames + frames_per_pose

    if animated_pose_freeze and int(frames_per_batch) != 16:
        raise ValueError(
            "Animated reference pose freezing is defined only for the existing 16-frame accumulation batches",
        )

    if animated_pose_freeze:
        capture_frames = sorted(
            [index * runtime_span + warmup_frames + frames_per_batch for index in range(len(poses))]
            + [index * runtime_span + warmup_frames + frames_per_pose for index in range(len(poses))])
    else:
        capture_frames = sorted(
            [index * frames_per_pose + frames_per_batch for index in range(len(poses))]
            + [index * frames_per_pose + frames_per_pose for index in range(len(poses))]
        )

    run_id = f"{experiment_id}_{unit_id}_accumulated"
    config_path = output_dir / "capture_config.json"
    prefix = f"targeted_{unit_id}"
    config: dict[str, Any] = {
        "schema": "targeted_accumulated_reference_capture_v1",
        "run_id": run_id, "project_root": str(ROOT),
        "scene_path": str(scene_path.resolve()), "scene": str(scene_path.resolve()),
        "width": width, "height": height, "fixed_seed": 0,
        "samples_per_pixel": 16, "capture_role": "independent_reference",
        "capture_frames": capture_frames, "allow_noncontiguous_frames": True,
        "capture_prefix": prefix, "output_dir": str(images_dir.resolve()),
        "run_dir": str(output_dir.resolve()), "capture_guides": True,
        "show_ui": False, "optix_capture": False, "drain_frames": 2,
        "camera_motion": source_capture_config.get("camera_motion", {"sequence": "static"}),
        "lighting_change": source_capture_config.get("lighting_change", {"sequence": "static"}),
        "clock": source_capture_config.get("clock", {}),
        "scene_animation_enabled": animated_pose_freeze,
        "scene_animation_usda": source_capture_config.get("reference_animation_usda"),
        "accumulated_reference": {
            "frames_per_batch": int(frames_per_batch),
            "frames_per_pose": frames_per_pose,
            # Source capture frame IDs are global clock frames (first rendered
            # frame is 1); scene schedules advance from callback frame 0.
            # Keep both IDs explicit so camera/light state matches the source.
            "pose_frames": [int(row.get("schedule_frame", row["frame"])) for row in poses],
            "pose_source_frames": [int(row["frame"]) for row in poses],
            "samples_per_pathtracer_frame": 16,
            "samples_per_batch": int(frames_per_batch) * 16,
            "sample_seed_policy": (
                "PathTracer frameCount; two disjoint consecutive seed ranges per "
                "pose; global capture frame = PathTracer frameCount + 1"
            ),
        },
    }

    if animated_pose_freeze:
        config["accumulated_reference"]["animated_pose_freeze"] = {
            "warmup_frames": warmup_frames,
            'scene_state_policy': (
                'use a reference-only USD animation retimed to hold the requested source geometry pose; '
                'keep scene animation evaluation active and exclude settle/seed-offset frames before '
                'accumulation'
            ),
            "sample_seed_range_policy": "preserve the two 16-pass batches as disjoint frameCount ranges; exclude two non-accumulated settle frames",
        }

    write_json(config_path, config)
    env = os.environ.copy()
    env["REGION_RESEARCH_FALCOR_CONFIG"] = str(config_path.resolve())
    env["REGION_RESEARCH_PROJECT_ROOT"] = str(ROOT)

    if animated_pose_freeze:
        animation_path = config.get("scene_animation_usda")

        if not animation_path:
            raise ValueError("Animated reference capture requires a pre-generated retimed USD animation asset")

        animation_path = Path(str(animation_path))

        if not animation_path.is_absolute():
            animation_path = ROOT / animation_path

        animation_path = animation_path.resolve(strict=True)
        env["REGION_RESEARCH_SCENE_ANIMATION_USDA"] = str(animation_path)
        config["scene_animation_usda"] = str(animation_path)

    write_json(config_path, config)
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["PATH"] = str(runtime_bin) + os.pathsep + env.get("PATH", "")
    stdout_path, stderr_path = logs_dir / "mogwai.stdout.log", logs_dir / "mogwai.stderr.log"
    falcor_log = logs_dir / "mogwai.falcor.log"
    command = [
        str(mogwai), "--device-type=d3d12", "--headless", "--verbosity=4",
        f"--logfile={falcor_log.resolve()}", f"--script={native_script.resolve()}",
        f"--width={width}", f"--height={height}"
    ]
    started: dict[str, Any] = {
        "schema": "targeted_accumulated_reference_started_v1", "run_id": run_id,
        "command": command, "started_utc": utc_now(), "config_sha256": sha256_file(config_path), "pid": None
    }
    write_json(output_dir / "started.json", started)
    gpu_before = nvidia_snapshot()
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
        write_json(output_dir / "started.json", started)

        try:
            returncode = process.wait(timeout=14400)
        except subprocess.TimeoutExpired:
            process.terminate()

            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

            raise TimeoutError(f"Mogwai accumulated reference exceeded 14400s: {run_id}")

    elapsed = (time.perf_counter_ns() - start_ns) / 1e9
    finish = {
        "schema": "targeted_accumulated_reference_finished_v1", "run_id": run_id,
        "returncode": int(returncode), "elapsed_seconds": elapsed, "finished_utc": utc_now(),
        "gpu_before": gpu_before, "gpu_after": nvidia_snapshot()
    }
    write_json(output_dir / "finished.json", finish)

    if returncode != 0:
        raise RuntimeError(
            f"Mogwai exited {returncode} for accumulated reference {run_id}; see {stderr_path} and {falcor_log}",
        )

    captures = {}

    for pose_index, pose in enumerate(poses):
        first_frame = pose_index * runtime_span + warmup_frames + frames_per_batch
        second_frame = pose_index * runtime_span + warmup_frames + frames_per_pose
        paths = []

        for captured_frame in (first_frame, second_frame):
            path = images_dir / f"{prefix}.AccumulatePass.output.{captured_frame}.exr"

            if not path.is_file():
                raise FileNotFoundError(f"Missing accumulated reference output: {path}")

            paths.append(path)

        guide_frames = (first_frame, second_frame)
        guides = {}

        for role, falcor_output in (
                ("albedo", "diffuseOpacity"),
                ("normal", "guideNormalW"), ("motion", "mvec")
        ):
            guide_paths = [images_dir / f"{prefix}.GBufferRT.{falcor_output}.{frame}.exr"
                           for frame in guide_frames]

            if any(not path.is_file() for path in guide_paths):
                raise FileNotFoundError(f"Missing accumulated-reference alignment guide {role}: {guide_paths}")

            guides[role] = {batch: {"path": str(path.resolve()), "sha256": sha256_file(path), "captured_runtime_frame": frame}
                            for batch, path, frame in zip(("batch_a", "batch_b"), guide_paths, guide_frames)}

        seed_start = (pose_index * runtime_span + warmup_frames
                      if animated_pose_freeze else pose_index * frames_per_pose)
        captures[str(pose["frame"])] = {
            "frame": int(pose["frame"]), "pose_index": pose_index,
            "schedule_frame": int(pose.get("schedule_frame", pose["frame"])),
            "global_capture_frame_offset": 1,
            "batch_a": {
                "path": str(paths[0].resolve()), "sha256": sha256_file(paths[0]),
                "captured_runtime_frame": first_frame,
                "pathtracer_framecount_seeds": list(range(seed_start, seed_start + frames_per_batch)),
                "samples_per_pixel": frames_per_batch * 16
            },
            "batch_b": {
                "path": str(paths[1].resolve()), "sha256": sha256_file(paths[1]),
                "captured_runtime_frame": second_frame,
                "pathtracer_framecount_seeds": list(range(seed_start + frames_per_batch, seed_start + frames_per_pose)),
                "samples_per_pixel": frames_per_batch * 16
            },
            "guides": guides,
        }

    validation = {
        "schema": "targeted_accumulated_reference_validation_v1",
        "status": "COMPLETE", "run_id": run_id, "config_path": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path), "native_script": str(native_script.resolve()),
        "native_script_sha256": sha256_file(native_script), "executable": str(mogwai.resolve()),
        "executable_sha256": sha256_file(mogwai), "scene_path": str(scene_path.resolve()),
        "scene_sha256": sha256_file(scene_path), "pathtracer_spp_per_frame": 16,
        "accumulation_pass": "Falcor AccumulatePass, SingleCompensated, fixed pose per batch",
        "animated_scene_pose_freeze": animated_pose_freeze,
        "animated_scene_clock": config.get("clock"),
        "scene_animation_usda": config.get("scene_animation_usda"),
        "scene_animation_usda_sha256": (sha256_file(Path(str(config["scene_animation_usda"])))
                                        if config.get("scene_animation_usda") else None),
        "captures": captures, "elapsed_seconds": elapsed,
        "log_spp_clamp_warning": any("must be in the range [1, 16]" in line for line in falcor_log.read_text(errors="ignore").splitlines()),
        "outputs_sha256": {str(path.resolve()): sha256_file(path) for path in images_dir.glob("*.exr")}
    }
    validation_path = output_dir / validation_filename
    write_json(validation_path, validation)
    return {
        "status": "COMPLETE", "run_id": run_id,
        "capture_validation": str(validation_path.resolve()),
        "capture_validation_sha256": sha256_file(validation_path), "captures": captures,
        "elapsed_seconds": elapsed, "config_sha256": sha256_file(config_path),
        "capture_output_count": len(list(images_dir.glob("*.exr")))
    }


def generate_high_spp_references(limit: int | None = None) -> dict:
    from .targeted_reference import generate_high_spp_references as implementation
    return implementation(limit=limit)


def generate_reference_technical_pilot() -> dict:
    from .targeted_reference import generate_reference_technical_pilot as implementation
    return implementation()


def _heldout_source_records(
    spec: dict,
) -> tuple[dict, dict, dict]:
    """Return source capture config, frame-to-file records, and capture provenance."""

    if spec.get("source_capture_dir"):
        source_dir = Path(spec["source_capture_dir"]).resolve(strict=True)
        config_path = source_dir / "capture_config.json"

        if sha256_file(config_path) != spec["source_capture_config_sha256"]:
            raise ValueError(f"Held-out source capture config hash changed: {config_path}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        validation_path = source_dir / "capture_validation.json"

        if not validation_path.is_file():
            raise FileNotFoundError(f"Held-out source input lacks a capture validation record: {source_dir}")

        validation = json.loads(validation_path.read_text(encoding="utf-8"))

        if validation.get("returncode") != 0 or validation.get("capture_role") != "denoiser_input":
            raise ValueError(f"Held-out source capture is not a valid 1-SPP input capture: {source_dir}")

        if [int(x) for x in validation.get("frames", [])] != list(map(int, spec["frames"])):
            raise ValueError(f"Held-out source frames do not match protocol: {source_dir}")

        if sha256_file(validation_path) != sha256_file(source_dir / "capture_validation.json"):
            raise ValueError(f"Unable to verify held-out capture validation: {validation_path}")

        record_by_key: dict[tuple[int, str, str], dict[str, Any]] = {
            (int(row["frame"]), str(row["node"]), str(row["output"])): row
            for row in validation.get("files", [])
            if isinstance(row, dict)
        }
        file_records = {}

        for frame in spec["frames"]:
            row = {}

            for role, node, out_name in (
                    ("color", "PathTracer", "color"),
                    ("albedo", "GBufferRT", "diffuseOpacity"),
                    ("normal", "GBufferRT", "guideNormalW"),
                    ("motion", "GBufferRT", "mvec")
            ):
                file_record = record_by_key.get((int(frame), node, out_name))

                if file_record is None:
                    raise ValueError(f"Missing validated source {role} at {spec['dataset_id']}/f{frame}")

                path = Path(file_record["path"]).resolve(strict=True)

                if sha256_file(path) != file_record["sha256"]:
                    raise ValueError(f"Source image hash mismatch: {path}")

                row[role] = path

            file_records[str(frame)] = row

        return config, file_records, {
            "capture_config": str(config_path.resolve()),
            "capture_config_sha256": sha256_file(config_path), "capture_validation": str(validation_path.resolve()),
            "capture_validation_sha256": sha256_file(validation_path), "source_capture_dir": str(source_dir)
        }

    runtime_bin, mogwai, native_script = runtime_paths()
    source_root = OUT / "datasets" / "heldout_source_inputs" / spec["dataset_id"]

    if source_root.exists():
        _archive_incomplete_unit(source_root, f"{spec['dataset_id']}_source_input")

    source_root.mkdir(parents=True, exist_ok=False)
    job = {
        "dataset_id": spec["dataset_id"], "run_id": f"{EXPERIMENT_ID}_{spec['dataset_id']}_input",
        "output_dir": str(source_root.resolve()), "samples_per_pixel_per_seed": 1,
        "mogwai_executable": str(mogwai.resolve()), "native_timeout_seconds": 14400,
        "frame_spp_schedule": {}, "allow_noncontiguous_frames": False
    }
    source_motion = {"camera_motion": spec["motion"], "lighting_change": spec["lighting"]}
    capture = capture_one_seed(job, int(spec["input_seed"]), True, source_motion,
        Path(spec["scene_path"]).resolve(strict=True), runtime_bin, native_script,
        list(map(int, spec["frames"])), 960, 540, capture_role="denoiser_input",
        capture_group="raw_input", optix_capture=False)
    config_path = Path(capture["run_dir"]) / "capture_config.json"
    validation_path = Path(capture["capture_validation"])
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records: dict[tuple[int, str, str], dict[str, Any]] = {
        (int(row["frame"]), str(row["node"]), str(row["output"])): row
        for row in capture["files"]
        if isinstance(row, dict)
    }
    file_records = {}

    for frame in spec["frames"]:
        row = {}

        for role, node, out_name in (
                ("color", "PathTracer", "color"),
                ("albedo", "GBufferRT", "diffuseOpacity"),
                ("normal", "GBufferRT", "guideNormalW"),
                ("motion", "GBufferRT", "mvec")
        ):
            record = records.get((int(frame), node, out_name))

            if record is None:
                raise ValueError(f"New held-out capture is missing {role} at frame {frame}")

            path = Path(record["path"]).resolve(strict=True)

            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"New held-out input capture artifact hash mismatch: {path}")

            row[role] = path

        file_records[str(frame)] = row

    provenance = {
        "capture_config": str(config_path.resolve()), "capture_config_sha256": sha256_file(config_path),
        "capture_validation": str(validation_path.resolve()), "capture_validation_sha256": sha256_file(validation_path),
        "source_capture_dir": capture["run_dir"], "generated_input_seed": int(spec["input_seed"])
    }
    return config, file_records, provenance


def _generate_one_heldout_dataset(spec: dict) -> dict:
    output = Path(spec["output_dir"])

    if validate_existing_dataset(output):
        manifest = json.loads((output / "input_manifest.json").read_text(encoding="utf-8"))
        return {
            "status": "REUSED", "dataset_id": spec["dataset_id"],
            "output_dir": str(output.resolve()), "input_manifest_sha256": sha256_file(output / "input_manifest.json"),
            "generation_complete_sha256": sha256_file(output / "generation_complete.json"),
            "frame_count": len(manifest["frames"])
        }

    if output.exists():
        _archive_incomplete_unit(output, spec["dataset_id"])

    output.mkdir(parents=True, exist_ok=False)
    input_dir = output / "inputs"
    input_dir.mkdir()
    source_config, source_files, source_provenance = _heldout_source_records(spec)
    scene_path = Path(spec["scene_path"]).resolve(strict=True)
    capture_dir = OUT / "datasets" / "heldout_reference_captures" / spec["dataset_id"]
    poses = [{"frame": int(frame)} for frame in spec["frames"]]
    from .targeted_reference import _load_valid_accumulated_capture

    capture = _load_valid_accumulated_capture(capture_dir, scene_path, 4, poses)

    if capture is None:
        if capture_dir.exists():
            _archive_incomplete_unit(capture_dir, f"{spec['dataset_id']}_references")

        _mark_execution_started("phase3_heldout_datasets")
        capture = _capture_accumulated_reference_poses(unit_id=f"heldout_{spec['dataset_id']}",
            scene_path=scene_path, source_capture_config=source_config, poses=poses,
            frames_per_batch=4, output_dir=capture_dir)
        capture = json.loads(Path(capture["capture_validation"]).read_text(encoding="utf-8"))

    capture_validation_path = Path(capture_dir) / "capture_validation.json"
    capture_validation_sha = sha256_file(capture_validation_path)
    alignment_records, frame_manifest, artifact_hashes = [], {}, {}

    for frame in map(int, spec["frames"]):
        source = source_files[str(frame)]
        ref = capture["captures"][str(frame)]
        per_frame_alignment = {}

        for role in ("albedo", "normal"):
            input_array = read_exr_raw(source[role], 960, 540)
            reference_array = read_exr_raw(Path(ref["guides"][role]["batch_a"]["path"]), 960, 540)
            exact = input_array.shape == reference_array.shape and np.array_equal(input_array, reference_array)
            max_abs = float(np.max(np.abs(input_array.astype(np.float64) - reference_array.astype(np.float64))))

            if not exact:
                raise ValueError(
                    f"Held-out scene reference guide mismatch {role} {spec['dataset_id']}/f{frame}: {max_abs}",
                )

            per_frame_alignment[role] = {
                "exact_pixel_match": True, "max_abs": max_abs,
                "input_sha256": sha256_file(source[role]), "reference_guide_sha256": ref["guides"][role]["batch_a"]["sha256"]
            }

        alignment_records.append({"frame": frame, "aovs": per_frame_alignment})
        outputs = {}

        for role in ("color", "albedo", "normal"):
            array = read_exr_rgb(source[role], 960, 540)

            if role == "color" and float(array.min()) < 0:
                raise ValueError(f"Negative HDR input sample in {spec['dataset_id']}/f{frame}")

            target = input_dir / f"frame{frame:04d}_{role}.pfm"
            write_pfm_atomic(target, array.astype(np.float32, copy=False))
            artifact_hashes[str(target.resolve())] = sha256_file(target)
            outputs[role] = {
                "path": str(target.resolve()), "sha256": sha256_file(target),
                "resolution": [960, 540], "channels": 3, "dtype": "float32", "finite": True
            }

        a = read_exr_rgb(Path(ref["batch_a"]["path"]), 960, 540)
        b = read_exr_rgb(Path(ref["batch_b"]["path"]), 960, 540)

        if np.array_equal(a, b):
            raise ValueError(f"Held-out independent reference batches are identical at {spec['dataset_id']}/f{frame}")

        mean = ((a.astype(np.float64) + b.astype(np.float64)) * 0.5).astype(np.float32)
        ref_arrays = {"a": a, "b": b, "mean": mean}
        ref_names = {"a": "reference_a_64spp.pfm", "b": "reference_b_64spp.pfm", "mean": f"frame{frame:04d}_reference.pfm"}

        for key, array in ref_arrays.items():
            target = input_dir / ref_names[key]

            if key == "a" or key == "b":
                # Keep per-frame batches separate to make their identity auditable.
                target = input_dir / f"frame{frame:04d}_{ref_names[key]}"

            write_pfm_atomic(target, array.astype(np.float32, copy=False))
            artifact_hashes[str(target.resolve())] = sha256_file(target)

            if key == "mean":
                outputs["reference"] = {
                    "path": str(target.resolve()), "sha256": sha256_file(target),
                    "resolution": [960, 540], "channels": 3, "dtype": "float32", "finite": True
                }

        motion = source["motion"]
        motion_raw = read_exr_raw(motion, 960, 540)

        if motion_raw.shape[:2] != (540, 960) or motion_raw.shape[2] < 2:
            raise ValueError(f"Invalid held-out motion-vector AOV at {motion}")

        for path in (
                source["color"], source["albedo"], source["normal"], motion,
                Path(ref["batch_a"]["path"]), Path(ref["batch_b"]["path"])
        ):
            artifact_hashes[str(path.resolve())] = sha256_file(path)

        diff = a.astype(np.float64) - b.astype(np.float64)
        frame_manifest[str(frame)] = {
            "source_files_sha256": {key: sha256_file(path) for key, path in source.items()},
            "source_file_paths": {key: str(path.resolve()) for key, path in source.items()},
            "outputs": outputs,
            "motion_vector": {
                "path": str(motion.resolve()), "sha256": sha256_file(motion),
                "resolution": [960, 540], "channels": int(motion_raw.shape[2]), "finite": True
            },
            "reference": {
                "kind": "independent_pathtracer_monte_carlo_mean", "samples_per_pixel": 128,
                "seed_a_frameCount_range": ref["batch_a"]["pathtracer_framecount_seeds"],
                "seed_b_frameCount_range": ref["batch_b"]["pathtracer_framecount_seeds"],
                "independent_of_input_seed": True,
                "split_rmse": float(np.sqrt(np.mean(diff * diff))),
            }
        }

    manifest: dict[str, Any] = {
        "schema": "research_dataset_manifest_v2", "dataset_id": spec["dataset_id"],
        "scene_id": spec["scene_id"], "sequence_id": spec["dataset_id"] + "_frames24_39",
        "split": "heldout_test", "frames": frame_manifest, "resolution": [960, 540],
        "reference_kind": "independent_pathtracer_monte_carlo_mean", "independent_reference_available": True,
        "reference_provenance": {
            "renderer": "Falcor Mogwai PathTracer + AccumulatePass",
            "denoiser_in_reference_path": False, "low_spp_input_samples_per_pixel": 1,
            "high_spp_reference_samples_per_pixel": 128, "reference_batches": [
                {
                    "samples_per_pixel": 64, "capture_validation": str(capture_validation_path.resolve()),
                    "capture_validation_sha256": capture_validation_sha
                }
            ],
            "input_fixed_seed": int(spec["input_seed"]), "input_capture": source_provenance,
            "input_capture_config_sha256": source_provenance["capture_config_sha256"],
            "scene_sha256": sha256_file(scene_path), "motion_vectors_channels": [0, 1],
            "camera_motion": spec["motion"], "lighting_change": spec["lighting"],
            "color_space": "linear RGB HDR float32; OpenCV EXR converted to RGB PFM",
            "spatiotemporal_alignment": (
                "Exact albedo and normal guide agreement at target camera poses; "
                "motion vectors are sourced from the original 1-SPP trajectory."
            ),
            "aov_alignment_verified": all(row["aovs"][k]["exact_pixel_match"] for row in alignment_records for k in ("albedo", "normal")),
            "aov_alignment_records": alignment_records,
            "pathtracer_spp_per_frame": 16, "accumulation_frames_per_batch": 4,
            "seed_policy": "Distinct non-overlapping PathTracer frameCount ranges per batch at each fixed pose."
        }
    }
    manifest_path = output / "input_manifest.json"
    write_json(manifest_path, manifest)
    artifact_hashes[str(manifest_path.resolve())] = sha256_file(manifest_path)
    generation_fingerprint = canonical_digest({
        "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": json.loads(LOCK_PATH.read_text(encoding="utf-8"))["design_fingerprint"],
        "dataset_id": spec["dataset_id"], "input_manifest_sha256": sha256_file(manifest_path),
        "source_capture_validation_sha256": source_provenance["capture_validation_sha256"],
        "reference_capture_validation_sha256": capture_validation_sha
    })
    complete = {
        "schema": "independent_reference_generation_complete_v1",
        "run_id": f"{EXPERIMENT_ID}_{spec['dataset_id']}", "finished_utc": utc_now(),
        "generation_fingerprint": generation_fingerprint, "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path), "reference_kind": manifest["reference_kind"],
        "independent_reference_available": True, "frames": list(map(int, spec["frames"])),
        "reference_batch_count": 2, "aov_alignment_verified": manifest["reference_provenance"]["aov_alignment_verified"],
        "artifact_sha256": artifact_hashes
    }
    complete_path = output / "generation_complete.json"
    write_json(complete_path, complete)
    validation = validate_existing_dataset(output)

    if validation is None:
        raise RuntimeError(f"Held-out dataset validation failed: {output}")

    return {
        "status": "COMPLETE", "dataset_id": spec["dataset_id"], "output_dir": str(output.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path), "generation_complete_sha256": sha256_file(complete_path),
        "frame_count": len(frame_manifest), "reference_capture_validation_sha256": capture_validation_sha,
        "source_capture_validation_sha256": source_provenance["capture_validation_sha256"],
        "generation_fingerprint": generation_fingerprint
    }


def generate_heldout_datasets() -> dict:
    protocol, _, _ = _load_locked()
    checkpoint_path = OUT / "checkpoints" / "heldout_dataset_units.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {"units": {}}
    rows = []

    for spec in protocol["phase3"]["trajectories"]:
        existing: dict[str, Any] | None = checkpoint.setdefault("units", {}).get(spec["dataset_id"])

        if isinstance(existing, dict) and existing.get("status") in {"COMPLETE", "REUSED"}:
            try:
                if all(
                    Path(path).is_file() and sha256_file(Path(path)) == digest
                    for path, digest in existing.get("hashes", {}).items()
                ):
                    rows.append(existing)
                    continue
            except (OSError, TypeError):
                pass

        _mark_execution_started("phase3_heldout_datasets")

        try:
            result = _generate_one_heldout_dataset(spec)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            _record_execution_failure("phase3_heldout_datasets", spec["dataset_id"], message)
            write_json(checkpoint_path, checkpoint)
            raise

        output_dir = Path(spec["output_dir"])
        complete_path = output_dir / "generation_complete.json"
        unit = {
            "status": "COMPLETE", **result, "reference_spp_per_batch": 64,
            "reference_seed_policy": "per-frame disjoint PathTracer frameCount intervals; no fixed seed IDs",
            "hashes": {
                str(complete_path.resolve()): sha256_file(complete_path),
                str((output_dir / "input_manifest.json").resolve()): sha256_file(output_dir / "input_manifest.json")
            }
        }
        checkpoint["units"][spec["dataset_id"]] = unit
        write_json(checkpoint_path, checkpoint)
        rows.append(unit)

    return {
        "status": "COMPLETE", "dataset_count": len(rows), "frames": 64,
        "new_input_frames": 16, "reference_frame_batches": 128, "units": rows
    }


def _prepare_heldout_runtime() -> tuple[dict, dict, dict, dict]:
    protocol, lock, config = _load_locked()
    registry_entries = {}

    for spec in protocol["phase3"]["trajectories"]:
        output = Path(spec["output_dir"])
        generation = json.loads((output / "generation_complete.json").read_text(encoding="utf-8"))
        spec_for_entry = {**spec, "sequence_id": spec["dataset_id"] + "_frames24_39", "split": "heldout_test"}
        registry_entries[spec["dataset_id"]] = registry_entry(spec_for_entry, output, generation)

    registry_path = OUT / "datasets" / "dataset_registry.json"
    write_json(registry_path, {
        "schema": "targeted_validation_dataset_registry_v1",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": lock["design_fingerprint"],
        "datasets": registry_entries
    })
    state = read_state(config)

    if state.get("experiment_id") != EXPERIMENT_ID or state.get("design_fingerprint") != lock["design_fingerprint"]:
        raise ValueError("Held-out process checkpoint belongs to a different targeted design")

    runtime = base_runtime()
    model_payload = json.loads(Path(protocol["phase3"]["feature_predictor"]["model"]).read_text(encoding="utf-8"))
    return protocol, config, state, {"registry": registry_entries, "runtime": runtime, "predictor": model_payload["model"]}


def run_heldout_streaming() -> dict:
    protocol, config, state, bundle = _prepare_heldout_runtime()
    _mark_execution_started("phase3_heldout_streaming")
    jobs = []

    for dataset_id, entry in bundle["registry"].items():
        for policy, budget in (("FullRUN", 1), ("AgeMotion", 4), ("FeaturePredictor", 4)):
            for replicate in range(1, 11):
                jobs.append((dataset_id, entry, policy, budget, replicate))

    random.Random(20261112).shuffle(jobs)
    results, failures = [], []

    for index, (dataset_id, entry, policy, budget, replicate) in enumerate(jobs, start=1):
        record, info = run_worker_unit(config, state, entry, bundle["runtime"], policy, budget, "HIGH", replicate,
            sample_frames=[], predictor_model=bundle["predictor"] if policy == "FeaturePredictor" else None,
            compute_hdr_flip=True)

        if record is None:
            failures.append(
                {"dataset_id": dataset_id, "policy": policy, "replicate": replicate, "failure": info.get("attempt", {}).get("failure")},
            )
        else:
            results.append({
                "dataset_id": dataset_id, "policy": policy,
                "replicate": replicate, "reused": bool(info.get("reused")),
                "summary_path": info["attempt"].get("summary_path"),
                "summary_sha256": sha256_file(Path(info["attempt"]["summary_path"]))
            })

        if index % 5 == 0 or index == len(jobs):
            write_state(config, state)
            write_json(OUT / "checkpoints" / "heldout_streaming_progress.json", {
                "schema": "targeted_validation_streaming_progress_v1", "updated_utc": utc_now(),
                "completed_or_reused": len(results), "failures": len(failures), "total": len(jobs),
                "last_unit": {"dataset_id": dataset_id, "policy": policy, "replicate": replicate}
            })

    write_json(OUT / "checkpoints" / "heldout_streaming_run.json", {
        "schema": "targeted_validation_streaming_run_v1", "finished_utc": utc_now(),
        "completed_or_reused": results, "failures": failures, "total_units": len(jobs),
        "status": "COMPLETE" if not failures else "PARTIALLY_COMPLETE"
    })
    return {
        "status": "COMPLETE" if not failures else "PARTIALLY_COMPLETE",
        "completed_or_reused": len(results), "failures": len(failures),
        "total_units": len(jobs), "failure_rows": failures
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze() -> dict:
    from .targeted_analysis import analyze as implementation
    return implementation()


def report() -> dict:
    from .targeted_reporting import report as implementation
    return implementation()


def audit_existing_data() -> dict:
    from .targeted_reporting import audit_existing_data as implementation
    return implementation()


def package() -> dict:
    from .targeted_reporting import package as implementation
    return implementation()


capture_accumulated_reference_poses = _capture_accumulated_reference_poses
archive_incomplete_unit = _archive_incomplete_unit
load_locked = _load_locked
mark_execution_started = _mark_execution_started
record_execution_failure = _record_execution_failure
record_preflight_no_renderer = _record_preflight_no_renderer
