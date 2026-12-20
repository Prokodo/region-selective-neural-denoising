import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..data import generation as generation_module
from ..data.catalog import resolve_path
from ..data.scene_integrity import identity_for_scene_name, verify_registered_historical_scene
from ..experiments.diagnostics.targeted import _capture_accumulated_reference_poses
from ..data.generation import read_exr_raw, read_exr_rgb, write_pfm_atomic
from ..core.io import (
    sha256_file as _shared_sha,
    read_json as _shared_read_json,
    atomic_write_json_sorted_newline as _shared_write_json,
    utc_now as _shared_utc,
)

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ID = "denoising_reference_revalidation_20261113"
OUT = ROOT / "runs/reference_512spp" / EXPERIMENT_ID
DATA_ROOT = Path(os.environ.get("RESEARCH_DATA_ROOT", ROOT)).expanduser().resolve()
REPORTS = OUT / "reports"
PLAN_PATH = OUT / "reference_rebuild_plan.json"
LOCK_PATH = OUT / "reference_rebuild_lock.json"
PROGRESS_PATH = OUT / "checkpoints" / "reference_rebuild_progress.json"

DATASET_PATHS = {
    "arcade_camera_cut_independent_128spp": DATA_ROOT / "results/generated_datasets/arcade_camera_cut_independent_128spp",
    "arcade_lateral_pan_independent_128spp": DATA_ROOT / "results/generated_datasets/arcade_lateral_pan_independent_128spp",
    "bunny_camera_cut_independent_128spp": DATA_ROOT / "results/generated_datasets/bunny_camera_cut_independent_128spp",
    "bunny_lateral_pan_independent_128spp": DATA_ROOT / "results/generated_datasets/bunny_lateral_pan_independent_128spp_attempt_20261103T164451Z",
    "cornell_box_camera_cut_independent_128spp": DATA_ROOT / "results/generated_datasets/cornell_box_camera_cut_independent_128spp",
    "cornell_box_lateral_pan_independent_128spp": DATA_ROOT / "results/generated_datasets/cornell_box_lateral_pan_independent_128spp",
    "extension_dynamic_occlusion_camera_cut": DATA_ROOT / "results/six_scene_cohort/datasets/extension_dynamic_occlusion_camera_cut_attempt_02",
    "extension_glossy_materials_camera_cut": DATA_ROOT / "results/six_scene_cohort/datasets/extension_glossy_materials_camera_cut_attempt_02",
    "extension_glossy_materials_lateral_pan": DATA_ROOT / "results/six_scene_cohort/datasets/extension_glossy_materials_lateral_pan",
    "extension_hf_geometry_camera_cut": DATA_ROOT / "results/six_scene_cohort/datasets/extension_hf_geometry_camera_cut",
    "extension_hf_geometry_lateral_pan": DATA_ROOT / "results/six_scene_cohort/datasets/extension_hf_geometry_lateral_pan",
    "extension_hf_geometry_static_64f": DATA_ROOT / "results/six_scene_cohort/datasets/extension_hf_geometry_static_64f_attempt_02",
}


def _utc() -> str:
    return _shared_utc()


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_hash(value: object) -> str:
    return _hash_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
    )


def _write_json(path: Path, value: dict) -> None:
    _shared_write_json(path, value)


def _read_json(path: Path) -> dict:
    return _shared_read_json(path)


def _resolve(value: str | Path, base: Path = ROOT) -> Path:
    return resolve_path(base, str(value))


def _original_reference_images(manifest: dict, frame: int) -> list[dict]:
    rows = []

    for batch in manifest["reference_provenance"]["reference_batches"]:
        validation_path = Path(batch["capture_validation"]).resolve(strict=True)

        if _sha(validation_path) != batch["capture_validation_sha256"]:
            raise ValueError(f"Original reference capture-validation hash mismatch: {validation_path}")

        validation = _read_json(validation_path)
        matches = [row for row in validation.get("files", [])
                   if int(row.get("frame", -1)) == frame and row.get("node") == "PathTracer"
                   and row.get("output") == "color"]

        if len(matches) != 1:
            raise ValueError(f"Expected one original reference batch at frame {frame}: {validation_path}")

        image = Path(matches[0]["path"]).resolve(strict=True)

        if _sha(image) != matches[0]["sha256"]:
            raise ValueError(f"Original reference image hash mismatch: {image}")

        rows.append({
            "path": str(image), "sha256": _sha(image),
            "capture_validation": str(validation_path),
            "capture_validation_sha256": _sha(validation_path),
            "declared_spp": int(matches[0].get("samples_per_pixel", 64)),
            "effective_spp": 16 if validation.get("log_spp_clamp_warning") else None,
            "clamp_warning": bool(validation.get("log_spp_clamp_warning"))
        })

    if len(rows) != 2:
        raise ValueError("Expected two historical reference realizations")

    return rows


def _validate_source_dataset(dataset_id: str, dataset_dir: Path) -> dict:

    manifest_path = dataset_dir / "input_manifest.json"
    generation_path = dataset_dir / "generation_started.json"

    if not manifest_path.is_file() or not generation_path.is_file():
        raise FileNotFoundError(f"Dataset manifest or generation record missing: {dataset_dir}")

    manifest = _read_json(manifest_path)
    generation = _read_json(generation_path)

    if manifest.get("dataset_id") != dataset_id:
        raise ValueError(f"Dataset ID/path mismatch: {dataset_id} != {manifest.get('dataset_id')}")

    validation = generation_module.validate_existing_dataset(dataset_dir)

    if validation is None:
        raise ValueError(f"Original input/reference manifest failed validation: {dataset_dir}")

    capture_config_path = Path(generation["source_capture_config"]).resolve(strict=True)
    capture_config = _read_json(capture_config_path)
    scene_path = _resolve(capture_config.get("scene_path", capture_config.get("scene", "")), ROOT)

    if not scene_path.is_file():
        raise FileNotFoundError(f"Source scene for {dataset_id} is missing: {scene_path}")

    scene_hash = _sha(scene_path)
    declared_scene_hash = (generation.get("generation_spec", {}).get("scene_sha256")
                           or generation.get("source_scene_sha256")
                           or manifest.get("reference_provenance", {}).get("scene_sha256"))
    scene_identity = identity_for_scene_name(scene_path.name)
    scene_source_validation = None

    if scene_identity is not None:
        if not declared_scene_hash:
            raise ValueError(f"Historical source scene has no registered source SHA-256 for {dataset_id}")

        scene_source_validation = verify_registered_historical_scene(
            scene_path,
            scene_identity,
            historical_sha256=declared_scene_hash,
            dataset_scene_id=manifest.get('scene_id', ''),
        )
    elif declared_scene_hash and scene_hash != declared_scene_hash:
        raise ValueError(f"Source scene hash differs from the original capture for {dataset_id}")

    return {
        "dataset_id": dataset_id, "dataset_dir": str(dataset_dir.resolve()),
        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": _sha(manifest_path),
        "generation_started_path": str(generation_path.resolve()),
        "generation_started_sha256": _sha(generation_path),
        "generation_complete_path": str((dataset_dir / "generation_complete.json").resolve()),
        "generation_complete_sha256": _sha(dataset_dir / "generation_complete.json"),
        "manifest": manifest, "generation": generation,
        "capture_config_path": str(capture_config_path),
        "capture_config_sha256": _sha(capture_config_path),
        "capture_config": capture_config, "scene_path": str(scene_path),
        "scene_sha256": scene_hash,
        "scene_source_validation": scene_source_validation,
        "validation": validation
    }


def _dataset_state_rows(source: dict) -> list[dict]:
    manifest = source["manifest"]
    dataset_id = source["dataset_id"]
    resolution = list(map(int, manifest["resolution"]))
    groups: dict[str, list[int]] = {}

    for frame_text, record in manifest["frames"].items():
        frame = int(frame_text)
        reference = record["outputs"]["reference"]
        path = Path(reference["path"]).resolve(strict=True)

        if _sha(path) != reference["sha256"]:
            raise ValueError(f"Original reference PFM hash mismatch: {path}")

        groups.setdefault(str(reference["sha256"]), []).append(frame)

    state_rows = []

    for state_index, (reference_hash, frames) in enumerate(
        sorted(groups.items(), key=lambda item: min(item[1]))
    ):
        frames = sorted(frames)
        representative = frames[0]
        ref_record = manifest["frames"][str(representative)]

        for frame in frames:
            record = manifest["frames"][str(frame)]

            if record["outputs"]["reference"]["sha256"] != reference_hash:
                raise AssertionError("Reference-state grouping changed unexpectedly")

            for key in ("color", "albedo", "normal"):
                left = ref_record["source_files_sha256"][key]
                right = record["source_files_sha256"][key]

                if left != right:
                    raise ValueError(f"Frames share a reference hash but differ in {key}: {dataset_id} {frames}")

        original_refs = _original_reference_images(manifest, representative)
        old_spp = [row["effective_spp"] for row in original_refs]
        state_id = f"{dataset_id}__state{state_index:02d}__frame{representative:04d}"
        state_rows.append({
            "state_id": state_id, "dataset_id": dataset_id,
            "scene_id": manifest["scene_id"], "sequence_id": manifest["sequence_id"],
            "sequence_type": ("static" if "static" in dataset_id else
                              "camera_cut" if "cut" in dataset_id else "lateral_pan"),
            "resolution": resolution, "frames_mapped": frames,
            "representative_source_frame": representative,
            "schedule_frame_zero_based": representative - 1,
            "original_mean_reference_path": ref_record["outputs"]["reference"]["path"],
            "original_mean_reference_sha256": reference_hash,
            "historical_reference_batches": original_refs,
            "historical_effective_spp_each_batch": old_spp,
            "historical_combined_spp": sum(old_spp) if all(x is not None for x in old_spp) else None,
            "input_source_hashes": {key: ref_record["source_files_sha256"][key]
                                    for key in ("color", "albedo", "normal", "motion")},
            "input_paths": {key: ref_record["source_file_paths"][key]
                            for key in ("color", "albedo", "normal", "motion")},
            "input_pfm_paths": {key: ref_record["outputs"][key]["path"]
                                for key in ("color", "albedo", "normal")},
            "input_pfm_hashes": {key: ref_record["outputs"][key]["sha256"]
                                 for key in ("color", "albedo", "normal")},
            "capture_config_path": source["capture_config_path"],
            "capture_config_sha256": source["capture_config_sha256"],
            "scene_path": source["scene_path"], "scene_sha256": source["scene_sha256"],
            "camera_motion": source["capture_config"].get("camera_motion", {"sequence": "static"}),
            "lighting_change": source["capture_config"].get("lighting_change", {"sequence": "static"}),
        })

    return state_rows


def _build_plan() -> dict:
    source_datasets = [_validate_source_dataset(dataset_id, path)
                       for dataset_id, path in DATASET_PATHS.items()]
    datasets = []
    states = []

    for source in source_datasets:
        rows = _dataset_state_rows(source)
        states.extend(rows)
        datasets.append({key: source[key] for key in (
            "dataset_id", "dataset_dir", "manifest_path", "manifest_sha256",
            "generation_started_path", "generation_started_sha256", "generation_complete_path",
            "generation_complete_sha256", "capture_config_path", "capture_config_sha256",
            "scene_path", "scene_sha256", "scene_source_validation"
        )})

    if len(states) != 93:
        raise ValueError(
            f"Expected 93 unique reference states after exact within-sequence deduplication, got {len(states)}",
        )

    state_counts = {}

    for row in states:
        state_counts[row["dataset_id"]] = state_counts.get(row["dataset_id"], 0) + 1

    dimensions = {}

    for row in states:
        key = "x".join(map(str, row["resolution"]))
        dimensions[key] = dimensions.get(key, 0) + 1

    pixel_samples = sum(row["resolution"][0] * row["resolution"][1] * 512 for row in states)
    capture_script = ROOT / "src/research_pipeline/data/falcor_capture.py"
    capture_helper = ROOT / "src/research_pipeline/experiments/diagnostics/targeted.py"
    dataset_tools = ROOT / "src/research_pipeline/data/generation.py"
    reference_module = ROOT / "src/research_pipeline/reference/revalidation.py"
    scene_integrity_module = ROOT / "src/research_pipeline/data/scene_integrity.py"
    confirmatory_manifest = ROOT / "results/manifest.json"
    cli_module = ROOT / "src/research_pipeline/cli.py"
    orchestration_sources = tuple(
        ROOT / "src/research_pipeline/core" / name
        for name in (
            "checkpoints.py",
            "dataset_generation.py",
            "dataset_validation.py",
            "environment.py",
            "provenance.py",
            "regions.py",
            "reporting.py",
            "runtime.py",
            "worker_execution.py",
        )
    )
    mogwai = ROOT / "vendor/Falcor/build/windows-vs2022/bin/Release/Mogwai.exe"
    build_inputs = {
        "experiment_id": EXPERIMENT_ID, "old_reference_batches_spp": [16, 16],
        "new_reference_batches_spp": [256, 256], "combined_reference_spp": 512,
        "pathtracer_spp_per_pass": 16, "passes_per_batch": 16,
        "accumulator": "Falcor AccumulatePass SingleCompensated with maxFrameCount 16 and Reset overflow",
        "global_capture_frame_offset": 1,
        'pathtracer_seed_policy': (
            'PathTracer non-fixed seed = frameCount; 16 distinct sequential seeds per realization; '
            'seed ranges for A and B are disjoint within each state; do not claim formal probabilistic '
            'independence'
        ),
        "state_deduplication": "Exact within-dataset identity of original reference PFM plus unchanged color/albedo/normal source hashes; no cross-dataset deduplication",
        "datasets": datasets, "states": states,
        "provenance_files": [{"path": str(confirmatory_manifest.resolve()), "sha256": _sha(confirmatory_manifest)}],
        "code_hashes": {str(p.resolve()): _sha(p) for p in
                        (
                            capture_script, capture_helper, dataset_tools, reference_module,
                            scene_integrity_module, cli_module,
                            *orchestration_sources, mogwai
                        )}
    }
    fingerprint = _canonical_hash(build_inputs)
    return {
        "schema": "reference_revalidation_plan_v1", "status": "DRY_RUN_LOCKED_BEFORE_RENDER",
        "created_utc": _utc(), "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": fingerprint, "plan": build_inputs,
        "dry_run": {
            "input_dataset_count": len(datasets), "input_frame_count": sum(len(_read_json(Path(x["manifest_path"]))["frames"]) for x in datasets),
            "unique_reference_state_count": len(states), "reference_image_count": 186,
            "combined_reference_count": 93, "new_256spp_batch_count": 186,
            "PathTracer_pass_frames": len(states) * 32,
            "PathTracer_spp_per_pass": 16,
            "combined_image_equivalent_spp": len(states) * 512,
            "pixel_sample_visits": pixel_samples,
            "reference_capture_processes": len(datasets),
            "resolution_state_counts": dimensions,
            "states_per_dataset": state_counts,
            "new_GPU_denoiser_inference_before_quality_revalidation": 0,
            "existing_noisy_inputs_regenerated": 0,
            "original_experiment_outputs_overwritten": 0,
        }
    }


def plan() -> dict:
    value = _build_plan()
    OUT.mkdir(parents=True, exist_ok=True)
    _write_json(PLAN_PATH, value)
    _write_json(LOCK_PATH, {
        "schema": "reference_revalidation_lock_v1",
        "status": "LOCKED_BEFORE_RENDER", "experiment_id": EXPERIMENT_ID,
        "plan_path": str(PLAN_PATH.resolve()), "plan_sha256": _sha(PLAN_PATH),
        "design_fingerprint": value["design_fingerprint"], "locked_utc": _utc(),
        "source_mutation_policy": "Original experiment inputs and results are read-only."
    })
    graph = {
        "schema": "reference_revalidation_dependency_graph_v1",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": value["design_fingerprint"],
        "nodes": [
            {"id": "source_noisy_inputs", "kind": "validated_existing_data", "reference_dependent": False},
            {"id": "source_motion_aovs", "kind": "validated_existing_data", "reference_dependent": False},
            {"id": "reference_512spp", "kind": "new_pathtracer_reference", "reference_dependent": False},
            {"id": "oidn_optix_fullrun_outputs", "kind": "denoiser_output", "reference_dependent": False},
            {"id": "agemotion_outputs", "kind": "regional_cache_output", "reference_dependent": False},
            {"id": "feature_predictor_labels", "kind": "oracle_gain_labels", "reference_dependent": True},
            {"id": "feature_predictor_loso_models", "kind": "trained_scheduler", "reference_dependent": True},
            {"id": "feature_predictor_cache_outputs", "kind": "regional_cache_output", "reference_dependent": True},
            {"id": "oracle_and_decomposition", "kind": "one_step_oracle_analysis", "reference_dependent": True},
            {"id": "quality_metrics", "kind": "derived_metrics", "reference_dependent": True},
            {"id": "gpu_timing", "kind": "measured_timing", "reference_dependent": False},
            {"id": "camera_cut_labels", "kind": "trajectory_metadata", "reference_dependent": False}
        ],
        "edges": [
            ["source_noisy_inputs", "reference_512spp"], ["source_motion_aovs", "reference_512spp"],
            ["reference_512spp", "feature_predictor_labels"], ["feature_predictor_labels", "feature_predictor_loso_models"],
            ["feature_predictor_loso_models", "feature_predictor_cache_outputs"], ["reference_512spp", "oracle_and_decomposition"],
            ["source_noisy_inputs", "oidn_optix_fullrun_outputs"], ["source_noisy_inputs", "agemotion_outputs"],
            ["reference_512spp", "quality_metrics"], ["oidn_optix_fullrun_outputs", "quality_metrics"],
            ["agemotion_outputs", "quality_metrics"], ["feature_predictor_cache_outputs", "quality_metrics"],
            ["oidn_optix_fullrun_outputs", "gpu_timing"], ["agemotion_outputs", "gpu_timing"],
            ["feature_predictor_cache_outputs", "gpu_timing"], ["camera_cut_labels", "quality_metrics"]
        ]
    }
    _write_json(OUT / "dependency_graph.json", graph)
    return {
        "status": value["status"], "design_fingerprint": value["design_fingerprint"],
        "scene_source_validation": {
            dataset["dataset_id"]: dataset.get("scene_source_validation")
            for dataset in value["plan"]["datasets"]
            if dataset.get("scene_source_validation") is not None
        },
        "plan_path": str(PLAN_PATH.resolve()), "lock_path": str(LOCK_PATH.resolve()),
        "dry_run": value["dry_run"]
    }


def _load_locked_plan() -> tuple[dict, dict]:
    if not PLAN_PATH.is_file() or not LOCK_PATH.is_file():
        raise FileNotFoundError("Run research.py reference-revalidation plan before rendering")

    plan = _read_json(PLAN_PATH)
    lock = _read_json(LOCK_PATH)

    if lock.get("status") != "LOCKED_BEFORE_RENDER" or lock.get("plan_sha256") != _sha(PLAN_PATH):
        raise ValueError("Reference rebuild plan changed after its lock")

    if plan.get("design_fingerprint") != lock.get("design_fingerprint"):
        raise ValueError("Reference rebuild design fingerprint mismatch")

    for record in plan["plan"].get("provenance_files", []):
        source = Path(record["path"])

        if not source.is_file() or _sha(source) != record["sha256"]:
            raise ValueError(f"Locked provenance input changed after planning: {source}")

    for source_text, expected_sha256 in plan["plan"].get("code_hashes", {}).items():
        source = Path(source_text)

        if not source.is_file() or _sha(source) != expected_sha256:
            raise ValueError(f"Locked code dependency changed after planning: {source}")

    for dataset in plan["plan"]["datasets"]:
        for key, hash_key in (
                ("manifest_path", "manifest_sha256"),
                ("generation_started_path", "generation_started_sha256"),
                ("generation_complete_path", "generation_complete_sha256"),
                ("capture_config_path", "capture_config_sha256"),
                ("scene_path", "scene_sha256")
        ):
            source = Path(dataset[key])

            if not source.is_file() or _sha(source) != dataset[hash_key]:
                raise ValueError(f"Locked source changed after planning: {source}")

    return plan, lock


def _load_reference_capture_function():
    return _capture_accumulated_reference_poses


def _capture_state_batch(dataset: dict, states: list[dict], plan: dict) -> dict:

    capture_fn = _load_reference_capture_function()
    dataset_id = dataset["dataset_id"]
    capture_root = OUT / "captures" / dataset_id
    capture_validation_path = capture_root / "capture_validation.json"

    if capture_validation_path.is_file():
        validation = _read_json(capture_validation_path)

        if validation.get("status") == "COMPLETE":
            all_valid = all(Path(p).is_file() and _sha(Path(p)) == h for p, h in validation.get("output_hashes", {}).items())

            if all_valid and validation.get("design_fingerprint") == plan["design_fingerprint"]:
                return validation

    if capture_root.exists():
        archive = OUT / "checkpoints" / "invalid_attempts" / f"{dataset_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        capture_root.rename(archive)

    source_config = _read_json(Path(dataset["capture_config_path"]))
    poses = [{"frame": row["representative_source_frame"], "schedule_frame": row["schedule_frame_zero_based"]} for row in states]
    raw = capture_fn(unit_id=dataset_id, scene_path=Path(dataset["scene_path"]),
        source_capture_config=source_config, poses=poses, frames_per_batch=16,
        output_dir=capture_root, experiment_id=EXPERIMENT_ID,
        validation_filename="falcor_capture_validation.json")
    raw_validation_path = Path(raw["capture_validation"])
    raw_validation = _read_json(raw_validation_path)

    if raw_validation.get("pathtracer_spp_per_frame") != 16 or raw_validation.get("log_spp_clamp_warning"):
        raise ValueError(f"Invalid PathTracer SPP configuration in {raw_validation_path}")

    if raw_validation.get("scene_sha256") != dataset["scene_sha256"]:
        raise ValueError(f"Scene hash changed during capture: {dataset_id}")

    manifest = _read_json(Path(dataset["manifest_path"]))
    references = {}
    output_hashes = {str(raw_validation_path.resolve()): _sha(raw_validation_path)}

    for state in states:
        capture = raw_validation["captures"][str(state["representative_source_frame"])]
        width, height = map(int, state["resolution"])

        for batch in ("batch_a", "batch_b"):
            for role in ("albedo", "normal"):
                captured = Path(capture["guides"][role][batch]["path"]).resolve(strict=True)
                source = Path(state["input_paths"][role]).resolve(strict=True)
                expected = read_exr_raw(source, width, height)
                observed = read_exr_raw(captured, width, height)

                if expected.shape != observed.shape or not np.array_equal(expected, observed):
                    max_abs = float(np.max(np.abs(expected.astype(np.float64) - observed.astype(np.float64))))
                    raise ValueError(f"{role} AOV is not aligned for {state['state_id']} {batch}; maxAbs={max_abs}")

            for role in ("albedo", "normal", "motion"):
                path = Path(capture["guides"][role][batch]["path"]).resolve(strict=True)
                output_hashes[str(path)] = _sha(path)

        a_path = Path(capture["batch_a"]["path"]).resolve(strict=True)
        b_path = Path(capture["batch_b"]["path"]).resolve(strict=True)
        a = read_exr_rgb(a_path, width, height)
        b = read_exr_rgb(b_path, width, height)

        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite high-SPP HDR values in {state['state_id']}")

        if np.array_equal(a, b):
            raise ValueError(f"The two new reference realizations are identical: {state['state_id']}")

        mean = ((a.astype(np.float64) + b.astype(np.float64)) * 0.5).astype(np.float32)
        ref_dir = OUT / "references" / state["state_id"]
        ref_dir.mkdir(parents=True, exist_ok=False)
        paths = {
            "a": ref_dir / "reference_A_256spp.pfm",
            "b": ref_dir / "reference_B_256spp.pfm",
            "combined": ref_dir / "reference_combined_512spp.pfm"
        }
        write_pfm_atomic(paths["a"], a.astype(np.float32, copy=False))
        write_pfm_atomic(paths["b"], b.astype(np.float32, copy=False))
        write_pfm_atomic(paths["combined"], mean)

        for p in (
                a_path, b_path, *[Path(capture["guides"][role][batch]["path"])
                                  for batch in ("batch_a", "batch_b") for role in ("albedo", "normal", "motion")]
        ):
            output_hashes[str(p.resolve())] = _sha(p)

        batch_rmse = float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))
        ref_record = {
            "schema": "revalidated_pathtracer_reference_v1", "status": "VALIDATED",
            "experiment_id": EXPERIMENT_ID, "design_fingerprint": plan["design_fingerprint"],
            "state_id": state["state_id"], "dataset_id": dataset_id,
            "scene_id": state["scene_id"], "frames_mapped": state["frames_mapped"],
            "representative_source_frame": state["representative_source_frame"],
            "schedule_frame_zero_based": state["schedule_frame_zero_based"],
            "resolution": [width, height], "scene_sha256": dataset["scene_sha256"],
            "source_capture_config_sha256": dataset["capture_config_sha256"],
            "new_reference_spp_each": 256, "combined_spp": 512,
            "pathtracer_spp_per_frame": 16, "pathtracer_passes_per_batch": 16,
            "seed_ranges": {key: capture[key]["pathtracer_framecount_seeds"]
                            for key in ("batch_a", "batch_b")},
            "capture_validation_path": str(raw_validation_path.resolve()),
            "capture_validation_sha256": _sha(raw_validation_path),
            "reference_paths": {key: {"path": str(path.resolve()), "sha256": _sha(path)}
                                for key, path in paths.items()},
            "batch_disagreement_rmse": batch_rmse,
            'source_aov_alignment': (
                'Exact float32 EXR array equality for albedo and normal at both batches; motion AOV is '
                'retained from the source noisy capture because it is not used in the reference radiance.'
            ),
            "artifact_sha256": {str(path.resolve()): _sha(path) for path in (a_path, b_path, *paths.values())}
        }
        record_path = ref_dir / "reference_validation.json"
        _write_json(record_path, ref_record)
        _write_json(ref_dir / "reference_validation.sha256.json", {"sha256": _sha(record_path)})
        ref_record["validation_path"] = str(record_path.resolve())
        ref_record["validation_sha256"] = _sha(record_path)
        references[state["state_id"]] = ref_record

    for path, digest in raw_validation.get("outputs_sha256", {}).items():
        p = Path(path)

        if not p.is_file() or _sha(p) != digest:
            raise ValueError(f"Captured artifact hash mismatch: {p}")

        output_hashes[str(p.resolve())] = digest

    dataset_validation = {
        "schema": "reference_rebuild_capture_validation_v1", "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": plan["design_fingerprint"],
        "dataset_id": dataset_id, "capture_validation": str(raw_validation_path.resolve()),
        "capture_validation_sha256": _sha(raw_validation_path), "state_ids": list(references),
        "scene_source_validation": dataset.get("scene_source_validation"),
        "reference_states": references, "capture_elapsed_seconds": raw_validation.get("elapsed_seconds"),
        "output_hashes": output_hashes, "finished_utc": _utc()
    }
    _write_json(capture_validation_path, dataset_validation)
    dataset_validation["validation_sha256"] = _sha(capture_validation_path)
    return dataset_validation


def render(dataset_id: str | None = None) -> dict:
    plan, lock = _load_locked_plan()
    requested_dataset_id = dataset_id

    if requested_dataset_id is not None and requested_dataset_id not in DATASET_PATHS:
        raise ValueError(f"Dataset is not in the locked reference plan: {requested_dataset_id}")

    progress = _read_json(PROGRESS_PATH) if PROGRESS_PATH.is_file() else {"units": {}}

    for dataset in plan["plan"]["datasets"]:
        current_dataset_id = dataset["dataset_id"]

        if requested_dataset_id is not None and current_dataset_id != requested_dataset_id:
            continue

        states = [row for row in plan["plan"]["states"] if row["dataset_id"] == current_dataset_id]
        existing = progress.get("units", {}).get(current_dataset_id)

        if existing and existing.get("status") == "COMPLETE":
            validation_path = Path(existing["validation_path"])

            if validation_path.is_file() and _sha(validation_path) == existing.get("validation_sha256"):
                validation = _read_json(validation_path)

                if (validation.get("design_fingerprint") == plan["design_fingerprint"]
                    and all(Path(p).is_file() and _sha(Path(p)) == h for p, h in validation.get("output_hashes", {}).items())):
                    continue

        result = _capture_state_batch(dataset, states, plan)
        progress.setdefault("units", {})[current_dataset_id] = {
            "status": "COMPLETE",
            "validation_path": str((OUT / "captures" / current_dataset_id / "capture_validation.json").resolve()),
            "validation_sha256": _sha(OUT / "captures" / current_dataset_id / "capture_validation.json"),
            "state_count": len(states), "capture_elapsed_seconds": result["capture_elapsed_seconds"]
        }
        progress.update({
            "schema": "reference_rebuild_progress_v1", "experiment_id": EXPERIMENT_ID,
            "design_fingerprint": plan["design_fingerprint"], "updated_utc": _utc()
        })
        _write_json(PROGRESS_PATH, progress)

    return {
        "status": "CAPTURES_COMPLETE" if len(progress.get("units", {})) == len(plan["plan"]["datasets"]) else "PARTIAL_CAPTURE_PROGRESS",
        "dataset_count": len(progress["units"]),
        "state_count": sum(x.get("state_count", 0) for x in progress["units"].values()),
        "scene_source_validation": {
            dataset["dataset_id"]: dataset.get("scene_source_validation")
            for dataset in plan["plan"]["datasets"]
            if dataset.get("scene_source_validation") is not None
        },
        "progress_path": str(PROGRESS_PATH.resolve())
    }


def validate() -> dict:
    plan, _ = _load_locked_plan()
    progress = _read_json(PROGRESS_PATH)
    missing = []
    state_records = {}

    for dataset in plan["plan"]["datasets"]:
        path = OUT / "captures" / dataset["dataset_id"] / "capture_validation.json"

        if not path.is_file():
            missing.append(dataset["dataset_id"])
            continue

        record = _read_json(path)

        if (record.get("status") != "COMPLETE"
            or record.get("design_fingerprint") != plan["design_fingerprint"]
            or _sha(path) != progress.get("units", {}).get(dataset["dataset_id"], {}).get("validation_sha256")):
            raise ValueError(f"Dataset capture validation mismatch: {path}")

        for state_id, ref in record["reference_states"].items():
            validation_path = Path(ref["validation_path"])

            if not validation_path.is_file() or _sha(validation_path) != ref["validation_sha256"]:
                raise ValueError(f"Reference validation sidecar hash mismatch: {validation_path}")

            for key, item in ref["reference_paths"].items():
                image = Path(item["path"])

                if not image.is_file() or _sha(image) != item["sha256"]:
                    raise ValueError(f"Reference output hash mismatch: {image}")

            state_records[state_id] = ref

    if missing:
        return {
            "status": "INCOMPLETE", "missing_dataset_captures": missing,
            "scene_source_validation": {
                dataset["dataset_id"]: dataset.get("scene_source_validation")
                for dataset in plan["plan"]["datasets"]
                if dataset.get("scene_source_validation") is not None
            }
        }

    if len(state_records) != 93:
        raise ValueError(f"Expected 93 revalidated reference states, found {len(state_records)}")

    state_map = {}

    for state in plan["plan"]["states"]:
        ref = state_records[state["state_id"]]

        for frame in state["frames_mapped"]:
            state_map.setdefault(state["dataset_id"], {})[str(frame)] = {
                "state_id": state["state_id"], "reference_path": ref["reference_paths"]["combined"]["path"],
                "reference_sha256": ref["reference_paths"]["combined"]["sha256"],
                "reference_a_path": ref["reference_paths"]["a"]["path"],
                "reference_b_path": ref["reference_paths"]["b"]["path"],
                "spp_per_batch": 256, "combined_spp": 512
            }

    map_path = OUT / "reference_frame_map.json"
    _write_json(map_path, {
        "schema": "reference_revalidation_frame_map_v1", "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": plan["design_fingerprint"],
        "datasets": state_map,
        "scene_source_validation": {
            dataset["dataset_id"]: dataset.get("scene_source_validation")
            for dataset in plan["plan"]["datasets"]
            if dataset.get("scene_source_validation") is not None
        },
        "state_count": len(state_records),
        "mapped_frame_count": sum(len(x) for x in state_map.values())
    })
    completion = {
        "schema": "reference_revalidation_complete_v1", "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": plan["design_fingerprint"],
        "state_count": len(state_records), "mapped_frame_count": sum(len(x) for x in state_map.values()),
        "dataset_count": len(state_map), "frame_map_path": str(map_path.resolve()),
        "scene_source_validation": {
            dataset["dataset_id"]: dataset.get("scene_source_validation")
            for dataset in plan["plan"]["datasets"]
            if dataset.get("scene_source_validation") is not None
        },
        "frame_map_sha256": _sha(map_path), "reference_record_count": len(state_records),
        "reference_validation_hashes": {key: value["validation_sha256"] for key, value in state_records.items()},
        "finished_utc": _utc()
    }
    completion_path = OUT / "reference_revalidation_complete.json"
    _write_json(completion_path, completion)
    file_manifest = []

    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS.txt":
            file_manifest.append(f"{_sha(path)}  {path.relative_to(ROOT).as_posix()}")

    (OUT / "SHA256SUMS.txt").write_text("\n".join(file_manifest) + "\n", encoding="ascii", newline="\n")
    return {
        "status": "COMPLETE", "state_count": len(state_records),
        "mapped_frame_count": completion["mapped_frame_count"], "dataset_count": len(state_map),
        "scene_source_validation": completion["scene_source_validation"],
        "completion_path": str(completion_path.resolve()), "frame_map_path": str(map_path.resolve()),
        "sha256_manifest": str((OUT / "SHA256SUMS.txt").resolve())
    }


def status() -> dict:
    if not PLAN_PATH.is_file():
        return {"status": "NOT_PLANNED", "experiment_id": EXPERIMENT_ID}

    plan, _ = _load_locked_plan()
    progress = _read_json(PROGRESS_PATH) if PROGRESS_PATH.is_file() else {"units": {}}
    return {
        "status": "COMPLETE" if (OUT / "reference_revalidation_complete.json").is_file() else "IN_PROGRESS",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": plan["design_fingerprint"],
        "scene_source_validation": {
            dataset["dataset_id"]: dataset.get("scene_source_validation")
            for dataset in plan["plan"]["datasets"]
            if dataset.get("scene_source_validation") is not None
        },
        "completed_datasets": sum(x.get("status") == "COMPLETE" for x in progress.get("units", {}).values()),
        "planned_datasets": len(plan["plan"]["datasets"]),
        "completed_states": sum(x.get("state_count", 0) for x in progress.get("units", {}).values()),
        "planned_states": plan["dry_run"]["unique_reference_state_count"]
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dependency-aware 512-SPP reference revalidation")
    sub = parser.add_subparsers(dest="action", required=True)

    for name in ("plan", "validate", "status"):
        sub.add_parser(name)

    render_parser = sub.add_parser("render")
    render_parser.add_argument(
        "--dataset-id",
        default=None,
        help="Capture only a dataset from the locked plan; omit to continue all pending datasets",
    )
    args = parser.parse_args(argv)

    if args.action == "render":
        result = render(args.dataset_id)
    else:
        result = {"plan": plan, "validate": validate, "status": status}[args.action]()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("status") in {"DRY_RUN_LOCKED_BEFORE_RENDER", "CAPTURES_COMPLETE", "COMPLETE", "IN_PROGRESS", "NOT_PLANNED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
