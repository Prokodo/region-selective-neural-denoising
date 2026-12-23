import csv
import json
from pathlib import Path

import numpy as np

from ...core.checkpoints import phase as _phase, write_state as _write_state
from ...core.dataset_validation import resolve_valid_dataset_attempt as _resolve_valid_dataset_attempt
from ...core.config import read_yaml_mapping as load_yaml
from ...core.io import atomic_write_json, sha256_file, utc_now
from ...core.provenance import fingerprint as _fingerprint
from ...core.regions import region_dict as _region_dict
from ...core.reporting import report_only
from ...core.runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT
from ...core.worker_execution import launch_unit as _launch_unit
from ...data.catalog import resolve_path
from ...data.geometry import Rect, Region, candidate_coverage_regions, fixed_core_grid_coverage_regions
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...publication.reporting_common import collect_units as _collect_units


def _run_candidate_coverage_sweep(exp_dir: Path, state: dict, config: dict,
                                  entries: list[tuple[str, dict]], force: bool = False,
                                  resolved_entries: dict[str, tuple[dict, dict]] | None = None,
                                  coverage_config_path: Path | None = None,
                                  phase_name: str = "candidate_coverage_sweep",
                                  unit_suffix: str = "") -> tuple[int, list[dict]]:
    """Run coverage variants on the exact cache states stored by the baseline oracle."""
    coverage_path = coverage_config_path or (CONFIG_DIR / "oracle" / "candidate_coverage.yaml")
    coverage_config = load_yaml(coverage_path)
    coverage_hash = sha256_file(coverage_path)
    target_50_config = (coverage_config.get("coverage_sets", {}).get("target_50")
                        or coverage_config.get("candidate_bank", {}).get("target_50"))

    if not target_50_config or "target_unique_core_pixel_fraction" not in target_50_config:
        raise ValueError("Coverage config must define candidate target_50 unique core pixel fraction")

    target_50_fraction = float(target_50_config["target_unique_core_pixel_fraction"])
    manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    worker = ROOT / "src" / "research_pipeline" / "workers/candidate_coverage.py"
    _, _, oracle_records, _, _ = _collect_units(exp_dir)
    completed, failures = [], []

    for dataset_id, registered_entry in entries:
        try:
            if resolved_entries and dataset_id in resolved_entries:
                entry, validation = resolved_entries[dataset_id]
            else:
                entry, validation = _resolve_valid_dataset_attempt(
                    dataset_id,
                    manifest.get(dataset_id, registered_entry),
                    list(map(int, registered_entry.get('frames', config['sequence']['frames']))),
                )

            if not validation.get("independent_reference_available"):
                raise ValueError("Independent reference is not validated for this sequence")

            baseline_records = [row for row in oracle_records
                                if row.get("dataset_id") == dataset_id
                                and row.get("sequence_id") == entry.get("sequence_id")]

            if not baseline_records:
                raise ValueError("No hash-valid shared-state oracle checkpoint exists for this sequence")

            baseline_record = max(baseline_records, key=lambda row: str(row.get("captured_utc", "")))
            metrics_path = Path(baseline_record["metrics_csv"])
            regions_path = Path(baseline_record["regions_csv"])
            baseline_attempt_dir = metrics_path.parent
            baseline_job_path = baseline_attempt_dir / "job.json"
            baseline_summary_path = baseline_attempt_dir / "summary.json"

            if not all(
                path.is_file()
                for path in (metrics_path, regions_path, baseline_job_path, baseline_summary_path)
            ):
                raise FileNotFoundError("Baseline oracle checkpoint is missing its summary, job, or metric CSV")

            baseline_artifacts = baseline_record.get("artifact_sha256", {})

            for path in (metrics_path, regions_path):
                expected_digest = baseline_artifacts.get(str(path.resolve()))

                if not expected_digest or sha256_file(path) != expected_digest:
                    raise ValueError(f"Baseline oracle artifact hash is missing or invalid: {path}")

            baseline_job = json.loads(baseline_job_path.read_text(encoding="utf-8"))
            state_hashes: dict[str, dict[str, str]] = {}
            state_hash_sets: dict[tuple[str, str], set[str]] = {}

            with metrics_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (str(row["state_schedule"]), str(int(row["frame"])))
                    state_hash_sets.setdefault(key, set()).add(str(row["state_sha256"]))

            if not state_hash_sets or any(len(values) != 1 for values in state_hash_sets.values()):
                raise ValueError("Baseline oracle cache-state hashes are incomplete or inconsistent across methods")

            for (schedule_id, frame), values in state_hash_sets.items():
                state_hashes.setdefault(schedule_id, {})[frame] = next(iter(values))

            expected_snapshots = len(baseline_job["state_schedules"]) * (len(baseline_job["frames"]) - 1)

            if sum(len(frames) for frames in state_hashes.values()) != expected_snapshots:
                raise ValueError(
                    f"Baseline cache hashes cover {sum(map(len, state_hashes.values()))} states; "
                    f"expected {expected_snapshots}",
                )

            model_path = exp_dir / "checkpoints" / "loso_models" / f"{str(entry['scene_id']).lower()}_model.json"

            if not model_path.is_file():
                raise FileNotFoundError(f"Missing held-out scene FeaturePredictor checkpoint: {model_path}")

            predictor_payload = json.loads(model_path.read_text(encoding="utf-8"))

            if (str(predictor_payload.get("heldout_scene")) != str(entry["scene_id"])
                or str(entry["scene_id"]) not in set(map(str, predictor_payload.get("test_scenes", [])))
                or str(entry["scene_id"]) in set(map(str, predictor_payload.get("training_scenes", [])))):
                raise ValueError(f"LOSO predictor checkpoint is not scene-disjoint for {entry['scene_id']}")

            reference_provenance = validation.get("reference_provenance") or {}
            reference_disagreement = reference_provenance.get(
                "reference_batch_disagreement_rmse_mean"
            )

            if not isinstance(reference_disagreement, (int, float, str)):
                raise ValueError("Reference batch disagreement is not recorded for the validated independent reference")

            reference_disagreement_rmse = float(reference_disagreement)

            if not np.isfinite(reference_disagreement_rmse):
                raise ValueError("Reference batch disagreement is not recorded for the validated independent reference")

            width, height = map(int, entry["resolution"])
            original_regions = [
                Region(
                    int(row["region_id"]),
                    Rect(*map(int, row["input_rect"])),
                    Rect(*map(int, row["core_rect"])),
                )
                for row in baseline_job["regions"]
            ]
            region_sets = candidate_coverage_regions(
                width, height, int(config["regions"]["crop_width"]),
                int(config["regions"]["crop_height"]), int(config["regions"]["halo_each_side"]),
                int(config["oidn"]["expected_tile_alignment"]), original_regions,
                target_50_fraction)
            frames = list(map(int, baseline_job["frames"]))
            frame_hashes = {
                f"{int(frame_row['frame'])}:{role}": str(info["sha256"])
                for frame_row in validation.get("frames", [])
                for role, info in frame_row.get("files", {}).items()
                if role in {"color", "albedo", "normal", "reference", "motion"}
            }

            if set(frame_hashes) != {f"{frame}:{role}" for frame in frames
                                     for role in ("color", "albedo", "normal", "reference", "motion")}:
                raise ValueError("Dataset validation did not provide hashes for every frame input/AOV/reference")

            job = {
                "schema": "research_candidate_coverage_sweep_job_v1",
                "oidn_implementation": implementation, "binary_dir": str(binary_dir),
                "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
                "input_patterns": {
                    **entry["inputs"],
                    "reference": entry.get(
                        "reference_pattern", entry.get("proxy_reference")
                    ),
                },
                "motion_vector_pattern": str(resolve_path(
                    ROOT,
                    entry["motion_vector_pattern"].format(frame="{frame}"),
                )),
                "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
                "dataset_id": dataset_id, "scene_id": entry["scene_id"],
                "sequence_id": entry["sequence_id"], "independent_reference_available": True,
                "reference_kind": entry["reference_kind"], "resolution": entry["resolution"],
                "frames": frames, "transition_frame": int(baseline_job["transition_frame"]),
                "baseline_regions": baseline_job["regions"],
                "candidate_sets": {name: [_region_dict(region) for region in regions]
                                   for name, regions in region_sets.items()},
                "state_schedules": baseline_job["state_schedules"],
                "expected_state_sha256": state_hashes,
                "budgets": list(map(int, coverage_config["budgets"])),
                "random_replicates": int(coverage_config["random_replicates"]),
                "random_seed": int(coverage_config["random_seed"]),
                "delta_scales": list(map(float, coverage_config["delta_reference_disagreement_scales"])),
                "reference_disagreement_rmse": reference_disagreement_rmse,
                "candidate_batch_size": int(coverage_config["candidate_batch_size"]),
                "heatmap_frame": int(coverage_config["heatmap_frame"]),
                "visual_sample": coverage_config.get("visual_sample"),
                "tile_alignment": int(config["oidn"]["expected_tile_alignment"]),
                "predictor_model": predictor_payload["model"],
                "predictor_checkpoint_metadata": {
                    "heldout_scene": predictor_payload["heldout_scene"],
                    "training_scenes": predictor_payload["training_scenes"],
                    "test_scenes": predictor_payload["test_scenes"],
                    "alpha": predictor_payload["alpha"],
                    "model_sha256": sha256_file(model_path),
                    "training_labels_sha256": predictor_payload["training_labels_sha256"],
                    "refit_during_coverage_sweep": False,
                },
                "coverage_config_sha256": coverage_hash,
                "input_manifest_sha256": validation.get("input_manifest_sha256"),
                "baseline_oracle_record_sha256": sha256_file(baseline_summary_path),
            }
            payload = {
                "job": job, "coverage_config_sha256": coverage_hash,
                "input_manifest_sha256": validation.get("input_manifest_sha256"),
                "frame_input_hashes": frame_hashes,
                "baseline_oracle_summary_sha256": sha256_file(baseline_summary_path),
                "baseline_oracle_metrics_sha256": sha256_file(metrics_path),
                "baseline_oracle_regions_sha256": sha256_file(regions_path),
                "baseline_state_sha256": state_hashes,
                "loso_predictor_sha256": sha256_file(model_path),
                "worker_sha256": sha256_file(worker), "oidn_implementation_sha256": implementation["sha256"],
                "oidn_binary_hashes": {name: sha256_file(binary_dir / name) for name in
                                       ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")},
            }
            record, info = _launch_unit(
                exp_dir,
                state,
                phase_name,
                f"{dataset_id}_{entry['sequence_id']}_candidate_coverage{unit_suffix}",
                worker,
                job,
                payload,
                force,
            )

            if record is None:
                failures.append({
                    "dataset_id": dataset_id, "sequence_id": entry["sequence_id"],
                    "detail": info.get("attempt", {}).get("failure") or "coverage worker failed"
                })
            else:
                completed.append(record)
        except (OSError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
            failures.append({
                "dataset_id": dataset_id,
                "sequence_id": registered_entry.get("sequence_id"),
                "detail": f"{type(exc).__name__}: {exc}",
            })

    _phase(state, phase_name,
        "VALIDATED_REFERENCE" if len(completed) == len(entries) and not failures else
        "INCOMPLETE" if completed else "BLOCKED",
        "",
        completed_sequences=[record.get("sequence_id") for record in completed],
        failures=failures, coverage_config_sha256=coverage_hash,
        cost_status="GEOMETRIC_MODELS_ONLY_NOT_VALIDATED_GPU_TIMING")
    return len(completed), failures


def run_quality_limit_validation(experiment_id: str, force: bool = False) -> tuple[int, dict]:
    """Separate support, refresh-quota, and regional-OIDN quality on shared states."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")
    study_path = CONFIG_DIR / "validation" / "quality_limits.yaml"
    study = load_yaml(study_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    phases = state.get("phases", {})

    for required in ("shared_state_oracle", "leave_one_scene_out", "candidate_coverage_confirmatory"):
        if phases.get(required, {}).get("status") != "VALIDATED_REFERENCE":
            raise ValueError(f"Quality-limit validation requires {required}=VALIDATED_REFERENCE")

    _, _, oracle_records, _, _ = _collect_units(exp_dir)
    dataset_manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    eligible = sorted({(str(row.get("dataset_id")), str(row.get("sequence_id")))
                       for row in oracle_records
                       if (entry := dataset_manifest.get(str(row.get("dataset_id"))))
                       and entry.get("independent_reference_available")
                       and str(entry.get("sequence_id")) == str(row.get("sequence_id"))})
    entries = [(dataset_id, dataset_manifest[dataset_id]) for dataset_id, _ in eligible]

    if len(entries) != len(eligible) or len(entries) < 6:
        raise ValueError(f"Expected at least six independent cache-state trajectories; found {len(entries)}")

    expected_scenes = set(map(str, study["data"]["expected_scenes"]))

    if {str(entry["scene_id"]) for _, entry in entries} != expected_scenes:
        raise ValueError("The validated dataset scenes differ from the frozen quality-limit configuration")

    quality = study["quality"]
    grid = study["grid"]
    core_w = int(grid["nominal_core_width_pixels"])
    core_h = int(grid["nominal_core_height_pixels"])
    target_fraction = float(grid["target_unique_pixel_fraction"])
    halos = list(map(int, grid["halo_values_each_side_pixels"]))
    budgets = list(map(int, study["budgets_regions"]))
    policies = list(map(str, study["policies"]))
    worker = ROOT / "src" / "research_pipeline" / "workers/candidate_coverage.py"
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    geometry_design = []
    prepared_jobs = []

    for dataset_id, registered_entry in entries:
        try:
            entry, validation = _resolve_valid_dataset_attempt(
                dataset_id,
                registered_entry,
                list(map(int, registered_entry.get("frames", config["sequence"]["frames"]))),
            )

            if validation.get("independent_reference_available") is not True:
                raise ValueError("The independent reference did not pass dataset validation")

            baseline_matches = [row for row in oracle_records
                                if row.get("status") == "COMPLETE"
                                and str(row.get("dataset_id")) == dataset_id
                                and str(row.get("sequence_id")) == str(entry["sequence_id"])]

            if not baseline_matches:
                raise ValueError("No completed shared-cache oracle checkpoint is available")

            baseline_record = max(baseline_matches, key=lambda row: str(row.get("captured_utc", "")))
            metrics_path = Path(baseline_record["metrics_csv"])
            baseline_dir = metrics_path.parent
            baseline_job_path = baseline_dir / "job.json"
            baseline_summary_path = baseline_dir / "summary.json"

            if not all(path.is_file() for path in (metrics_path, baseline_job_path, baseline_summary_path)):
                raise FileNotFoundError("Shared-state checkpoint is missing job, summary, or metrics")

            baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))

            if baseline_summary.get("status") != "COMPLETE":
                raise ValueError("The shared-state checkpoint summary is not complete")

            baseline_artifacts = baseline_record.get("artifact_sha256", {})

            if baseline_artifacts.get(str(metrics_path.resolve())) != sha256_file(metrics_path):
                raise ValueError("Shared-state cache metrics fail their recorded SHA-256")

            baseline_job = json.loads(baseline_job_path.read_text(encoding="utf-8"))

            state_hash_sets: dict[tuple[str, str], set[str]] = {}

            with metrics_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    state_hash_sets.setdefault((str(row["state_schedule"]), str(int(row["frame"]))), set()).add(
                        str(row["state_sha256"]),
                    )

            if not state_hash_sets or any(len(values) != 1 for values in state_hash_sets.values()):
                raise ValueError("Shared-state cache hashes are incomplete or disagree across methods")

            state_hashes: dict[str, dict[str, str]] = {}

            for (schedule_id, frame), values in state_hash_sets.items():
                state_hashes.setdefault(schedule_id, {})[frame] = next(iter(values))

            expected_count = len(baseline_job["state_schedules"]) * (len(baseline_job["frames"]) - 1)

            if sum(len(rows) for rows in state_hashes.values()) != expected_count:
                raise ValueError(f"Cache checkpoint covers fewer states than expected: {expected_count}")

            original_regions = [
                Region(
                    int(row["region_id"]),
                    Rect(*map(int, row["input_rect"])),
                    Rect(*map(int, row["core_rect"])),
                )
                for row in baseline_job["regions"]
            ]
            base_halo = int(config["regions"]["halo_each_side"])

            if (int(config["regions"]["crop_width"]) != core_w + 2 * base_halo
                or int(config["regions"]["crop_height"]) != core_h + 2 * base_halo):
                raise ValueError("The frozen core size is inconsistent with the registered crop and halo")

            width, height = map(int, entry["resolution"])
            region_sets_by_halo = {
                str(halo): fixed_core_grid_coverage_regions(
                    width,
                    height,
                    core_w,
                    core_h,
                    halo,
                    int(config["oidn"]["expected_tile_alignment"]),
                    original_regions,
                    target_fraction,
                )
                for halo in halos
            }

            for halo, sets in region_sets_by_halo.items():
                coverage_ids = {name: {region.region_id for region in regions}
                                for name, regions in sets.items()}

                if not (coverage_ids["original"] <= coverage_ids["target_50"]
                        <= coverage_ids["full_grid"]):
                    raise ValueError(f"Candidate sets are not nested at halo {halo}")

            model_path = (exp_dir / "checkpoints" / "loso_models"
                          / f"{str(entry['scene_id']).lower()}_model.json")

            if not model_path.is_file():
                raise FileNotFoundError(f"Missing leave-one-scene-out model: {model_path}")

            model_payload = json.loads(model_path.read_text(encoding="utf-8"))
            heldout = str(entry["scene_id"])

            if (model_payload.get("heldout_scene") != heldout
                or heldout not in set(map(str, model_payload.get("test_scenes", [])))
                or heldout in set(map(str, model_payload.get("training_scenes", [])))):
                raise ValueError(f"The predictor is not scene-held-out for {heldout}")

            frame_records = {int(row["frame"]): row for row in validation["frames"]}
            reference_frames = {"mean_128spp": {}, "seed_a_64spp": {}, "seed_b_64spp": {}}
            input_hashes = {}

            for frame in baseline_job["frames"]:
                frame = int(frame)
                frame_record = frame_records.get(frame)

                if not frame_record:
                    raise ValueError(f"Validated manifest is missing frame {frame}")

                input_hashes[str(frame)] = {
                    name: frame_record["files"][name]["sha256"]
                    for name in ("color", "albedo", "normal", "motion")}
                ref_info = frame_record["files"]["reference"]
                reference_frames["mean_128spp"][str(frame)] = {"path": ref_info["path"], "sha256": ref_info["sha256"]}

            provenance = validation.get("reference_provenance") or {}
            batches = provenance.get("reference_batches", [])

            if len(batches) != 2 or len({int(batch.get("fixed_seed", -1)) for batch in batches}) != 2:
                raise ValueError("Exactly two distinct independent PathTracer reference seeds are required")

            input_seed = int(provenance.get("input_fixed_seed", -1))

            if input_seed in {int(batch["fixed_seed"]) for batch in batches}:
                raise ValueError("A reference seed is not independent of the noisy input seed")

            reference_seeds = []

            for index, batch in enumerate(batches):
                if int(batch.get("samples_per_pixel", 0)) != 64:
                    raise ValueError("Reference sensitivity expects both registered 64-SPP PathTracer batches")

                capture_path = Path(batch["capture_validation"])

                if (not capture_path.is_file()
                    or sha256_file(capture_path) != batch.get("capture_validation_sha256")):
                    raise ValueError(f"Reference capture validation hash mismatch: {capture_path}")

                capture = json.loads(capture_path.read_text(encoding="utf-8"))

                if (capture.get("returncode") != 0
                    or int(capture.get("fixed_seed", -1)) != int(batch["fixed_seed"])
                    or int(capture.get("samples_per_pixel", 0)) != 64):
                    raise ValueError(f"Raw PathTracer run metadata is invalid: {capture_path}")

                reference_seeds.append(int(batch["fixed_seed"]))
                raw_by_frame = {}

                for item in capture.get("files", []):
                    if item.get("node") == "PathTracer" and item.get("output") == "color":
                        raw_by_frame[int(item["frame"])] = item

                for frame in baseline_job["frames"]:
                    item = raw_by_frame.get(int(frame))

                    if (
                        not item
                        or not Path(item["path"]).is_file()
                        or sha256_file(Path(item["path"])) != item["sha256"]
                    ):
                        raise ValueError(f"Raw reference is missing or hash-invalid at frame {frame}: {capture_path}")

                    variant = "seed_a_64spp" if index == 0 else "seed_b_64spp"
                    reference_frames[variant][str(int(frame))] = {"path": item["path"], "sha256": item["sha256"]}

            candidate_sets = {
                halo: {name: [_region_dict(region) for region in regions]
                       for name, regions in sets.items()}
                for halo, sets in region_sets_by_halo.items()
            }
            region_hashes = {
                halo: _fingerprint(candidate_sets[halo]) for halo in candidate_sets}
            geometry_design.append({
                "dataset_id": dataset_id, "scene_id": entry["scene_id"],
                "sequence_id": entry["sequence_id"], "resolution": [width, height],
                "reference_seeds": reference_seeds,
                "reference_manifest_sha256": validation["input_manifest_sha256"],
                "shared_cache_summary_sha256": sha256_file(baseline_summary_path),
                "shared_cache_state_hashes": state_hashes,
                "candidate_region_geometry_sha256_by_halo": region_hashes,
                "candidate_sets_by_halo": {
                    halo: {name: {
                        "region_count": len(regions),
                        "unique_core_pixel_fraction": (
                            sum(
                                region.core_pixels
                                for region in region_sets_by_halo[halo][name]
                            )
                            / (width * height)
                        ),
                    }
                        for name, regions in region_sets_by_halo[halo].items()}
                    for halo in region_sets_by_halo},
            })
            job = {
                "schema": "research_quality_limit_validation_job_v1",
                "mode": "quality_limit_validation",
                "oidn_implementation": implementation,
                "binary_dir": str(binary_dir),
                "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
                "input_patterns": entry["inputs"],
                "motion_vector_pattern": str(resolve_path(
                    ROOT,
                    entry["motion_vector_pattern"].format(frame="{frame}"),
                )),
                "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
                "dataset_id": dataset_id, "scene_id": entry["scene_id"],
                "sequence_id": entry["sequence_id"], "independent_reference_available": True,
                "resolution": [width, height], "frames": list(map(int, baseline_job["frames"])),
                "transition_frame": int(baseline_job["transition_frame"]),
                "baseline_regions": baseline_job["regions"],
                "candidate_sets_by_halo": candidate_sets,
                "state_schedules": baseline_job["state_schedules"],
                "expected_state_sha256": state_hashes,
                "input_sha256_by_frame": input_hashes,
                "reference_variants": [
                    {
                        "id": "mean_128spp", "kind": "registered_mean_reference_pfm",
                        "format": "pfm", "samples_per_pixel": 128,
                        "frames": reference_frames["mean_128spp"]
                    },
                    {
                        "id": "seed_a_64spp", "kind": "independent_raw_pathtracer_exr",
                        "format": "exr_rgb", "fixed_seed": reference_seeds[0],
                        "samples_per_pixel": 64, "frames": reference_frames["seed_a_64spp"]
                    },
                    {
                        "id": "seed_b_64spp", "kind": "independent_raw_pathtracer_exr",
                        "format": "exr_rgb", "fixed_seed": reference_seeds[1],
                        "samples_per_pixel": 64, "frames": reference_frames["seed_b_64spp"]
                    },
                ],
                "predictor_model": model_payload["model"],
                "predictor_checkpoint_metadata": {
                    "heldout_scene": heldout,
                    "training_scenes": model_payload["training_scenes"],
                    "test_scenes": model_payload["test_scenes"],
                    "model_sha256": sha256_file(model_path),
                    "fit_scope": model_payload.get("normalization_fit_scope"),
                },
                "policies": policies, "budgets": budgets,
                "random_seed": int(study["random"]["seed"]),
                "random_replicates": int(study["random"]["replicates"]),
                "candidate_batch_size": int(study.get("candidate_batch_size", 8)),
                "boundary_band_width_pixels": int(study["halo_analysis"]["boundary_band_width_pixels"]),
                "nominal_core_shape": [core_w, core_h],
                "visual_map_frames": list(map(int, study.get("visual_map_frames", []))),
                "design_fingerprint": None,
                "input_manifest_sha256": validation["input_manifest_sha256"],
                "baseline_summary_sha256": sha256_file(baseline_summary_path),
                "baseline_metrics_sha256": sha256_file(metrics_path),
                "predictor_checkpoint_sha256": sha256_file(model_path),
            }
            prepared_jobs.append((dataset_id, entry, job, baseline_summary_path, metrics_path, model_path))
        except (OSError, ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
            prepared_jobs.append((dataset_id, registered_entry, None, None, None, None, exc))

    source_hashes = {
        "quality_config_sha256": sha256_file(study_path),
        "dataset_manifest_sha256": sha256_file(DATASET_MANIFEST_PATH),
        "geometry_source_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "data/geometry.py"),
        "worker_source_sha256": sha256_file(worker),
        "orchestrator_source_sha256": sha256_file(Path(__file__).resolve()),
        "reporting_source_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "publication/reporting.py"),
        "oidn_implementation": implementation,
        "oidn_binary_sha256": {
            name: sha256_file(binary_dir / name)
            for name in ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")},
    }
    design_payload = {
        "schema": "research_quality_limit_validation_design_v1",
        "status": "FROZEN_BEFORE_QUALITY_WORKERS",
        "frozen_utc": utc_now(), "base_experiment_id": experiment_id,
        "base_experiment_fingerprint": metadata.get("fingerprint"),
        "configuration": study,
        "configuration_sha256": source_hashes["quality_config_sha256"],
        "source_hashes": source_hashes,
        "scene_trajectory_geometry_and_shared_states": geometry_design,
    }
    design_payload["design_fingerprint"] = _fingerprint(
        {key: value for key, value in design_payload.items() if key not in {"frozen_utc", "source_hashes"}},
    )
    design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"

    if design_path.is_file():
        existing = json.loads(design_path.read_text(encoding="utf-8"))

        if existing.get("design_fingerprint") != design_payload["design_fingerprint"]:
            successful_attempts = any(
                key.startswith("quality_limit_validation:")
                and any(attempt.get("integrity_status") == "COMPLETE" for attempt in unit.get("attempts", []))
                for key, unit in state.get("units", {}).items())

            if successful_attempts:
                raise ValueError(
                    "Frozen quality-limit design inputs changed after a valid worker; use a new experiment ID",
                )

            archive_path = exp_dir / "checkpoints" / (
                f"quality_limit_validation_design_{str(existing.get('design_fingerprint', 'unknown'))[:12]}.json")

            if not archive_path.exists():
                atomic_write_json(archive_path, existing)

            atomic_write_json(design_path, design_payload)
    else:
        atomic_write_json(design_path, design_payload)

    completed, failures = [], []

    for item in prepared_jobs:
        dataset_id, entry, job, baseline_summary_path, metrics_path, model_path = item[:6]

        if job is None:
            exc = item[6]
            failures.append({
                "dataset_id": dataset_id,
                "sequence_id": entry.get("sequence_id"),
                "detail": f"{type(exc).__name__}: {exc}",
            })
            continue

        job["design_fingerprint"] = design_payload["design_fingerprint"]
        payload = {
            "job": job,
            "quality_design_fingerprint": design_payload["design_fingerprint"],
            "frame_inputs_and_reference_hashes": {
                frame: job["input_sha256_by_frame"][frame] for frame in job["input_sha256_by_frame"]},
            "reference_variant_hashes": {
                variant["id"]: {frame: info["sha256"] for frame, info in variant["frames"].items()}
                for variant in job["reference_variants"]},
            "baseline_summary_sha256": sha256_file(baseline_summary_path),
            "baseline_metrics_sha256": sha256_file(metrics_path),
            "state_hashes": job["expected_state_sha256"],
            "predictor_sha256": sha256_file(model_path),
            "worker_sha256": sha256_file(worker),
            "oidn_implementation_sha256": implementation["sha256"],
            "oidn_binary_hashes": source_hashes["oidn_binary_sha256"],
        }
        record, info = _launch_unit(
            exp_dir,
            state,
            "quality_limit_validation",
            f"{dataset_id}_{entry['sequence_id']}_fixed_grid_v1",
            worker,
            job,
            payload,
            force,
        )

        if record is None:
            failures.append({
                "dataset_id": dataset_id, "sequence_id": entry["sequence_id"],
                "detail": info.get("attempt", {}).get("failure") or "quality worker failed"
            })
        elif (record.get("status") == "COMPLETE"
              and record.get("cache_state_hashes_valid") is True
              and record.get("reference_integrity_status") == "VALIDATED_MEAN_EQUALS_SEED_AVERAGE"):
            completed.append(record)
        else:
            failures.append({
                "dataset_id": dataset_id, "sequence_id": entry["sequence_id"],
                "detail": "Worker outputs did not meet quality/reference/cache integrity gates"
            })

    phase_status = "VALIDATED_REFERENCE" if len(completed) == len(entries) and not failures else (
        "INCOMPLETE" if completed else "BLOCKED")
    _phase(state, "quality_limit_validation", phase_status, "",
        completed_sequences=[record.get("sequence_id") for record in completed],
        failures=failures, design_fingerprint=design_payload["design_fingerprint"],
        design_path=str(design_path.resolve()),
        quality_metric=quality["primary_metric"], cost_status="NOT_MEASURED_QUALITY_ONLY")
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["quality_limit_validation"] = {
        "design_fingerprint": design_payload["design_fingerprint"],
        "completed_sequences": len(completed), "expected_sequences": len(entries),
        "failures": failures,
    }

    atomic_write_json(metadata_path, metadata)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id, "status": phase_status,
        "completed_sequences": len(completed), "expected_sequences": len(entries),
        "failures": failures, "design": str(design_path.resolve()),
        "report": report.get("report"),
        "quality_limit_summary": str((exp_dir / "reports" / "quality_limit_validation_summary.json").resolve()),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if phase_status == "VALIDATED_REFERENCE" and report_code == 0 else 2), result
