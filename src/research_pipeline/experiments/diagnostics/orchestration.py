import csv
import json
import shutil
from pathlib import Path

from ...core.checkpoints import phase as _phase, valid_attempt as _valid_attempt, write_state as _write_state
from ...core.dataset_validation import resolve_valid_dataset_attempt as _resolve_valid_dataset_attempt
from ...core.io import atomic_write_json, sha256_file
from ...core.provenance import fingerprint as _fingerprint, utc_now
from ...core.regions import candidate_regions as _candidate_regions, region_dict as _region_dict
from ...core.reporting import report_only
from ...core.runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT
from ...core.worker_execution import launch_unit as _launch_unit
from ...data.catalog import dataset_frame_paths, load_yaml, resolve_path
from ...data.geometry import Rect, Region, candidate_coverage_regions
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...publication.reporting_common import collect_units as _collect_units
from .quality_limits import _run_candidate_coverage_sweep


def run_denoiser_error_decomposition(experiment_id: str, force: bool = False) -> tuple[int, dict]:
    """Pair FullRUN core errors with hash-validated regional outputs on the same actions."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    quality_phase = state.get("phases", {}).get("quality_limit_validation", {})

    if quality_phase.get("status") != "VALIDATED_REFERENCE":
        raise ValueError("Denoiser decomposition requires quality_limit_validation=VALIDATED_REFERENCE")

    design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"

    if not design_path.is_file():
        raise FileNotFoundError(f"Missing frozen quality design: {design_path}")

    design = json.loads(design_path.read_text(encoding="utf-8"))
    design_fingerprint = str(design["design_fingerprint"])

    valid_quality_units = []

    for key, unit in state.get("units", {}).items():
        if not key.startswith("quality_limit_validation:"):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if not _valid_attempt(attempt, attempt.get("fingerprint", "")):
                continue

            summary_path = Path(attempt["record_path"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if (summary.get("status") != "COMPLETE"
                or summary.get("design_fingerprint") != design_fingerprint
                or summary.get("cache_state_hashes_valid") is not True
                or summary.get("reference_integrity_status") != "VALIDATED_MEAN_EQUALS_SEED_AVERAGE"):
                continue

            job_path = Path(attempt["attempt_dir"]) / "job.json"

            if not job_path.is_file():
                continue

            job = json.loads(job_path.read_text(encoding="utf-8"))
            valid_quality_units.append(
                (str(summary.get("dataset_id")), str(summary.get("sequence_id")), summary_path, summary, attempt, job),
            )
            break

    latest_by_sequence = {}

    for item in valid_quality_units:
        key = (item[0], item[1])
        old = latest_by_sequence.get(key)

        if old is None or str(item[3].get("captured_utc", "")) > str(old[3].get("captured_utc", "")):
            latest_by_sequence[key] = item

    quality_units = sorted(latest_by_sequence.values(), key=lambda item: (item[0], item[1]))

    if len(quality_units) != 6:
        raise ValueError(f"Expected six hash-valid quality units; found {len(quality_units)}")

    manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    camera_cut_sequences = {}

    for item in quality_units:
        scene, sequence = item[3].get("scene_id"), item[1]

        if "cut" in sequence.lower():
            camera_cut_sequences.setdefault(str(scene), item)

    if len(camera_cut_sequences) != 3:
        raise ValueError(
            "Expected one registered camera-cut trajectory per scene for representative images; "
            f"found {sorted(camera_cut_sequences)}",
        )

    worker = ROOT / "src" / "research_pipeline" / "workers/candidate_coverage.py"
    # There is no separate native runner module in the public package.
    runner_hash = None
    records, failures = [], []

    for dataset_id, sequence_id, summary_path, quality_summary, quality_attempt, quality_job in quality_units:
        out_dir = Path(quality_attempt["attempt_dir"])
        saved_by_name = {Path(path).name: Path(path) for path in quality_summary.get("saved_outputs", [])}
        required_outputs = {name: saved_by_name.get(name) for name in (
            "quality_limit_state_metrics.csv", "quality_limit_region_metrics.csv",
            "quality_limit_halo_region_comparison.csv"
        )}

        if any(path is None or not path.is_file() for path in required_outputs.values()):
            failures.append(
                {
                    "dataset_id": dataset_id,
                    "sequence_id": sequence_id,
                    "detail": "A required hash-validated quality source CSV is missing",
                },
            )
            continue

        required_outputs = {
            name: path for name, path in required_outputs.items() if path is not None
        }
        state_csv = required_outputs["quality_limit_state_metrics.csv"]
        visual_samples = []

        if "cut" in sequence_id.lower():
            with state_csv.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))

            for frame in map(int, quality_job.get("visual_map_frames", [33, 34])):
                matched = [
                    row
                    for row in rows
                    if row.get("state_schedule") == "hold"
                    and int(row.get("frame", -1)) == frame
                    and row.get("reference_variant") == "mean_128spp"
                    and row.get("halo_each_side_pixels") == "48"
                    and row.get("coverage_set") == "full_grid"
                    and row.get("budget_regions") == "8"
                    and row.get("policy") == "ClairvoyantOracleAtMostK"
                ]

                if not matched:
                    failures.append({
                        "dataset_id": dataset_id,
                        "sequence_id": sequence_id,
                        "detail": (
                            "No valid matched-selection source for visual "
                            f"frame {frame}"
                        ),
                    })
                    continue

                row = matched[0]
                visual_samples.append({
                    "frame": frame,
                    "state_schedule": "hold",
                    "state_sha256": row["state_sha256"],
                    "expected_cache_sha256": row["state_sha256"],
                    "selected_region_ids": [int(value) for value in row["selected_region_ids"].split(";") if value],
                })

        source_paths: list[Path] = [
            summary_path,
            *(path for path in required_outputs.values() if path is not None),
        ]
        source_hashes = {
            str(path.resolve()): sha256_file(path)
            for path in source_paths
        }
        q_summary_artifacts = quality_attempt.get("artifact_sha256", {})

        if any(
            q_summary_artifacts.get(str(path.resolve()))
            != source_hashes[str(path.resolve())]
            for path in required_outputs.values()
        ):
            failures.append({
                "dataset_id": dataset_id,
                "sequence_id": sequence_id,
                "detail": "A required quality source no longer matches its checkpoint hash",
            })
            continue

        job = {
            "schema": "research_denoiser_error_decomposition_job_v1",
            "mode": "denoiser_error_decomposition",
            "oidn_implementation": quality_job["oidn_implementation"],
            "binary_dir": quality_job["binary_dir"],
            "input_dir": quality_job["input_dir"],
            "input_patterns": quality_job["input_patterns"],
            "input_sha256_by_frame": quality_job["input_sha256_by_frame"],
            "reference_variants": quality_job["reference_variants"],
            "candidate_sets_by_halo": quality_job["candidate_sets_by_halo"],
            "frames": quality_job["frames"], "resolution": quality_job["resolution"],
            "dataset_id": dataset_id, "scene_id": quality_job["scene_id"],
            "sequence_id": sequence_id, "independent_reference_available": True,
            "motion_vector_pattern": quality_job["motion_vector_pattern"],
            "quality_design_fingerprint": design_fingerprint,
            "source_quality_attempt": quality_attempt["attempt_id"],
            "existing_quality_summary": str(summary_path.resolve()),
            "existing_state_metrics_csv": str(state_csv.resolve()),
            "existing_region_metrics_csv": str(required_outputs["quality_limit_region_metrics.csv"].resolve()),
            "existing_halo_metrics_csv": str(required_outputs["quality_limit_halo_region_comparison.csv"].resolve()),
            "source_sha256": source_hashes,
            "visual_samples": visual_samples,
        }
        fingerprint_payload = {
            "job": job, "quality_summary_sha256": source_hashes[str(summary_path.resolve())],
            "source_csv_sha256": {str(path.resolve()): source_hashes[str(path.resolve())]
                                  for path in required_outputs.values()},
            "quality_design_sha256": sha256_file(design_path),
            "worker_sha256": sha256_file(worker), "runner_source_sha256": runner_hash,
            "base_experiment_fingerprint": metadata.get("fingerprint"),
        }
        record, info = _launch_unit(
            exp_dir,
            state,
            "denoiser_error_decomposition",
            f"{dataset_id}_{sequence_id}_fullpatch_pair_v1",
            worker,
            job,
            fingerprint_payload,
            force,
        )

        if record is None:
            failures.append({
                "dataset_id": dataset_id, "sequence_id": sequence_id,
                "detail": info.get("attempt", {}).get("failure") or "Decomposition worker failed"
            })
            continue

        records.append(record)

    anchor_ok = (
        len(records) == len(quality_units)
        and not failures
        and all(
        record.get("anchor_validation", {}).get("status") == "MATCHED"
        for record in records
    )
    )
    phase_status = "VALIDATED_REFERENCE" if anchor_ok else (
        "INCONCLUSIVE" if records else "BLOCKED")
    _phase(state, "denoiser_error_decomposition", phase_status, "",
        completed_sequences=[record.get("sequence_id") for record in records], failures=failures,
        quality_design_fingerprint=design_fingerprint,
        anchor_validation="MATCHED" if anchor_ok else "INCONCLUSIVE")
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["denoiser_error_decomposition"] = {
        "status": phase_status, "quality_design_fingerprint": design_fingerprint,
        "completed_sequences": len(records), "expected_sequences": len(quality_units),
        "failures": failures,
    }

    atomic_write_json(metadata_path, metadata)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id, "status": phase_status,
        "completed_sequences": len(records), "expected_sequences": len(quality_units),
        "failures": failures,
        "decomposition_summary": str((exp_dir / "reports" / "denoiser_error_decomposition_summary.json").resolve()),
        "report": report.get("report"),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if phase_status == "VALIDATED_REFERENCE" and report_code == 0 else 2), result


def run_confirmatory_coverage(experiment_id: str, force: bool = False) -> tuple[int, dict]:
    """Run the nested-action coverage confirmation from hash-valid shared-cache checkpoints."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    phases = state.get("phases", {})

    for required in ("shared_state_oracle", "leave_one_scene_out"):
        if phases.get(required, {}).get("status") != "VALIDATED_REFERENCE":
            raise ValueError(f"Confirmatory coverage requires {required}=VALIDATED_REFERENCE")

    coverage_path = CONFIG_DIR / "oracle" / "candidate_coverage_confirmatory.yaml"

    if not coverage_path.is_file():
        raise FileNotFoundError(f"Missing prespecified nested-action config: {coverage_path}")

    _, _, oracle_records, _, _ = _collect_units(exp_dir)
    manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    eligible_pairs = sorted({(str(row.get("dataset_id")), str(row.get("sequence_id")))
                             for row in oracle_records
                             if (registered := manifest.get(str(row.get("dataset_id"))))
                             and registered.get("independent_reference_available")
                             and str(registered.get("sequence_id")) == str(row.get("sequence_id"))})
    entries = []

    for dataset_id, sequence_id in eligible_pairs:
        registered = manifest.get(dataset_id)

        if registered and str(registered.get("sequence_id")) == sequence_id:
            entries.append((dataset_id, registered))

    if len(entries) < 6:
        raise ValueError(
            f"Expected the six hash-validated original independent trajectories; found {len(entries)}",
        )

    coverage_config = load_yaml(coverage_path)
    geometry_design = []

    for dataset_id, entry in entries:
        baseline_records = [row for row in oracle_records
                            if str(row.get("dataset_id")) == dataset_id
                            and str(row.get("sequence_id")) == str(entry.get("sequence_id"))]

        if not baseline_records:
            raise ValueError(f"No shared-cache oracle source exists for {dataset_id}")

        baseline_record = max(baseline_records, key=lambda row: str(row.get("captured_utc", "")))
        metrics_path = Path(baseline_record["metrics_csv"])
        baseline_job_path = metrics_path.parent / "job.json"

        if not baseline_job_path.is_file():
            raise FileNotFoundError(f"Missing source job for shared-cache geometry: {baseline_job_path}")

        baseline_job = json.loads(baseline_job_path.read_text(encoding="utf-8"))
        original = [Region(int(row["region_id"]), Rect(*map(int, row["input_rect"])), Rect(*map(int, row["core_rect"])))
                    for row in baseline_job["regions"]]
        width, height = map(int, entry["resolution"])
        region_sets = candidate_coverage_regions(
            width, height, int(config["regions"]["crop_width"]),
            int(config["regions"]["crop_height"]), int(config["regions"]["halo_each_side"]),
            int(config["oidn"]["expected_tile_alignment"]), original,
            float(coverage_config["candidate_bank"]["target_50"]["target_unique_core_pixel_fraction"]))
        geometry_design.append({
            "dataset_id": dataset_id, "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"], "resolution": [width, height],
            "cache_source_summary_sha256": sha256_file(metrics_path.parent / "summary.json"),
            "candidate_sets": {
                name: {
                    "region_count": len(regions),
                    "unique_core_coverage_fraction": sum(r.core_pixels for r in regions) / (width * height),
                    "regions": [_region_dict(region) for region in regions]
                }
                for name, regions in region_sets.items()},
        })

    design_payload = {
        "schema": "research_confirmatory_coverage_design_v1",
        "status": "FROZEN_BEFORE_CONFIRMATORY_WORKERS",
        "frozen_utc": utc_now(), "base_experiment_id": experiment_id,
        "base_experiment_fingerprint": metadata.get("fingerprint"),
        "config_path": str(coverage_path.resolve()), "config_sha256": sha256_file(coverage_path),
        "dataset_manifest_sha256": sha256_file(DATASET_MANIFEST_PATH),
        "geometry_source_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "data/geometry.py"),
        "worker_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "workers/candidate_coverage.py"),
        "worker_modules_sha256": {
            "candidate_coverage_quality.py": sha256_file(
                ROOT / "src" / "research_pipeline" / "workers/candidate_coverage_quality.py"
            ),
            "candidate_coverage_decomposition.py": sha256_file(
                ROOT / "src" / "research_pipeline" / "workers/candidate_coverage_decomposition.py"
            ),
        },
        "budgets": list(map(int, coverage_config["budgets"])),
        "quality_metric": coverage_config["quality"]["primary_metric"],
        "reference": coverage_config["quality"]["reference"],
        "halo_each_side_pixels": int(config["regions"]["halo_each_side"]),
        "cost_levels": coverage_config["cost"]["levels"],
        "scene_trajectory_geometry": geometry_design,
    }
    fingerprint_payload = {
        key: value
        for key, value in design_payload.items()
        if key != "frozen_utc"
    }
    design_payload["design_fingerprint"] = _fingerprint(fingerprint_payload)
    design_path = exp_dir / "checkpoints" / "confirmatory_coverage_design.json"

    if design_path.is_file():
        existing_design = json.loads(design_path.read_text(encoding="utf-8"))

        if existing_design.get("design_fingerprint") != design_payload["design_fingerprint"]:
            raise ValueError(
                "The frozen confirmatory design differs from the existing checkpoint; use a new experiment ID",
            )
    else:
        atomic_write_json(design_path, design_payload)

    nsys_path, ncu_path = shutil.which("nsys"), shutil.which("ncu")
    _phase(
        state,
        "confirmatory_gpu_profiling",
        "BLOCKED",
        "",
        nsys_path=nsys_path,
        ncu_path=ncu_path,
        prior_timing_status="EXPLORATORY_WDDM_AND_EXTERNAL_CONTEXTS",
        candidate_gpu_cost="NOT_MEASURED",
    )
    valid_scenes = sorted({str(entry.get("scene_id")) for _, entry in entries})
    incomplete_extensions = []

    for dataset_id, dataset_entry in manifest.items():
        generation = dataset_entry.get("generation") or {}

        if not generation or str(dataset_entry.get("scene_id")) in valid_scenes:
            continue

        output_dir = resolve_path(ROOT, generation.get("output_dir", ""))

        if not output_dir.exists() or (output_dir / "generation_complete.json").is_file():
            continue

        failure = None
        failure_log = None

        for log_path in output_dir.glob("raw_reference/seed_*/logs/mogwai.stderr.log"):
            try:
                failure = next(
                    (
                        line.strip()
                        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                        if "DXGI_ERROR_DEVICE_REMOVED" in line
                    ),
                    None,
                )
            except OSError:
                continue

            if failure:
                failure_log = str(log_path.resolve())
                break

        incomplete_extensions.append({
            "dataset_id": dataset_id,
            "scene_id": dataset_entry.get("scene_id"),
            "output_dir": str(output_dir.resolve()),
            "complete_reference_manifest": False,
            "failure": failure,
            "failure_log": failure_log,
        })

    extension_status = "VALIDATED_REFERENCE" if len(valid_scenes) >= 5 else "BLOCKED"
    extension_detail = (
        "Confirmatory target is at least five independent scenes; "
        f"{len(valid_scenes)} scenes and {len(entries)} reference-backed "
        "trajectories are available. Incomplete generation attempts: "
        f"{incomplete_extensions}. Partial input/AOV captures are excluded "
        "until both independent PathTracer batches validate."
    )
    _phase(
        state,
        "confirmatory_dataset_extension",
        extension_status,
        extension_detail,
        target_independent_scene_count=5,
        validated_scenes=valid_scenes,
        valid_trajectory_count=len(entries),
        incomplete_attempts=incomplete_extensions,
    )

    atomic_write_json(exp_dir / "checkpoints" / "confirmatory_dataset_extension.json", {
        "schema": "research_confirmatory_dataset_extension_v1", "status": extension_status,
        "target_independent_scene_count": 5, "validated_scenes": valid_scenes,
        "valid_trajectory_count": len(entries), "incomplete_attempts": incomplete_extensions,
        "generated_utc": utc_now(),
    })
    _write_state(state_path, state)

    count, failures = _run_candidate_coverage_sweep(
        exp_dir, state, config, entries, force=force,
        coverage_config_path=coverage_path,
        phase_name="candidate_coverage_confirmatory",
        unit_suffix="_nested_actions_v1")
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()

    atomic_write_json(metadata_path, metadata)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id,
        "status": state["phases"]["candidate_coverage_confirmatory"]["status"],
        "completed_sequences": count,
        "expected_sequences": len(entries),
        "failures": failures,
        "coverage_config": str(coverage_path.resolve()),
        "report": report.get("report"),
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if count == len(entries) and not failures and report_code == 0 else 2), result


def run_diagnostics(experiment_id: str, force: bool = False) -> tuple[int, dict]:
    """Run targeted quality diagnostics and regenerate research decision outputs."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")
    diagnostic_path = CONFIG_DIR / "validation" / "diagnostics.yaml"
    diagnostic_config = load_yaml(diagnostic_path)
    diagnostic_hash = sha256_file(diagnostic_path)

    atomic_write_json(exp_dir / "checkpoints" / "diagnostics_config.json",
        {"path": str(diagnostic_path.resolve()), "sha256": diagnostic_hash, "config": diagnostic_config})
    state = json.loads(state_path.read_text(encoding="utf-8"))
    manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    phase = state.setdefault("phases", {})
    predictor_phase = phase.get("feature_predictor", {})
    predictor_path = exp_dir / "checkpoints" / "feature_predictor_model.json"
    predictor_model = None

    if predictor_phase.get("status") == "PASS" and predictor_path.is_file():
        if predictor_phase.get("model_sha256") != sha256_file(predictor_path):
            raise ValueError("FeaturePredictor checkpoint hash does not match the completed predictor phase")

        predictor_model = json.loads(predictor_path.read_text(encoding="utf-8"))

    worker = ROOT / "src" / "research_pipeline" / "workers/sequence.py"
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    alignment = int(config["oidn"]["expected_tile_alignment"])
    frames = list(map(int, config["sequence"]["frames"]))
    all_scenes = set(map(str, diagnostic_config["leave_one_scene_out"]["scenes"]))
    entries = [(dsid, row) for dsid, row in manifest.items()
               if str(row.get("scene_id")) in all_scenes
               and row.get("independent_reference_available")
               and str(row.get("split", "")).lower() in {"train", "training", "test", "testing"}]

    if len(entries) != 6:
        raise ValueError(f"Diagnostics require the six existing independent sequences; found {len(entries)}")

    fullrun_failures = []
    fullrun_count = 0
    resolved_dataset_entries: dict[str, tuple[dict, dict]] = {}

    for dataset_id, registered_entry in entries:
        try:
            entry, validation = _resolve_valid_dataset_attempt(dataset_id, registered_entry, frames)
            resolved_dataset_entries[dataset_id] = (entry, validation)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            fullrun_failures.append({
                "dataset_id": dataset_id,
                "detail": (
                    "independent dataset resolution/validation failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
            })
            continue

        regions = _candidate_regions(config, entry)
        frame_hashes = {
            f"{frame}:{role}": sha256_file(path)
            for frame in frames
            for role, path in dataset_frame_paths(ROOT, entry, frame).items()
        }
        job = {
            "schema": "research_sequence_job_v1",
            "oidn_implementation": implementation,
            "binary_dir": str(binary_dir),
            "dataset_id": dataset_id,
            "scene_id": entry["scene_id"],
            "sequence_id": entry["sequence_id"],
            "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
            "input_patterns": {
                **entry["inputs"],
                "reference": entry.get(
                    "reference_pattern", entry.get("proxy_reference")
                ),
            },
            "reference_kind": entry["reference_kind"],
            "independent_reference_available": True,
            "motion_vector_pattern": str(resolve_path(
                ROOT,
                entry["motion_vector_pattern"].format(frame="{frame}"),
            )),
            "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
            "resolution": entry["resolution"],
            "frames": frames,
            "regions": [_region_dict(region) for region in regions],
            "tile_alignment": alignment,
            "policy": "FullRUN",
            "budget_regions": 1,
            "replicate": 1,
            "seed": int(config["seed"]),
            "save_samples": False,
        }
        payload = {
            "job": job,
            "diagnostics_config_sha256": diagnostic_hash,
            "input_manifest_sha256": validation.get("input_manifest_sha256"),
            "frame_input_hashes": frame_hashes,
            "worker_sha256": sha256_file(worker),
            "oidn_implementation_sha256": implementation["sha256"],
            "oidn_binary_hashes": {
                name: sha256_file(binary_dir / name)
                for name in (
                    "OpenImageDenoise.dll",
                    "OpenImageDenoise_device_cuda.dll",
                )
            },
        }
        record, info = _launch_unit(
            exp_dir,
            state,
            "diagnostic_fullrun",
            f"{dataset_id}_framewise_fullrun",
            worker,
            job,
            payload,
            force,
        )

        if record is None:
            fullrun_failures.append({
                "dataset_id": dataset_id,
                "detail": info.get("attempt"),
            })
        else:
            fullrun_count += 1

    fullrun_status = (
        "VALIDATED_REFERENCE" if fullrun_count == len(entries) else "INCOMPLETE"
    )
    _phase(
        state,
        "diagnostic_fullrun",
        fullrun_status,
        "Framewise FullRUN quality references completed for "
        f"{fullrun_count}/{len(entries)} independent sequences; this is "
        "quality evaluation, not GPU profiling.",
        datasets=[dataset_id for dataset_id, _ in entries],
        failures=fullrun_failures,
        diagnostics_config_sha256=diagnostic_hash,
    )

    cut_config = diagnostic_config["camera_cut_invalidation"]
    test_dataset_ids = predictor_phase.get("test_dataset_ids", [])
    test_entries = [
        (dataset_id, manifest[dataset_id])
        for dataset_id in test_dataset_ids
        if dataset_id in manifest
        and manifest[dataset_id].get("independent_reference_available")
    ]
    cut_failures = []
    cut_count = 0

    if cut_config.get("enabled"):
        if predictor_model is None:
            cut_failures.append(
                {"detail": "FeaturePredictor checkpoint is unavailable; configured policy set cannot be completed."},
            )

        for dataset_id, registered_entry in test_entries:
            try:
                entry, validation = _resolve_valid_dataset_attempt(dataset_id, registered_entry, frames)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                cut_failures.append({
                    "dataset_id": dataset_id,
                    "detail": (
                        "independent dataset resolution/validation failed: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                })
                continue

            regions = _candidate_regions(config, entry)
            detector = {
                "history_frames": int(cut_config["history_frames"]),
                "threshold_multiplier": float(cut_config["threshold_multiplier"]),
                "threshold_floor": float(cut_config["threshold_floor"])
            }
            frame_hashes = {
                f"{frame}:{role}": sha256_file(path)
                for frame in frames
                for role, path in dataset_frame_paths(ROOT, entry, frame).items()
            }

            for policy in map(str, cut_config["policies"]):
                budgets = (
                    [int(config["sequence"]["budget_regions"][0])]
                    if policy == "AlwaysReuse"
                    else list(map(int, config["sequence"]["budget_regions"]))
                )

                if policy == "FeaturePredictor" and predictor_model is None:
                    continue

                for budget in budgets:
                    if budget > len(regions):
                        cut_failures.append({
                            "dataset_id": dataset_id,
                            "policy": policy,
                            "budget": budget,
                            "detail": (
                                "budget exceeds available candidate regions "
                                f"({len(regions)})"
                            ),
                        })
                        continue

                    job = {
                        "schema": "research_sequence_job_v1",
                        "oidn_implementation": implementation,
                        "binary_dir": str(binary_dir),
                        "dataset_id": dataset_id,
                        "scene_id": entry["scene_id"],
                        "sequence_id": entry["sequence_id"],
                        "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
                        "input_patterns": {
                            **entry["inputs"],
                            "reference": entry.get(
                                "reference_pattern", entry.get("proxy_reference")
                            ),
                        },
                        "reference_kind": entry["reference_kind"],
                        "independent_reference_available": True,
                        "motion_vector_pattern": str(resolve_path(
                            ROOT,
                            entry["motion_vector_pattern"].format(frame="{frame}"),
                        )),
                        "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
                        "resolution": entry["resolution"],
                        "frames": frames,
                        "regions": [_region_dict(region) for region in regions],
                        "tile_alignment": alignment,
                        "policy": policy,
                        "budget_regions": budget,
                        "replicate": 1,
                        "seed": int(config["seed"]),
                        "save_samples": False,
                        "camera_cut_invalidation": True,
                        "camera_cut_detector": detector,
                    }

                    if policy == "FeaturePredictor":
                        job["feature_predictor_model"] = predictor_model["model"]
                        job["feature_predictor_model_sha256"] = sha256_file(predictor_path)

                    payload = {
                        "job": job,
                        "diagnostics_config_sha256": diagnostic_hash,
                        "predictor_model_sha256": (
                            sha256_file(predictor_path) if predictor_model else None
                        ),
                        "input_manifest_sha256": validation.get("input_manifest_sha256"),
                        "frame_input_hashes": frame_hashes,
                        "worker_sha256": sha256_file(worker),
                        "oidn_implementation_sha256": implementation["sha256"],
                        "oidn_binary_hashes": {
                            name: sha256_file(binary_dir / name)
                            for name in (
                                "OpenImageDenoise.dll",
                                "OpenImageDenoise_device_cuda.dll",
                            )
                        },
                    }
                    unit_key = f"{dataset_id}_{policy}_k{budget}_rep1_input_cut_invalidation"
                    record, info = _launch_unit(
                        exp_dir,
                        state,
                        "camera_cut_invalidation",
                        unit_key,
                        worker,
                        job,
                        payload,
                        force,
                    )

                    if record is None:
                        cut_failures.append({
                            "dataset_id": dataset_id,
                            "policy": policy,
                            "budget": budget,
                            "detail": info.get("attempt"),
                        })
                    else:
                        cut_count += 1

    expected_cut_count = sum((1 if policy == "AlwaysReuse" else len(config["sequence"]["budget_regions"]))
                             for _ in test_entries for policy in cut_config["policies"]
                             if policy != "FeaturePredictor" or predictor_model is not None)
    _phase(state, "camera_cut_invalidation",
        "EXPLORATORY" if cut_count == expected_cut_count and not cut_failures else "INCOMPLETE",
        ("" if cut_count == expected_cut_count and not cut_failures
         else f"Camera-cut diagnostic completed {cut_count}/{expected_cut_count} runs; failures: {cut_failures}"),
        datasets=[dataset_id for dataset_id, _ in test_entries], detector=cut_config,
        failures=cut_failures, diagnostics_config_sha256=diagnostic_hash,
        hard_frame_deadline_ms=config.get("gpu_profile", {}).get("hard_frame_deadline_ms"))
    preserved_coverage_pairs = set()

    if not force and state.get("phases", {}).get("candidate_coverage_sweep", {}).get("status") == "VALIDATED_REFERENCE":
        for unit_key, unit_state in state.get("units", {}).items():
            if not str(unit_key).startswith("candidate_coverage_sweep:"):
                continue

            for attempt in reversed(unit_state.get("attempts", [])):
                fingerprint = str(attempt.get("fingerprint", ""))

                if fingerprint and _valid_attempt(attempt, fingerprint):
                    record_path = Path(attempt.get("record_path", ""))

                    try:
                        record = json.loads(record_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue

                    if record.get("status") == "COMPLETE":
                        preserved_coverage_pairs.add((str(record.get("dataset_id")), str(record.get("sequence_id"))))

                    break

    expected_coverage_pairs = {(str(dataset_id), str(entry.get("sequence_id")))
                               for dataset_id, entry in entries}

    if expected_coverage_pairs and expected_coverage_pairs.issubset(preserved_coverage_pairs):
        coverage_count, coverage_failures = len(expected_coverage_pairs), []
    else:
        coverage_count, coverage_failures = _run_candidate_coverage_sweep(
            exp_dir,
            state,
            config,
            entries,
            force=force,
            resolved_entries=resolved_dataset_entries,
        )

    state["phases"]["diagnostic_fullrun"].setdefault("updated_utc", utc_now())
    state["phases"]["camera_cut_invalidation"].setdefault("updated_utc", utc_now())
    state["phases"]["candidate_coverage_sweep"].setdefault("updated_utc", utc_now())
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["diagnostics_config_sha256"] = diagnostic_hash

    atomic_write_json(metadata_path, metadata)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id,
        "diagnostic_fullrun": f"{fullrun_count}/{len(entries)}",
        "camera_cut_invalidation": f"{cut_count}/{expected_cut_count}",
        "candidate_coverage_sweep": f"{coverage_count}/{len(entries)}",
        "candidate_coverage_failures": coverage_failures,
        "status": state["phases"]["candidate_coverage_sweep"]["status"],
        "report": report.get("report")
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if fullrun_count == len(entries) and cut_count == expected_cut_count
                 and coverage_count == len(entries) and report_code == 0 else 2), result
