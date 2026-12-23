from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from ..core.io import sha256_file
from .reporting_candidate_coverage import _candidate_coverage_tables
from .reporting_common import _collect_units, read_json, _write_csv
from .reporting_decision_diagnostics import (
    _break_even_diagnostic_tables,
    _camera_cut_diagnostic_tables,
    _diagnostic_phase_data,
    _load_predictor_checkpoint,
    _load_reporting_context,
    _loso_diagnostic_tables,
    _quality_fields,
    _unthresholded_frontier_table,
)
from .reporting_oracle_diagnostics import _oracle_diagnostic_tables


def _build_tables(
    exp_dir: Path,
    config: dict,
    metadata: dict,
    dataset_validation: dict,
    phase_status: dict,
) -> dict:
    profiles, policy_records, oracle_records, halo_records, invalid_attempts = _collect_units(exp_dir)
    tables = exp_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    independent_reference = bool(dataset_validation.get("independent_reference_available"))
    quality_key, quality_target = _quality_fields(independent_reference)
    predictor_model, predictor_error = _load_predictor_checkpoint(exp_dir, phase_status)
    diagnostics_config, manifest_datasets = _load_reporting_context(config, metadata, dataset_validation)
    observed_dataset_ids = {str(row["dataset_id"]) for row in
                            profiles + policy_records + oracle_records + halo_records
                            if row.get("dataset_id") not in (None, "")}
    unresolved_dataset_ids = sorted(observed_dataset_ids - set(manifest_datasets))

    if unresolved_dataset_ids:
        raise ValueError(
            'Report records lack frozen dataset manifest entries: ' + ', '.join(unresolved_dataset_ids),
        )

    profile_rows = []

    for rec in profiles:
        env = rec.get("environment", {}).get("classification", "UNKNOWN")
        timing = rec.get("summary_ms", {})
        profile_rows.append({
            "case_id": rec["case_id"], "region_count": rec["invocation_count"] if rec["case_id"] != "full_frame" else 0,
            "profile_crop_size": rec.get("profile_crop_size"),
            "replicate": rec.get("replicate"), "pid": rec.get("pid"),
            "active_core_pixels": rec.get("total_active_core_pixels"),
            "processed_input_pixels": rec.get("total_input_pixels"),
            "process_median_ms": timing.get("median_ms"), "within_process_p95_ms": timing.get("p95_ms"),
            "within_process_sd_ms": timing.get("sd_ms"), "within_process_n": rec.get("measured_groups"),
            "environment": env,
            "performance_validated": False,
        })

    _write_csv(tables / "gpu_profile_processes.csv", profile_rows)
    profile_by_case: dict[str, list[dict]] = defaultdict(list)

    for row in profile_rows:
        profile_by_case[row["case_id"]].append(row)

    profile_summary = []
    full_rows = profile_by_case.get("full_frame", [])
    full_median = float(np.median([r["process_median_ms"] for r in full_rows])) if full_rows else None
    frame_pixels = int(
        dataset_validation['frames'][0]['files']['color']['resolution'][0] * dataset_validation['frames'][0]['files']['color']['resolution'][1],
    )

    for case_id, rows in sorted(profile_by_case.items()):
        process_medians = np.asarray([r["process_median_ms"] for r in rows], dtype=float)
        core_pixels = int(np.median([r["active_core_pixels"] for r in rows]))
        input_pixels = int(np.median([r["processed_input_pixels"] for r in rows]))
        profile_summary.append({
            "case_id": case_id, "region_count": 0 if case_id == "full_frame" else int(np.median([r["region_count"] for r in rows])),
            "profile_crop_size": next((r.get("profile_crop_size") for r in rows if r.get("profile_crop_size") is not None), None),
            "process_replicates": len(rows), "median_process_ms": float(np.median(process_medians)),
            "p95_process_median_ms": float(np.percentile(process_medians, 95)),
            "sd_process_median_ms": float(np.std(process_medians, ddof=1)) if len(rows) > 1 else None,
            "min_process_median_ms": float(np.min(process_medians)), "max_process_median_ms": float(np.max(process_medians)),
            "active_core_pixels": core_pixels, "processed_input_pixels": input_pixels,
            "active_core_fraction": core_pixels / frame_pixels, "processed_input_fraction": input_pixels / frame_pixels,
            "environment": ";".join(sorted({r["environment"] for r in rows})),
            "performance_validated": False,
        })

    _write_csv(tables / "gpu_profile_summary.csv", profile_summary)

    cost_rows = []

    if full_median is not None and full_median > 0:
        for row in profile_summary:
            cost_rows.append({
                "case_id": row["case_id"], "region_count": row["region_count"],
                "profile_crop_size": row.get("profile_crop_size"),
                "ideal_pixel_proportional_ms": full_median * row["active_core_fraction"],
                "context_area_proportional_ms": full_median * row["processed_input_fraction"],
                "measured_batch_median_ms": row["median_process_ms"],
                "core_pixel_fraction": row["active_core_fraction"],
                "context_input_fraction": row["processed_input_fraction"],
                "environment": row["environment"],
            })

    _write_csv(tables / "cost_model_comparison.csv", cost_rows)

    halo_rows = []

    for rec in halo_records:
        dataset_id = rec.get('dataset_id') or next(
            (
                key
                for key, entry in manifest_datasets.items()
                if entry.get('scene_id') == rec.get('scene_id')
                   and entry.get('sequence_id') == rec.get('sequence_id')
            ),
            None,
        )

        for row in rec.get("halo_results", []):
            halo_rows.append({
                "frame": rec.get("frame"), "dataset_id": dataset_id, "scene_id": rec.get("scene_id"),
                "sequence_id": rec.get("sequence_id"),
                "region_label": rec.get("region_label") or ("center" if row.get("core_rect") == config.get("halo_validation", {}).get("core_rect") else "unspecified"),
                "halo_each_side": row.get("halo_each_side"),
                "total_context_width": row.get("total_context_width"),
                "core_rect": json.dumps(row.get("core_rect")),
                "input_rect": json.dumps(row.get("input_rect")),
                "core_pixels": row.get("core_pixels"), "input_pixels": row.get("input_pixels"),
                "queried_tile_overlap": rec.get("queried_tile_overlap"),
                "queried_overlap_semantics": rec.get("queried_tile_overlap_semantics"),
                "regional_vs_full_rmse": row.get("core_vs_full_oidn", {}).get("rmse"),
                "regional_vs_reference_rmse": row.get("core_vs_independent_reference", {}).get("rmse"),
                "full_vs_reference_rmse": row.get("full_oidn_vs_independent_reference", {}).get("rmse"),
                "boundary_vs_full_rmse": row.get("regional_vs_full_boundary_band_16px", {}).get("rmse"),
                "interior_vs_full_rmse": row.get("regional_vs_full_interior", {}).get("rmse"),
                "environment": rec.get("environment", {}).get("classification"),
                "diagnostic_arrays": rec.get("diagnostic_arrays"),
                "diagnostic_figure": rec.get("diagnostic_figure"),
            })

    _write_csv(tables / "oidn_halo_validation.csv", halo_rows)

    policy_rows = []
    frame_quality = []
    action_rows = []
    age_rows = []

    for rec in policy_records:
        unit_key = str(rec.get("_unit_key", ""))
        dataset_id = str(
            rec.get('dataset_id')
            or next(
                (
                    dataset_key
                    for dataset_key in manifest_datasets
                    if unit_key.startswith(dataset_key + '_')
                ),
                config.get('dataset_id', ''),
            )
        )
        manifest_entry = manifest_datasets.get(dataset_id, {})
        scene_id = rec.get("scene_id") or manifest_entry.get("scene_id", dataset_validation.get("scene_id"))
        sequence_id = rec.get("sequence_id") or manifest_entry.get("sequence_id", dataset_validation.get("sequence_id"))
        rec.update({"dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id})
        env = rec.get("environment", {}).get("classification", "UNKNOWN")
        qrows = rec.get("per_frame_quality", [])
        arows = rec.get("per_frame_actions", [])
        policy_rows.append({
            "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id,
            "policy": rec.get("policy"), "budget_regions": rec.get("budget_regions"),
            "replicate": rec.get("replicate"), "pid": rec.get("pid"), "seed": rec.get("seed"),
            "evaluated_frames": len(qrows), "mean_quality_rmse": rec.get("mean_quality_rmse", rec.get("mean_proxy_rmse")),
            "max_quality_rmse": rec.get("max_quality_rmse", rec.get("max_proxy_rmse")),
            "mean_execute_sync_ms": float(np.mean([a["execute_sync_ms"] for a in arows])) if arows else None,
            "mean_end_to_end_policy_step_ms": rec.get("mean_end_to_end_step_ms"),
            "mean_region_age": rec.get("mean_region_age"), "environment": env,
            "reference_kind": rec.get("reference_kind"), "independent_reference_available": independent_reference,
            "quality_target": quality_target,
            "runtime_cost_comparable": rec.get("policy") != "ClairvoyantOracle",
            "budget_scope": "not_applicable" if rec.get("policy") in ("FullRUN", "AlwaysReuse") else "fixed_region_quota",
        })
        frame_quality.extend([{
            **row, "dataset_id": dataset_id, "scene_id": scene_id,
            "sequence_id": sequence_id, "replicate": rec.get("replicate"),
            "pid": rec.get("pid")
        } for row in qrows])

        for row in arows:
            action_rows.append({
                **row, "dataset_id": dataset_id, "scene_id": scene_id,
                "sequence_id": sequence_id, "replicate": rec.get("replicate"),
                "pid": rec.get("pid"), "environment": env
            })

        age_path = Path(rec.get("error_age_log", ""))

        if age_path.is_file():
            with age_path.open("r", encoding="utf-8", newline="") as stream:
                age_rows.extend(
                    [{**row, "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id} for row in csv.DictReader(stream)],
                )

    _write_csv(tables / "sequential_policy_processes.csv", policy_rows)
    _write_csv(tables / "temporal_quality.csv", frame_quality)
    _write_csv(tables / "scheduler_actions.csv", action_rows)
    _write_csv(tables / "error_vs_cache_age.csv", age_rows)

    grouped: dict[tuple[str, str, str, str, int], list[dict]] = defaultdict(list)

    for row in policy_rows:
        grouped[str(row['dataset_id']), str(row['scene_id']), str(row['sequence_id']), str(row['policy']), int(row['budget_regions'])].append(
            row,
        )

    policy_summary = []

    for (dataset_id, scene_id, sequence_id, name, budget), rows in sorted(grouped.items()):
        vals = np.asarray(
            [r["mean_quality_rmse"] for r in rows if r["mean_quality_rmse"] is not None],
            dtype=float,
        )
        times = np.asarray(
            [r['mean_end_to_end_policy_step_ms'] for r in rows if r['mean_end_to_end_policy_step_ms'] is not None],
            dtype=float,
        )
        policy_summary.append({
            "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id,
            "policy": name, "budget_regions": budget, "process_replicates": int(len(rows)),
            "mean_process_quality_rmse": float(np.mean(vals)) if vals.size else None,
            "sd_process_quality_rmse": float(np.std(vals, ddof=1)) if vals.size > 1 else None,
            "min_process_quality_rmse": float(np.min(vals)) if vals.size else None,
            "max_process_quality_rmse": float(np.max(vals)) if vals.size else None,
            "mean_end_to_end_step_ms": float(np.mean(times)) if times.size else None,
            "sd_process_end_to_end_step_ms": float(np.std(times, ddof=1)) if times.size > 1 else None,
            "budget_scope": "not_applicable" if name in ("FullRUN", "AlwaysReuse") else "fixed_region_quota",
        })

    _write_csv(tables / "policy_summary.csv", policy_summary)

    dataset_records = {str(record.get("dataset_id")): record for record in oracle_records}
    current_id = str(config.get("dataset_id", ""))
    current_record = dataset_records.get(current_id, {})
    dataset_records[current_id] = {
        **current_record, "dataset_id": current_id,
        "scene_id": dataset_validation.get("scene_id"),
        "sequence_id": dataset_validation.get("sequence_id"),
        "frames": current_record.get("frames", [row.get("frame") for row in dataset_validation.get("frames", [])]),
        "reference_kind": dataset_validation.get("reference_kind"),
        "independent_reference_available": independent_reference
    }
    dataset_rows = []

    for dataset_id, record in sorted(dataset_records.items()):
        entry = manifest_datasets.get(dataset_id, {})
        frames_for_dataset = record.get("frames", entry.get("frames", []))
        dataset_rows.append({
            "dataset_id": dataset_id,
            "scene_id": record.get("scene_id", entry.get("scene_id")),
            "sequence_id": record.get("sequence_id", entry.get("sequence_id")),
            "split": entry.get("split"), "frame_count": len(frames_for_dataset),
            "frames": ";".join(map(str, frames_for_dataset)),
            "resolution": "x".join(map(str, entry.get("resolution", []))),
            "reference_kind": record.get("reference_kind", entry.get("reference_kind")),
            "independent_reference_available": bool(
                record.get("independent_reference_available", entry.get("independent_reference_available", False)),
            )
        })

    _write_csv(tables / "dataset_characterization.csv", dataset_rows)
    dataset_provenance_rows = []
    dataset_artifact_rows = []
    root = Path(__file__).resolve().parents[3]

    for row in dataset_rows:
        dataset_id = str(row["dataset_id"])
        entry = manifest_datasets.get(dataset_id, {})
        manifest_path = Path(str(entry.get("input_manifest", "")))

        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path

        if not manifest_path.is_file():
            candidates = sorted(
                (root / "runs" / "generated_datasets").glob(dataset_id + "_attempt_*/input_manifest.json"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            manifest_path = next(
                (
                    candidate
                    for candidate in candidates
                    if json.loads(candidate.read_text(encoding='utf-8')).get('dataset_id') == dataset_id
                ),
                manifest_path,
            )

        if not manifest_path.is_file():
            dataset_provenance_rows.append(
                {"dataset_id": dataset_id, "status": "MANIFEST_MISSING", "manifest_path": str(manifest_path)},
            )
            continue

        manifest_sha = sha256_file(manifest_path)

        try:
            generated = read_json(manifest_path)
            provenance = generated.get("reference_provenance", {})
            aov_records = provenance.get("aov_alignment_records", [])
            reference_batches = provenance.get("reference_batches", [])
            capture_hashes_valid = all(
                Path(batch.get("capture_validation", "")).is_file()
                and sha256_file(Path(batch["capture_validation"])) == batch.get("capture_validation_sha256")
                for batch in reference_batches)
            dataset_provenance_rows.append({
                "dataset_id": dataset_id, "scene_id": generated.get("scene_id"),
                "sequence_id": generated.get("sequence_id"), "split": generated.get("split"),
                "manifest_path": str(manifest_path.resolve()), "manifest_sha256": manifest_sha,
                "status": "VALIDATED" if generated.get("independent_reference_available")
                                         and provenance.get("aov_alignment_verified") and capture_hashes_valid else "INVALID",
                "renderer": provenance.get("renderer"),
                "denoiser_in_reference_path": provenance.get("denoiser_in_reference_path"),
                "input_spp": provenance.get("low_spp_input_samples_per_pixel"),
                "reference_spp": provenance.get("high_spp_reference_samples_per_pixel"),
                "input_fixed_seed": provenance.get("input_fixed_seed"),
                "reference_seeds": ";".join(str(batch.get("fixed_seed")) for batch in reference_batches),
                "reference_batch_spp": ";".join(str(batch.get("samples_per_pixel")) for batch in reference_batches),
                "reference_capture_validation_sha256": ";".join(str(batch.get("capture_validation_sha256")) for batch in reference_batches),
                "input_capture_config_sha256": provenance.get("input_capture_config_sha256"),
                "scene_sha256": provenance.get("scene_sha256"),
                "aov_alignment_verified": provenance.get("aov_alignment_verified"),
                "aov_alignment_record_count": len(aov_records),
                "color_space": provenance.get("color_space"),
                "reference_batch_disagreement_rmse_mean": provenance.get("reference_batch_disagreement_rmse_mean"),
                "reference_batch_disagreement_rmse_p95": provenance.get("reference_batch_disagreement_rmse_p95"),
                "capture_validation_hashes_valid": capture_hashes_valid,
            })

            for frame, frame_info in generated.get("frames", {}).items():
                for role, item in frame_info.get("outputs", {}).items():
                    artifact_path = Path(item.get("path", ""))
                    valid = artifact_path.is_file() and sha256_file(artifact_path) == item.get("sha256")
                    dataset_artifact_rows.append({
                        "dataset_id": dataset_id, "frame": int(frame),
                        "role": role, "path": str(artifact_path),
                        "sha256": item.get("sha256"),
                        "hash_valid": valid
                    })

                for role, digest in frame_info.get("source_files_sha256", {}).items():
                    source_path = Path(frame_info.get("source_file_paths", {}).get(role, ""))
                    valid = source_path.is_file() and sha256_file(source_path) == digest
                    dataset_artifact_rows.append({
                        "dataset_id": dataset_id, "frame": int(frame),
                        "role": f"source_{role}", "path": str(source_path),
                        "sha256": digest, "hash_valid": valid
                    })
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            dataset_provenance_rows.append({
                "dataset_id": dataset_id, "status": "INVALID",
                "manifest_path": str(manifest_path.resolve()),
                "validation_error": f"{type(exc).__name__}: {exc}"
            })

    _write_csv(tables / "dataset_reference_provenance.csv", dataset_provenance_rows)
    _write_csv(tables / "dataset_artifact_sha256.csv", dataset_artifact_rows)

    # Sensitivity analysis: delta is expressed in multiples of the measured
    # disagreement between the two independent PathTracer batches. These are
    # transparent analysis scales, not perceptual or preregistered thresholds.
    disagreement_by_dataset = {
        str(row.get("dataset_id")): row.get("reference_batch_disagreement_rmse_mean")
        for row in dataset_provenance_rows if row.get("status") == "VALIDATED"
    }
    policy_lookup = {(
                         str(row["dataset_id"]), str(row["sequence_id"]), str(row["policy"]),
                         int(row["budget_regions"])
                     ): row for row in policy_summary}
    resolution_by_dataset = {str(key): value.get("resolution", []) for key, value in manifest_datasets.items()}
    action_groups: dict[tuple[str, str, str, int], list[dict]] = defaultdict(list)

    for row in action_rows:
        action_groups[str(row.get('dataset_id')), str(row.get('sequence_id')), str(row.get('policy')), int(row.get('budget_regions', 1))].append(
            row,
        )

    temporal_quality_groups: dict[tuple[str, str, str, int, int], list[float]] = defaultdict(list)

    for row in frame_quality:
        value = row.get(quality_key, row.get("proxy_rmse"))

        if value is not None:
            temporal_quality_groups[(
                str(row.get("dataset_id")), str(row.get("sequence_id")),
                str(row.get("policy")), int(row.get("budget_regions", 1)),
                int(row.get("frame"))
            )].append(float(value))

    break_even_rows = []
    delta_scales = (0.0, 0.5, 1.0, 2.0, 4.0)

    for candidate in policy_summary:
        name = str(candidate["policy"])

        if name in ("FullRUN", "ClairvoyantOracle"):
            continue

        dsid, seq = str(candidate["dataset_id"]), str(candidate["sequence_id"])
        full = policy_lookup.get((dsid, seq, "FullRUN", int(candidate["budget_regions"])))

        if full is None:
            full = next(
                (row for row in policy_summary if row['dataset_id'] == dsid and row['sequence_id'] == seq and (row['policy'] == 'FullRUN')),
                None,
            )

        disagreement = disagreement_by_dataset.get(dsid)

        if full is None or not isinstance(disagreement, (float, int, str)):
            continue

        disagreement_rmse = float(disagreement)

        if disagreement_rmse <= 0:
            continue

        size = resolution_by_dataset.get(dsid, [])

        if len(size) != 2:
            continue

        frame_pixels = int(size[0]) * int(size[1])
        actions = action_groups.get((dsid, seq, name, int(candidate["budget_regions"])), [])
        selected_counts = [len(str(row.get("selected_region_ids", "")).split(";"))
                           for row in actions if row.get("selected_region_ids")]
        mean_selected = float(np.mean(selected_counts)) if selected_counts else float(candidate["budget_regions"])
        core_pixels_per_region = (
            max(1, int(config['regions']['crop_width']) - 2 * int(config['regions']['halo_each_side']))
            * max(1, int(config['regions']['crop_height']) - 2 * int(config['regions']['halo_each_side']))
        )
        input_pixels_per_region = int(config["regions"]["crop_width"]) * int(config["regions"]["crop_height"])
        full_ms = full.get("mean_end_to_end_step_ms")
        measured_ms = candidate.get("mean_end_to_end_step_ms")

        if full_ms is None or float(full_ms) <= 0 or measured_ms is None:
            continue

        model_costs = {
            "ideal_pixel_proportional_model": float(full_ms) * mean_selected * core_pixels_per_region / frame_pixels,
            "context_aware_area_model": float(full_ms) * mean_selected * input_pixels_per_region / frame_pixels,
            "measured_end_to_end_wall": float(measured_ms),
        }
        error = candidate.get("mean_process_quality_rmse")
        full_error = full.get("mean_process_quality_rmse")

        if error is None or full_error is None:
            continue

        quality_excess = float(error) - float(full_error)
        candidate_frames = sorted(
            {
                key[4]
                for key in temporal_quality_groups
                if key[:4] == (dsid, seq, name, int(candidate['budget_regions']))
            }
        )
        full_frames = sorted({key[4] for key in temporal_quality_groups if key[:3] == (dsid, seq, 'FullRUN')})
        common_frames = sorted(set(candidate_frames) & set(full_frames))
        full_budget = next((key[3] for key in temporal_quality_groups if key[:3] == (dsid, seq, 'FullRUN')), 1)
        frame_excesses = [(
            frame_id,
            float(np.mean(temporal_quality_groups[dsid, seq, name, int(candidate['budget_regions']), frame_id])) -
            float(np.mean(temporal_quality_groups[dsid, seq, 'FullRUN', full_budget, frame_id]))
        )
            for frame_id in common_frames]
        worst_frame, max_temporal_excess = (max(frame_excesses, key=lambda item: item[1])
                                            if frame_excesses else (None, None))

        for scale in delta_scales:
            delta = disagreement_rmse * scale
            mean_quality_pass = quality_excess <= delta
            temporal_quality_pass = (max_temporal_excess is not None and max_temporal_excess <= delta)
            quality_pass = bool(mean_quality_pass and temporal_quality_pass)

            for cost_level, cost_ms in model_costs.items():
                break_even_rows.append({
                    "dataset_id": dsid, "scene_id": candidate["scene_id"], "sequence_id": seq,
                    "policy": name, "budget_regions": candidate["budget_regions"],
                    "delta_scale_reference_batch_disagreement": scale,
                    "delta_rmse": delta,
                    "reference_batch_disagreement_rmse_mean": disagreement_rmse,
                    "quality_rmse": float(error), "fullrun_quality_rmse": float(full_error),
                    "quality_excess_over_fullrun_rmse": quality_excess,
                    "mean_quality_pass": mean_quality_pass,
                    "max_temporal_quality_excess_over_fullrun_rmse": max_temporal_excess,
                    "worst_temporal_frame": worst_frame,
                    "common_temporal_frames": len(common_frames),
                    "temporal_quality_pass": temporal_quality_pass,
                    "quality_pass": quality_pass,
                    "cost_level": cost_level, "estimated_or_measured_step_ms": cost_ms,
                    "fullrun_end_to_end_wall_ms": float(full_ms),
                    "faster_than_fullrun": float(cost_ms) < float(full_ms),
                    "quality_and_speed_pass": bool(quality_pass and float(cost_ms) < float(full_ms)),
                    "cost_status": "measured wall-clock; exploratory under WDDM" if cost_level == "measured_end_to_end_wall"
                    else "geometric model normalized to FullRUN wall time; not measured GPU time",
                    "process_replicates": candidate["process_replicates"],
                    "quality_process_sd": candidate["sd_process_quality_rmse"],
                    "cost_process_sd_ms": candidate["sd_process_end_to_end_step_ms"],
                })

    _write_csv(tables / "quality_constrained_break_even.csv", break_even_rows)
    config_rows = []

    def flatten(prefix: str, value):
        if isinstance(value, dict):
            for key, child in value.items():
                flatten(f"{prefix}.{key}" if prefix else str(key), child)
        else:
            config_rows.append(
                {
                    "parameter": prefix,
                    "value": json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else value,
                }
            )

    flatten("", config)
    _write_csv(tables / "experiment_configuration.csv", config_rows)
    hardware_rows = [{"key": key, "value": json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value}
                     for key, value in metadata.get("environment", {}).items()]
    _write_csv(tables / "hardware_software.csv", hardware_rows)

    # Compare the first action only: every policy starts from the same initialized cache.
    # Later frames have policy-specific cache states and do not form a common-state oracle gap.
    first_step: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    first_frame_by_dataset_budget: dict[tuple[str, str, str, int], int] = {}

    for rec in policy_records:
        qrows = rec.get("per_frame_quality", [])

        if not qrows:
            continue

        budget = int(rec["budget_regions"])
        frame = min(int(row["frame"]) for row in qrows)
        dsid, scene_id, sequence_id = rec["dataset_id"], rec["scene_id"], rec["sequence_id"]
        scope = (str(dsid), str(scene_id), str(sequence_id), budget)
        first_frame_by_dataset_budget[scope] = min(first_frame_by_dataset_budget.get(scope, frame), frame)
        match = next(row for row in qrows if int(row["frame"]) == frame)
        value = match.get(quality_key, match.get("proxy_rmse"))

        if value is not None:
            first_step[(str(dsid), str(sequence_id), str(rec["policy"]), budget)].append(float(value))

    initial_gap_rows = []

    for (dsid, scene_id, sequence_id, budget), first_frame in first_frame_by_dataset_budget.items():
        oracle_values = first_step.get((dsid, sequence_id, "ClairvoyantOracle", budget), [])

        if not oracle_values:
            continue

        oracle_mean = float(np.mean(oracle_values))

        for name in ("Random", "Age", "Motion", "AgeMotion", "FeaturePredictor"):
            values = first_step.get((dsid, sequence_id, name, budget), [])

            if values:
                initial_gap_rows.append({
                    "dataset_id": dsid, "scene_id": scene_id,
                    "sequence_id": sequence_id,
                    "comparison": f"{name}-to-ClairvoyantOracle", "budget_regions": budget,
                    "common_initial_cache_frame": first_frame,
                    "quality_rmse_difference": float(np.mean(values)) - oracle_mean,
                    "process_replicates_method": len(values),
                    "process_replicates_oracle": len(oracle_values),
                    "quality_target": quality_target,
                })

    _write_csv(tables / "oracle_to_baseline_initial_state_gap.csv", initial_gap_rows)
    # Preserve the earlier filename as an explicitly initialization-only legacy table.
    _write_csv(tables / "oracle_to_baseline_proxy_gap.csv", initial_gap_rows)

    oracle_state_metrics: list[dict] = []
    oracle_state_regions: list[dict] = []

    for rec in oracle_records:
        for field, target in (("metrics_csv", oracle_state_metrics), ("regions_csv", oracle_state_regions)):
            path = Path(rec.get(field, ""))

            if path.is_file():
                with path.open("r", encoding="utf-8", newline="") as stream:
                    target.extend(list(csv.DictReader(stream)))

    gap_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in oracle_state_metrics:
        if row.get("policy") == "ClairvoyantOracle":
            continue

        key = (
            row.get("dataset_id"), row.get("scene_id"), row.get("sequence_id"),
            row.get("state_schedule"), row.get("frame"), row.get("change_phase"),
            row.get("budget_regions"), row.get("policy")
        )
        gap_groups[key].append(row)

    oracle_gap_rows = []

    for key, rows in sorted(gap_groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        gap_values = np.asarray([float(row["gap_rmse_vs_oracle"]) for row in rows], dtype=float)
        oracle_gap_rows.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "state_schedule": key[3], "frame": int(key[4]), "change_phase": key[5],
            "budget_regions": int(key[6]), "policy": key[7],
            "cache_mean_age": float(np.mean([float(row["cache_mean_age"]) for row in rows])),
            "cache_p95_age": float(np.mean([float(row["cache_p95_age"]) for row in rows])),
            "cache_max_age": int(max(float(row["cache_max_age"]) for row in rows)),
            "frame_input_change_mean": float(np.mean([float(row["frame_input_change_mean"]) for row in rows])),
            "candidate_core_coverage_fraction": float(np.mean([float(row["candidate_core_coverage_fraction"]) for row in rows])),
            "mean_gap_rmse_vs_oracle": float(np.mean(gap_values)),
            "sd_random_draws": float(np.std(gap_values, ddof=1)) if len(gap_values) > 1 else None,
            "mean_candidate_gap_rmse_vs_oracle": float(np.mean([float(row["candidate_gap_rmse_vs_oracle"]) for row in rows])),
            "sd_candidate_random_draws": (float(np.std([float(row["candidate_gap_rmse_vs_oracle"]) for row in rows], ddof=1))
                                          if len(rows) > 1 else None),
            "random_draws": len(rows), "state_shared_across_methods": True,
            "quality_target": "independent_pathtracer_monte_carlo_mean",
        })

    _write_csv(tables / "oracle_state_metrics.csv", oracle_state_metrics)
    _write_csv(tables / "oracle_state_regions.csv", oracle_state_regions)
    _write_csv(tables / "oracle_gap_by_cache_state.csv", oracle_gap_rows)
    _write_csv(tables / "oracle_to_baseline_gap.csv", oracle_gap_rows)

    predictor_groups: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    predictor_state_metadata = {}

    for row in oracle_state_metrics:
        key = (
            str(row.get("dataset_id", "")), str(row.get("scene_id", "")), str(row.get("sequence_id", "")),
            str(row.get("state_schedule", "")), int(row["frame"]), str(row.get("change_phase", "")),
            int(row["budget_regions"]),
        )
        predictor_groups[key][str(row.get("policy"))].append(float(row["quality_rmse"]))
        predictor_state_metadata[key] = row

    predictor_gap_rows = []

    for key, methods in sorted(predictor_groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        if "FeaturePredictor" not in methods or "ClairvoyantOracle" not in methods:
            continue

        state = predictor_state_metadata[key]
        values = {name: float(np.mean(items)) for name, items in methods.items()}
        predictor_gap_rows.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "state_schedule": key[3], "frame": key[4], "change_phase": key[5],
            "budget_regions": key[6], "cache_mean_age": float(state["cache_mean_age"]),
            "feature_predictor_rmse": values["FeaturePredictor"],
            "oracle_rmse": values["ClairvoyantOracle"],
            "oracle_to_predictor_gap_rmse": values["FeaturePredictor"] - values["ClairvoyantOracle"],
            "predictor_to_agemotion_difference_rmse": (
                values["FeaturePredictor"] - values["AgeMotion"] if "AgeMotion" in values else None),
            "predictor_to_age_difference_rmse": values["FeaturePredictor"] - values["Age"] if "Age" in values else None,
            "predictor_to_motion_difference_rmse": values["FeaturePredictor"] - values["Motion"] if "Motion" in values else None,
            "state_shared_across_methods": True,
        })

    predictor_gap_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in predictor_gap_rows:
        predictor_gap_groups[row['dataset_id'], row['scene_id'], row['sequence_id'], row['state_schedule'], row['change_phase'], row['budget_regions']].append(
            row,
        )

    predictor_gap_summary = []

    for key, rows in sorted(predictor_gap_groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        oracle_gaps = [row["oracle_to_predictor_gap_rmse"] for row in rows]
        heuristic_gaps = [row["predictor_to_agemotion_difference_rmse"] for row in rows
                          if row["predictor_to_agemotion_difference_rmse"] is not None]
        predictor_gap_summary.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "state_schedule": key[3], "change_phase": key[4], "budget_regions": key[5],
            "paired_cache_states": len(rows),
            "mean_oracle_to_predictor_gap_rmse": float(np.mean(oracle_gaps)),
            "sd_oracle_to_predictor_gap_across_states": float(np.std(oracle_gaps, ddof=1)) if len(oracle_gaps) > 1 else None,
            "mean_predictor_minus_agemotion_rmse": float(np.mean(heuristic_gaps)) if heuristic_gaps else None,
            "sd_predictor_minus_agemotion_across_states": float(np.std(heuristic_gaps, ddof=1)) if len(heuristic_gaps) > 1 else None,
        })

    _write_csv(tables / "predictor_gap_by_cache_state.csv", predictor_gap_rows)
    _write_csv(tables / "predictor_gap_summary.csv", predictor_gap_summary)

    diagnostic_phase_data = _diagnostic_phase_data(exp_dir, manifest_datasets, policy_records)
    oracle_diagnostics = _oracle_diagnostic_tables(
        exp_dir, config, manifest_datasets, oracle_state_metrics, oracle_state_regions,
        {str(key): float(value) for key, value in disagreement_by_dataset.items()
         if value not in (None, "")}, diagnostic_phase_data["fullrun_by_frame"], predictor_model)
    gate_diagnostics = _break_even_diagnostic_tables(
        exp_dir, config, manifest_datasets, break_even_rows, frame_quality, action_rows,
        {str(key): float(value) for key, value in disagreement_by_dataset.items()
         if value not in (None, "")})
    frontier_rows = _unthresholded_frontier_table(
        exp_dir,
        gate_diagnostics["quality_cost_gate_frame_rows"],
        frame_quality,
        action_rows,
    )
    loso_diagnostics = _loso_diagnostic_tables(
        exp_dir, diagnostics_config, manifest_datasets,
        oracle_diagnostics["oracle_region_observations"],
        oracle_diagnostics["oracle_diagnostic_states"],
        oracle_diagnostics["oracle_state_layouts"], diagnostic_phase_data["fullrun_by_frame"])
    camera_cut_diagnostics = _camera_cut_diagnostic_tables(
        exp_dir,
        diagnostic_phase_data["cut_records"],
        policy_records,
        phase_status,
    )
    candidate_coverage = _candidate_coverage_tables(exp_dir, phase_status)
    confirmatory_candidate_coverage = {}

    if phase_status.get("candidate_coverage_confirmatory"):
        confirmatory_candidate_coverage = _candidate_coverage_tables(
            exp_dir,
            phase_status,
            phase_name='candidate_coverage_confirmatory',
            output_root=exp_dir / 'confirmatory_coverage',
            expected_sequence_count=6,
        )

    stats_rows = []

    for row in profile_summary:
        stats_rows.append({
            "metric": f"profile_ms:{row['case_id']}", "n_independent_processes": row["process_replicates"],
            "mean": float(np.mean([r["process_median_ms"] for r in profile_by_case[row["case_id"]]])),
            "sd": row["sd_process_median_ms"]
        })

    for row in policy_summary:
        stats_rows.append({
            "metric": f"quality_rmse:{row['policy']}:k{row['budget_regions']}",
            "n_independent_processes": row["process_replicates"],
            "mean": row["mean_process_quality_rmse"], "sd": row["sd_process_quality_rmse"]
        })

    _write_csv(tables / "statistical_summary.csv", stats_rows)

    return {
        "profiles": profiles, "profile_summary": profile_summary, "cost_rows": cost_rows,
        "policy_records": policy_records, "policy_rows": policy_rows, "policy_summary": policy_summary,
        "frame_quality": frame_quality, "action_rows": action_rows, "age_rows": age_rows,
        "dataset_rows": dataset_rows, "gap_rows": oracle_gap_rows,
        "dataset_provenance_rows": dataset_provenance_rows,
        "dataset_artifact_rows": dataset_artifact_rows,
        "break_even_rows": break_even_rows,
        "initial_gap_rows": initial_gap_rows, "oracle_records": oracle_records,
        "oracle_state_metrics": oracle_state_metrics, "oracle_state_regions": oracle_state_regions,
        "oracle_diagnostics": oracle_diagnostics,
        "gate_diagnostics": gate_diagnostics, "frontier_rows": frontier_rows,
        "loso_diagnostics": loso_diagnostics,
        "camera_cut_diagnostics": camera_cut_diagnostics,
        "candidate_coverage": candidate_coverage,
        "confirmatory_candidate_coverage": confirmatory_candidate_coverage,
        "diagnostic_phase_data": diagnostic_phase_data,
        "predictor_model": predictor_model, "predictor_error": predictor_error,
        "predictor_gap_rows": predictor_gap_rows, "predictor_gap_summary": predictor_gap_summary,
        "phase_status": phase_status,
        "halo_records": halo_records, "halo_rows": halo_rows,
        "invalid_attempts": invalid_attempts, "independent_reference": independent_reference,
        "quality_key": quality_key, "quality_target": quality_target
    }
