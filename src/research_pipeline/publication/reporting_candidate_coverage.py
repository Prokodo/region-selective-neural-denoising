from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from ..core.io import sha256_file
from .reporting_common import (
    _collect_phase_records,
    _csv_float,
    _read_csv_rows,
    _write_csv,
    _write_csv_plain,
)


def _candidate_coverage_tables(exp_dir: Path, phase_status: dict,
                               phase_name: str = "candidate_coverage_sweep",
                               output_root: Path | None = None,
                               expected_sequence_count: int = 6) -> dict:
    """Collect only integrity-valid candidate-coverage outputs and derive clustered summaries."""
    phase_records, invalid = _collect_phase_records(exp_dir, phase_name)
    source_names = {
        "geometry": "candidate_coverage_geometry.csv",
        "metrics": "candidate_coverage_state_metrics.csv",
        "regions": "candidate_coverage_region_metrics.csv",
        "states": "candidate_coverage_state_summary.csv",
        "cache_states": "candidate_coverage_cache_states.csv",
        "gates": "candidate_coverage_break_even.csv",
        "heatmaps": "candidate_coverage_heatmap_manifest.csv",
    }
    sources = {key: [] for key in source_names}
    valid_records, invalid_records, visual_sample_rows = [], [], []

    for record in phase_records:
        saved = {Path(path).name: Path(path) for path in record.get("saved_outputs", [])}
        hashes = record.get("artifact_sha256", {})

        if any(not path.is_file() or hashes.get(str(path.resolve())) != sha256_file(path)
               for name, path in saved.items() if name in source_names.values()
                                                  or path.suffix.lower() == ".npz"):
            invalid_records.append(record.get("sequence_id"))
            continue

        if not all(name in saved for name in source_names.values()):
            invalid_records.append(record.get("sequence_id"))
            continue

        valid_records.append(record)

        for key, name in source_names.items():
            for row in _read_csv_rows(saved[name]):
                row.setdefault("source_experiment_id", exp_dir.name)
                row.setdefault("source_sequence_id", record.get("sequence_id"))
                sources[key].append(row)

        visual = record.get("visual_sample") or {}
        visual_path = Path(str(visual.get("path", ""))) if visual.get("path") else None

        if (visual_path and visual_path.is_file()
            and visual.get("sha256") == sha256_file(visual_path)):
            visual_sample_rows.append({
                **visual,
                "source_phase": phase_name,
                "visual_status": "VALIDATED_REFERENCE_SAMPLE",
                "image_sha256": visual.get("sha256"),
                "display_transform": "not applied to source NPZ; figure uses shared Reinhard then gamma 1/2.2",
            })

    output_root = output_root or exp_dir
    tables = output_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    raw_outputs = {
        "geometry": "candidate_coverage_geometry.csv",
        "metrics": "candidate_coverage_state_metrics.csv",
        "regions": "candidate_coverage_region_metrics.csv",
        "states": "candidate_coverage_state_summary.csv",
        "cache_states": "candidate_coverage_cache_states.csv",
        "gates": "candidate_coverage_break_even.csv",
        "heatmaps": "candidate_coverage_heatmap_manifest.csv",
    }

    for key, filename in raw_outputs.items():
        _write_csv_plain(tables / filename, sources[key])

    _write_csv_plain(tables / "candidate_coverage_visual_samples.csv", visual_sample_rows)

    numeric_fields = (
        "candidate_core_coverage_fraction", "E_REUSE_MSE", "E_REUSE_RMSE",
        "E_FULLRUN_MSE", "E_FULLRUN_RMSE", "E_POLICY_MSE", "E_POLICY_RMSE",
        "policy_gain_MSE", "policy_gain_RMSE", "E_ORACLE_FIXED_K_MSE",
        "E_ORACLE_FIXED_K_RMSE", "oracle_gain_fixed_k_MSE", "oracle_gain_fixed_k_RMSE",
        "E_ORACLE_AT_MOST_K_MSE", "E_ORACLE_AT_MOST_K_RMSE",
        "oracle_all_candidates_at_most_MSE", "oracle_all_candidates_at_most_RMSE",
        "policy_oracle_gap_MSE", "policy_oracle_gap_RMSE",
        "captured_oracle_gain_fraction_MSE", "selected_core_pixel_fraction",
        "selected_input_pixel_fraction",
    )
    group_fields = (
        "dataset_id", "scene_id", "sequence_id", "state_schedule",
        "coverage_set", "budget_regions", "policy", "event_phase"
    )

    def summarize_rows(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
        grouped: dict[tuple, list[dict]] = defaultdict(list)

        for row in rows:
            grouped[tuple(str(row.get(key, "")) for key in keys)].append(row)

        output = []

        for key, group in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
            row = dict(zip(keys, key))
            row["input_policy_state_rows"] = len(group)
            row["unique_common_cache_states"] = len({str(item.get("state_sha256")) for item in group})

            for field in numeric_fields:
                values = [value for item in group if (value := _csv_float(item, field)) is not None]
                row[f"mean_{field}"] = float(np.mean(values)) if values else None

            output.append(row)

        return output

    trajectory_summary = summarize_rows(sources["metrics"], group_fields)
    phase_fields = tuple(field for field in group_fields if field != "event_phase")
    all_phase_rows = summarize_rows(sources["metrics"], phase_fields)

    for row in all_phase_rows:
        row["event_phase"] = "ALL_PHASES"

    trajectory_summary.extend(all_phase_rows)
    _write_csv(tables / "candidate_coverage_trajectory_summary.csv", trajectory_summary)

    scene_fields = ("scene_id", "state_schedule", "coverage_set", "budget_regions", "policy", "event_phase")
    scene_grouped: dict[tuple, list[dict]] = defaultdict(list)

    for row in trajectory_summary:
        scene_grouped[tuple(str(row.get(field, "")) for field in scene_fields)].append(row)

    scene_summary = []

    for key, rows in sorted(scene_grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        scene_row = dict(zip(scene_fields, key))
        scene_row["trajectory_count"] = len({row.get("sequence_id") for row in rows})
        scene_row["dataset_ids"] = ";".join(sorted({str(row.get("dataset_id")) for row in rows}))

        for field in numeric_fields:
            values = [float(row[f"mean_{field}"]) for row in rows
                      if row.get(f"mean_{field}") is not None]
            scene_row[f"mean_{field}"] = float(np.mean(values)) if values else None

        scene_summary.append(scene_row)

    _write_csv(tables / "candidate_coverage_scene_summary.csv", scene_summary)

    # Split the ideal support bound, actual OIDN residual inside supported pixels,
    # and finite-budget loss. These are distinct quantities and remain MSE.
    decomposition = []

    for row in sources["states"]:
        try:
            k = int(row.get("budget_regions", 0))
            fixed = json.loads(row.get("oracle_fixed_k_MSE_by_budget", "{}"))[str(k)]
            atmost = json.loads(row.get("oracle_at_most_k_MSE_by_budget", "{}"))[str(k)]
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue

        coverage_floor = float(row["hypothetical_perfect_fix_MSE"])
        actual_unlimited = float(row["actual_all_candidates_at_most_MSE"])
        decomposition.append({
            **{key: row.get(key) for key in (
                "dataset_id", "scene_id", "sequence_id", "state_schedule",
                "state_sha256", "frame", "event_phase", "coverage_set",
                "candidate_core_coverage_fraction", "budget_regions"
            )},
            "coverage_limited_unreachable_MSE": coverage_floor,
            "OIDN_residual_inside_candidate_support_MSE": max(0.0, actual_unlimited - coverage_floor),
            "actual_candidate_oracle_at_most_k_MSE": float(atmost),
            "actual_candidate_oracle_fixed_k_MSE": float(fixed),
            "budget_limited_loss_vs_all_candidate_at_most_MSE": max(0.0, float(atmost) - actual_unlimited),
            "forced_negative_update_penalty_MSE": max(0.0, float(fixed) - float(atmost)),
        })

    _write_csv_plain(tables / "candidate_coverage_limiter_decomposition.csv", decomposition)

    state_by_key = {}

    for row in sources["states"]:
        key = (
            str(row.get("dataset_id")), str(row.get("state_schedule")),
            str(row.get("state_sha256")), str(row.get("frame")),
            str(row.get("coverage_set")), str(row.get("budget_regions"))
        )
        state_by_key[key] = row

    feasibility_rows = []

    for gate in sources["gates"]:
        key = (
            str(gate.get("dataset_id")), str(gate.get("state_schedule")),
            str(gate.get("state_sha256")), str(gate.get("frame")),
            str(gate.get("coverage_set")), str(gate.get("budget_regions"))
        )
        state_row = state_by_key.get(key)

        if state_row is None:
            continue

        try:
            fullrun_rmse = float(gate["E_FULLRUN_RMSE"])
            delta_rmse = float(gate.get("delta_rmse") or 0.0)
            allowed_mse = (fullrun_rmse + delta_rmse) ** 2
            perfect_rmse = math.sqrt(max(0.0, float(state_row["hypothetical_perfect_fix_MSE"])))
            all_candidate_rmse = math.sqrt(max(0.0, float(state_row["actual_all_candidates_at_most_MSE"])))
            oracle_atmost_values = json.loads(state_row.get("oracle_at_most_k_MSE_by_budget", "{}"))
            oracle_atmost_mse = float(oracle_atmost_values[str(int(gate["budget_regions"]))])
            oracle_atmost_rmse = math.sqrt(max(0.0, oracle_atmost_mse))
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue

        policy_pass = str(gate.get("policy_quality_pass", "")).lower() == "true"
        model_cost = str(gate.get("cost_level", "")) in {
            "ideal_pixel_proportional_model", "context_aware_input_area_model"
        }
        time_pass = str(gate.get("time_pass_model", "")).lower() == "true"

        if perfect_rmse > fullrun_rmse + delta_rmse:
            category = "coverage_limited"
        elif all_candidate_rmse > fullrun_rmse + delta_rmse:
            category = "regional_oidn_output_limited"
        elif oracle_atmost_rmse > fullrun_rmse + delta_rmse:
            category = "budget_limited"
        elif not policy_pass:
            category = "decision_limited"
        elif not model_cost:
            category = "execution_unmeasured"
        elif not time_pass:
            category = "execution_limited_by_geometric_model_only"
        else:
            category = "quality_and_geometric_model_cost_pass_unverified"

        feasibility_rows.append({
            **{field: gate.get(field) for field in (
                "dataset_id", "scene_id", "sequence_id", "state_schedule", "state_sha256",
                "frame", "event_phase", "coverage_set", "candidate_core_coverage_fraction",
                "budget_regions", "policy", "replicate", "cost_level",
                "delta_scale_reference_batch_disagreement", "delta_rmse"
            )},
            "E_FULLRUN_RMSE": fullrun_rmse,
            "hypothetical_perfect_support_RMSE": perfect_rmse,
            "actual_all_candidate_OIDN_at_most_RMSE": all_candidate_rmse,
            "actual_OIDN_at_most_k_oracle_RMSE": oracle_atmost_rmse,
            "allowed_RMSE": fullrun_rmse + delta_rmse,
            "policy_quality_pass": policy_pass,
            "geometric_time_pass": time_pass if model_cost else None,
            "feasibility_class": category,
            "status": "EXPLORATORY_GEOMETRIC_COST_AND_TOLERANCE_SWEEP",
        })

    _write_csv_plain(tables / "candidate_coverage_feasibility_map.csv", feasibility_rows)

    reference_delta_scales = sorted(
        {float(row.get('delta_scale_reference_batch_disagreement') or 0.0) for row in sources['gates']},
    )
    state_feasibility_rows = []

    for state_row in sources["states"]:
        try:
            fullrun_mse = float(state_row["same_frame_fullrun_MSE"])
            disagreement_rmse = float(state_row["reference_batch_disagreement_RMSE"])
            support_floor_rmse = math.sqrt(max(0.0, float(state_row["hypothetical_perfect_fix_MSE"])))
            all_candidates_rmse = math.sqrt(max(0.0, float(state_row["actual_all_candidates_at_most_MSE"])))
            budget_values = json.loads(state_row.get("oracle_at_most_k_MSE_by_budget", "{}"))
            budget = int(state_row["budget_regions"])
            oracle_rmse = math.sqrt(max(0.0, float(budget_values[str(budget)])))
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue

        fullrun_rmse = math.sqrt(max(0.0, fullrun_mse))

        for scale in reference_delta_scales:
            tolerance_rmse = scale * disagreement_rmse
            allowed_rmse = fullrun_rmse + tolerance_rmse

            if support_floor_rmse > allowed_rmse:
                limitation = "coverage_limited"
            elif all_candidates_rmse > allowed_rmse:
                limitation = "regional_oidn_output_limited"
            elif oracle_rmse > allowed_rmse:
                limitation = "budget_limited"
            else:
                limitation = "oracle_quality_feasible"

            state_feasibility_rows.append({
                **{field: state_row.get(field) for field in (
                    "dataset_id", "scene_id", "sequence_id", "state_schedule", "state_sha256",
                    "frame", "event_phase", "coverage_set", "candidate_core_coverage_fraction",
                    "budget_regions"
                )},
                "reference_batch_disagreement_RMSE": disagreement_rmse,
                "delta_scale_reference_batch_disagreement": scale,
                "allowed_RMSE": allowed_rmse,
                "E_FULLRUN_RMSE": fullrun_rmse,
                "hypothetical_perfect_support_RMSE": support_floor_rmse,
                "actual_all_candidate_OIDN_at_most_RMSE": all_candidates_rmse,
                "actual_OIDN_at_most_k_oracle_RMSE": oracle_rmse,
                "oracle_quality_limiter": limitation,
                "status": "EXPLORATORY_TOLERANCE_SWEEP_ON_VALIDATED_REFERENCE",
            })

    _write_csv_plain(tables / "candidate_coverage_state_feasibility.csv", state_feasibility_rows)
    spatial_feasibility_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in state_feasibility_rows:
        spatial_feasibility_groups[
            tuple(
                str(row.get(key, ""))
                for key in (
                    "scene_id",
                    "coverage_set",
                    "budget_regions",
                    "delta_scale_reference_batch_disagreement",
                )
            )
        ].append(row)

    spatial_feasibility_rows = []

    for key, rows in sorted(spatial_feasibility_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        successes = sum(row.get("oracle_quality_limiter") == "oracle_quality_feasible" for row in rows)
        spatial_feasibility_rows.append({
            "scene_id": key[0], "coverage_set": key[1], "budget_regions": int(key[2]),
            "delta_scale_reference_batch_disagreement": float(key[3]),
            "mean_candidate_core_coverage_fraction": float(np.mean([float(row.get("candidate_core_coverage_fraction") or 0.0) for row in rows])),
            "state_observations": len(rows), "oracle_quality_feasible_observations": successes,
            "oracle_quality_feasible_fraction": successes / len(rows) if rows else None,
            "status": "EXPLORATORY_TOLERANCE_SWEEP_ON_VALIDATED_REFERENCE",
        })

    _write_csv_plain(
        tables / 'candidate_coverage_spatial_quality_feasibility_source.csv',
        spatial_feasibility_rows,
    )

    # Every Pareto point is a geometric cost fraction, never a measured regional latency.
    pareto = []

    for row in trajectory_summary:
        if row.get("event_phase") != "ALL_PHASES":
            continue

        for level, field in (
                ("ideal_pixel_proportional_model", "mean_selected_core_pixel_fraction"),
                ("context_aware_input_area_model", "mean_selected_input_pixel_fraction")
        ):
            cost = row.get(field)
            quality = row.get("mean_E_POLICY_RMSE")

            if isinstance(cost, (int, float, str)) and isinstance(quality, (int, float, str)):
                pareto.append({
                    **{
                        key: row.get(key)
                        for key in (
                            "dataset_id",
                            "scene_id",
                            "sequence_id",
                            "state_schedule",
                            "coverage_set",
                            "budget_regions",
                            "policy",
                        )
                    },
                    "cost_level": level,
                    "cost_fraction_of_full_frame": float(cost),
                    "independent_reference_RMSE": float(quality),
                    "cost_status": "geometric model only; no GPU latency inferred",
                })
        # Add the matched FullRUN endpoint once for each common evaluation group.
        pareto.append({
            **{key: row.get(key) for key in (
                "dataset_id", "scene_id", "sequence_id", "state_schedule",
                "coverage_set", "budget_regions"
            )},
            "policy": "FullRUN", "cost_level": "ideal_pixel_proportional_model",
            "cost_fraction_of_full_frame": 1.0,
            "independent_reference_RMSE": row.get("mean_E_FULLRUN_RMSE"),
            "cost_status": "normalized full-frame endpoint; not a measured regional GPU cost",
        })

    _write_csv(tables / "candidate_coverage_pareto.csv", pareto)

    gate_groups: dict[tuple, list[dict]] = defaultdict(list)
    gate_keys = (
        "scene_id", "sequence_id", "state_schedule", "coverage_set", "budget_regions",
        "policy", "cost_level", "delta_scale_reference_batch_disagreement", "event_phase"
    )

    for row in sources["gates"]:
        gate_groups[tuple(str(row.get(key, "")) for key in gate_keys)].append(row)

    gate_summary = []

    for key, rows in sorted(gate_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        group = dict(zip(gate_keys, key))
        group["state_observations"] = len({str(row.get("state_sha256")) for row in rows})

        for category in ("quality_and_time", "quality_only", "time_only", "neither"):
            count = sum(row.get("policy_gate_category_model") == category for row in rows)
            group[f"policy_gate_{category}_rows"] = count
            group[f"policy_gate_{category}_fraction"] = count / len(rows) if rows else None

        group["oracle_quality_pass_rows"] = sum((str(row.get('oracle_quality_pass', '')).lower() == 'true' for row in rows))
        group["oracle_at_most_k_quality_pass_rows"] = sum(str(row.get("oracle_at_most_k_quality_pass", "")).lower() == "true" for row in rows)
        group["gate_status"] = "EXPLORATORY_TOLERANCE_AND_GEOMETRIC_COST_MODEL"
        gate_summary.append(group)

    _write_csv(tables / "candidate_coverage_gate_summary.csv", gate_summary)

    coverage_levels = {}

    for row in sources["geometry"]:
        coverage_levels.setdefault(
            (row.get('dataset_id'), row.get('scene_id'), row.get('sequence_id'), row.get('coverage_set')),
            set(),
        )
        coverage_levels[(
            row.get("dataset_id"), row.get("scene_id"),
            row.get("sequence_id"), row.get("coverage_set")
        )].add(
            float(row.get("actual_unique_core_coverage_fraction") or 0.0))

    geometry_summary = [{
        "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
        "coverage_set": key[3], "candidate_core_coverage_fraction": next(iter(values)) if values else None,
        "coverage_value_count": len(values),
        "status": "VALIDATED_REFERENCE" if valid_records else "BLOCKED",
        "geometry_source": "candidate_coverage_geometry.csv",
    } for key, values in sorted(coverage_levels.items())]
    _write_csv(tables / "candidate_coverage_geometry_summary.csv", geometry_summary)

    action_sets: dict[tuple[str, str], set[tuple]] = defaultdict(set)
    core_sets: dict[tuple[str, str], set[tuple[int, int, int, int]]] = defaultdict(set)

    for row in sources["geometry"]:
        dataset_id, coverage_set = str(row.get("dataset_id")), str(row.get("coverage_set"))
        core: tuple[int, int, int, int] = (
            int(row["core_x"]),
            int(row["core_y"]),
            int(row["core_width"]),
            int(row["core_height"]),
        )
        input_rect = tuple(int(row[field]) for field in ("input_x", "input_y", "input_width", "input_height"))
        action_sets[(dataset_id, coverage_set)].add((int(row["region_id"]), core, input_rect))
        core_sets[(dataset_id, coverage_set)].add(core)

    nested_audit = []

    for dataset_id in sorted({key[0] for key in action_sets}):
        original = action_sets.get((dataset_id, "original"), set())
        target = action_sets.get((dataset_id, "target_50"), set())
        full = action_sets.get((dataset_id, "full_grid"), set())
        original_core = core_sets.get((dataset_id, "original"), set())
        target_core = core_sets.get((dataset_id, "target_50"), set())
        full_core = core_sets.get((dataset_id, "full_grid"), set())
        nested_audit.append({
            "dataset_id": dataset_id,
            "scene_id": next(
                (str(row.get('scene_id')) for row in sources['geometry'] if str(row.get('dataset_id')) == dataset_id),
                None,
            ),
            "original_region_count": len(original), "target_50_region_count": len(target),
            "full_grid_region_count": len(full),
            "original_core_support_subset_target_50": original_core.issubset(target_core),
            "target_50_core_support_subset_full_grid": target_core.issubset(full_core),
            "original_actions_subset_target_50": bool(original) and original.issubset(target),
            "target_50_actions_subset_full_grid": bool(target) and target.issubset(full),
            "status": ("VALIDATED_NESTED_ACTIONS" if original and target and full
                                                     and original.issubset(target) and target.issubset(full)
                       else "INCONCLUSIVE_NON_NESTED_OR_MISSING_ACTIONS"),
            "action_identity": "region_id plus exact core and input rectangles",
        })

    _write_csv(tables / "candidate_coverage_geometry_nested_audit.csv", nested_audit)

    figure_sources = []

    for name, filename in (
            ("candidate_coverage_vs_oracle_gain", "candidate_coverage_oracle_gain_source.csv"),
            ("candidate_coverage_vs_error_mass_captured", "candidate_coverage_error_mass_source.csv"),
            ("oracle_gain_vs_refresh_budget", "candidate_coverage_budget_source.csv"),
            ("refresh_budget_vs_attainable_quality", "candidate_coverage_refresh_budget_quality_source.csv"),
            ("spatial_coverage_vs_quality_feasibility", "candidate_coverage_spatial_quality_feasibility_source.csv"),
            ("coverage_limited_vs_budget_limited", "candidate_coverage_limiter_decomposition.csv"),
            ("quality_constrained_feasibility_map", "candidate_coverage_feasibility_map.csv"),
            ("quality_feasibility_limiter_by_state", "candidate_coverage_state_feasibility.csv"),
            ("spatial_coverage_quality_feasibility", "candidate_coverage_spatial_quality_feasibility_source.csv"),
            ("visual_policy_comparison", "candidate_coverage_visual_samples.csv"),
            ("quality_cost_pareto_frontiers", "candidate_coverage_pareto.csv"),
            ("scene_wise_results", "candidate_coverage_scene_summary.csv"),
            ("coverage_error_heatmaps", "candidate_coverage_heatmap_manifest.csv"),
    ):
        figure_sources.append({
            "figure": name, "source_csv": f"tables/{filename}",
            "status": "VALIDATED_REFERENCE" if valid_records else "BLOCKED",
            "cache_integrity": "exact SHA-256 match with original shared-state checkpoint" if valid_records else "unavailable",
        })

    _write_csv(tables / "candidate_coverage_figure_sources.csv", figure_sources)
    result = {
        "phase_records": valid_records, "invalid_records": invalid + len(invalid_records),
        "record_count": len(valid_records),
        "status": (phase_status.get(phase_name, {}).get("status", "NOT_RUN")
                   if nested_audit and all((row.get('status') == 'VALIDATED_NESTED_ACTIONS' for row in nested_audit))
                   else "INCONCLUSIVE_GEOMETRY_NOT_NESTED"),
        "geometry_rows": sources["geometry"], "state_metric_rows": sources["metrics"],
        "region_metric_rows": sources["regions"], "state_summary_rows": sources["states"],
        "cache_state_rows": sources["cache_states"],
        "gate_rows": sources["gates"], "heatmap_rows": sources["heatmaps"],
        "trajectory_summary": trajectory_summary, "scene_summary": scene_summary,
        "decomposition_rows": decomposition, "feasibility_rows": feasibility_rows,
        "state_feasibility_rows": state_feasibility_rows,
        "spatial_feasibility_rows": spatial_feasibility_rows,
        "pareto_rows": pareto, "gate_summary": gate_summary,
        "geometry_summary": geometry_summary, "geometry_nested_audit_rows": nested_audit,
        "figure_sources": figure_sources,
        "visual_sample_rows": visual_sample_rows,
        "raw_table_paths": [str((tables / filename).resolve()) for filename in raw_outputs.values()],
        "summary_table_paths": [str((tables / filename).resolve()) for filename in (
            "candidate_coverage_trajectory_summary.csv", "candidate_coverage_scene_summary.csv",
            "candidate_coverage_limiter_decomposition.csv", "candidate_coverage_geometry_nested_audit.csv",
            "candidate_coverage_feasibility_map.csv", "candidate_coverage_state_feasibility.csv",
            "candidate_coverage_visual_samples.csv", "candidate_coverage_pareto.csv",
            "candidate_coverage_gate_summary.csv", "candidate_coverage_geometry_summary.csv",
            "candidate_coverage_spatial_quality_feasibility_source.csv",
            "candidate_coverage_figure_sources.csv"
        )],
        "sequence_count": len({record.get("sequence_id") for record in valid_records}),
        "expected_sequence_count": expected_sequence_count,
        "cache_hash_valid": (
            bool(valid_records)
            and bool(sources["cache_states"])
            and all(
                str(row.get("cache_match", "")).lower() == "true"
                for row in sources["cache_states"]
            )
        ),
    }
    return result
