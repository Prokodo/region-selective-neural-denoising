from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.io import atomic_write_json, sha256_file
from .reporting_common import read_json
from .reporting_decision_diagnostics import _as_bool


def _temporal_observations(frame_quality: list[dict]) -> list[dict]:
    """Surface the largest observed error jump without treating frames as replicates."""
    grouped: dict[tuple[str, str, str, str, int, int], list[float]] = defaultdict(list)

    for row in frame_quality:
        value = row.get("quality_rmse")

        if value is None:
            value = row.get("proxy_rmse")

        if isinstance(value, (float, int, str)):
            grouped[(
                str(row.get("dataset_id", "")), str(row.get("scene_id", "")),
                str(row.get("sequence_id", "")), str(row.get("policy")),
                int(row.get("budget_regions", 1)), int(row["frame"])
            )].append(float(value))

    scopes = sorted({(dsid, scene_id, sequence_id) for dsid, scene_id, sequence_id, _, _, _ in grouped})
    results = []

    for dsid, scene_id, sequence_id in scopes:
        reuse = {frame: float(np.mean(values))
                 for (dataset_id, row_scene, row_sequence, policy, budget, frame), values in grouped.items()
                 if (dataset_id, row_scene, row_sequence) == (dsid, scene_id, sequence_id)
                 and policy == "AlwaysReuse" and budget == 1}
        full = {frame: float(np.mean(values))
                for (dataset_id, row_scene, row_sequence, policy, budget, frame), values in grouped.items()
                if (dataset_id, row_scene, row_sequence) == (dsid, scene_id, sequence_id)
                and policy == "FullRUN" and budget == 1}
        frames = sorted(reuse)
        jumps = [(reuse[after] - reuse[before], before, after)
                 for before, after in zip(frames, frames[1:])]

        if not jumps:
            continue

        jump, before, after = max(jumps, key=lambda item: item[0])
        results.append({
            "kind": "largest_always_reuse_temporal_error_increase",
            "dataset_id": dsid, "scene_id": scene_id, "sequence_id": sequence_id,
            "frame_before": before, "frame_after": after,
            "always_reuse_rmse_before": reuse[before],
            "always_reuse_rmse_after": reuse[after],
            "always_reuse_rmse_increase": jump,
            "full_run_rmse_after": full.get(after),
        })

    return sorted(results, key=lambda row: row["always_reuse_rmse_increase"], reverse=True)


def _research_decision_summary(data: dict, phase_status: dict) -> dict:
    oracle_rows = data.get("oracle_diagnostics", {}).get("oracle_gain_diagnostic_rows", [])
    unique_oracle, seen = [], set()

    for row in oracle_rows:
        key = (row.get("dataset_id"), row.get("state_sha256"), int(row.get("budget_regions", 0)))

        if key not in seen:
            seen.add(key)
            unique_oracle.append(row)

    gains_rmse = [float(row["oracle_gain_RMSE"]) for row in unique_oracle]
    gains_mse = [float(row["oracle_gain_MSE"]) for row in unique_oracle]
    coverage = [float(row["candidate_core_coverage_fraction"]) for row in unique_oracle]
    mass_fraction = [float(row["candidate_reuse_error_mass_fraction"])
                     for row in unique_oracle if row.get("candidate_reuse_error_mass_fraction") is not None]
    residual = [float(row["oracle_MSE_reconstruction_abs_error"]) for row in oracle_rows]
    arcade_cut_k4 = [row for row in oracle_rows if row.get("scene_id") == "Arcade"
                     and "cut" in str(row.get("sequence_id", "")).lower()
                     and int(row.get("frame", -1)) == 33 and int(row.get("budget_regions", 0)) == 4]
    arcade_cut_age_motion = [row for row in arcade_cut_k4 if row.get("policy") == "AgeMotion"]
    arcade_cut_gain = [float(row["oracle_gain_RMSE"]) for row in arcade_cut_age_motion]
    arcade_cut_error_mass = [float(row["candidate_reuse_error_mass_fraction"])
                             for row in arcade_cut_age_motion
                             if row.get("candidate_reuse_error_mass_fraction") is not None]
    arcade_cut_policy_gaps = {}

    for name in ("Random", "Age", "Motion", "AgeMotion", "FeaturePredictor"):
        values = [float(row["oracle_gap_RMSE"]) for row in arcade_cut_k4 if row.get("policy") == name]

        if values:
            arcade_cut_policy_gaps[name] = float(np.mean(values))

    cornell_cut = [row for row in oracle_rows if row.get("scene_id") == "CornellBox"
                   and "cut" in str(row.get("sequence_id", "")).lower()
                   and int(row.get("frame", -1)) == 33 and int(row.get("budget_regions", 0)) == 4
                   and row.get("policy") == "AgeMotion"]
    cornell_cut_gain = [float(row["oracle_gain_RMSE"]) for row in cornell_cut]
    overlaps = data.get("oracle_diagnostics", {}).get("oracle_selection_overlap_rows", [])
    overlap_by_policy = {}

    for name in ("Random", "Age", "Motion", "AgeMotion", "FeaturePredictor"):
        vals = [float(row["mean_selection_overlap_fraction"]) for row in overlaps if row["policy"] == name]

        if vals:
            overlap_by_policy[name] = float(np.mean(vals))

    gate_rows = data.get("gate_diagnostics", {}).get("quality_cost_gate_trajectory_rows", [])
    measured = [row for row in gate_rows if row.get("cost_level") == "measured_end_to_end_wall"]
    max_delta = max(
        (float(row.get('delta_scale_reference_batch_disagreement', 0.0)) for row in measured),
        default=0.0,
    )
    widest = [row for row in measured if float(row.get("delta_scale_reference_batch_disagreement", 0.0)) == max_delta]
    gate_counts = {category: sum(row.get("gate_category") == category for row in widest)
                   for category in ("quality_and_time", "quality_only", "time_only", "neither")}
    frame_gate_rows = data.get("gate_diagnostics", {}).get("quality_cost_gate_frame_rows", [])
    frame_measured = [row for row in frame_gate_rows
                      if row.get("cost_level") == "measured_end_to_end_wall"
                      and float(row.get("delta_scale", 0.0)) == max_delta]
    frame_gate_counts = {category: sum(row.get("gate_category") == category for row in frame_measured)
                         for category in ("quality_and_time", "quality_only", "time_only", "neither")}
    frame_phase_gate_counts: dict[str, dict[str, int]] = {}

    for row in frame_measured:
        phase = str(row.get("time_phase", "unknown"))
        category = str(row.get("gate_category", "unknown"))
        frame_phase_gate_counts.setdefault(phase, {})[category] = (
            frame_phase_gate_counts.setdefault(phase, {}).get(category, 0) + 1)

    trajectory_mean_excess = [float(row["quality_excess_over_fullrun_rmse"]) for row in widest
                              if row.get("quality_excess_over_fullrun_rmse") not in (None, "")]
    trajectory_max_temporal_excess = [float(row["max_temporal_quality_excess_over_fullrun_rmse"])
                                      for row in widest
                                      if row.get("max_temporal_quality_excess_over_fullrun_rmse") not in (None, "")]
    trajectory_worst_frames: dict[str, int] = {}

    for row in widest:
        frame = str(row.get("worst_temporal_frame", "unknown"))
        trajectory_worst_frames[frame] = trajectory_worst_frames.get(frame, 0) + 1

    cut = data.get("camera_cut_diagnostics", {})
    cut_rows = cut.get("camera_cut_rows", [])
    cut_event_rows = [row for row in cut_rows if row.get("event_phase") == "cut_frame"]
    cut_quality_deltas = [float(row["quality_delta_vs_baseline"]) for row in cut_event_rows
                          if row.get("quality_delta_vs_baseline") not in (None, "")]
    cut_invalidation_count = sum(_as_bool(row.get("cache_invalidated_by_fullrun")) for row in cut_event_rows)
    cut_overrides = sum(_as_bool(row.get("region_quota_overridden")) for row in cut_event_rows)
    loso = data.get("loso_diagnostics", {})
    scene_rows = loso.get("loso_scene_rows", [])
    predictor_vs = {}

    for comparator in ("AgeMotion", "Motion", "Random"):
        comparisons = []

        for row in scene_rows:
            if row["policy"] != "FeaturePredictor":
                continue

            other = next((candidate for candidate in scene_rows
                          if candidate["fold_test_scene"] == row["fold_test_scene"]
                          and int(candidate["budget_regions"]) == int(row["budget_regions"])
                          and candidate["policy"] == comparator), None)

            if other:
                comparisons.append(
                    float(row['mean_trajectory_E_POLICY_RMSE']) - float(other['mean_trajectory_E_POLICY_RMSE']),
                )

        if comparisons:
            predictor_vs[comparator] = {
                "n_scene_budget_comparisons": len(comparisons),
                "predictor_better_count": sum(value < 0 for value in comparisons),
                "mean_paired_RMSE_difference": float(np.mean(comparisons))
            }

    phases_of_interest = (
        "shared_state_oracle", "diagnostic_fullrun", "oracle_diagnostic_audit",
        "leave_one_scene_out", "camera_cut_invalidation",
        "feature_predictor_test_oracle", "publication_readiness"
    )

    def stat(values, fn):
        return fn(values) if values else float("nan")

    continuous_false_positives = sum((_as_bool(row.get('camera_cut_detected')) for row in cut_rows if row.get('event_phase') == 'continuous_motion_no_cut'))
    metrics = {
        "unique_oracle_state_budget_points": len(unique_oracle),
        "oracle_gain_rmse_mean": stat(gains_rmse, np.mean),
        "oracle_gain_rmse_max": stat(gains_rmse, max),
        "oracle_gain_mse_mean": stat(gains_mse, np.mean),
        "arcade_camera_cut_frame33_k4_oracle_gain_rmse_mean": stat(arcade_cut_gain, np.mean),
        "arcade_camera_cut_frame33_k4_candidate_reuse_error_mass_fraction_mean": stat(arcade_cut_error_mass, np.mean),
        "arcade_camera_cut_frame33_k4_policy_oracle_gaps_rmse": arcade_cut_policy_gaps,
        "cornell_box_camera_cut_frame33_k4_oracle_gain_rmse_mean": stat(cornell_cut_gain, np.mean),
        "max_oracle_mse_reconstruction_abs_error": stat(residual, max),
        "candidate_core_coverage_fraction_mean": stat(coverage, np.mean),
        "candidate_reuse_error_mass_fraction_mean": stat(mass_fraction, np.mean),
        "break_even_gate_counts_widest_delta_measured": gate_counts,
        "break_even_frame_gate_counts_widest_delta_measured": frame_gate_counts,
        "break_even_frame_phase_gate_counts_widest_delta_measured": frame_phase_gate_counts,
        "break_even_trajectory_mean_rmse_excess_range_widest_delta": [
            stat(trajectory_mean_excess, min), stat(trajectory_mean_excess, max)
        ],
        "break_even_max_temporal_rmse_excess_widest_delta": stat(trajectory_max_temporal_excess, max),
        "break_even_worst_temporal_frames_widest_delta": trajectory_worst_frames,
        "camera_cut_invalidation_at_cut_frame_count": cut_invalidation_count,
        "camera_cut_quota_override_at_cut_frame_count": cut_overrides,
        "continuous_motion_false_cut_detections": continuous_false_positives,
        "camera_cut_mean_quality_difference_vs_baseline": stat(cut_quality_deltas, np.mean),
        "loso_predictor_comparisons": predictor_vs,
        "phase_status": {name: phase_status.get(name, {}).get("status", "NOT_RUN")
                         for name in phases_of_interest}
    }
    return metrics


def _coverage_research_decision_summary(coverage: dict) -> dict:
    if not coverage or not coverage.get("record_count"):
        phase = (coverage or {}).get("status", "NOT_RUN")
        return {"status": "BLOCKED", "source_phase_status": phase}

    trajectory = [row for row in coverage.get("trajectory_summary", [])
                  if row.get("event_phase") == "ALL_PHASES"]
    state_support_rows = {}

    for row in coverage.get("state_summary_rows", []):
        key = (
            row.get("dataset_id"), row.get("state_schedule"), row.get("frame"),
            row.get("coverage_set")
        )
        state_support_rows[key] = row

    coverage_stats = {}

    for coverage_set in ("original", "target_50", "full_grid"):
        rows = [row for row in trajectory
                if row.get("coverage_set") == coverage_set
                and row.get("policy") == "ClairvoyantOracle"
                and int(row.get("budget_regions", 0)) == 4]
        by_sequence: dict[tuple, list[dict]] = defaultdict(list)

        for row in rows:
            by_sequence[(str(row.get("scene_id")), str(row.get("sequence_id")))].append(row)

        scene_gain: dict[str, list[float]] = defaultdict(list)

        for (scene, _sequence), repeated_schedules in by_sequence.items():
            vals = [float(row["mean_oracle_gain_fixed_k_MSE"]) for row in repeated_schedules
                    if row.get("mean_oracle_gain_fixed_k_MSE") is not None]

            if vals:
                scene_gain[scene].append(float(np.mean(vals)))

        per_sequence_coverage: dict[tuple[str, str], list[float]] = defaultdict(list)
        per_sequence_error_mass: dict[tuple[str, str], list[float]] = defaultdict(list)

        for row in state_support_rows.values():
            if row.get("coverage_set") != coverage_set:
                continue

            sequence_key = (str(row.get("scene_id")), str(row.get("sequence_id")))
            core_fraction = row.get("candidate_core_coverage_fraction")
            error_fraction = row.get("candidate_error_mass_fraction")

            if core_fraction not in (None, ""):
                per_sequence_coverage[sequence_key].append(float(core_fraction))

            if error_fraction not in (None, ""):
                per_sequence_error_mass[sequence_key].append(float(error_fraction))

        scene_coverage: dict[str, list[float]] = defaultdict(list)
        scene_mass: dict[str, list[float]] = defaultdict(list)

        for (scene, _sequence), values in per_sequence_coverage.items():
            scene_coverage[scene].append(float(np.mean(values)))

        for (scene, _sequence), values in per_sequence_error_mass.items():
            scene_mass[scene].append(float(np.mean(values)))

        scene_gain_means = {scene: float(np.mean(values)) for scene, values in scene_gain.items()}
        coverage_stats[coverage_set] = {
            "oracle_gain_MSE_scene_equal_mean_k4": float(np.mean(list(scene_gain_means.values()))) if scene_gain_means else None,
            "oracle_gain_by_scene_MSE": scene_gain_means,
            "core_coverage_scene_equal_mean": float(np.mean([np.mean(values) for values in scene_coverage.values()])) if scene_coverage else None,
            "error_mass_captured_scene_equal_mean": float(np.mean([np.mean(values) for values in scene_mass.values()])) if scene_mass else None,
        }

    orig = coverage_stats["original"]["oracle_gain_MSE_scene_equal_mean_k4"]
    full = coverage_stats["full_grid"]["oracle_gain_MSE_scene_equal_mean_k4"]
    delta_gain = full - orig if full is not None and orig is not None else None
    ratio = full / orig if full is not None and orig is not None and abs(orig) > 1e-15 else None
    original_by_scene = coverage_stats["original"]["oracle_gain_by_scene_MSE"]
    full_by_scene = coverage_stats["full_grid"]["oracle_gain_by_scene_MSE"]
    common_scenes = set(original_by_scene) & set(full_by_scene)
    direction_count = sum(full_by_scene[scene] > original_by_scene[scene] for scene in common_scenes)

    strict_oracle = [row for row in coverage.get("gate_rows", [])
                     if row.get("coverage_set") == "full_grid"
                     and int(row.get("budget_regions", 0)) == 8
                     and row.get("policy") == "ClairvoyantOracle"
                     and float(row.get("delta_scale_reference_batch_disagreement", 0.0)) == 0.0]
    oracle_state_pass = {}

    for row in strict_oracle:
        key = (row.get("dataset_id"), row.get("state_schedule"), row.get("frame"), row.get("state_sha256"))
        oracle_state_pass[key] = str(row.get("oracle_quality_pass", "")).lower() == "true"

    strict_heuristics = [row for row in coverage.get("gate_rows", [])
                         if row.get("coverage_set") == "full_grid"
                         and int(row.get("budget_regions", 0)) == 8
                         and row.get("policy") in {"Random", "Age", "Motion", "AgeMotion", "FeaturePredictor"}
                         and row.get("cost_level") == "ideal_pixel_proportional_model"
                         and float(row.get("delta_scale_reference_batch_disagreement", 0.0)) == 0.0]
    heuristic_counts = {}

    for policy in ("Random", "Age", "Motion", "AgeMotion", "FeaturePredictor"):
        rows = [row for row in strict_heuristics if row.get("policy") == policy]
        heuristic_counts[policy] = {
            "quality_pass_rows": sum(str(row.get("policy_quality_pass", "")).lower() == "true" for row in rows),
            "observed_rows": len(rows),
        }

    oracle_categories_by_cost = {}

    for cost_level in ("ideal_pixel_proportional_model", "context_aware_input_area_model"):
        categories = defaultdict(int)

        for row in strict_oracle:
            if row.get("cost_level") == cost_level:
                categories[str(row.get("oracle_gate_category_model"))] += 1

        oracle_categories_by_cost[cost_level] = dict(categories)

    oracle_categories = oracle_categories_by_cost["ideal_pixel_proportional_model"]
    scene_count = len({row.get("scene_id") for row in coverage.get("scene_summary", [])})
    nested_ok = bool(coverage.get("geometry_nested_audit_rows")) and all(
        row.get("status") == "VALIDATED_NESTED_ACTIONS"
        for row in coverage.get("geometry_nested_audit_rows", [])
    )
    status = ("VALIDATED_REFERENCE" if coverage.get("cache_hash_valid")
                                       and coverage.get("sequence_count") == coverage.get("expected_sequence_count", 6)
                                       and nested_ok else "INCONCLUSIVE_GEOMETRY_NOT_NESTED")
    oracle_fraction = sum(oracle_state_pass.values()) / len(oracle_state_pass) if oracle_state_pass else None
    summary = {
        "status": status, "valid_sequences": coverage.get("sequence_count"), "scenes": scene_count,
        "common_cache_states": len(coverage.get("cache_state_rows", [])),
        "coverage_metrics_k4_scene_equal": coverage_stats, "full_grid_minus_original_oracle_gain_MSE": delta_gain,
        "full_grid_to_original_oracle_gain_ratio": ratio,
        "full_grid_gain_exceeds_original_scene_count": direction_count,
        "matched_scene_count": len(common_scenes),
        "full_grid_k8_zero_delta_oracle_quality_pass_fraction": oracle_fraction,
        "full_grid_k8_zero_delta_oracle_gate_counts_geometric": oracle_categories_by_cost,
        "full_grid_k8_zero_delta_heuristic_quality_counts": heuristic_counts,
        "cost_status": "GEOMETRIC_MODELS_ONLY_NOT_VALIDATED_GPU_TIMING",
    }
    return summary


def _make_report(
    exp_dir: Path,
    config: dict,
    metadata: dict,
    dataset_validation: dict,
    phase_status: dict,
    data: dict,
) -> dict:
    reports = exp_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    independent_reference = bool(dataset_validation.get("independent_reference_available"))
    reference_status = "VALIDATED" if independent_reference and dataset_validation.get("status") == "VALID" else "PROXY_ONLY"
    status_axes = {
        "experiment": metadata.get("overall_status", "INCOMPLETE"),
        "reference": reference_status,
        "publication_readiness": phase_status.get("publication_readiness", {}).get("status", "UNKNOWN"),
        "policy_comparison": "VALIDATED" if metadata.get("overall_status") == "VALIDATED" else "INCONCLUSIVE",
    }
    warnings = []

    diagnostic_summary = _research_decision_summary(data, phase_status)
    coverage_summary = _coverage_research_decision_summary(data.get("candidate_coverage", {}))
    temporal_observations = _temporal_observations(data.get("frame_quality", []))
    oracle_records = data.get("oracle_records", [])
    oracle_metrics = data.get("oracle_state_metrics", [])
    halo_rows = data.get("halo_rows", [])
    halo96_rows = [row for row in halo_rows if int(row["halo_each_side"]) == 96]
    break_even_rows = data.get("break_even_rows", [])
    break_even_scales = sorted({float(row["delta_scale_reference_batch_disagreement"]) for row in break_even_rows})
    widest_scale = max(break_even_scales, default=None)
    widest_measured = [
        row for row in break_even_rows
        if widest_scale is not None
           and row["cost_level"] == "measured_end_to_end_wall"
           and float(row["delta_scale_reference_batch_disagreement"]) == widest_scale
    ]
    widest_points = {
        (row["dataset_id"], row["sequence_id"], row["policy"], int(row["budget_regions"]))
        for row in widest_measured
    }
    predictor_model = data.get("predictor_model") or {}
    confirmatory_coverage = data.get("confirmatory_candidate_coverage", {})
    summary_json = {
        "schema": "research_results_summary_v1",
        "experiment_id": metadata["experiment_id"],
        "overall_status": metadata.get("overall_status"),
        "status_axes": status_axes,
        "dataset": data.get("dataset_rows", []),
        "independent_reference_provenance": data.get("dataset_provenance_rows", []),
        "dataset_artifact_sha256_checks": {
            "valid": sum(bool(row.get("hash_valid")) for row in data.get("dataset_artifact_rows", [])),
            "total": len(data.get("dataset_artifact_rows", [])),
        },
        "gpu_profile": data.get("profile_summary", []),
        "policies": data.get("policy_summary", []),
        "gpu_profile_extension_batches": (
            read_json(exp_dir / "checkpoints" / "gpu_profile_extensions.json").get("batches", [])
            if (exp_dir / "checkpoints" / "gpu_profile_extensions.json").is_file() else []
        ),
        "temporal_observations": temporal_observations,
        "shared_state_oracle": {
            "phase_status": phase_status.get("shared_state_oracle", {}).get("status", "NOT_RUN"),
            "measured_scenes": sorted({row.get("scene_id") for row in oracle_metrics}),
            "measured_scene_trajectory_pairs": sorted({
                f"{row.get('scene_id')} / {row.get('sequence_id')}" for row in oracle_metrics
            }),
            "common_state_counts_by_sequence": [
                {
                    "dataset_id": row.get("dataset_id"),
                    "scene_id": row.get("scene_id"),
                    "sequence_id": row.get("sequence_id"),
                    "common_state_count": row.get("common_state_count"),
                }
                for row in oracle_records
            ],
            "policies": sorted({row.get("policy") for row in oracle_metrics}),
            "budgets": oracle_records[0].get("budgets", []) if oracle_records else [],
            "candidate_core_coverage_fraction": (
                oracle_records[0].get("candidate_core_coverage_fraction") if oracle_records else None
            ),
            "gap_rows": len(data.get("gap_rows", [])),
        },
        "feature_predictor": {
            "phase_status": phase_status.get("feature_predictor", {}).get("status", "NOT_RUN"),
            "model_fingerprint": predictor_model.get("fingerprint"),
            "training_scenes": predictor_model.get("training_scenes", []),
            "test_scenes": predictor_model.get("test_scenes", []),
            "training_label_rows": predictor_model.get("training_label_rows"),
            "gap_rows": len(data.get("predictor_gap_rows", [])),
            "gap_summary": data.get("predictor_gap_summary", []),
            "checkpoint_validation_error": data.get("predictor_error"),
        },
        "halo_validation": {
            "phase_status": phase_status.get("halo_validation", {}).get("status", "NOT_RUN"),
            "quality_comparison_status": (
                "VALIDATED_REFERENCE"
                if data.get("halo_records") and all(row.get("independent_reference_available") for row in data["halo_records"])
                else "PROXY_ONLY"
            ),
            "completed_regions": sorted({
                f"{row.get('scene_id')} / {row.get('sequence_id')} / {row.get('region_label')}"
                for row in halo_rows
            }),
            "halo_values_each_side": sorted({int(row["halo_each_side"]) for row in halo_rows}),
            "measurements": len(halo_rows),
            "halo96_exact_full_oidn_comparisons": sum(
                float(row.get("regional_vs_full_rmse") or 0.0) == 0.0 for row in halo96_rows
            ),
            "halo96_total_comparisons": len(halo96_rows),
            "quality_reference": "independent_pathtracer_monte_carlo_mean",
        },
        "quality_constrained_break_even": {
            "rows": len(break_even_rows),
            "delta_scales": break_even_scales,
            "widest_delta_scale": widest_scale,
            "widest_scale_policy_budget_points": len(widest_points),
            "widest_scale_quality_and_speed_pass_count": sum(
                bool(row["quality_and_speed_pass"]) for row in widest_measured
            ),
            "widest_scale_faster_measured_wall_count": sum(bool(row["faster_than_fullrun"]) for row in widest_measured),
            "table": "tables/quality_constrained_break_even.csv",
            "status": "EXPLORATORY" if break_even_rows else "INCONCLUSIVE",
        },
        "diagnostic_decision": diagnostic_summary,
        "candidate_coverage": coverage_summary,
        "confirmatory_candidate_coverage": {
            "phase_status": phase_status.get("candidate_coverage_confirmatory", {}).get("status", "NOT_RUN"),
            "status": confirmatory_coverage.get("status", "NOT_RUN"),
            "sequence_count": confirmatory_coverage.get("sequence_count", 0),
            "expected_sequence_count": confirmatory_coverage.get("expected_sequence_count", 6),
            "cache_hash_valid": confirmatory_coverage.get("cache_hash_valid", False),
            "geometry_nested_audit": confirmatory_coverage.get("geometry_nested_audit_rows", []),
            "table_root": "confirmatory_coverage/tables",
        },
        "confirmatory_dataset_extension": phase_status.get(
            "confirmatory_dataset_extension", {"status": "NOT_RUN"}
        ),
        "confirmatory_gpu_profiling": phase_status.get("confirmatory_gpu_profiling", {"status": "NOT_RUN"}),
        "oracle_gain_diagnostic_rows": len(data.get("oracle_diagnostics", {}).get("oracle_gain_diagnostic_rows", [])),
        "quality_cost_gate_frame_rows": len(data.get("gate_diagnostics", {}).get("quality_cost_gate_frame_rows", [])),
        "camera_cut_diagnostic_rows": len(data.get("camera_cut_diagnostics", {}).get("camera_cut_rows", [])),
        "loso_scene_summary_rows": len(data.get("loso_diagnostics", {}).get("loso_scene_rows", [])),
        "loso_models": data.get("loso_diagnostics", {}).get("loso_model_artifacts", []),
        "diagnostic_phase_integrity": {
            "diagnostic_fullrun_hash_invalid_records": data.get("diagnostic_phase_data", {}).get("fullrun_invalid", 0),
            "camera_cut_hash_invalid_records": data.get("diagnostic_phase_data", {}).get("cut_invalid", 0),
            "camera_cut_phase_status": phase_status.get("camera_cut_invalidation", {}).get("status", "NOT_RUN"),
            "diagnostic_fullrun_phase_status": phase_status.get("diagnostic_fullrun", {}).get("status", "NOT_RUN"),
        },
        "independent_reference_available": independent_reference,
        "figures_generated": [],
        "pdf_build": {"status": "NOT_GENERATED"},
        "warnings": warnings,
        "omitted_outputs": [],
        "invalid_attempts_excluded": data.get("invalid_attempts", 0),
    }
    summary_path = reports / "results_summary.json"

    atomic_write_json(summary_path, summary_json)

    output_paths = [summary_path]

    for folder in (exp_dir / "tables", reports / "tables"):
        if folder.is_dir():
            output_paths.extend(
                path for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in {".csv", ".tex", ".json"}
            )

    for folder in (exp_dir / "figures", reports / "figures"):
        if folder.is_dir():
            output_paths.extend(
                path for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in {".pdf", ".svg", ".png", ".json"}
            )

    for folder in (reports / "quality_limit_validation", reports / "denoiser_error_decomposition"):
        if folder.is_dir():
            output_paths.extend(
                path for path in folder.rglob("*")
                if path.is_file() and path.suffix.lower() in {".csv", ".json", ".pdf", ".svg", ".png"}
            )

    for checkpoint in (
            exp_dir / "checkpoints" / "confirmatory_coverage_design.json",
            exp_dir / "checkpoints" / "confirmatory_dataset_extension.json",
    ):
        if checkpoint.is_file():
            output_paths.append(checkpoint)

    for artifact in data.get("loso_diagnostics", {}).get("loso_model_artifacts", []):
        for field in ("model_path", "training_labels_path"):
            path = exp_dir / artifact[field]

            if path.is_file():
                output_paths.append(path)

    confirmatory_root = exp_dir / "confirmatory_coverage"

    if confirmatory_root.is_dir():
        output_paths.extend(
            path for path in confirmatory_root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".csv", ".tex", ".pdf", ".svg", ".png", ".json"}
        )

    report_generated_utc = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema": "research_experiment_manifest_v1",
        "experiment_id": metadata["experiment_id"],
        "status_axes": status_axes,
        "profile": config.get("profile"),
        "config_sha256": metadata.get("config_sha256"),
        "diagnostics_config_sha256": metadata.get("diagnostics_config_sha256"),
        "report_generated_utc": report_generated_utc,
        "report_generator_sha256": sha256_file(Path(__file__).resolve()),
        "dataset_manifest_sha256": dataset_validation.get("input_manifest_sha256"),
        "inputs": {
            item["path"]: item["sha256"]
            for frame in dataset_validation.get("frames", [])
            for item in frame.get("files", {}).values()
        },
        "source_hashes": metadata.get("source_hashes", {}),
        "git_commit": metadata.get("git_commit"),
        "shared_state_oracle_sources": [
            {"oracle_config_sha256": row.get("oracle_config_sha256"), "worker_sha256": row.get("worker_sha256")}
            for row in oracle_records
        ],
        "loso_models": data.get("loso_diagnostics", {}).get("loso_model_artifacts", []),
        "environment": metadata.get("environment"),
        "gpu_profile_extensions": (
            read_json(exp_dir / "checkpoints" / "gpu_profile_extensions.json")
            if (exp_dir / "checkpoints" / "gpu_profile_extensions.json").is_file() else None
        ),
        "phases": phase_status,
        "tables": [
            str(path.relative_to(exp_dir))
            for path in sorted((exp_dir / "tables").glob("*"), key=lambda path: str(path).casefold())
            if path.is_file() and path.suffix.lower() in {".csv", ".tex"}
        ] if (exp_dir / "tables").is_dir() else [],
        "figures": [],
        "outputs": [
            str(path.relative_to(exp_dir))
            for path in sorted(set(output_paths), key=lambda path: str(path).casefold())
            if path.is_file()
        ],
        "warnings": warnings,
        "omitted_outputs": [],
    }
    manifest["output_sha256"] = {
        str(path.relative_to(exp_dir)): sha256_file(path)
        for path in sorted(set(output_paths), key=lambda path: str(path).casefold())
        if path.is_file()
    }
    manifest_path = reports / "experiment_manifest.json"

    atomic_write_json(manifest_path, manifest)
    return {
        "report": str(summary_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "summary": str(summary_path.resolve()),
        "figures": [],
        "warnings": warnings,
        "omitted_outputs": [],
    }
