from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data.geometry import spatial_candidate_regions
from .reporting_common import _write_csv
from ..scheduling.region_selection import RidgeFeaturePredictor


def _diagnostic_regions(config: dict, entry: dict):
    width, height = map(int, entry["resolution"])
    regions_cfg = config["regions"]
    alignment = int(config["oidn"]["expected_tile_alignment"])
    crop_w, crop_h = int(regions_cfg["crop_width"]), int(regions_cfg["crop_height"])
    halo = int(regions_cfg["halo_each_side"])
    core_w, core_h = crop_w - 2 * halo, crop_h - 2 * halo
    max_x = max(0, (width - crop_w) // alignment * alignment)
    max_y = max(0, (height - crop_h) // alignment * alignment)
    columns = min(int(regions_cfg["grid_columns"]), max_x // core_w + 1)
    rows = min(int(regions_cfg["grid_rows"]), max_y // core_h + 1)
    return spatial_candidate_regions(width, height, crop_w, crop_h, halo, alignment, columns, rows)


def _rank01(values: list[float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)

    if values.size <= 1 or float(np.ptp(values)) == 0:
        return np.zeros_like(values)

    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order.astype(float) / (values.size - 1)


def _oracle_diagnostic_tables(exp_dir: Path, config: dict, manifest_datasets: dict,
                              metric_rows: list[dict], region_rows: list[dict],
                              disagreement_by_dataset: dict[str, float],
                              fullrun_by_frame: dict[tuple[str, str, int], dict],
                              predictor_payload: dict | None) -> dict:
    """Recompute common-state MSE gains, selection overlap and stable gain fractions."""
    tables = exp_dir / "tables"
    layouts = {}
    used_dataset_ids = {str(row.get("dataset_id")) for row in region_rows}

    for dataset_id, entry in manifest_datasets.items():
        if str(dataset_id) in used_dataset_ids and entry.get("independent_reference_available"):
            layouts[str(dataset_id)] = {r.region_id: r for r in _diagnostic_regions(config, entry)}

    def state_key(row: dict) -> tuple:
        return (
            str(row.get("dataset_id")), str(row.get("scene_id")), str(row.get("sequence_id")),
            str(row.get("state_schedule")), str(row.get("state_sha256")), int(row.get("frame")),
            str(row.get("change_phase"))
        )

    # Some pilot oracle units were first run without a predictor and then repeated
    # for the predictor extension. Collapse only identical state/region labels.
    region_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in region_rows:
        region_groups[(state_key(row), int(row["region_id"]))].append(row)

    regions_by_state: dict[tuple, list[dict]] = defaultdict(list)
    duplicate_region_rows = 0

    for (key, region_id), rows in region_groups.items():
        duplicate_region_rows += max(0, len(rows) - 1)
        chosen = dict(rows[0])

        for field in (
                "reuse_mse", "run_mse", "gain_mse", "cache_age",
                "motion_magnitude_mean", "input_change_mean"
        ):
            values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]

            if values:
                chosen[field] = float(np.mean(values))

        chosen["region_id"] = region_id
        regions_by_state[key].append(chosen)

    for rows in regions_by_state.values():
        rows.sort(key=lambda row: int(row["region_id"]))

    outcome_keyed = {}
    duplicate_metric_rows = 0

    for row in metric_rows:
        key = state_key(row) + (
            int(row["budget_regions"]), str(row["policy"]),
            int(row.get("replicate", 1)), str(row.get("selected_region_ids", ""))
        )

        if key in outcome_keyed:
            duplicate_metric_rows += 1
            continue

        outcome_keyed[key] = row

    outcomes_by_state_budget: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for key, row in outcome_keyed.items():
        state_budget = state_key(row) + (int(row["budget_regions"]),)
        outcomes_by_state_budget[state_budget][str(row["policy"])].append(row)

    predictor = None
    predictor_test_scenes: set[str] = set()

    if predictor_payload and predictor_payload.get("model"):
        predictor = RidgeFeaturePredictor.from_dict(predictor_payload["model"])
        predictor_test_scenes = set(map(str, predictor_payload.get("test_scenes", [])))

    gain_rows, overlap_rows, region_detail_rows = [], [], []
    all_policy_names = ("AlwaysReuse", "Random", "Age", "Motion", "AgeMotion", "FeaturePredictor", "ClairvoyantOracle")

    for state_budget, methods in sorted(
        outcomes_by_state_budget.items(),
        key=lambda item: tuple(map(str, item[0])),
    ):
        key, budget = state_budget[:-1], int(state_budget[-1])

        if key not in regions_by_state or "ClairvoyantOracle" not in methods:
            continue

        dataset_id, scene_id, sequence_id, schedule, state_sha, frame, phase = key

        if dataset_id not in layouts:
            continue

        geometry = layouts[dataset_id]
        region_info = regions_by_state[key]

        if any(int(row["region_id"]) not in geometry for row in region_info):
            continue

        frame_pixels = int(np.prod(manifest_datasets[dataset_id]["resolution"]))
        reference_scale = disagreement_by_dataset.get(dataset_id)
        oracle_outcomes = methods["ClairvoyantOracle"]
        oracle_row = oracle_outcomes[0]
        reuse_rmse = float(oracle_row["reuse_rmse"])
        base_mse = reuse_rmse ** 2
        oracle_ids = [int(value) for value in str(oracle_row["selected_region_ids"]).split(";") if value]
        gain_by_id = {int(row["region_id"]): float(row["gain_mse"]) for row in region_info}
        run_mse_by_id = {int(row["region_id"]): float(row["run_mse"]) for row in region_info}
        reuse_mse_by_id = {int(row["region_id"]): float(row["reuse_mse"]) for row in region_info}
        fixed_oracle_mse = (
            base_mse
            - sum(gain_by_id[rid] * geometry[rid].core_pixels for rid in oracle_ids) / frame_pixels
        )
        fixed_oracle_mse = max(0.0, fixed_oracle_mse)
        fixed_oracle_rmse = float(np.sqrt(fixed_oracle_mse))
        recorded_oracle_mse = float(oracle_row["quality_mse"])
        fixed_oracle_rmse_recorded = float(oracle_row["oracle_rmse"])
        oracle_gain_rmse = reuse_rmse - fixed_oracle_rmse
        oracle_gain_mse = base_mse - fixed_oracle_mse
        atmost_ids = [int(row["region_id"]) for row in sorted(region_info, key=lambda row: (-float(row["gain_mse"]), int(row["region_id"])))
                      if float(row["gain_mse"]) > 0][:budget]
        atmost_mse = max(
            0.0,
            base_mse
            - sum((gain_by_id[rid] * geometry[rid].core_pixels for rid in atmost_ids)) / frame_pixels,
        )
        atmost_rmse = float(np.sqrt(atmost_mse))
        candidate_reuse_mass = sum(
            reuse_mse_by_id[rid] * geometry[rid].core_pixels for rid in reuse_mse_by_id
        ) / frame_pixels
        candidate_run_mass = sum(
            run_mse_by_id[rid] * geometry[rid].core_pixels for rid in run_mse_by_id
        ) / frame_pixels
        candidate_gain_mass = sum((gain_by_id[rid] * geometry[rid].core_pixels for rid in gain_by_id)) / frame_pixels
        outside_mse_mass = base_mse - candidate_reuse_mass
        fullrun = fullrun_by_frame.get((dataset_id, sequence_id, frame), {})
        e_fullrun = fullrun.get("rmse")
        e_fullrun_mse = fullrun.get("mse")
        rmse_fraction_ok = (reference_scale is not None and oracle_gain_rmse > float(reference_scale))
        mse_fraction_ok = (reference_scale is not None and oracle_gain_mse > float(reference_scale) ** 2)
        selected_by_policy = {}

        for policy_name in all_policy_names:
            rows = methods.get(policy_name, [])

            if policy_name == "AlwaysReuse":
                chosen_rmse, chosen_mse = reuse_rmse, base_mse
                choices = [set()]
            elif rows:
                rmse_values = [float(row["quality_rmse"]) for row in rows]
                mse_values = [float(row["quality_mse"]) for row in rows]
                chosen_rmse = float(np.mean(rmse_values))
                chosen_mse = float(np.mean(mse_values))
                choices = [set(int(value) for value in str(row["selected_region_ids"]).split(";") if value)
                           for row in rows]
            else:
                continue

            selected_union = set().union(*choices) if choices else set()
            selected_by_policy[policy_name] = (chosen_rmse, chosen_mse, choices)
            overlap_values = [len(choice & set(oracle_ids)) / max(1, budget) for choice in choices]
            overlap_rows.append({
                "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id,
                "state_schedule": schedule, "state_sha256": state_sha, "frame": frame,
                "change_phase": phase, "budget_regions": budget, "policy": policy_name,
                "selected_region_ids": ";".join(map(str, sorted(selected_union))),
                "oracle_selected_region_ids": ";".join(map(str, oracle_ids)),
                "mean_selection_overlap_count": float(np.mean([len(choice & set(oracle_ids)) for choice in choices])),
                "mean_selection_overlap_fraction": float(np.mean(overlap_values)),
                "draws": len(choices), "state_shared_across_methods": True,
            })
            policy_gain_rmse = reuse_rmse - chosen_rmse
            policy_gain_mse = base_mse - chosen_mse
            gap_rmse = chosen_rmse - fixed_oracle_rmse
            gain_rows.append({
                "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id,
                "state_schedule": schedule, "state_sha256": state_sha, "frame": frame,
                "change_phase": phase, "budget_regions": budget, "policy": policy_name,
                "cache_mean_age": float(oracle_row["cache_mean_age"]),
                "E_REUSE_RMSE": reuse_rmse, "E_FULLRUN_RMSE": e_fullrun,
                "E_FULLRUN_MSE": e_fullrun_mse, "E_POLICY_RMSE": chosen_rmse,
                "E_POLICY_MSE": chosen_mse, "E_ORACLE_RMSE": fixed_oracle_rmse,
                "E_ORACLE_MSE": fixed_oracle_mse,
                "oracle_gain_RMSE": oracle_gain_rmse, "oracle_gain_MSE": oracle_gain_mse,
                "policy_gain_RMSE": policy_gain_rmse, "policy_gain_MSE": policy_gain_mse,
                "oracle_gap_RMSE": gap_rmse, "oracle_gap_MSE": chosen_mse - fixed_oracle_mse,
                "captured_gain_fraction_RMSE": (policy_gain_rmse / oracle_gain_rmse if rmse_fraction_ok else None),
                "captured_gain_fraction_MSE": (policy_gain_mse / oracle_gain_mse if mse_fraction_ok else None),
                "captured_fraction_status": ("INTERPRETABLE_ABOVE_REFERENCE_SPLIT_SCALE" if rmse_fraction_ok and mse_fraction_ok
                                             else "UNSTABLE_BELOW_REFERENCE_SPLIT_DISAGREEMENT_SCALE"),
                "reference_batch_disagreement_RMSE": reference_scale,
                "reference_batch_disagreement_MSE_scale": float(reference_scale) ** 2 if reference_scale is not None else None,
                "fixed_quota_oracle_region_ids": ";".join(map(str, oracle_ids)),
                "at_most_k_oracle_region_ids": ";".join(map(str, atmost_ids)),
                "at_most_k_region_count": len(atmost_ids), "E_ORACLE_AT_MOST_K_RMSE": atmost_rmse,
                "oracle_gain_at_most_k_RMSE": reuse_rmse - atmost_rmse,
                "oracle_gain_at_most_k_MSE": base_mse - atmost_mse,
                "candidate_core_coverage_fraction": sum(region.core_pixels for region in geometry.values()) / frame_pixels,
                "candidate_reuse_MSE_contribution": candidate_reuse_mass,
                "candidate_run_MSE_contribution": candidate_run_mass,
                "candidate_actual_gain_MSE_contribution": candidate_gain_mass,
                "outside_candidate_reuse_MSE_contribution": outside_mse_mass,
                "candidate_reuse_error_mass_fraction": candidate_reuse_mass / base_mse if base_mse > 0 else None,
                "oracle_MSE_reconstruction_abs_error": abs(recorded_oracle_mse - fixed_oracle_mse),
                "oracle_RMSE_reconstruction_abs_error": abs(fixed_oracle_rmse_recorded - fixed_oracle_rmse),
                "reference_kind": "independent_pathtracer_monte_carlo_mean",
                "timing_status": "quality-only; policy decision times are not inferred from batched oracle evaluation",
            })

        # Per-region scores and selected sets support direct feature/selection diagnosis.
        obs_rows = region_info
        ages = [float(row["cache_age"]) for row in obs_rows]
        motions = [float(row["motion_magnitude_mean"]) for row in obs_rows]
        changes = [float(row["input_change_mean"]) for row in obs_rows]
        age_motion_scores = _rank01(ages) + _rank01(motions)
        predictor_scores = None

        if predictor is not None and scene_id in predictor_test_scenes:
            feature_values = {"age": ages, "motion": motions, "input_change": changes}
            X = np.column_stack([feature_values[name] for name in predictor.feature_names])
            predictor_scores = predictor.predict(X)

        oracle_set = set(oracle_ids)
        choices_by_policy = {name: tuple_info[2] for name, tuple_info in selected_by_policy.items()}

        for index, row in enumerate(obs_rows):
            region_id = int(row["region_id"])
            geo = geometry[region_id]
            random_sets = choices_by_policy.get("Random", [])
            region_detail_rows.append({
                "dataset_id": dataset_id, "scene_id": scene_id, "sequence_id": sequence_id,
                "state_schedule": schedule, "state_sha256": state_sha, "frame": frame,
                "change_phase": phase, "budget_regions": budget, "region_id": region_id,
                "core_x": geo.core_rect.x, "core_y": geo.core_rect.y,
                "core_width": geo.core_rect.width, "core_height": geo.core_rect.height,
                "input_x": geo.input_rect.x, "input_y": geo.input_rect.y,
                "input_width": geo.input_rect.width, "input_height": geo.input_rect.height,
                "actual_gain_MSE": float(row["gain_mse"]),
                "reuse_region_MSE": float(row["reuse_mse"]), "run_region_MSE": float(row["run_mse"]),
                "cache_age_frames": ages[index], "motion_magnitude_mean": motions[index],
                "input_change_mean": changes[index], "Age_score": ages[index],
                "Motion_score": motions[index], "AgeMotion_score": float(age_motion_scores[index]),
                "FeaturePredictor_predicted_gain_score": (float(predictor_scores[index])
                                                          if predictor_scores is not None else None),
                "oracle_actual_gain_score": float(row["gain_mse"]),
                "selected_by_oracle": region_id in oracle_set,
                "selected_by_Age": any(region_id in choices for choices in choices_by_policy.get("Age", [])),
                "selected_by_Motion": any(region_id in choices for choices in choices_by_policy.get("Motion", [])),
                "selected_by_AgeMotion": any(region_id in choices for choices in choices_by_policy.get("AgeMotion", [])),
                "selected_by_FeaturePredictor": any(region_id in choices for choices in choices_by_policy.get("FeaturePredictor", [])),
                "random_selection_frequency": (sum(region_id in choice for choice in random_sets) / len(random_sets)
                                               if random_sets else None),
            })

    _write_csv(tables / "oracle_gain_diagnostics.csv", gain_rows)
    _write_csv(tables / "oracle_selection_overlap.csv", overlap_rows)
    _write_csv(tables / "oracle_region_selection_diagnostics.csv", region_detail_rows)
    summary_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in gain_rows:
        summary_groups[row['dataset_id'], row['scene_id'], row['sequence_id'], row['change_phase'], int(row['budget_regions']), row['policy']].append(
            row,
        )

    summary_rows = []

    for key, rows in sorted(summary_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        def mean_field(field):
            values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
            return float(np.mean(values)) if values else None

        values = [float(row["oracle_gain_RMSE"]) for row in rows]
        summary_rows.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "change_phase": key[3], "budget_regions": key[4], "policy": key[5],
            "common_cache_state_rows": len(rows),
            "mean_oracle_gain_RMSE": mean_field("oracle_gain_RMSE"),
            "median_oracle_gain_RMSE": float(np.median(values)),
            "max_oracle_gain_RMSE": max(values),
            "mean_oracle_gain_MSE": mean_field("oracle_gain_MSE"),
            "mean_policy_gain_RMSE": mean_field("policy_gain_RMSE"),
            "mean_oracle_gap_RMSE": mean_field("oracle_gap_RMSE"),
            "mean_E_REUSE_RMSE": mean_field("E_REUSE_RMSE"),
            "mean_E_FULLRUN_RMSE": mean_field("E_FULLRUN_RMSE"),
            "mean_E_ORACLE_RMSE": mean_field("E_ORACLE_RMSE"),
            "mean_candidate_core_coverage_fraction": mean_field("candidate_core_coverage_fraction"),
            "mean_candidate_reuse_error_mass_fraction": mean_field("candidate_reuse_error_mass_fraction"),
            "mean_cache_age_frames": mean_field("cache_mean_age"),
        })

    _write_csv(tables / "oracle_gain_summary_by_phase.csv", summary_rows)
    return {
        "oracle_gain_diagnostic_rows": gain_rows,
        "oracle_gain_summary_rows": summary_rows,
        "oracle_selection_overlap_rows": overlap_rows,
        "oracle_region_selection_rows": region_detail_rows,
        "oracle_duplicate_region_rows_collapsed": duplicate_region_rows,
        "oracle_duplicate_metric_rows_collapsed": duplicate_metric_rows,
        "oracle_state_layouts": layouts,
        "oracle_region_observations": regions_by_state,
        "oracle_diagnostic_states": outcomes_by_state_budget
    }
