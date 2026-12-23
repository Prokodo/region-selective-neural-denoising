from collections import defaultdict
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..core.io import atomic_write_json, sha256_file
from .reporting_common import _quality_float, _quality_read_rows, read_json, _write_csv


def _quality_group_means(
    rows: list[dict],
    key_fields: tuple[str, ...],
    value_fields: tuple[str, ...],
) -> list[dict]:
    groups: dict[tuple, dict] = {}

    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        group = groups.setdefault(key, {"n": 0, **{field: 0.0 for field in value_fields}, "quality_gate_passes": 0})
        group["n"] += 1

        for field in value_fields:
            value = _quality_float(row, field)

            if np.isfinite(value):
                group[field] += value

        group["quality_gate_passes"] += int(str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() in {'true', '1'})

    result = []

    for key, group in groups.items():
        row = dict(zip(key_fields, key))

        for field in value_fields:
            row[f"mean_{field}"] = group[field] / max(1, group["n"])

        row["row_count_in_trajectory_aggregate"] = group["n"]
        row["zero_delta_quality_gate_rate"] = group["quality_gate_passes"] / max(1, group["n"])
        result.append(row)

    return result


def _quality_weighted_halo_summary(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """Aggregate halo consistency by the number of output pixels, not by region count."""
    accumulators: dict[tuple[str, str, str], dict] = {}
    frames: dict[tuple[str, str, str, str], dict] = {}

    for row in rows:
        scene = str(row.get("scene_id", ""))
        sequence = str(row.get("sequence_id", ""))
        halo = str(row.get("halo_each_side_pixels", ""))
        frame_key = (scene, sequence, halo, str(row.get("frame", "")))
        width = int(_quality_float(row, "core_width", 0))
        height = int(_quality_float(row, "core_height", 0))
        band = max(0, int(_quality_float(row, "boundary_band_width_pixels", 0)))
        area = width * height
        interior_area = max(0, width - 2 * band) * max(0, height - 2 * band)
        boundary_area = area - interior_area

        if area <= 0:
            continue

        record = frames.setdefault(frame_key, {
            "core_squared_error_sum": 0.0, "core_pixels": 0,
            "boundary_squared_error_sum": 0.0, "boundary_pixels": 0,
            "interior_squared_error_sum": 0.0, "interior_pixels": 0,
            "region_count": 0,
        })
        fields = (
            ("regional_vs_fullrun_MSE", area, "core_squared_error_sum", "core_pixels"),
            ("boundary_band_MSE", boundary_area, "boundary_squared_error_sum", "boundary_pixels"),
            ("interior_MSE", interior_area, "interior_squared_error_sum", "interior_pixels"),
        )

        for value_field, pixels, sum_field, count_field in fields:
            value = _quality_float(row, value_field)

            if pixels > 0 and np.isfinite(value):
                record[sum_field] += value * pixels
                record[count_field] += pixels

        record["region_count"] += 1

    for (scene, sequence, halo, _frame), frame in frames.items():
        key = (scene, sequence, halo)
        total = accumulators.setdefault(key, {
            "frame_count": 0, "region_count": 0,
            "core_squared_error_sum": 0.0, "core_pixels": 0,
            "boundary_squared_error_sum": 0.0, "boundary_pixels": 0,
            "interior_squared_error_sum": 0.0, "interior_pixels": 0,
        })
        total["frame_count"] += 1
        total["region_count"] += frame["region_count"]

        for suffix in ("core", "boundary", "interior"):
            for field in ("squared_error_sum", "pixels"):
                name = f"{suffix}_{field}"
                total[name] += frame[name]

    result = {}

    for key, row in accumulators.items():
        summary = dict(row)

        for name, prefix in (
                ("core", "regional_vs_fullrun_core"),
                ("boundary", "boundary_band"),
                ("interior", "interior")
        ):
            pixels = row[f"{name}_pixels"]
            mse = row[f"{name}_squared_error_sum"] / pixels if pixels else float("nan")
            summary[f"{prefix}_MSE"] = mse
            summary[f"{prefix}_RMSE"] = float(np.sqrt(max(0.0, mse))) if np.isfinite(mse) else None

        result[key] = summary

    return result


def _quality_halo_selection_sensitivity(rows: list[dict]) -> list[dict]:
    """Compare matched one-step oracle selections between halos on identical states."""
    key_fields = (
        "scene_id", "sequence_id", "state_schedule", "state_sha256", "frame",
        "coverage_set", "budget_regions"
    )
    selected_by_state: dict[tuple, dict[str, set[str]]] = {}

    for row in rows:
        if (row.get("reference_variant") != "mean_128spp"
            or row.get("policy") != "ClairvoyantOracleAtMostK"):
            continue

        halo = str(row.get("halo_each_side_pixels", ""))

        if halo not in {"48", "96"}:
            continue

        key = tuple(str(row.get(field, "")) for field in key_fields)
        ids = {part.strip() for part in str(row.get("oidn_oracle_selected_region_ids", "")).split(";")
               if part.strip()}
        selected_by_state.setdefault(key, {})[halo] = ids

    aggregates: dict[tuple[str, str, str, str], list[tuple[float, bool]]] = {}

    for key, selections in selected_by_state.items():
        if "48" not in selections or "96" not in selections:
            continue

        left, right = selections["48"], selections["96"]
        union = left | right
        jaccard = len(left & right) / len(union) if union else 1.0
        aggregate_key = (key[0], key[1], key[5], key[6])
        aggregates.setdefault(aggregate_key, []).append((jaccard, left == right))

    result = []

    for (scene, sequence, coverage, budget), values in sorted(aggregates.items()):
        result.append({
            "scene_id": scene, "sequence_id": sequence, "coverage_set": coverage,
            "budget_regions": int(budget), "matched_cache_state_count": len(values),
            "mean_oracle_selection_jaccard_48_vs_96": float(np.mean([x[0] for x in values])),
            "exact_selection_match_fraction": float(np.mean([x[1] for x in values])),
        })

    return result


def _quality_history_audit(
    exp_dir: Path,
    fixed_rows: list[dict],
    design: dict | None,
    fixed_geometry_rows: list[dict],
) -> tuple[list[dict], dict]:
    old_path = exp_dir / "tables" / "candidate_coverage_state_feasibility.csv"
    confirm_path = exp_dir / "confirmatory_coverage" / "tables" / "candidate_coverage_state_feasibility.csv"
    sources = [
        (
            "historical_full_grid", old_path, exp_dir / "measurements" / "candidate_coverage_sweep",
            exp_dir.parent.parent / "configs" / "oracle" / "candidate_coverage.yaml",
            exp_dir / "tables" / "candidate_coverage_geometry.csv"
        ),
        (
            "confirmatory_nested_full_grid", confirm_path,
            exp_dir / "measurements" / "candidate_coverage_confirmatory",
            exp_dir.parent.parent / "configs" / "oracle" / "candidate_coverage_confirmatory.yaml",
            exp_dir / "confirmatory_coverage" / "tables" / "candidate_coverage_geometry.csv"
        ),
    ]
    historical: dict[str, dict] = {}

    for label, table_path, unit_root, config_path, geometry_path in sources:
        rows = _quality_read_rows(table_path)
        selected = [row for row in rows
                    if row.get("coverage_set") == "full_grid"
                    and str(row.get("budget_regions")) == "8"
                    and abs(_quality_float(row, "delta_scale_reference_batch_disagreement", -1.0)) < 1e-12]
        histories = []

        for summary_path in sorted(unit_root.rglob("summary.json")) if unit_root.is_dir() else []:
            try:
                summary = read_json(summary_path)
            except (OSError, json.JSONDecodeError):
                continue

            if summary.get("status") == "COMPLETE":
                histories.append(summary)

        hist_by_key = {(str(item.get("dataset_id")), str(item.get("sequence_id"))): item
                       for item in histories}
        success = sum(row.get("oracle_quality_limiter") == "oracle_quality_feasible" for row in selected)
        status_counts: dict[str, int] = defaultdict(int)

        for row in selected:
            status_counts[str(row.get("oracle_quality_limiter", "UNKNOWN"))] += 1

        state_keys = {(
            row.get("dataset_id"), row.get("sequence_id"), row.get("state_schedule"),
            str(row.get("frame")), row.get("state_sha256")
        ) for row in selected}
        all_geometry_rows = _quality_read_rows(geometry_path)
        geometry_by_sequence = {}

        for dataset_id in {str(row.get("dataset_id")) for row in selected}:
            sequence_ids = {str(row.get("sequence_id")) for row in selected
                            if str(row.get("dataset_id")) == dataset_id}

            for sequence_id in sequence_ids:
                matching = [row for row in all_geometry_rows
                            if str(row.get("dataset_id")) == dataset_id
                            and str(row.get("sequence_id")) == sequence_id
                            and row.get("coverage_set") == "full_grid"]

                if matching:
                    geometry_by_sequence[(dataset_id, sequence_id)] = {
                        "core_shapes": sorted({(int(row['core_width']), int(row['core_height'])) for row in matching}),
                        "input_shapes": sorted({(int(row['input_width']), int(row['input_height'])) for row in matching}),
                        "grid_origin": [
                            int(min(matching, key=lambda row: int(row["region_id"]))["core_x"]),
                            int(min(matching, key=lambda row: int(row["region_id"]))["core_y"])
                        ],
                    }

        historical[label] = {
            "rows": selected, "state_keys": state_keys,
            "summaries": hist_by_key, "successful": success,
            "status_counts": dict(status_counts),
            "geometry": geometry_by_sequence,
            "geometry_rows": all_geometry_rows,
            "table_sha256": sha256_file(table_path) if table_path.is_file() else None,
            "config_sha256": sha256_file(config_path) if config_path.is_file() else None,
            "worker_sha256s": sorted({str(item.get("worker_sha256")) for item in histories})
        }

    old = historical.get("historical_full_grid", {})
    confirm = historical.get("confirmatory_nested_full_grid", {})
    old_rows, confirm_rows = old.get("rows", []), confirm.get("rows", [])
    old_by_state = {(
                        row.get("dataset_id"), row.get("sequence_id"), row.get("state_schedule"),
                        str(row.get("frame"))
                    ): row for row in old_rows}
    confirm_by_state = {(
                            row.get("dataset_id"), row.get("sequence_id"), row.get("state_schedule"),
                            str(row.get("frame"))
                        ): row for row in confirm_rows}
    common_state_keys = set(old_by_state) & set(confirm_by_state)
    paired_state_count = sum(
        old_by_state[key].get('state_sha256') == confirm_by_state[key].get('state_sha256')
        for key in common_state_keys
    )
    fullrun_equal = all(
        _quality_float(old_by_state[key], 'E_FULLRUN_RMSE')
        == _quality_float(confirm_by_state[key], 'E_FULLRUN_RMSE')
        for key in common_state_keys
    )
    support_floor_equal = all(
        _quality_float(old_by_state[key], "hypothetical_perfect_support_RMSE")
        == _quality_float(confirm_by_state[key], "hypothetical_perfect_support_RMSE")
        for key in common_state_keys)
    reference_disagreement_equal = all(
        _quality_float(old_by_state[key], "reference_batch_disagreement_RMSE")
        == _quality_float(confirm_by_state[key], "reference_batch_disagreement_RMSE")
        for key in common_state_keys)

    new_rows = [row for row in fixed_rows
                if row.get("reference_variant") == "mean_128spp"
                and row.get("coverage_set") == "full_grid"
                and str(row.get("halo_each_side_pixels")) == "48"
                and str(row.get("budget_regions")) == "8"
                and row.get("policy") == "ClairvoyantOracleAtMostK"]
    new_by_dataset = defaultdict(list)

    for row in new_rows:
        new_by_dataset[str(row.get("dataset_id"))].append(row)

    def signatures(rows, predicate):
        grouped = defaultdict(set)

        for row in rows:
            if predicate(row):
                key = (str(row.get("dataset_id")), str(row.get("sequence_id")))
                grouped[key].add(tuple(
                    str(row.get(field))
                    for field in (
                        'region_id', 'core_x', 'core_y', 'core_width', 'core_height',
                        'input_x', 'input_y', 'input_width', 'input_height',
                    )
                ))

        return grouped

    old_geometry = signatures(old.get('geometry_rows', []), lambda row: row.get('coverage_set') == 'full_grid')
    confirm_geometry = signatures(confirm.get('geometry_rows', []), lambda row: row.get('coverage_set') == 'full_grid')
    fixed_geometry = signatures(
        fixed_geometry_rows,
        lambda row: row.get('coverage_set') == 'full_grid' and str(row.get('halo_each_side_pixels')) == '48',
    )
    fixed_matches_old = {key: old_geometry.get(key, set()) == fixed_geometry.get(key, set())
                         for key in set(old_geometry) | set(fixed_geometry)}
    geometry_comparison_keys = set(old_geometry) & set(confirm_geometry)
    changed_confirmatory_geometry_count = sum(
        old_geometry[key] != confirm_geometry[key] for key in geometry_comparison_keys
    )
    record_rows = []

    for label, _, _, _, _ in sources:
        hist = historical.get(label, {})
        summaries = hist.get("summaries", {})

        if not isinstance(summaries, dict):
            continue

        for key, summary in sorted(summaries.items(), key=lambda item: str(item[0])):
            dataset_id, sequence_id = key
            grid = summary.get("coverage_sets", {}).get("full_grid", {})
            geometry = hist.get("geometry", {}).get(key, {})
            record_rows.append({
                "definition": label, "dataset_id": dataset_id,
                "scene_id": summary.get("scene_id"), "sequence_id": sequence_id,
                "candidate_region_count": grid.get("regions"),
                "coverage_fraction": grid.get("coverage_fraction"),
                "core_size_range": json.dumps(grid.get("core_size_range"), separators=(",", ":")),
                "core_shapes_observed": json.dumps(geometry.get("core_shapes"), separators=(",", ":")),
                "input_crop_shapes_observed": json.dumps(geometry.get("input_shapes"), separators=(",", ":")),
                "grid_origin_xy": json.dumps(geometry.get("grid_origin")),
                "fixed_grid_matches_historical_halo48_exactly": fixed_matches_old.get(key),
                "halo_each_side_pixels": summary.get("halo_each_side_pixels", 48),
                "state_rows_at_zero_delta_k8": sum(row.get("dataset_id") == dataset_id for row in hist.get("rows", [])),
                'oracle_quality_feasible_states': sum(
                    row.get('dataset_id') == dataset_id
                    and row.get('oracle_quality_limiter') == 'oracle_quality_feasible'
                    for row in hist.get('rows', [])
                ),
                "quality_criterion": "regional OIDN oracle RMSE <= same-frame FullRUN RMSE (delta=0)",
                "reference": "same validated independent PathTracer mean; Monte Carlo estimate",
                "config_sha256": hist.get("config_sha256"),
                "worker_sha256": summary.get("worker_sha256"),
                "state_feasibility_table_sha256": hist.get("table_sha256"),
            })

    for dataset_id, rows in sorted(new_by_dataset.items()):
        if not rows:
            continue

        first = rows[0]
        coverage = _quality_float(first, "candidate_core_coverage_fraction")
        geometry_count = None

        if design:
            for entry in design.get("scene_trajectory_geometry_and_shared_states", []):
                if entry.get("dataset_id") == dataset_id:
                    geometry_count = entry.get("candidate_sets_by_halo", {}).get("48", {}).get("full_grid", {}).get("region_count")

        record_rows.append({
            "definition": "fixed_geometry_quality_limit_validation", "dataset_id": dataset_id,
            "scene_id": first.get("scene_id"), "sequence_id": first.get("sequence_id"),
            "candidate_region_count": geometry_count, "coverage_fraction": coverage,
            "core_size_range": "160x160 nominal; terminal edges clipped",
            "core_shapes_observed": "160x160 nominal; terminal edges clipped",
            "input_crop_shapes_observed": "core plus halo clipped at image boundary",
            "grid_origin_xy": "[0,0]",
            "fixed_grid_matches_historical_halo48_exactly": fixed_matches_old.get((dataset_id, str(first.get("sequence_id")))),
            "halo_each_side_pixels": 48,
            "state_rows_at_zero_delta_k8": len(rows),
            "oracle_quality_feasible_states": sum((str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() == 'true' for row in rows)),
            "quality_criterion": "regional OIDN oracle RMSE <= same-frame FullRUN RMSE (delta=0)",
            "reference": "independent PathTracer mean of two 64-SPP seeds",
            "config_sha256": design.get("configuration_sha256") if design else None,
            "worker_sha256": (design.get("source_hashes", {}).get("worker_source_sha256")
                              if design else None),
            "design_fingerprint": design.get("design_fingerprint") if design else None,
            "state_feasibility_table_sha256": None,
        })

    # Verify the shared original-action outputs, where their exact registered
    # core and input crop rectangles are identical across the old studies.
    old_regions_path = exp_dir / "tables" / "candidate_coverage_region_metrics.csv"
    confirm_regions_path = exp_dir / "confirmatory_coverage" / "tables" / "candidate_coverage_region_metrics.csv"
    old_action_rows = _quality_read_rows(old_regions_path)
    confirm_action_rows = _quality_read_rows(confirm_regions_path)
    action_key_fields = (
        "dataset_id", "sequence_id", "state_schedule", "frame", "budget_regions",
        "region_id", "core_x", "core_y", "core_width", "core_height",
        "input_x", "input_y", "input_width", "input_height"
    )

    def action_map(rows):
        return {tuple(row.get(field) for field in action_key_fields): row for row in rows
                if row.get("coverage_set") == "original"}

    old_actions, confirm_actions = action_map(old_action_rows), action_map(confirm_action_rows)
    common_actions = set(old_actions) & set(confirm_actions)
    action_equal = all(
        all(
            _quality_float(old_actions[key], metric)
            == _quality_float(confirm_actions[key], metric)
            for metric in ('reuse_region_MSE', 'run_region_MSE', 'actual_gain_MSE')
        )
        for key in common_actions)
    geometry_counts_by_scene = {}
    first_core_by_scene = {}

    for label, source in (
            ("historical_full_grid", old),
            ("confirmatory_nested_full_grid", confirm)
    ):
        for key, summary in source.get("summaries", {}).items():
            scene = str(summary.get("scene_id"))
            geometry_counts_by_scene.setdefault(scene, {})[label] = int(summary.get("coverage_sets", {}).get("full_grid", {}).get("regions", 0))
            geometry = source.get("geometry", {}).get(key, {})
            first_core_by_scene.setdefault(scene, {})[label] = geometry.get("grid_origin")

    comparison = {
        "historical_quality_state_rows": len(old_rows),
        "confirmatory_quality_state_rows": len(confirm_rows),
        "common_state_keys": len(common_state_keys),
        "identical_state_sha256_rows": paired_state_count,
        "fullrun_rmse_identical": fullrun_equal,
        "perfect_support_floor_identical": support_floor_equal,
        "reference_disagreement_identical": reference_disagreement_equal,
        "fixed_halo48_geometry_matches_historical_count": sum(value is True for value in fixed_matches_old.values()),
        "fixed_halo48_geometry_sequence_count": len(fixed_matches_old),
        "confirmatory_fullgrid_geometry_changed_trajectories": changed_confirmatory_geometry_count,
        "confirmatory_grid_origin_by_scene": {
            f"{dataset_id}/{sequence_id}": geometry.get("grid_origin")
            for (dataset_id, sequence_id), geometry in confirm.get("geometry", {}).items()},
        "original_action_state_rows_common": len(common_actions),
        'original_unique_action_state_rows_common': len(
            {
                tuple(
                    old_actions[key].get(field)
                    for field in action_key_fields
                    if field != 'budget_regions'
                )
                for key in common_actions
            }
        ),
        "original_action_region_mse_identical": action_equal,
        "candidate_count_by_scene": geometry_counts_by_scene,
        "region_id_zero_core_by_scene": first_core_by_scene,
        "historical_zero_delta_k8_successes": old.get("successful"),
        "confirmatory_zero_delta_k8_successes": confirm.get("successful"),
        "historical_limiter_counts": old.get("status_counts"),
        "confirmatory_limiter_counts": confirm.get("status_counts"),
    }
    return record_rows, comparison


def _build_quality_limit_validation_report(exp_dir: Path, phase_status: dict) -> dict:
    reports = exp_dir / "reports"
    output_root = reports / "quality_limit_validation"
    tables_dir = output_root / "tables"
    figures_dir = output_root / "figures"
    metadata_dir = output_root / "metadata"

    for folder in (tables_dir, figures_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"
    design = read_json(design_path) if design_path.is_file() else None
    expected_design = design.get("design_fingerprint") if design else None
    frozen_grid = (design or {}).get("configuration", {}).get("grid", {})
    core_w = int(frozen_grid.get("nominal_core_width_pixels", 160))
    core_h = int(frozen_grid.get("nominal_core_height_pixels", 160))
    summaries = []

    for summary_path in (exp_dir / "measurements" / "quality_limit_validation").rglob("summary.json"):
        try:
            summary = read_json(summary_path)
        except (OSError, json.JSONDecodeError):
            continue

        if summary.get("status") != "COMPLETE" or summary.get("design_fingerprint") != expected_design:
            continue

        valid = True

        for output in summary.get("saved_outputs", []):
            path = Path(output)
            digest = summary.get("artifact_sha256", {}).get(str(path.resolve()))

            if not path.is_file() or not digest or sha256_file(path) != digest:
                valid = False
                break

        if valid:
            summaries.append((summary_path, summary))

    by_sequence = {}

    for summary_path, summary in summaries:
        key = (str(summary.get("dataset_id")), str(summary.get("sequence_id")))
        previous = by_sequence.get(key)

        if previous is None or str(summary.get("captured_utc", "")) > str(previous[1].get("captured_utc", "")):
            by_sequence[key] = (summary_path, summary)

    raw_state_rows = []
    raw_halo_rows = []
    geometry_rows = []
    map_rows = []

    for summary_path, summary in by_sequence.values():
        out_dir = summary_path.parent
        raw_state_rows.extend(_quality_read_rows(out_dir / "quality_limit_state_metrics.csv"))
        raw_halo_rows.extend(_quality_read_rows(out_dir / "quality_limit_halo_region_comparison.csv"))
        geometry_rows.extend(_quality_read_rows(out_dir / "quality_limit_geometry.csv"))
        map_rows.extend(_quality_read_rows(out_dir / "quality_limit_visual_maps.csv"))

    state_keys = (
        "dataset_id", "scene_id", "sequence_id", "coverage_set",
        "halo_each_side_pixels", "budget_regions", "policy", "reference_variant"
    )
    value_fields = (
        "candidate_core_coverage_fraction", "E_REUSE_MSE", "E_REUSE_RMSE",
        "E_FULLRUN_MSE", "E_FULLRUN_RMSE", "E_PERFECT_SUPPORT_MSE",
        "E_PERFECT_K_MSE", "E_OIDN_ORACLE_K_MSE", "E_POLICY_K_MSE",
        "oracle_gain_MSE", "policy_gain_MSE", "policy_oracle_gap_MSE",
        "support_error_MSE", "refresh_budget_increment_MSE",
        "oidn_residual_increment_MSE", "policy_decision_increment_MSE",
    )
    trajectory_rows = _quality_group_means(raw_state_rows, state_keys, value_fields)
    _write_csv(tables_dir / "quality_limit_trajectory_summary.csv", trajectory_rows)
    scene_value_fields = tuple(f"mean_{field}" for field in value_fields)
    scene_key_fields = (
        "scene_id", "coverage_set", "halo_each_side_pixels",
        "budget_regions", "policy", "reference_variant"
    )
    scene_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in trajectory_rows:
        scene_groups[tuple(row.get(field) for field in scene_key_fields)].append(row)

    scene_rows = []

    for key, trajectories in scene_groups.items():
        row = dict(zip(scene_key_fields, key))
        row["trajectory_count"] = len(trajectories)
        row["trajectory_ids"] = ";".join(str(item["sequence_id"]) for item in trajectories)

        for field in scene_value_fields:
            values = [float(item[field]) for item in trajectories if np.isfinite(float(item[field]))]
            row[f"scene_mean_{field.removeprefix('mean_')}"] = float(np.mean(values)) if values else None
            row[f"between_trajectory_sd_{field.removeprefix('mean_')}"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None)

        scene_rows.append(row)

    _write_csv(tables_dir / "quality_limit_scene_decomposition.csv", scene_rows)

    geometry_groups = {}

    for row in geometry_rows:
        key = (
            row.get("scene_id"), row.get("sequence_id"), row.get("halo_each_side_pixels"),
            row.get("coverage_set")
        )
        geometry_groups.setdefault(key, row)

    geometry_summary = []

    for key, row in sorted(geometry_groups.items()):
        geometry_summary.append({
            "scene_id": key[0], "sequence_id": key[1], "halo_each_side_pixels": key[2],
            "coverage_set": key[3], "candidate_region_count": row.get("candidate_region_count"),
            "unique_core_coverage_fraction": row.get("candidate_core_coverage_fraction"),
            "nominal_core_width": row.get("nominal_core_width"),
            "nominal_core_height": row.get("nominal_core_height"),
            "geometry_frozen": True,
        })

    _write_csv(tables_dir / "quality_limit_geometry_summary.csv", geometry_summary)

    sensitivity_rows = [row for row in trajectory_rows
                        if row.get("coverage_set") == "full_grid"
                        and str(row.get("halo_each_side_pixels")) == "48"
                        and str(row.get("budget_regions")) == "8"]
    sensitivity_pairs = {}

    for row in sensitivity_rows:
        sensitivity_pairs.setdefault((row.get('scene_id'), row.get('sequence_id'), row.get('policy')), {})[row.get("reference_variant")] = row

    ref_sensitivity_rows = []

    for key, variants in sorted(sensitivity_pairs.items()):
        mean_row = variants.get("mean_128spp")

        if not mean_row:
            continue

        for reference_id in ("mean_128spp", "seed_a_64spp", "seed_b_64spp"):
            row = variants.get(reference_id)

            if not row:
                continue

            ref_sensitivity_rows.append({
                "scene_id": key[0], "sequence_id": key[1], "policy": key[2],
                "coverage_set": "full_grid", "halo_each_side_pixels": 48, "budget_regions": 8,
                "reference_variant": reference_id,
                "mean_E_POLICY_K_MSE": row["mean_E_POLICY_K_MSE"],
                "mean_E_FULLRUN_MSE": row["mean_E_FULLRUN_MSE"],
                "zero_delta_quality_gate_rate": row["zero_delta_quality_gate_rate"],
                "policy_mse_difference_vs_mean_reference": (
                    float(row["mean_E_POLICY_K_MSE"]) - float(mean_row["mean_E_POLICY_K_MSE"])),
            })

    _write_csv(tables_dir / "quality_limit_reference_sensitivity.csv", ref_sensitivity_rows)
    reference_gate_rows = []

    for reference_id in ("mean_128spp", "seed_a_64spp", "seed_b_64spp"):
        selected = [row for row in raw_state_rows
                    if row.get("reference_variant") == reference_id
                    and row.get("coverage_set") == "full_grid"
                    and str(row.get("halo_each_side_pixels")) == "48"
                    and str(row.get("budget_regions")) == "8"
                    and row.get("policy") == "ClairvoyantOracleAtMostK"]
        reference_gate_rows.append({
            "reference_variant": reference_id, "state_rows": len(selected),
            "zero_delta_quality_passes": sum((str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() == 'true' for row in selected)),
            "zero_delta_quality_pass_rate": (
                sum((str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() == 'true' for row in selected)) / len(selected) if selected else None),
        })

    _write_csv(tables_dir / "quality_limit_reference_gate_summary.csv", reference_gate_rows)

    history_rows, history_comparison = _quality_history_audit(exp_dir, raw_state_rows, design, geometry_rows)
    _write_csv(tables_dir / "quality_limit_historical_definition_comparison.csv", history_rows)

    atomic_write_json(
        tables_dir / "quality_limit_historical_comparison_metadata.json",
        history_comparison,
    )

    # Keep independently generated source CSVs small and at trajectory/scene level.
    coverage_source = [row for row in trajectory_rows
                       if row.get("reference_variant") == "mean_128spp"
                       and str(row.get("halo_each_side_pixels")) == "48"
                       and str(row.get("budget_regions")) == "8"
                       and row.get("policy") == "ClairvoyantOracleAtMostK"]
    coverage_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in coverage_source:
        coverage_groups[(str(row.get("scene_id")), str(row.get("coverage_set")))].append(row)

    coverage_decomposition_rows = []

    for (scene, coverage_set), trajectories in sorted(coverage_groups.items()):
        mean = lambda field: float(
            np.mean(
                [float(row[field]) for row in trajectories if row.get(field) not in (None, '')]
            )
        )
        reuse = mean("mean_E_REUSE_MSE")
        perfect_support = mean("mean_E_PERFECT_SUPPORT_MSE")
        perfect_k = mean("mean_E_PERFECT_K_MSE")
        oidn_oracle = mean("mean_E_OIDN_ORACLE_K_MSE")
        fullrun = mean("mean_E_FULLRUN_MSE")
        quota_increment = mean("mean_refresh_budget_increment_MSE")
        oidn_residual = mean("mean_oidn_residual_increment_MSE")
        coverage_decomposition_rows.append({
            "scene_id": scene, "coverage_set": coverage_set,
            "trajectory_count": len(trajectories),
            "mean_pixel_coverage_fraction": mean("mean_candidate_core_coverage_fraction"),
            "E_REUSE_MSE": reuse, "E_PERFECT_SUPPORT_MSE": perfect_support,
            "E_PERFECT_K_MSE": perfect_k, "E_OIDN_ORACLE_K_MSE": oidn_oracle,
            "E_FULLRUN_MSE": fullrun,
            "support_repair_gain_MSE": reuse - perfect_support,
            "refresh_quota_increment_MSE": quota_increment,
            "actual_OIDN_residual_increment_MSE": oidn_residual,
            "decomposition_reconstruction_residual_MSE": oidn_oracle - (
                perfect_support + quota_increment + oidn_residual),
        })

    coverage_decomposition_path = tables_dir / "quality_limit_coverage_decomposition_by_scene.csv"
    _write_csv(coverage_decomposition_path, coverage_decomposition_rows)
    _write_csv(tables_dir / "quality_limit_coverage_quality_source.csv", coverage_source)
    perfect_source = [row for row in trajectory_rows
                      if row.get("reference_variant") == "mean_128spp"
                      and str(row.get("halo_each_side_pixels")) == "48"
                      and str(row.get("budget_regions")) == "8"
                      and row.get("policy") == "ClairvoyantOracleAtMostK"]
    _write_csv(tables_dir / "quality_limit_perfect_vs_oidn_source.csv", perfect_source)
    residual_source = [row for row in scene_rows
                       if row.get("reference_variant") == "mean_128spp"
                       and row.get("coverage_set") == "full_grid"
                       and str(row.get("halo_each_side_pixels")) == "48"
                       and row.get("policy") == "ClairvoyantOracleAtMostK"]
    _write_csv(tables_dir / "quality_limit_refresh_budget_residual_source.csv", residual_source)
    halo_trajectory_rows = [row for row in trajectory_rows
                            if row.get("reference_variant") == "mean_128spp"
                            and row.get("coverage_set") == "full_grid"
                            and str(row.get("budget_regions")) == "8"
                            and row.get("policy") == "ClairvoyantOracleAtMostK"]
    halo_age_motion = {
        (row.get("scene_id"), row.get("sequence_id"), str(row.get("halo_each_side_pixels"))): row
        for row in trajectory_rows
        if row.get("reference_variant") == "mean_128spp"
           and row.get("coverage_set") == "full_grid"
           and str(row.get("budget_regions")) == "8"
           and row.get("policy") == "AgeMotion"
    }
    halo_region_agg = _quality_weighted_halo_summary(raw_halo_rows)
    halo_selection_rows = _quality_halo_selection_sensitivity(raw_state_rows)
    _write_csv(tables_dir / "quality_limit_halo_selection_sensitivity.csv", halo_selection_rows)
    selection_by_trajectory = {
        (row["scene_id"], row["sequence_id"], row["coverage_set"], str(row["budget_regions"])): row
        for row in halo_selection_rows
    }
    halo_source = []

    for row in halo_trajectory_rows:
        halo = str(row.get("halo_each_side_pixels"))
        per_sequence = halo_region_agg.get((str(row.get("scene_id", "")), str(row.get("sequence_id", "")), halo), {})
        selection = selection_by_trajectory.get((row.get('scene_id'), row.get('sequence_id'), 'full_grid', '8'), {})
        policy_row = halo_age_motion.get((row.get("scene_id"), row.get("sequence_id"), halo), {})
        core_mse = per_sequence.get("regional_vs_fullrun_core_MSE")
        boundary_rmse = per_sequence.get("boundary_band_RMSE")
        interior_rmse = per_sequence.get("interior_RMSE")
        oracle_mse = _quality_float(row, "mean_E_OIDN_ORACLE_K_MSE")

        if not np.isfinite(oracle_mse):
            continue

        oracle_rmse = oracle_mse ** 0.5
        core_rmse = (
            float(core_mse) ** 0.5
            if isinstance(core_mse, (float, int))
            else None
        )
        halo_source.append({
            "scene_id": row.get("scene_id"), "sequence_id": row.get("sequence_id"), "halo_each_side_pixels": halo,
            "mean_E_OIDN_ORACLE_K_RMSE": oracle_rmse,
            "mean_E_FULLRUN_RMSE": row.get("mean_E_FULLRUN_RMSE"),
            "oracle_minus_fullrun_RMSE": oracle_rmse
                                         - float(row["mean_E_FULLRUN_RMSE"]),
            "pixel_weighted_regional_vs_fullrun_core_RMSE": core_rmse,
            "pixel_weighted_boundary_band_RMSE": boundary_rmse,
            "pixel_weighted_interior_RMSE": interior_rmse,
            "regions_compared": per_sequence.get("region_count", 0),
            "frames_compared": per_sequence.get("frame_count", 0),
            "core_pixels_compared": per_sequence.get("core_pixels", 0),
            "all_region_core_outputs_zero_mse_vs_fullrun": (
                core_mse == 0.0 if core_mse is not None else None),
            "oracle_selection_matched_state_count_48_vs_96": selection.get("matched_cache_state_count"),
            "mean_oracle_selection_jaccard_48_vs_96": selection.get("mean_oracle_selection_jaccard_48_vs_96"),
            "oracle_selection_exact_match_fraction_48_vs_96": selection.get("exact_selection_match_fraction"),
            "oracle_zero_delta_passes": round(
                float(row.get('zero_delta_quality_gate_rate') or 0) * int(row.get('row_count_in_trajectory_aggregate') or 0),
            ),
            "oracle_zero_delta_state_count": row.get("row_count_in_trajectory_aggregate"),
            "oracle_zero_delta_quality_pass_rate": row.get("zero_delta_quality_gate_rate"),
            "age_motion_zero_delta_passes": round(
                float(policy_row.get('zero_delta_quality_gate_rate') or 0) * int(policy_row.get('row_count_in_trajectory_aggregate') or 0),
            ),
            "age_motion_zero_delta_quality_pass_rate": policy_row.get("zero_delta_quality_gate_rate"),
            "boundary_band_width_pixels": 16,
        })

    _write_csv(tables_dir / "quality_limit_halo_sensitivity_source.csv", halo_source)

    halo_gate_rows = []

    for halo in ("48", "96"):
        for policy in ("ClairvoyantOracleAtMostK", "AgeMotion"):
            selected = [row for row in raw_state_rows
                        if row.get("reference_variant") == "mean_128spp"
                        and row.get("coverage_set") == "full_grid"
                        and str(row.get("halo_each_side_pixels")) == halo
                        and str(row.get("budget_regions")) == "8"
                        and row.get("policy") == policy]
            passes = sum((str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() in {'true', '1'} for row in selected))
            halo_gate_rows.append({
                "halo_each_side_pixels": int(halo), "policy": policy,
                "cache_state_rows": len(selected), "strict_zero_delta_passes": passes,
                "strict_zero_delta_pass_rate": passes / len(selected) if selected else None,
                "criterion": "RMSE no worse than same-frame FullRUN; diagnostic only, not perceptual acceptance",
            })

    _write_csv(tables_dir / "quality_limit_halo_gate_summary.csv", halo_gate_rows)

    maps_path = tables_dir / "quality_limit_visual_maps.csv"
    _write_csv(maps_path, map_rows)

    figure_records = []
    figure_metadata_common = {
        "design_fingerprint": expected_design,
        "study_status": phase_status.get("quality_limit_validation", {}).get("status", "NOT_RUN"),
        "reference": "independent PathTracer Monte Carlo radiance; not exact ground truth",
        "gpu_cost_status": "not measured in this quality-only phase",
    }

    def save_chart(name: str, title: str, source_rows: list[dict], draw) -> None:
        source_path = tables_dir / f"quality_limit_{name}_source.csv"
        _write_csv(source_path, source_rows)
        fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)

        if source_rows:
            draw(fig, ax)
        else:
            ax.text(0.5, 0.5, "No valid observations", ha="center", va="center", transform=ax.transAxes)

        fig.suptitle(title)
        paths = {}

        for suffix, dpi in (("pdf", None), ("svg", None), ("png", 300)):
            path = figures_dir / f"quality_limit_{name}.{suffix}"
            kwargs = {"bbox_inches": "tight"}

            if dpi:
                kwargs["dpi"] = dpi

            fig.savefig(path, **kwargs)
            paths[suffix] = str(path.resolve())

        plt.close(fig)
        meta = {
            **figure_metadata_common, "figure": name,
            "status": "VALIDATED_REFERENCE" if source_rows and
                                               phase_status.get("quality_limit_validation", {}).get("status") == "VALIDATED_REFERENCE"
            else "INCONCLUSIVE",
            "source_csv": str(source_path.resolve()), "source_csv_sha256": sha256_file(source_path),
            "outputs": paths,
            "output_sha256": {key: sha256_file(Path(value)) for key, value in paths.items()}
        }
        meta_path = metadata_dir / f"quality_limit_{name}.json"

        atomic_write_json(meta_path, meta)
        figure_records.append({
            "name": name, "metadata": str(meta_path.resolve()),
            "source_csv": str(source_path.resolve()), "outputs": paths,
            "status": meta["status"]
        })

    coverage_plot_rows = [row for row in coverage_source]

    def draw_coverage(fig, ax):
        fig.set_size_inches(11.5, 4.4)
        axes = fig.subplots(1, max(1, len(sorted({row['scene_id'] for row in coverage_plot_rows}))), squeeze=False)[0]
        ax.remove()
        scenes = sorted({row["scene_id"] for row in coverage_plot_rows})

        for axis, scene in zip(axes, scenes):
            values = [row for row in coverage_plot_rows if row["scene_id"] == scene]

            for seq in sorted({row["sequence_id"] for row in values}):
                trajectory = sorted(
                    (row for row in values if row['sequence_id'] == seq),
                    key=lambda row: float(row['mean_candidate_core_coverage_fraction']),
                )
                x = [100 * float(row["mean_candidate_core_coverage_fraction"]) for row in trajectory]
                axis.plot(x, [np.sqrt(max(0.0, float(row["mean_E_PERFECT_SUPPORT_MSE"]))) for row in trajectory],
                    marker="o", linestyle=":", alpha=.75, label=f"perfect support Â· {seq}")
                axis.plot(x, [np.sqrt(max(0.0, float(row['mean_E_PERFECT_K_MSE']))) for row in
                              trajectory], marker='s', linestyle='--', alpha=0.8, label=f'perfect K Â· {seq}')
                axis.plot(
                    x,
                    [np.sqrt(max(0.0, float(row['mean_E_OIDN_ORACLE_K_MSE']))) for row in trajectory],
                    marker='^',
                    label=f'OIDN oracle Â· {seq}',
                )

            axis.set_title(str(scene))
            axis.set_xlabel("Unique core support (% frame pixels)")
            axis.grid(True, alpha=.25)

        axes[0].set_ylabel("Linear RGB HDR RMSE to PathTracer mean")

        if axes.size:
            axes[-1].legend(fontsize=5, loc="best")

    save_chart("coverage_vs_attainable_quality", "Coverage and attainable quality (halo 48, K=8)",
        coverage_plot_rows, draw_coverage)

    perfect_plot_rows = [row for row in perfect_source if row.get("coverage_set") == "full_grid"]

    def draw_perfect(fig, ax):
        scenes = sorted({row["scene_id"] for row in perfect_plot_rows})

        for scene in scenes:
            values = [row for row in perfect_plot_rows if row["scene_id"] == scene]
            x = [np.sqrt(max(0.0, float(row["mean_E_PERFECT_K_MSE"]))) for row in values]
            y = [np.sqrt(max(0.0, float(row["mean_E_OIDN_ORACLE_K_MSE"]))) for row in values]
            ax.scatter(x, y, label=str(scene), s=40)

        maximum = max([*ax.get_xlim(), *ax.get_ylim(), 1e-8])
        ax.plot([0, maximum], [0, maximum], color="black", linestyle="--", linewidth=1, label="equal error")
        ax.set_xlabel("Best perfect repair of â‰¤K cores: RMSE")
        ax.set_ylabel("Best actual regional OIDN of â‰¤K: RMSE")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=8)

    save_chart("perfect_repair_vs_actual_oidn", "Ideal repair bound vs actual regional OIDN",
        perfect_plot_rows, draw_perfect)

    def draw_refresh(fig, ax):
        scenes = sorted({row["scene_id"] for row in residual_source})

        for scene in scenes:
            values = sorted(
                (row for row in residual_source if row['scene_id'] == scene),
                key=lambda row: int(row['budget_regions']),
            )
            x = [int(row["budget_regions"]) for row in values]
            ax.plot(
                x,
                [float(row['scene_mean_refresh_budget_increment_MSE']) for row in values],
                marker='o',
                linestyle='--',
                label=f'quota increment Â· {scene}',
            )
            ax.plot(
                x,
                [float(row['scene_mean_oidn_residual_increment_MSE']) for row in values],
                marker='s',
                label=f'OIDN residual Â· {scene}',
            )

        ax.set_xlabel("Maximum refreshed regions K")
        ax.set_ylabel("Incremental global linear RGB HDR MSE")
        ax.set_xticks([1, 4, 8])
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=7)

    save_chart("refresh_budget_vs_residual_error", "Refresh quota and OIDN residual (full grid, halo 48)",
        residual_source, draw_refresh)

    def draw_halo(fig, ax):
        fig.set_size_inches(13.0, 4.4)
        axes = fig.subplots(1, 3, squeeze=False)[0]
        ax.remove()
        scenes = sorted({row["scene_id"] for row in halo_source})

        for scene in scenes:
            sequences = sorted({row["sequence_id"] for row in halo_source if row["scene_id"] == scene})

            for sequence in sequences:
                values = sorted(
                    (
                        row
                        for row in halo_source
                        if row['scene_id'] == scene and row['sequence_id'] == sequence
                    ),
                    key=lambda row: int(row['halo_each_side_pixels']),
                )
                x = [int(row["halo_each_side_pixels"]) for row in values]
                axes[0].plot(
                    x,
                    [float(row['oracle_minus_fullrun_RMSE']) for row in values],
                    marker='o',
                    label=f'{scene} Â· {sequence}',
                )
                axes[1].plot(
                    x,
                    [float(row['pixel_weighted_boundary_band_RMSE']) for row in values],
                    marker='o',
                    linestyle='--',
                    label=f'boundary Â· {scene} Â· {sequence}',
                )
                axes[1].plot(
                    x,
                    [float(row['pixel_weighted_interior_RMSE']) for row in values],
                    marker='s',
                    label=f'interior Â· {scene} Â· {sequence}',
                )

        selection_plot_rows = [row for row in halo_selection_rows
                               if row.get("coverage_set") == "full_grid"
                               and str(row.get("budget_regions")) == "8"]
        sequences = sorted(selection_plot_rows, key=lambda row: (row["scene_id"], row["sequence_id"]))
        colors = {scene: color for scene, color in zip(sorted({r['scene_id'] for r in sequences}), ('#4477AA', '#EE6677', '#228833'))}
        labels = [f"{row['scene_id']} Â· {row['sequence_id']}" for row in sequences]
        axes[2].barh(
            labels,
            [float(row['mean_oracle_selection_jaccard_48_vs_96']) for row in sequences],
            color=[colors[row['scene_id']] for row in sequences],
        )
        axes[2].set_xlim(0, 1.02)
        axes[2].set_xlabel("Mean Jaccard (48 px vs 96 px)")
        axes[2].set_ylabel("Trajectory, full grid, K=8")
        axes[0].axhline(0, color="black", linewidth=.8)
        axes[0].set_ylabel("OIDN oracle RMSE â’ FullRUN RMSE")
        axes[0].set_xlabel("Halo on each side (px)")
        axes[0].set_xticks([48, 96])
        axes[1].set_ylabel("Pixel-weighted regional vs FullRUN RMSE")
        axes[1].set_xlabel("Halo on each side (px)")
        axes[1].set_xticks([48, 96])

        for axis in axes:
            axis.grid(True, alpha=.25)

        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=7)
        axes[2].grid(True, axis="x", alpha=.25)

    save_chart("halo_sensitivity_of_feasibility", "Quality, boundary, and selection sensitivity to halo",
        halo_source, draw_halo)

    decomposition_rows = [row for row in scene_rows
                          if row.get("reference_variant") == "mean_128spp"
                          and row.get("coverage_set") == "full_grid"
                          and str(row.get("halo_each_side_pixels")) == "48"
                          and str(row.get("budget_regions")) == "8"
                          and row.get("policy") == "AgeMotion"]

    def draw_decomposition(fig, ax):
        scenes = [row["scene_id"] for row in decomposition_rows]
        labels = ["support", "refresh quota", "OIDN residual", "Age/Motion decision"]
        fields = [
            "scene_mean_support_error_MSE", "scene_mean_refresh_budget_increment_MSE",
            "scene_mean_oidn_residual_increment_MSE", "scene_mean_policy_decision_increment_MSE"
        ]
        bottoms = np.zeros(len(scenes), dtype=float)

        for field, label in zip(fields, labels):
            values = np.asarray([float(row.get(field) or 0.0) for row in decomposition_rows])
            ax.bar(scenes, values, bottom=bottoms, label=label)
            bottoms += values

        ax.set_ylabel("Linear RGB HDR MSE")
        ax.grid(True, axis="y", alpha=.25)
        ax.legend(fontsize=8)

    save_chart("error_decomposition_by_scene", "Nested quality increments by scene (full grid, K=8, halo 48)",
        decomposition_rows, draw_decomposition)

    first_dataset_with_rows = next(
        iter(sorted({str(row.get('dataset_id')) for row in raw_state_rows})),
        next(iter(sorted({str(row.get('dataset_id')) for row in history_rows})), None),
    )
    history_plot_rows = [{
        "definition": row.get("definition"),
        "successful_zero_delta_states": row.get("oracle_quality_feasible_states"),
        "state_count": row.get("state_rows_at_zero_delta_k8"),
        "coverage_fraction": row.get("coverage_fraction"),
        "candidate_region_count": row.get("candidate_region_count")
    }
        for row in history_rows if row.get("dataset_id") == first_dataset_with_rows]

    def draw_history(fig, ax):
        x = np.arange(len(history_plot_rows))
        values = [int(row.get("successful_zero_delta_states") or 0) for row in history_plot_rows]
        ax.bar(x, values, color=["#648fff", "#dc267f", "#785ef0"][:len(x)])
        ax.set_xticks(
            x,
            [str(row["definition"]).replace("_", "\n") for row in history_plot_rows],
            rotation=0,
            fontsize=8,
        )
        ax.set_ylabel("Oracle quality-feasible cache states at zero delta")
        ax.grid(True, axis="y", alpha=.25)

        for index, value in enumerate(values):
            ax.text(
                index,
                value,
                f"{value}/{history_plot_rows[index].get('state_count')}",
                ha="center",
                va="bottom",
            )

    save_chart("historical_vs_fixed_geometry_comparison", "Historical full-grid feasibility definitions",
        history_plot_rows, draw_history)

    # Render one aligned hold-state heatmap with the three nested candidate masks per scene.
    valid_maps = []

    for row in map_rows:
        if row.get("state_schedule") != "hold" or str(row.get("frame")) != "33" or row.get("reference_variant") != "mean_128spp":
            continue

        map_path = Path(row.get("path", ""))

        if map_path.is_file() and sha256_file(map_path) == row.get("sha256"):
            valid_maps.append(row)

    map_by_scene = {}

    for row in valid_maps:
        map_by_scene.setdefault(str(row.get("scene_id")), row)

    map_figure = None

    if map_by_scene:
        map_source_rows = list(map_by_scene.values())
        map_source_path = tables_dir / "quality_limit_representative_error_maps_source.csv"
        _write_csv(map_source_path, map_source_rows)
        scenes = sorted(map_by_scene)
        fig, axes = plt.subplots(
            1,
            len(scenes),
            figsize=(4.2 * len(scenes), 3.1),
            squeeze=False,
            constrained_layout=True,
        )

        for axis, scene in zip(axes[0], scenes):
            record = map_by_scene[scene]

            with np.load(record["path"]) as arrays:
                error = arrays["reuse_error_mse"]
                axis.imshow(np.log10(np.maximum(error, 1e-12)), cmap="magma", origin="upper")
                colors = {"original": "cyan", "target_50": "white", "full_grid": "lime"}

                for set_name, color in colors.items():
                    mask = arrays[f"candidate_mask_{set_name}"].astype(bool)

                    if mask.any():
                        axis.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=.45)

            axis.set_title(f"{scene}: cache error, frame 33")
            axis.set_xticks([])
            axis.set_yticks([])

        figure_name = "quality_limit_representative_error_maps"
        image_paths = {}

        for suffix, dpi in (("pdf", None), ("svg", None), ("png", 300)):
            path = figures_dir / f"{figure_name}.{suffix}"
            kwargs = {"bbox_inches": "tight"}

            if dpi:
                kwargs["dpi"] = dpi

            fig.savefig(path, **kwargs)
            image_paths[suffix] = str(path.resolve())

        plt.close(fig)
        map_meta = {
            **figure_metadata_common, "figure": figure_name,
            "status": "VALIDATED_REFERENCE", "source_csv": str(map_source_path.resolve()),
            "source_csv_sha256": sha256_file(map_source_path), "outputs": image_paths,
            "output_sha256": {key: sha256_file(Path(value)) for key, value in image_paths.items()}
        }
        map_meta_path = metadata_dir / f"{figure_name}.json"

        atomic_write_json(map_meta_path, map_meta)
        figure_records.append({
            "name": figure_name, "metadata": str(map_meta_path.resolve()),
            "source_csv": str(map_source_path.resolve()), "outputs": image_paths,
            "status": "VALIDATED_REFERENCE"
        })

    _write_csv(tables_dir / "quality_limit_reference_integrity.csv",
        [row for _, summary in by_sequence.values()
         for row in _quality_read_rows(
             Path(summary['saved_outputs'][0]).parent / 'quality_limit_reference_integrity.csv',
         )])

    report_status = phase_status.get("quality_limit_validation", {}).get("status", "NOT_RUN")
    valid_sequence_count = len(by_sequence)
    scenes = sorted({str(summary.get("scene_id")) for _, summary in by_sequence.values()})
    all_state = [row for row in raw_state_rows if row.get("reference_variant") == "mean_128spp"
                 and row.get("coverage_set") == "full_grid" and str(row.get("halo_each_side_pixels")) == "48"
                 and str(row.get("budget_regions")) == "8" and row.get("policy") == "ClairvoyantOracleAtMostK"]
    oracle_successes = sum((str(row.get('quality_gate_zero_delta_vs_fullrun', 'False')).lower() == 'true' for row in all_state))
    output_rows = [
        *trajectory_rows, *scene_rows, *geometry_summary, *history_rows,
        *ref_sensitivity_rows, *halo_source, *halo_selection_rows,
        *halo_gate_rows, *map_rows
    ]

    halo96_raw = [row for row in raw_halo_rows if str(row.get("halo_each_side_pixels")) == "96"]
    halo48_raw = [row for row in raw_halo_rows if str(row.get("halo_each_side_pixels")) == "48"]
    halo96_zero_mse = sum((_quality_float(row, 'regional_vs_fullrun_MSE') == 0.0 for row in halo96_raw))
    halo48_nonzero_mse = sum((_quality_float(row, 'regional_vs_fullrun_MSE') > 0.0 for row in halo48_raw))
    full_grid_k8_selection = [row for row in halo_selection_rows
                              if row.get("coverage_set") == "full_grid"
                              and str(row.get("budget_regions")) == "8"]
    halo_selection_mean = (float(np.mean([row['mean_oracle_selection_jaccard_48_vs_96'] for row in full_grid_k8_selection]))
                           if full_grid_k8_selection else None)
    status_text = "VALIDATED_REFERENCE" if report_status == "VALIDATED_REFERENCE" and valid_sequence_count >= 6 else (
        "INCONCLUSIVE" if valid_sequence_count else "BLOCKED")
    summary_path = reports / "quality_limit_validation_summary.json"

    atomic_write_json(summary_path, {
        "schema": "research_quality_limit_validation_report_v1", "status": status_text,
        "design_fingerprint": expected_design, "valid_trajectory_count": valid_sequence_count,
        "valid_scenes": scenes, "mean_reference_zero_delta_oracle_passes": oracle_successes,
        "mean_reference_zero_delta_oracle_rows": len(all_state),
        "historical_audit": history_comparison,
        "halo_sensitivity": {
            "halo_96_zero_core_mse_region_frame_count": halo96_zero_mse,
            "halo_96_region_frame_count": len(halo96_raw),
            "halo_48_nonzero_core_mse_region_frame_count": halo48_nonzero_mse,
            "halo_48_region_frame_count": len(halo48_raw),
            "mean_full_grid_k8_oracle_selection_jaccard_48_vs_96": halo_selection_mean,
            "strict_zero_delta_gate_counts": halo_gate_rows,
        },
        "figures": figure_records,
        "quality_status": "VALIDATED_REFERENCE" if status_text == "VALIDATED_REFERENCE" else status_text,
        "cost_status": "NOT_MEASURED_QUALITY_ONLY",
    })
    return {
        "summary": str(summary_path.resolve()), "status": status_text,
        "valid_trajectory_count": valid_sequence_count, "scenes": scenes,
        "figures": figure_records, "history_comparison": history_comparison,
        "outputs": [str(path.resolve()) for path in output_root.rglob("*") if path.is_file()]
    }
