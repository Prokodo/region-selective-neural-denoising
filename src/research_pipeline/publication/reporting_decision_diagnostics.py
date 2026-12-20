from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import yaml

from ..core.io import atomic_write_json, sha256_file
from .reporting_common import _collect_phase_records, _read_json, _write_csv
from .reporting_oracle_diagnostics import _diagnostic_regions
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions


def _gate_category(quality_pass: bool, speed_pass: bool) -> str:
    if quality_pass and speed_pass:
        return "quality_and_time"

    if quality_pass:
        return "quality_only"

    if speed_pass:
        return "time_only"

    return "neither"


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value

    if value is None:
        return False

    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _break_even_diagnostic_tables(exp_dir: Path, config: dict, manifest_datasets: dict,
                                  break_even_rows: list[dict], frame_quality: list[dict],
                                  action_rows: list[dict], disagreement_by_dataset: dict[str, float]) -> dict:
    """Classify quality and speed gates by trajectory and by frame phase."""
    tables = exp_dir / "tables"
    crop_w, crop_h = int(config["regions"]["crop_width"]), int(config["regions"]["crop_height"])
    halo = int(config["regions"]["halo_each_side"])

    try:
        repo_root = Path(__file__).resolve().parents[3]
        oracle_config = yaml.safe_load((repo_root / "configs" / "oracle" / "sweep.yaml").read_text(encoding="utf-8"))
        transition_frame = int(oracle_config.get("transition_frame", -1))
    except (OSError, yaml.YAMLError, AttributeError, TypeError, ValueError):
        transition_frame = -1

    used_dataset_ids = {str(row.get("dataset_id")) for row in frame_quality}
    layouts = {dataset_id: {r.region_id: r for r in _diagnostic_regions(config, entry)}
               for dataset_id, entry in manifest_datasets.items()
               if dataset_id in used_dataset_ids and entry.get("independent_reference_available")}
    trajectory_rows = []

    for row in break_even_rows:
        quality_pass = _as_bool(row.get("quality_pass"))
        speed_pass = _as_bool(row.get("faster_than_fullrun"))
        trajectory_rows.append({
            **row,
            "time_phase": "whole_trajectory",
            "region_input_size": f"{crop_w}x{crop_h}",
            "region_core_size": f"{crop_w - 2 * halo}x{crop_h - 2 * halo}",
            "gate_category": _gate_category(quality_pass, speed_pass),
        })

    _write_csv(tables / "quality_cost_gate_trajectory.csv", trajectory_rows)

    quality_by_key: dict[tuple, list[dict]] = defaultdict(list)

    for row in frame_quality:
        if row.get("quality_rmse") in (None, "") or row.get("policy") in ("FullRUN", "ClairvoyantOracle"):
            continue

        key = (
            str(row.get("dataset_id")), str(row.get("sequence_id")), str(row.get("policy")),
            int(row.get("budget_regions", 1)), int(row.get("frame")), int(row.get("replicate", 1))
        )
        quality_by_key[key].append(row)

    action_by_key: dict[tuple, list[dict]] = defaultdict(list)
    full_action_by_key: dict[tuple, list[dict]] = defaultdict(list)

    for row in action_rows:
        key = (
            str(row.get("dataset_id")), str(row.get("sequence_id")), str(row.get("policy")),
            int(row.get("budget_regions", 1)), int(row.get("frame")), int(row.get("replicate", 1))
        )

        if row.get("policy") == "FullRUN":
            full_action_by_key[(key[0], key[1], key[4], key[5])].append(row)
        else:
            action_by_key[key].append(row)

    full_quality_by_key: dict[tuple, list[dict]] = defaultdict(list)

    for row in frame_quality:
        if row.get("policy") == "FullRUN" and row.get("quality_rmse") not in (None, ""):
            key = (
                str(row.get("dataset_id")), str(row.get("sequence_id")), int(row.get("frame")),
                int(row.get("replicate", 1))
            )
            full_quality_by_key[key].append(row)

    frame_rows = []
    delta_scales = (0.0, 0.5, 1.0, 2.0, 4.0)

    for key, qrows in sorted(quality_by_key.items(), key=lambda item: tuple(map(str, item[0]))):
        dsid, sequence_id, policy, budget, frame, replicate = key
        entry = manifest_datasets.get(dsid)

        if not entry or dsid not in layouts:
            continue

        frows = full_quality_by_key.get((dsid, sequence_id, frame, replicate), [])
        arows = action_by_key.get(key, [])
        full_arows = full_action_by_key.get((dsid, sequence_id, frame, replicate), [])

        if not frows or not arows or not full_arows:
            continue

        e_full = float(np.mean([float(row["quality_rmse"]) for row in frows]))
        full_ms = float(np.mean([float(row["end_to_end_policy_step_ms"]) for row in full_arows]))
        e_policy = float(np.mean([float(row["quality_rmse"]) for row in qrows]))
        policy_ms = float(np.mean([float(row["end_to_end_policy_step_ms"]) for row in arows]))
        action = arows[0]
        selected_ids = [int(value) for value in str(action.get("selected_region_ids", "")).split(";") if value]
        layout = layouts[dsid]
        selected_core_pixels = sum(layout[rid].core_pixels for rid in selected_ids if rid in layout)
        selected_input_pixels = sum(layout[rid].input_pixels for rid in selected_ids if rid in layout)
        width, height = map(int, entry["resolution"])
        frame_pixels = width * height
        cost_values = {
            "ideal_pixel_proportional_model": full_ms * selected_core_pixels / frame_pixels,
            "context_aware_area_model": full_ms * selected_input_pixels / frame_pixels,
            "measured_end_to_end_wall": policy_ms,
        }
        change = float(action.get("frame_input_change_mean") or 0.0)

        if "cut" in sequence_id.lower():
            if frame < transition_frame:
                time_phase = "pre_cut_static" if change <= 1e-6 else "pre_cut_motion"
            elif frame == transition_frame:
                time_phase = "camera_cut"
            elif frame <= transition_frame + 3:
                time_phase = "post_cut_frames_1_to_3"
            else:
                time_phase = "post_cut_frames_4_plus"
        else:
            time_phase = "continuous_motion_no_cut" if change > 1e-6 else "static_no_cut"

        disagreement = disagreement_by_dataset.get(dsid)

        if disagreement is None:
            continue

        for scale in delta_scales:
            delta = float(disagreement) * scale
            quality_pass = (e_policy - e_full) <= delta

            for cost_level, cost_ms in cost_values.items():
                speed_pass = cost_ms < full_ms
                frame_rows.append({
                    "dataset_id": dsid, "scene_id": entry["scene_id"], "sequence_id": sequence_id,
                    "frame": frame, "time_phase": time_phase, "frame_input_change_mean": change,
                    "policy": policy, "budget_regions": budget, "replicate": replicate,
                    "region_input_size": f"{crop_w}x{crop_h}",
                    "region_core_size": f"{crop_w - 2 * halo}x{crop_h - 2 * halo}",
                    "selected_region_ids": ";".join(map(str, selected_ids)),
                    "selected_region_count": len(selected_ids), "delta_scale": scale, "delta_rmse": delta,
                    "policy_rmse": e_policy, "fullrun_rmse": e_full,
                    "quality_excess_rmse": e_policy - e_full,
                    "quality_pass": quality_pass, "cost_level": cost_level,
                    "policy_cost_ms": cost_ms, "fullrun_cost_ms": full_ms,
                    "speed_pass": speed_pass,
                    "gate_category": _gate_category(quality_pass, speed_pass),
                    "cost_status": "measured end-to-end wall; exploratory under WDDM" if cost_level == "measured_end_to_end_wall"
                    else "geometric model normalized to same-frame FullRUN end-to-end wall time",
                    "quality_status": "independent PathTracer RMSE; tolerance remains sensitivity analysis",
                })

    _write_csv(tables / "quality_cost_gate_by_frame.csv", frame_rows)
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    group_fields = (
        "scene_id", "sequence_id", "time_phase", "policy", "budget_regions",
        "region_input_size", "region_core_size", "cost_level", "delta_scale", "gate_category"
    )

    for row in frame_rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)

    phase_rows = []

    for key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        phase_rows.append({
            **dict(zip(group_fields, key)),
            "observed_frame_process_rows": len(rows),
            "mean_quality_excess_rmse": float(np.mean([float(row["quality_excess_rmse"]) for row in rows])),
            "mean_policy_cost_ms": float(np.mean([float(row["policy_cost_ms"]) for row in rows])),
            "mean_fullrun_cost_ms": float(np.mean([float(row["fullrun_cost_ms"]) for row in rows])),
        })

    _write_csv(tables / "quality_cost_gate_by_phase.csv", phase_rows)
    category_counts = defaultdict(int)

    for row in trajectory_rows:
        category_counts[(row["cost_level"], float(row["delta_scale_reference_batch_disagreement"]), row["gate_category"])] += 1

    return {
        "quality_cost_gate_trajectory_rows": trajectory_rows,
        "quality_cost_gate_frame_rows": frame_rows,
        "quality_cost_gate_phase_rows": phase_rows,
        "quality_cost_gate_trajectory_category_counts": [
            {"cost_level": k[0], "delta_scale": k[1], "gate_category": k[2], "count": v}
            for k, v in sorted(category_counts.items())]
    }


def _diagnostic_phase_data(
    exp_dir: Path,
    manifest_datasets: dict,
    policy_records: list[dict],
) -> dict:
    fullrun_records, fullrun_invalid = _collect_phase_records(exp_dir, "diagnostic_fullrun")
    cut_records, cut_invalid = _collect_phase_records(exp_dir, "camera_cut_invalidation")
    # A fresh framewise diagnostic has priority; existing FullRUN policy runs are
    # a fallback until that phase has completed for a sequence.
    fullrun_by_frame: dict[tuple[str, str, int], dict] = {}
    sources = [(record, "diagnostic_fullrun") for record in fullrun_records]
    sources += [(record, "sequential_validation") for record in policy_records
                if record.get("policy") == "FullRUN"]

    for record, source in sources:
        dataset_id = str(record.get("dataset_id", ""))
        entry = manifest_datasets.get(dataset_id, {})
        sequence_id = str(record.get("sequence_id", entry.get("sequence_id", "")))

        for row in record.get("per_frame_quality", []):
            key = (dataset_id, sequence_id, int(row["frame"]))
            candidate = {
                "rmse": float(row["quality_rmse"]),
                "mse": float(row.get("quality_mse", float(row["quality_rmse"]) ** 2)),
                "source": source
            }

            if key not in fullrun_by_frame or source == "diagnostic_fullrun":
                fullrun_by_frame[key] = candidate
            elif (source == "sequential_validation" and
                  fullrun_by_frame[key].get("source") == "sequential_validation"):
                # Average distinct baseline process runs, preserving process-level
                # variation in the original policy tables.
                previous = fullrun_by_frame[key]
                count = int(previous.get("n", 1))
                fullrun_by_frame[key] = {
                    "rmse": (float(previous["rmse"]) * count + candidate["rmse"]) / (count + 1),
                    "mse": (float(previous["mse"]) * count + candidate["mse"]) / (count + 1),
                    "source": source, "n": count + 1,
                }

    return {
        "fullrun_records": fullrun_records, "cut_records": cut_records,
        "fullrun_invalid": fullrun_invalid, "cut_invalid": cut_invalid,
        "fullrun_by_frame": fullrun_by_frame
    }


def _loso_diagnostic_tables(exp_dir: Path, diagnostics_config: dict, manifest_datasets: dict,
                            regions_by_state: dict, outcomes_by_state_budget: dict,
                            layouts: dict, fullrun_by_frame: dict) -> dict:
    """Fit the fixed Ridge configuration per held-out scene using train-scene labels only."""
    tables = exp_dir / "tables"
    cfg = diagnostics_config.get("leave_one_scene_out", {})
    scenes = list(map(str, cfg.get("scenes", [])))
    features = tuple(map(str, cfg.get("features", ["age", "motion", "input_change"])))
    alpha = float(cfg.get("ridge_alpha", 1.0))
    scene_set = set(scenes)
    states = list(regions_by_state.items())
    folds = []
    trajectory_rows = []
    scene_rows = []
    model_artifacts = []
    checkpoint_dir = exp_dir / "checkpoints" / "loso_models"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for heldout_scene in scenes:
        training_scenes = sorted(scene_set - {heldout_scene})
        train_x, train_y, train_rows = [], [], []

        for key, region_rows in states:
            if str(key[1]) not in training_scenes:
                continue

            for row in region_rows:
                feature_map = {
                    "age": float(row["cache_age"]),
                    "motion": float(row["motion_magnitude_mean"]),
                    "input_change": float(row["input_change_mean"])
                }
                train_x.append([feature_map[name] for name in features])
                train_y.append(float(row["gain_mse"]))
                train_rows.append({
                    "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
                    "state_schedule": key[3], "state_sha256": key[4], "frame": key[5],
                    "change_phase": key[6], "region_id": int(row["region_id"]),
                    **feature_map, "target_gain_MSE": float(row["gain_mse"])
                })

        if not train_y:
            continue

        model = RidgeFeaturePredictor.fit(
            np.asarray(train_x),
            np.asarray(train_y),
            alpha=alpha,
            feature_names=features,
        )
        fold_slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in heldout_scene).strip("_")
        labels_path = checkpoint_dir / f"{fold_slug}_training_labels.csv"
        _write_csv(labels_path, train_rows)
        model_payload = {
            "schema": "research_loso_feature_predictor_v1", "method": "RidgeFeaturePredictor",
            "heldout_scene": heldout_scene, "training_scenes": training_scenes,
            "test_scenes": [heldout_scene], "alpha": alpha, "feature_names": list(features),
            "normalization_fit_scope": "training_scenes_only",
            "hyperparameter_selection": "none; fixed by configs/validation/diagnostics.yaml",
            "training_label_rows": len(train_rows),
            "training_labels_csv": str(labels_path.resolve()),
            "training_labels_sha256": sha256_file(labels_path), "model": model.to_dict(),
        }
        model_path = checkpoint_dir / f"{fold_slug}_model.json"

        atomic_write_json(model_path, model_payload)
        model_artifacts.append({
            "heldout_scene": heldout_scene,
            "model_path": str(model_path.relative_to(exp_dir)),
            "model_sha256": sha256_file(model_path),
            "training_labels_path": str(labels_path.relative_to(exp_dir)),
            "training_labels_sha256": sha256_file(labels_path),
            "training_scenes": ";".join(training_scenes),
            "test_scene": heldout_scene, "training_label_rows": len(train_rows),
            "features": ";".join(features), "ridge_alpha": alpha,
            "normalization_fit_scope": "training_scenes_only"
        })

        state_rows = []
        rng = np.random.default_rng(20261104 + scenes.index(heldout_scene))

        for state_budget, methods in sorted(
            outcomes_by_state_budget.items(),
            key=lambda item: tuple(map(str, item[0])),
        ):
            key, budget = state_budget[:-1], int(state_budget[-1])

            if str(key[1]) != heldout_scene or key not in regions_by_state or key[0] not in layouts:
                continue

            if "ClairvoyantOracle" not in methods:
                continue

            region_rows = regions_by_state[key]
            geometry = layouts[key[0]]
            frame_pixels = int(np.prod(manifest_datasets[key[0]]["resolution"]))
            reuse_rmse = float(methods["ClairvoyantOracle"][0]["reuse_rmse"])
            base_mse = reuse_rmse ** 2
            gain_by_id = {int(row["region_id"]): float(row["gain_mse"]) for row in region_rows}
            weights = {rid: float(geo.core_pixels) / frame_pixels for rid, geo in geometry.items()}
            feature_map = {
                "age": [float(row["cache_age"]) for row in region_rows],
                "motion": [float(row["motion_magnitude_mean"]) for row in region_rows],
                "input_change": [float(row["input_change_mean"]) for row in region_rows]
            }
            X = np.column_stack([feature_map[name] for name in features])
            observations = [
                RegionObservation(
                    int(row['region_id']),
                    float(row['cache_age']),
                    float(row['motion_magnitude_mean']),
                    float(row['input_change_mean']),
                )
                for row in region_rows
            ]
            predictor_ids = select_regions("FeaturePredictor", observations, budget, rng, model)
            method_sets: dict[str, list[list[int]]] = {"FeaturePredictor": [predictor_ids]}

            for name in ("AlwaysReuse", "Random", "Age", "Motion", "AgeMotion", "ClairvoyantOracle"):
                rows = methods.get(name, [])

                if name == "AlwaysReuse":
                    method_sets[name] = [[]]
                elif rows:
                    method_sets[name] = [[int(v) for v in str(row.get("selected_region_ids", "")).split(";") if v]
                                         for row in rows]

            full = fullrun_by_frame.get((str(key[0]), str(key[2]), int(key[5])))

            if full:
                method_sets["FullRUN"] = [[]]

            oracle_ids_for_state = set(method_sets.get("ClairvoyantOracle", [[]])[0])
            oracle_mse_for_state = max(
                0.0,
                base_mse - sum(gain_by_id[rid] * weights[rid] for rid in oracle_ids_for_state),
            )
            oracle_rmse_for_state = float(np.sqrt(oracle_mse_for_state))

            for name, selections in method_sets.items():
                if name == "ClairvoyantOracle":
                    # Verify the recorded exact-k selection against the weighted
                    # additive objective, then score the recorded selection itself.
                    weighted_order = sorted(
                        gain_by_id,
                        key=lambda rid: (-gain_by_id[rid] * geometry[rid].core_pixels, rid),
                    )
                    expected = set(weighted_order[:budget])
                    selected = set(selections[0])
                    oracle_selection_matches = selected == expected
                else:
                    oracle_selection_matches = None

                scored = []

                for selection in selections:
                    if name == "FullRUN" and full:
                        mse = float(full["mse"])
                        rmse = float(full["rmse"])
                    else:
                        mse = max(0.0, base_mse - sum(gain_by_id[rid] * weights[rid] for rid in selection))
                        rmse = float(np.sqrt(mse))

                    scored.append({"mse": mse, "rmse": rmse, "selected": selection})

                for scored_row in scored:
                    state_rows.append({
                        "fold_test_scene": heldout_scene, "training_scenes": ";".join(training_scenes),
                        "scene_id": str(key[1]), "sequence_id": str(key[2]),
                        "state_schedule": str(key[3]), "state_sha256": str(key[4]),
                        "frame": int(key[5]), "change_phase": str(key[6]), "budget_regions": budget,
                        "policy": name, "E_REUSE_RMSE": reuse_rmse,
                        "E_FULLRUN_RMSE": full.get("rmse") if full else None,
                        "E_POLICY_MSE": scored_row["mse"], "E_POLICY_RMSE": scored_row["rmse"],
                        "oracle_gain_MSE": base_mse - scored_row["mse"],
                        "oracle_gap_RMSE": scored_row["rmse"] - oracle_rmse_for_state,
                        "selected_region_ids": ";".join(map(str, scored_row["selected"])),
                        "selection_overlap_with_oracle": len(set(scored_row["selected"]) & oracle_ids_for_state)
                                                         / max(1, budget),
                        "recorded_oracle_matches_recomputed_weighted_exact_k": oracle_selection_matches,
                    })

        _write_csv(tables / f"loso_state_results_{fold_slug}.csv", state_rows)
        folds.append(
            {"heldout_scene": heldout_scene, "training_scenes": training_scenes, "state_rows": state_rows, "model": model_payload},
        )

    # First average across cache-state observations within each trajectory,
    # then give trajectories equal weight in each held-out scene summary.
    trajectory_groups: dict[tuple, list[dict]] = defaultdict(list)

    for fold in folds:
        for row in fold["state_rows"]:
            trajectory_groups[row['fold_test_scene'], row['scene_id'], row['sequence_id'], int(row['budget_regions']), row['policy']].append(
                row,
            )

    for key, rows in sorted(trajectory_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        trajectory_rows.append({
            "fold_test_scene": key[0], "scene_id": key[1], "sequence_id": key[2],
            "budget_regions": key[3], "policy": key[4],
            "common_cache_state_rows": len(rows),
            "mean_E_POLICY_RMSE": float(np.mean([float(row["E_POLICY_RMSE"]) for row in rows])),
            "sd_E_POLICY_RMSE_across_states": float(np.std([float(row["E_POLICY_RMSE"]) for row in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_oracle_gap_RMSE": float(np.mean([float(row["oracle_gap_RMSE"]) for row in rows])),
            "mean_selection_overlap_with_oracle": float(np.mean([float(row["selection_overlap_with_oracle"]) for row in rows])),
        })

    scene_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in trajectory_rows:
        scene_groups[(row["fold_test_scene"], int(row["budget_regions"]), row["policy"])].append(row)

    for key, rows in sorted(scene_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        scene_rows.append({
            "fold_test_scene": key[0], "budget_regions": key[1], "policy": key[2],
            "test_trajectories": len(rows),
            "mean_trajectory_E_POLICY_RMSE": float(np.mean([float(row["mean_E_POLICY_RMSE"]) for row in rows])),
            "sd_between_trajectory_mean_RMSE": float(np.std([float(row["mean_E_POLICY_RMSE"]) for row in rows], ddof=1)) if len(rows) > 1 else None,
            "mean_trajectory_oracle_gap_RMSE": float(np.mean([float(row["mean_oracle_gap_RMSE"]) for row in rows])),
        })

    _write_csv(tables / "loso_trajectory_summary.csv", trajectory_rows)
    _write_csv(tables / "loso_scene_summary.csv", scene_rows)
    _write_csv(tables / "loso_model_manifest.csv", model_artifacts)
    return {
        "loso_folds": folds, "loso_trajectory_rows": trajectory_rows,
        "loso_scene_rows": scene_rows, "loso_model_artifacts": model_artifacts
    }


def _camera_cut_diagnostic_tables(
    exp_dir: Path,
    cut_records: list[dict],
    policy_records: list[dict],
    phase_status: dict,
) -> dict:
    tables = exp_dir / "tables"
    rows = []

    try:
        transition_frame = int(yaml.safe_load((
            Path(__file__).resolve().parents[3] / 'configs' / 'oracle' / 'sweep.yaml').read_text(encoding='utf-8')).get('transition_frame', -1))
    except (OSError, yaml.YAMLError, AttributeError, TypeError, ValueError):
        transition_frame = -1

    baseline_groups: dict[tuple, list[dict]] = defaultdict(list)
    full_action_by_frame: dict[tuple, list[dict]] = defaultdict(list)

    for record in policy_records:
        key = (
            str(record.get("dataset_id")), str(record.get("sequence_id")),
            str(record.get("policy")), int(record.get("budget_regions", 1))
        )
        baseline_groups[key].append(record)

        if record.get("policy") == "FullRUN":
            for item in record.get("per_frame_actions", []):
                full_action_by_frame[str(record.get('dataset_id')), str(record.get('sequence_id')), int(item['frame'])].append(
                    item,
                )

    full_quality = defaultdict(list)

    for record in policy_records:
        if record.get("policy") == "FullRUN":
            for item in record.get("per_frame_quality", []):
                full_quality[str(record.get('dataset_id')), str(record.get('sequence_id')), int(item['frame'])].append(
                    item,
                )

    for record in cut_records:
        dsid, scene_id, sequence_id = (
            str(record.get("dataset_id", "")),
            str(record.get("scene_id", "")),
            str(record.get("sequence_id", ""))
        )
        policy, budget = str(record.get("policy")), int(record.get("budget_regions", 1))
        baseline = baseline_groups.get((dsid, sequence_id, policy, budget), [])
        baseline_quality: dict[int, list[float]] = defaultdict(list)
        baseline_actions: dict[int, list[dict]] = defaultdict(list)

        for base in baseline:
            for item in base.get("per_frame_quality", []):
                baseline_quality[int(item["frame"])].append(float(item["quality_rmse"]))

            for item in base.get("per_frame_actions", []):
                baseline_actions[int(item["frame"])].append(item)

        q_by_frame = {int(item["frame"]): item for item in record.get("per_frame_quality", [])}
        action_by_frame = {int(item["frame"]): item for item in record.get("per_frame_actions", [])}

        for frame, quality in sorted(q_by_frame.items()):
            action = action_by_frame.get(frame, {})
            is_cut_sequence = "cut" in sequence_id.lower()

            if not is_cut_sequence:
                event_phase = "continuous_motion_no_cut"
            elif frame < transition_frame:
                event_phase = "pre_cut"
            elif frame == transition_frame:
                event_phase = "cut_frame"
            elif frame <= transition_frame + 3:
                event_phase = "post_cut_frames_1_to_3"
            else:
                event_phase = "post_cut_frames_4_plus"

            base_values = baseline_quality.get(frame, [])
            full_values = [float(item["quality_rmse"]) for item in full_quality.get((dsid, sequence_id, frame), [])]
            baseline_times = [float(item["end_to_end_policy_step_ms"]) for item in baseline_actions.get(frame, [])
                              if item.get("end_to_end_policy_step_ms") not in (None, "")]
            full_times = [float(item["end_to_end_policy_step_ms"]) for item in
                          full_action_by_frame.get((dsid, sequence_id, frame), [])
                          if item.get("end_to_end_policy_step_ms") not in (None, "")]
            rows.append({
                "dataset_id": dsid, "scene_id": scene_id, "sequence_id": sequence_id,
                "frame": frame, "event_phase": event_phase, "policy": policy,
                "budget_regions": budget, "variant": "camera_cut_invalidation",
                "quality_rmse": float(quality["quality_rmse"]),
                "baseline_quality_rmse_mean": float(np.mean(base_values)) if base_values else None,
                "fullrun_quality_rmse_mean": float(np.mean(full_values)) if full_values else None,
                "quality_delta_vs_baseline": (float(quality["quality_rmse"]) - float(np.mean(base_values))
                                              if base_values else None),
                "baseline_end_to_end_wall_ms_mean": float(np.mean(baseline_times)) if baseline_times else None,
                "fullrun_end_to_end_wall_ms_mean": float(np.mean(full_times)) if full_times else None,
                "wall_delta_vs_baseline_ms": (float(action["end_to_end_policy_step_ms"]) -
                                              float(np.mean(baseline_times)) if baseline_times and
                                                                                action.get("end_to_end_policy_step_ms") not in (None, "") else None),
                "end_to_end_wall_ms": action.get("end_to_end_policy_step_ms"),
                "selected_region_ids": action.get("selected_region_ids", ""),
                "selected_region_count": len([x for x in str(action.get("selected_region_ids", "")).split(";") if x]),
                "camera_cut_detected": action.get("camera_cut_detected", False),
                "cache_invalidated_by_fullrun": action.get("cache_invalidated_by_fullrun", False),
                "action_mode": action.get("action_mode"),
                "hard_ms_deadline": None,
                "deadline_assessment": "not configured; latency comparisons are descriptive",
                "region_quota_overridden": _as_bool(action.get("cache_invalidated_by_fullrun")),
                "phase_status": phase_status.get("camera_cut_invalidation", {}).get("status", "NOT_RUN"),
                "timing_status": "exploratory synchronized host-wall; WDDM context attribution unavailable"
            })

    _write_csv(tables / "camera_cut_recovery_comparison.csv", rows)
    summaries: dict[tuple, list[dict]] = defaultdict(list)

    for row in rows:
        summaries[row['dataset_id'], row['scene_id'], row['sequence_id'], row['policy'], int(row['budget_regions'])].append(
            row,
        )

    summary_rows = []

    for key, group in sorted(summaries.items(), key=lambda item: tuple(map(str, item[0]))):
        def mean_available(field):
            values = [float(row[field]) for row in group if row.get(field) not in (None, "")]
            return float(np.mean(values)) if values else None

        summary_rows.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "policy": key[3], "budget_regions": key[4],
            "frames": len(group), "detected_cut_frames": sum(_as_bool(row.get("camera_cut_detected")) for row in group),
            "fullrun_invalidation_frames": sum(_as_bool(row.get("cache_invalidated_by_fullrun")) for row in group),
            "mean_quality_rmse_baseline": mean_available("baseline_quality_rmse_mean"),
            "mean_quality_rmse_invalidation": mean_available("quality_rmse"),
            "mean_quality_rmse_fullrun": mean_available("fullrun_quality_rmse_mean"),
            "mean_wall_ms_baseline": mean_available("baseline_end_to_end_wall_ms_mean"),
            "mean_wall_ms_invalidation": mean_available("end_to_end_wall_ms"),
            "mean_wall_ms_fullrun": mean_available("fullrun_end_to_end_wall_ms_mean"),
            "hard_frame_deadline_ms": None,
            "deadline_assessment": "not configured; report per-frame and long-run means without a deadline claim",
            "timing_status": "exploratory synchronized host-wall; WDDM context attribution unavailable"
        })

    _write_csv(tables / "camera_cut_recovery_summary.csv", summary_rows)
    detected = sorted(
        {(row['dataset_id'], int(row['frame'])) for row in rows if _as_bool(row.get('camera_cut_detected'))},
    )
    invalidated = sorted(
        {(row['dataset_id'], int(row['frame'])) for row in rows if _as_bool(row.get('cache_invalidated_by_fullrun'))},
    )
    return {
        "camera_cut_rows": rows, "camera_cut_summary_rows": summary_rows,
        "detected_cut_dataset_frames": detected,
        "invalidated_dataset_frames": invalidated
    }


def _unthresholded_frontier_table(
    exp_dir: Path,
    frame_gate_rows: list[dict],
    frame_quality: list[dict],
    action_rows: list[dict],
) -> list[dict]:
    """Export paired frame quality and all three costs without a chosen delta gate."""
    tables = exp_dir / "tables"

    if not frame_gate_rows:
        _write_csv(tables / "quality_cost_frontier_unthresholded.csv", [])
        return []

    minimum_scale = min(float(row["delta_scale"]) for row in frame_gate_rows)
    selected = [row for row in frame_gate_rows if float(row["delta_scale"]) == minimum_scale]
    rows = [
        {
            **row,
            "frontier_x_cost_ms": row["policy_cost_ms"],
            "frontier_y_independent_reference_rmse": row["policy_rmse"],
            "quality_gate_used_for_frontier": False,
            "reference_status": "VALIDATED_REFERENCE",
            "cost_status": (
                "EXPLORATORY_WALL_LATENCY"
                if row["cost_level"] == "measured_end_to_end_wall"
                else "GEOMETRIC_COST_MODEL_NOT_MEASURED_TIME"
            ),
        }
        for row in selected
    ]
    full_actions = {(
                        str(row.get("dataset_id")), str(row.get("sequence_id")),
                        int(row.get("frame", -1)), int(row.get("replicate", 1))
                    ): row
                    for row in action_rows if row.get("policy") == "FullRUN"}

    for quality in frame_quality:
        if quality.get("policy") != "FullRUN" or quality.get("quality_rmse") in (None, ""):
            continue

        key = (
            str(quality.get("dataset_id")), str(quality.get("sequence_id")),
            int(quality.get("frame", -1)), int(quality.get("replicate", 1))
        )
        action = full_actions.get(key)

        if not action or action.get("end_to_end_policy_step_ms") in (None, ""):
            continue

        for cost_level in (
                "ideal_pixel_proportional_model", "context_aware_area_model",
                "measured_end_to_end_wall"
        ):
            cost = float(action["end_to_end_policy_step_ms"])
            rows.append({
                "dataset_id": key[0], "scene_id": quality.get("scene_id"),
                "sequence_id": key[1], "frame": key[2],
                "time_phase": "FullRUN_reference", "policy": "FullRUN",
                "budget_regions": int(quality.get("budget_regions", 1)),
                "replicate": key[3], "delta_scale": None, "delta_rmse": None,
                "cost_level": cost_level, "policy_cost_ms": cost,
                "fullrun_cost_ms": cost, "policy_rmse": float(quality["quality_rmse"]),
                "fullrun_rmse": float(quality["quality_rmse"]),
                "quality_excess_rmse": 0.0, "selected_region_ids": action.get("selected_region_ids", ""),
                "frontier_x_cost_ms": cost,
                "frontier_y_independent_reference_rmse": float(quality["quality_rmse"]),
                "quality_gate_used_for_frontier": False,
                "reference_status": "VALIDATED_REFERENCE",
                "cost_status": ("EXPLORATORY_WALL_LATENCY" if cost_level == "measured_end_to_end_wall"
                                else "FULL_FRAME_NORMALIZATION_MODEL_NOT_GPU_TIME")
            })

    _write_csv(tables / "quality_cost_frontier_unthresholded.csv", rows)
    return rows


def _quality_fields(independent_reference: bool) -> tuple[str, str]:
    """Return the per-frame quality metric and the human-readable target label."""

    if independent_reference:
        return "quality_rmse", "independent high-SPP PathTracer reference"

    return "proxy_rmse", "same-frame Full OIDN proxy"


def _load_predictor_checkpoint(exp_dir: Path, phase_status: dict) -> tuple[dict | None, str | None]:
    model_path = exp_dir / "checkpoints" / "feature_predictor_model.json"

    if not model_path.is_file():
        return None, "FeaturePredictor model checkpoint is absent."

    try:
        payload = _read_json(model_path)

        if payload.get("schema") != "research_feature_predictor_v1" or not payload.get("fingerprint"):
            return None, "FeaturePredictor model checkpoint schema/fingerprint is invalid."

        RidgeFeaturePredictor.from_dict(payload["model"])

        for path_text, digest in payload.get("training_label_sha256", {}).items():
            path = Path(path_text)

            if not path.is_file() or sha256_file(path) != digest:
                return None, f"FeaturePredictor training oracle labels failed integrity validation: {path}"

        labels_path = Path(payload.get("training_labels_csv", ""))

        if (not labels_path.is_file() or
            sha256_file(labels_path) != payload.get("training_labels_csv_sha256")):
            return None, "FeaturePredictor training-label export failed integrity validation."

        expected = phase_status.get("feature_predictor", {}).get("model_sha256")

        if expected and sha256_file(model_path) != expected:
            return None, "FeaturePredictor checkpoint hash differs from the recorded phase hash."

        return payload, None
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return None, f"FeaturePredictor checkpoint could not be validated: {type(exc).__name__}: {exc}"


def _load_reporting_context(
    config: dict,
    metadata: dict,
    dataset_validation: dict,
) -> tuple[dict, dict]:
    """Load report protocols from current config and the run's immutable dataset snapshot.

    The manifest entry frozen in experiment metadata is the authoritative dataset
    record for this single-dataset run; the global catalog is not used as a fallback.
    Other dataset IDs are left unresolved rather than inferred from a cohort plan.
    """
    repo_root = Path(__file__).resolve().parents[3]
    diagnostics_path = repo_root / "configs" / "validation" / "diagnostics.yaml"

    try:
        diagnostics_config = yaml.safe_load(diagnostics_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Could not load diagnostics protocol {diagnostics_path}: {exc}") from exc

    if not isinstance(diagnostics_config, dict):
        raise ValueError(f"Diagnostics protocol must be a YAML mapping: {diagnostics_path}")

    dataset_metadata = metadata.get("dataset", {})

    if not isinstance(dataset_metadata, dict):
        dataset_metadata = {}

    stored_entry = dataset_metadata.get("manifest_entry")
    dataset_id = str(
        config.get('dataset_id')
        or dataset_metadata.get('dataset_id')
        or (stored_entry.get('dataset_id') if isinstance(stored_entry, dict) else '')
        or ''
    )

    if not dataset_id or not isinstance(stored_entry, dict):
        raise ValueError(
            "Report generation requires the run's stored dataset manifest_entry and dataset_id; the global catalog is not used as a fallback.",
        )

    entry = dict(stored_entry)

    for field in ("scene_id", "sequence_id", "reference_kind"):
        if not entry.get(field):
            value = dataset_metadata.get(field) or dataset_validation.get(field)

            if value is not None:
                entry[field] = value

    if not entry.get("resolution"):
        frames = dataset_validation.get("frames", [])

        if frames:
            color = frames[0].get("files", {}).get("color", {})

            if color.get("resolution"):
                entry["resolution"] = list(map(int, color["resolution"]))

    resolution = entry.get("resolution")

    if (not entry.get("scene_id") or not entry.get("sequence_id") or
        not isinstance(resolution, (list, tuple)) or len(resolution) != 2 or
        any(int(value) <= 0 for value in resolution)):
        raise ValueError(f"Stored dataset manifest_entry is incomplete for reporting: {dataset_id}")

    if "independent_reference_available" in dataset_validation:
        entry["independent_reference_available"] = bool(dataset_validation["independent_reference_available"])
    elif "independent_reference_available" in dataset_metadata:
        entry["independent_reference_available"] = bool(dataset_metadata["independent_reference_available"])
    else:
        raise ValueError(f"Validated reference status is missing for reporting dataset {dataset_id}")

    entry["resolution"] = list(map(int, resolution))
    return diagnostics_config, {dataset_id: entry}
