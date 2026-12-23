from collections import defaultdict
import csv
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
import numpy as np
from typing import cast

from ..core.io import atomic_write_json, sha256_file
from .reporting_common import _quality_read_rows, read_json, _write_csv


def _quality_state_context_key(row: dict) -> tuple:
    """Policy state tables include refresh budget in their action-context key."""
    return (
        str(row["state_schedule"]), str(row["state_sha256"]), int(row["frame"]),
        str(row["reference_variant"]), str(row["coverage_set"]), int(row["budget_regions"])
    )


def _quality_region_context_key(row: dict) -> tuple:
    """Per-region OIDN outputs are shared across budgets for a fixed cache/image context."""
    return (
        str(row["state_schedule"]), str(row["state_sha256"]), int(row["frame"]),
        str(row["reference_variant"]), str(row["coverage_set"])
    )


def _build_denoiser_error_decomposition_report(exp_dir: Path, phase_status: dict) -> dict:
    """Build paired same-action denoiser and regional-execution error diagnostics."""
    reports_dir = exp_dir / "reports"
    output_root = reports_dir / "denoiser_error_decomposition"
    tables_dir, figures_dir, metadata_dir = (output_root / name for name in
                                             ("tables", "figures", "metadata"))

    for folder in (tables_dir, figures_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    run_state_path = exp_dir / "checkpoints" / "run_state.json"
    run_state = read_json(run_state_path) if run_state_path.is_file() else {"units": {}, "phases": {}}
    quality_design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"
    quality_design = read_json(quality_design_path) if quality_design_path.is_file() else {}
    design_fingerprint = quality_design.get("design_fingerprint")

    def valid_attempt(attempt: dict) -> bool:
        if attempt.get("integrity_status") != "COMPLETE":
            return False

        for path_text, digest in attempt.get("artifact_sha256", {}).items():
            path = Path(path_text)

            if not path.is_file() or sha256_file(path) != digest:
                return False

        record = Path(attempt.get("record_path", ""))
        return record.is_file() and sha256_file(record) == attempt.get("record_sha256")

    valid_units: dict[tuple[str, str], tuple[Path, dict, dict, dict]] = {}

    for unit_key, unit in run_state.get("units", {}).items():
        if not unit_key.startswith("denoiser_error_decomposition:"):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if not valid_attempt(attempt):
                continue

            summary_path = Path(attempt["record_path"])
            summary = read_json(summary_path)

            if (summary.get("status") != "COMPLETE"
                or summary.get("quality_design_fingerprint") != design_fingerprint):
                continue

            key = (str(summary.get("dataset_id")), str(summary.get("sequence_id")))
            previous = valid_units.get(key)

            if previous is None or str(summary.get("captured_utc", "")) > str(previous[1].get("captured_utc", "")):
                valid_units[key] = (summary_path, summary, attempt, unit)

            break

    fullpatch_all_rows = []
    matched_rows: list[dict] = []
    transfer_rows: list[dict] = []
    optimal_rows: list[dict] = []
    overlap_rows: list[dict] = []
    policy_decomposition_rows: list[dict] = []
    visual_records: list[dict] = []
    anchor_summaries = []
    integrity_issues = []
    max_identity_residual = 0.0
    target_names = ("PerfectRepair", "FullRUNPatch", "RegionalOIDN48", "RegionalOIDN96")
    target_mse_fields = {
        "PerfectRepair": "E_PERFECT_MSE", "FullRUNPatch": "E_FULLPATCH_MSE",
        "RegionalOIDN48": "E_REGIONAL_48_MSE", "RegionalOIDN96": "E_REGIONAL_96_MSE"
    }
    oracle_selection_for_target = {
        "PerfectRepair": "PerfectRepairOracle", "FullRUNPatch": "FullRUNPatchOracle",
        "RegionalOIDN48": "RegionalOIDN48Oracle", "RegionalOIDN96": "RegionalOIDN96Oracle",
    }
    policy_source_names = ("Age", "Motion", "AgeMotion", "FeaturePredictor")
    valid_sequence_count = 0

    for (dataset_id, sequence_id), (summary_path, summary, attempt, _unit) in sorted(valid_units.items()):
        job_path = Path(attempt["attempt_dir"]) / "job.json"

        if not job_path.is_file():
            integrity_issues.append(f"Missing decomposition job for {dataset_id}/{sequence_id}")
            continue

        job = read_json(job_path)
        source_summary = Path(job.get("existing_quality_summary", ""))
        source_sha = job.get("source_sha256", {})

        if (not source_summary.is_file()
            or sha256_file(source_summary) != summary.get("source_quality_summary_sha256")):
            integrity_issues.append(f"Hash-invalid quality source summary for {dataset_id}/{sequence_id}")
            continue

        source_job_path = source_summary.parent / "job.json"

        if not source_job_path.is_file():
            integrity_issues.append(f"Missing original quality job for {dataset_id}/{sequence_id}")
            continue

        source_job = read_json(source_job_path)
        reference_seed_by_id = {
            str(item["id"]): item.get("fixed_seed")
            for item in source_job.get("reference_variants", [])}
        source_outputs = {Path(path).name: Path(path) for path in
                          read_json(source_summary).get("saved_outputs", [])}
        state_csv = source_outputs.get("quality_limit_state_metrics.csv")
        region_csv = source_outputs.get("quality_limit_region_metrics.csv")

        if not state_csv or not region_csv:
            integrity_issues.append(
                f"Missing validated state/region source tables for {dataset_id}/{sequence_id}",
            )
            continue

        source_halo_csv = source_outputs.get("quality_limit_halo_region_comparison.csv")
        source_metrics_hashes_ok = (
            source_halo_csv is not None
            and all(
            path.is_file() and source_sha.get(str(path.resolve())) == sha256_file(path)
            for path in (source_summary, state_csv, region_csv, source_halo_csv)
        )
        )

        if not source_metrics_hashes_ok:
            integrity_issues.append(f"A source quality artifact changed for {dataset_id}/{sequence_id}")
            continue

        fullpatch_csv = next(
            (Path(path) for path in summary.get('saved_outputs', []) if Path(path).name == 'denoiser_fullpatch_region_metrics.csv'),
            None,
        )

        if not fullpatch_csv or not fullpatch_csv.is_file():
            integrity_issues.append(f"Missing FullRUN Patch core errors for {dataset_id}/{sequence_id}")
            continue

        if attempt.get("artifact_sha256", {}).get(str(fullpatch_csv.resolve())) != sha256_file(fullpatch_csv):
            integrity_issues.append(f"FullRUN Patch CSV hash mismatch for {dataset_id}/{sequence_id}")
            continue

        anchor = summary.get("anchor_validation", {})
        row_validity = "VALIDATED_REFERENCE" if anchor.get("status") == "MATCHED" else "INCONCLUSIVE"
        anchor_summaries.append(
            {"dataset_id": dataset_id, "scene_id": summary.get("scene_id"), "sequence_id": sequence_id, **anchor},
        )

        with fullpatch_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            fullpatch_rows = list(csv.DictReader(stream))

        for row in fullpatch_rows:
            row["validity"] = row_validity

        fullpatch_all_rows.extend(fullpatch_rows)
        fullpatch_by_frame: dict[tuple[int, str, int], float] = {}

        for row in fullpatch_rows:
            fullpatch_by_frame[(
                int(row["frame"]), str(row["reference_variant"]),
                int(row["region_id"])
            )] = float(row["fullpatch_core_MSE"])

        with state_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            state_rows = list(csv.DictReader(stream))

        allowed_policies = {
            "AlwaysReuse", "Age", "Motion", "AgeMotion", "FeaturePredictor",
            "ClairvoyantOracleAtMostK"
        }
        contexts: dict[tuple, dict] = {}

        for row in state_rows:
            policy = str(row.get("policy"))

            if policy not in allowed_policies:
                continue

            common_key = _quality_state_context_key(row)
            halo = str(row["halo_each_side_pixels"])
            cell = contexts.setdefault(common_key, {}).setdefault(halo, {"policies": {}})

            if policy in cell["policies"]:
                integrity_issues.append(
                    f"Duplicate non-Random policy row: {dataset_id}/{sequence_id}/{common_key}/{halo}/{policy}",
                )
                continue

            cell["policies"][policy] = row

        region_data: dict[tuple, dict[int, dict]] = defaultdict(dict)

        with region_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("reference_variant") not in {"mean_128spp", "seed_a_64spp", "seed_b_64spp"}:
                    continue

                region_context_key = _quality_region_context_key(row)
                halo = str(row["halo_each_side_pixels"])
                region_data[(region_context_key, halo)][int(row["region_id"])] = {
                    "area": int(row["core_width"]) * int(row["core_height"]),
                    "reuse_mse": float(row["reuse_region_MSE"]),
                    "regional_mse": float(row["run_region_MSE"]),
                    "perfect_gain_global": float(row["perfect_repair_gain_contribution_global_MSE"]),
                    "actual_gain_global": float(row["actual_gain_contribution_global_MSE"]),
                    "core_x": int(row["core_x"]), "core_y": int(row["core_y"]),
                    "core_width": int(row["core_width"]), "core_height": int(row["core_height"]),
                }

        sequence_matched = 0

        for common_key, halo_cells in contexts.items():
            if "48" not in halo_cells or "96" not in halo_cells:
                integrity_issues.append(f"Unpaired halo context {dataset_id}/{sequence_id}/{common_key}")
                continue

            cell48, cell96 = halo_cells["48"], halo_cells["96"]
            policies48, policies96 = cell48["policies"], cell96["policies"]
            base = policies48.get("ClairvoyantOracleAtMostK") or policies48.get("AgeMotion")
            base96 = policies96.get("ClairvoyantOracleAtMostK") or policies96.get("AgeMotion")

            if base is None or base96 is None:
                integrity_issues.append(f"Missing base metrics for {dataset_id}/{sequence_id}/{common_key}")
                continue
            # Regional inference is budget-independent. The quality worker records
            # one per-core output per shared state/candidate set/halo, while the
            # policy state table repeats selections for K=1/4/8.
            region_context_key = common_key[:-1]
            common_region_key = (region_context_key, "48")
            regions48 = region_data.get(common_region_key, {})
            regions96 = region_data.get((region_context_key, "96"), {})

            if set(regions48) != set(regions96) or not regions48:
                integrity_issues.append(
                    f"Candidate IDs differ between halo values at {dataset_id}/{sequence_id}/{common_key}",
                )
                continue

            frame = common_key[2]
            reference_variant = common_key[3]
            coverage_set = common_key[4]
            budget = common_key[5]
            reference_key = (frame, reference_variant)
            e_reuse = float(base["E_REUSE_MSE"])
            e_fullrun = float(base["E_FULLRUN_MSE"])
            total_pixels = int(job["resolution"][0]) * int(job["resolution"][1])
            fullpatch_map = {rid: fullpatch_by_frame[(frame, reference_variant, rid)]
                             for rid in regions48 if (frame, reference_variant, rid) in fullpatch_by_frame}

            if set(fullpatch_map) != set(regions48):
                integrity_issues.append(
                    f"Missing FullRUN Patch core errors at {dataset_id}/{sequence_id}/{common_key}",
                )
                continue

            if abs(e_reuse - float(base96["E_REUSE_MSE"])) > 1e-12 * max(1.0, abs(e_reuse)):
                integrity_issues.append(
                    f"Matched halos do not share E_REUSE at {dataset_id}/{sequence_id}/{common_key}",
                )
                continue

            def parse_ids(value: str) -> list[int]:
                return [int(part) for part in str(value or "").split(";") if part.strip()]

            def select_oracle(target: str) -> list[int]:
                gains = {}

                for rid, data in regions48.items():
                    if target == "PerfectRepair":
                        target_mse = 0.0
                    elif target == "FullRUNPatch":
                        target_mse = fullpatch_map[rid]
                    elif target == "RegionalOIDN48":
                        target_mse = data["regional_mse"]
                    else:
                        target_mse = regions96[rid]["regional_mse"]

                    gains[rid] = (data["reuse_mse"] - target_mse) * data["area"] / total_pixels

                return [rid for rid in sorted(gains, key=lambda rid: (-gains[rid], rid))
                        if gains[rid] > 0.0][:budget]

            oracle_ids = {target: select_oracle(target) for target in target_names}
            saved_oracle_row = policies48["ClairvoyantOracleAtMostK"]
            saved_reg48 = set(parse_ids(saved_oracle_row.get("oidn_oracle_selected_region_ids", "")))
            saved_reg96 = set(parse_ids(policies96["ClairvoyantOracleAtMostK"].get("oidn_oracle_selected_region_ids", "")))

            for label, computed, saved in (
                    ("RegionalOIDN48", set(oracle_ids["RegionalOIDN48"]), saved_reg48),
                    ("RegionalOIDN96", set(oracle_ids["RegionalOIDN96"]), saved_reg96)
            ):
                saved_score = sum((regions48[rid]["reuse_mse"] -
                                   (regions48[rid]["regional_mse"] if label.endswith("48")
                                    else regions96[rid]["regional_mse"]))
                                  * regions48[rid]["area"] / total_pixels for rid in saved)
                best_score = sum((regions48[rid]["reuse_mse"] -
                                  (regions48[rid]["regional_mse"] if label.endswith("48")
                                   else regions96[rid]["regional_mse"]))
                                 * regions48[rid]["area"] / total_pixels for rid in computed)

                if best_score - saved_score > 1e-10 * max(1.0, abs(best_score)):
                    integrity_issues.append(
                        f"Saved {label} oracle is not optimal for its actual outputs at " f"{dataset_id}/{sequence_id}/{common_key}",
                    )

            source_selections = {f"{target}Oracle": ids for target, ids in oracle_ids.items()}
            context_result_by_source = {}
            policy_halo_matches = {}

            for policy in policy_source_names:
                row48 = policies48.get(policy)
                row96 = policies96.get(policy)

                if row48 is None or row96 is None:
                    continue

                ids48 = parse_ids(row48.get("selected_region_ids", ""))
                ids96 = parse_ids(row96.get("selected_region_ids", ""))
                policy_halo_matches[policy] = set(ids48) == set(ids96)
                source_selections[policy] = ids48

            for source, selected in source_selections.items():
                if len(selected) != len(set(selected)) or not set(selected).issubset(regions48):
                    integrity_issues.append(
                        f"Invalid matched region selection from {source} at " f"{dataset_id}/{sequence_id}/{common_key}",
                    )
                    continue

                def evaluate(target: str) -> float:
                    total = e_reuse

                    for rid in selected:
                        data = regions48[rid]

                        if target == "PerfectRepair":
                            target_mse = 0.0
                        elif target == "FullRUNPatch":
                            target_mse = fullpatch_map[rid]
                        elif target == "RegionalOIDN48":
                            target_mse = data["regional_mse"]
                        else:
                            target_mse = regions96[rid]["regional_mse"]

                        total += data["area"] * (target_mse - data["reuse_mse"]) / total_pixels

                    if total < -1e-10 * max(1.0, abs(e_reuse)):
                        raise ValueError(f"Negative composite MSE for {source}, {target}, {common_key}")

                    return max(0.0, total)

                errors = {target: evaluate(target) for target in target_names}
                differences = {
                    "D_DENOISER": errors["FullRUNPatch"] - errors["PerfectRepair"],
                    "D_REGIONAL_48": errors["RegionalOIDN48"] - errors["FullRUNPatch"],
                    "D_REGIONAL_96": errors["RegionalOIDN96"] - errors["FullRUNPatch"],
                    "D_TOTAL_48": errors["RegionalOIDN48"] - errors["PerfectRepair"],
                    "D_TOTAL_96": errors["RegionalOIDN96"] - errors["PerfectRepair"],
                    "D_REGIONAL_48_MINUS_96": errors["RegionalOIDN48"] - errors["RegionalOIDN96"],
                }
                identity48 = abs(differences['D_TOTAL_48'] - (differences['D_DENOISER'] + differences['D_REGIONAL_48']))
                identity96 = abs(differences['D_TOTAL_96'] - (differences['D_DENOISER'] + differences['D_REGIONAL_96']))
                max_identity_residual = max(max_identity_residual, identity48, identity96)

                if identity48 > 1e-10 or identity96 > 1e-10:
                    integrity_issues.append(
                        f"Paired identity failed at {dataset_id}/{sequence_id}/{common_key}/{source}",
                    )

                matched = {
                    "dataset_id": dataset_id, "scene_id": summary.get("scene_id"), "sequence_id": sequence_id,
                    "state_schedule": common_key[0], "state_sha256": common_key[1], "frame": frame,
                    "reference_variant": reference_variant,
                    "reference_fixed_seed": reference_seed_by_id.get(reference_variant),
                    "coverage_set": coverage_set,
                    "budget_regions": budget, "selection_source": source,
                    "selected_region_ids": ";".join(map(str, selected)),
                    "selected_region_count": len(selected),
                    "selected_output_pixels": sum(regions48[rid]["area"] for rid in selected),
                    "candidate_region_count": len(regions48),
                    "validity": row_validity,
                    "policy_selection_same_at_both_halos": policy_halo_matches.get(source),
                    "E_REUSE_MSE": e_reuse, "E_FULLRUN_MSE": e_fullrun,
                    "E_PERFECT_MSE": errors["PerfectRepair"],
                    "E_FULLPATCH_MSE": errors["FullRUNPatch"],
                    "E_REGIONAL_48_MSE": errors["RegionalOIDN48"],
                    "E_REGIONAL_96_MSE": errors["RegionalOIDN96"],
                    **differences, "identity_residual_48": identity48,
                    "identity_residual_96": identity96,
                }
                matched_rows.append(matched)
                context_result_by_source[source] = matched
                source_selections[source] = list(selected)

                if source.endswith("Oracle"):
                    optimal_rows.append({
                        "dataset_id": dataset_id, "scene_id": summary.get("scene_id"),
                        "sequence_id": sequence_id, "state_schedule": common_key[0],
                        "state_sha256": common_key[1], "frame": frame,
                        "reference_variant": reference_variant,
                        "reference_fixed_seed": reference_seed_by_id.get(reference_variant),
                        "coverage_set": coverage_set,
                        "budget_regions": budget, "optimized_variant": source.removesuffix("Oracle"),
                        "validity": row_validity,
                        "selected_region_ids": ";".join(map(str, selected)),
                        "selected_region_count": len(selected),
                        "E_PERFECT_MSE": errors["PerfectRepair"],
                        "E_FULLPATCH_MSE": errors["FullRUNPatch"],
                        "E_REGIONAL_48_MSE": errors["RegionalOIDN48"],
                        "E_REGIONAL_96_MSE": errors["RegionalOIDN96"],
                    })

            oracle_sources = [
                "PerfectRepairOracle", "FullRUNPatchOracle",
                "RegionalOIDN48Oracle", "RegionalOIDN96Oracle"
            ]
            selection_rows_by_source = context_result_by_source

            for left_index, left_source in enumerate(oracle_sources):
                for right_source in oracle_sources[left_index + 1:]:
                    left_set, right_set = (set(source_selections[left_source]), set(source_selections[right_source]))
                    union = left_set | right_set
                    overlap_rows.append({
                        "scene_id": summary.get("scene_id"), "sequence_id": sequence_id,
                        "state_schedule": common_key[0], "state_sha256": common_key[1],
                        "frame": frame, "reference_variant": reference_variant,
                        "reference_fixed_seed": reference_seed_by_id.get(reference_variant),
                        "coverage_set": coverage_set, "budget_regions": budget,
                        "validity": row_validity,
                        "selection_a": left_source, "selection_b": right_source,
                        "selected_region_jaccard": len(left_set & right_set) / len(union) if union else 1.0,
                        "exact_selection_match": left_set == right_set,
                    })

            opt_mse = {target: selection_rows_by_source[source][target_mse_fields[target]]
                       for target, source in oracle_selection_for_target.items()
                       if source in selection_rows_by_source}

            for source in oracle_sources:
                result = selection_rows_by_source.get(source)

                if result is None:
                    continue

                for target in target_names:
                    actual = float(result[target_mse_fields[target]])
                    baseline = float(opt_mse[target])
                    regret = actual - baseline
                    tolerance = 1e-10 * max(1.0, abs(actual), abs(baseline))

                    if regret < -tolerance:
                        integrity_issues.append(
                            f"Selection-transfer regret is negative for {source}->{target} " f"at {dataset_id}/{sequence_id}/{common_key}",
                        )

                    transfer_rows.append({
                        "dataset_id": dataset_id, "scene_id": summary.get("scene_id"),
                        "sequence_id": sequence_id, "state_schedule": common_key[0],
                        "state_sha256": common_key[1], "frame": frame,
                        "reference_variant": reference_variant,
                        "reference_fixed_seed": reference_seed_by_id.get(reference_variant),
                        "coverage_set": coverage_set,
                        "budget_regions": budget, "selection_source": source,
                        "validity": row_validity,
                        "evaluation_variant": target, "selected_region_ids": result["selected_region_ids"],
                        "global_mse": actual, "same_variant_oracle_mse": baseline,
                        "selection_regret_MSE": max(0.0, regret) if regret >= -tolerance else regret,
                        "is_own_variant_optimum": source == oracle_selection_for_target[target],
                    })

            policy_result_by_name = {row["selection_source"]: row for row in matched_rows[-len(source_selections):]}

            for policy in policy_source_names:
                result = policy_result_by_name.get(policy)

                if result is None:
                    continue

                support_floor = float(base["E_PERFECT_SUPPORT_MSE"])
                best_perfect_k = float(base["E_PERFECT_K_MSE"])
                perfect_for_policy = float(result["E_PERFECT_MSE"])
                refresh_for_policy = perfect_for_policy - support_floor
                d_denoiser = float(result["D_DENOISER"])

                for halo, target in ((48, "RegionalOIDN48"), (96, "RegionalOIDN96")):
                    e_regional = float(result[f"E_REGIONAL_{halo}_MSE"])
                    d_regional = e_regional - float(result["E_FULLPATCH_MSE"])
                    oracle_result = policy_result_by_name.get(f"RegionalOIDN{halo}Oracle")
                    oracle_mse = float(oracle_result[f"E_REGIONAL_{halo}_MSE"]) if oracle_result else None
                    gap = e_regional - oracle_mse if oracle_mse is not None else None
                    policy_decomposition_rows.append({
                        "dataset_id": dataset_id, "scene_id": summary.get("scene_id"),
                        "sequence_id": sequence_id, "state_schedule": common_key[0],
                        "state_sha256": common_key[1], "frame": frame,
                        "reference_variant": reference_variant,
                        "reference_fixed_seed": reference_seed_by_id.get(reference_variant),
                        "coverage_set": coverage_set, "validity": row_validity,
                        "budget_regions": budget, "policy": policy, "halo_each_side_pixels": halo,
                        "support_floor_E_PERFECT_SUPPORT_MSE": support_floor,
                        "best_possible_refresh_quota_increment_MSE": max(0.0, best_perfect_k - support_floor),
                        "selected_set_refresh_increment_MSE": max(0.0, refresh_for_policy),
                        "fullframe_denoiser_residual_MSE": d_denoiser,
                        "regional_execution_effect_MSE": d_regional,
                        "E_REGIONAL_POLICY_MSE": e_regional,
                        "policy_selection_gap_vs_variant_oracle_MSE": max(0.0, gap)
                        if gap is not None and gap >= -1e-10 else gap,
                        "policy_component_reconstruction_MSE": support_floor + refresh_for_policy
                                                               + d_denoiser + d_regional,
                        "component_identity_abs_residual_MSE": abs(e_regional - (support_floor + refresh_for_policy + d_denoiser + d_regional)),
                        "policy_gap_is_additive_component": False,
                    })

            sequence_matched += 1

        valid_sequence_count += int(sequence_matched > 0)

        for sample_record in summary.get("visual_sample_records", []):
            sample_file = next(
                (Path(path) for path in summary.get('sample_outputs', []) if f"frame{sample_record.get('frame')}_" in Path(path).name),
                None,
            )

            if (
                sample_file
                and sample_file.is_file()
                and attempt.get("artifact_sha256", {}).get(str(sample_file.resolve())) == sha256_file(sample_file)
            ):
                visual_records.append({
                    **sample_record, "dataset_id": dataset_id,
                    "scene_id": summary.get("scene_id"),
                    "sequence_id": sequence_id,
                    "sample_path": str(sample_file.resolve()),
                    "sample_sha256": sha256_file(sample_file),
                    "worker_status": sample_record.get("validity", "INCONCLUSIVE")
                })
            else:
                integrity_issues.append(
                    f"Missing or hash-invalid visual sample for {dataset_id}/{sequence_id}/" f"frame{sample_record.get('frame')}",
                )

    _write_csv(tables_dir / "denoiser_fullpatch_region_metrics.csv", fullpatch_all_rows)
    _write_csv(tables_dir / "denoiser_matched_selection_results.csv", matched_rows)
    _write_csv(tables_dir / "denoiser_independent_oracle_optima.csv", optimal_rows)
    _write_csv(tables_dir / "denoiser_oracle_selection_overlap.csv", overlap_rows)
    _write_csv(tables_dir / "denoiser_oracle_selection_transfer.csv", transfer_rows)
    _write_csv(tables_dir / "denoiser_scene_error_decomposition.csv", policy_decomposition_rows)
    _write_csv(tables_dir / "denoiser_visual_sample_metadata.csv", visual_records)
    _write_csv(tables_dir / "denoiser_anchor_validation.csv", anchor_summaries)

    def summarize(
        rows: list[dict],
        key_fields: tuple[str, ...],
        value_fields: tuple[str, ...],
    ) -> list[dict]:
        groups: dict[tuple, list[dict]] = defaultdict(list)

        for row in rows:
            groups[tuple(row.get(key) for key in key_fields)].append(row)

        result = []

        for key, values in groups.items():
            output = dict(zip(key_fields, key))
            output["matched_state_count"] = len(values)
            validities = {str(item.get("validity")) for item in values if item.get("validity")}
            output["validity"] = ("VALIDATED_REFERENCE" if validities == {"VALIDATED_REFERENCE"}
                                  else "INCONCLUSIVE")

            for field in value_fields:
                nums = [float(item[field]) for item in values if item.get(field) not in (None, "")
                        and np.isfinite(float(item[field]))]
                output[f"mean_{field}"] = float(np.mean(nums)) if nums else None
                output[f"between_state_sd_{field}"] = float(np.std(nums, ddof=1)) if len(nums) > 1 else None

            result.append(output)

        return result

    trajectory_keys = (
        "scene_id", "sequence_id", "coverage_set", "budget_regions",
        "reference_variant", "reference_fixed_seed", "selection_source"
    )
    matched_values = (
        "E_REUSE_MSE", "E_FULLRUN_MSE", "E_PERFECT_MSE", "E_FULLPATCH_MSE",
        "E_REGIONAL_48_MSE", "E_REGIONAL_96_MSE", "D_DENOISER", "D_REGIONAL_48",
        "D_REGIONAL_96", "D_TOTAL_48", "D_TOTAL_96", "D_REGIONAL_48_MINUS_96",
        "identity_residual_48", "identity_residual_96"
    )
    matched_trajectory = summarize(matched_rows, trajectory_keys, matched_values)
    _write_csv(tables_dir / "denoiser_matched_trajectory_summary.csv", matched_trajectory)
    scene_keys = (
        "scene_id", "coverage_set", "budget_regions", "reference_variant",
        "reference_fixed_seed", "selection_source"
    )
    scene_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in matched_trajectory:
        scene_groups[tuple(row.get(key) for key in scene_keys)].append(row)

    matched_scene = []

    for key, trajectories in scene_groups.items():
        row = dict(zip(scene_keys, key))
        row["trajectory_count"] = len(trajectories)
        row["validity"] = ("VALIDATED_REFERENCE" if all((item.get('validity') == 'VALIDATED_REFERENCE' for item in trajectories)) else "INCONCLUSIVE")
        row["trajectory_ids"] = ";".join(sorted(str(item["sequence_id"]) for item in trajectories))

        for field in matched_values:
            nums = [float(item[f"mean_{field}"]) for item in trajectories
                    if item.get(f"mean_{field}") not in (None, "")]
            row[f"scene_mean_{field}"] = float(np.mean(nums)) if nums else None
            row[f"between_trajectory_sd_{field}"] = float(np.std(nums, ddof=1)) if len(nums) > 1 else None

        matched_scene.append(row)

    _write_csv(tables_dir / "denoiser_matched_scene_summary.csv", matched_scene)

    transfer_keys = (
        "scene_id", "sequence_id", "coverage_set", "budget_regions", "reference_variant",
        "reference_fixed_seed", "selection_source", "evaluation_variant", "is_own_variant_optimum"
    )
    transfer_trajectory = summarize(
        transfer_rows,
        transfer_keys,
        ('global_mse', 'same_variant_oracle_mse', 'selection_regret_MSE'),
    )
    _write_csv(tables_dir / "denoiser_transfer_trajectory_summary.csv", transfer_trajectory)
    transfer_scene_keys = (
        "scene_id", "coverage_set", "budget_regions", "reference_variant",
        "reference_fixed_seed", "selection_source", "evaluation_variant", "is_own_variant_optimum"
    )
    transfer_scene_groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in transfer_trajectory:
        transfer_scene_groups[tuple(row.get(key) for key in transfer_scene_keys)].append(row)

    transfer_scene = []

    for key, trajectories in transfer_scene_groups.items():
        row = dict(zip(transfer_scene_keys, key))
        row["trajectory_count"] = len(trajectories)
        row["validity"] = ("VALIDATED_REFERENCE" if all((item.get('validity') == 'VALIDATED_REFERENCE' for item in trajectories)) else "INCONCLUSIVE")
        row["trajectory_ids"] = ";".join(sorted(str(item["sequence_id"]) for item in trajectories))

        for field in ("global_mse", "same_variant_oracle_mse", "selection_regret_MSE"):
            values = [float(item[f"mean_{field}"]) for item in trajectories if item.get(f"mean_{field}") is not None]
            row[f"scene_mean_{field}"] = float(np.mean(values)) if values else None

        transfer_scene.append(row)

    _write_csv(tables_dir / "denoiser_transfer_scene_summary.csv", transfer_scene)

    overlap_trajectory = summarize(overlap_rows,
        (
            "scene_id", "sequence_id", "coverage_set", "budget_regions", "reference_variant",
            "reference_fixed_seed", "selection_a", "selection_b"
        ),
        ("selected_region_jaccard",))
    _write_csv(tables_dir / "denoiser_selection_overlap_trajectory_summary.csv", overlap_trajectory)

    policy_trajectory = summarize(policy_decomposition_rows,
        (
            "scene_id", "sequence_id", "coverage_set", "budget_regions", "reference_variant",
            "reference_fixed_seed", "policy", "halo_each_side_pixels"
        ),
        (
            "support_floor_E_PERFECT_SUPPORT_MSE", "best_possible_refresh_quota_increment_MSE",
            "selected_set_refresh_increment_MSE", "fullframe_denoiser_residual_MSE",
            "regional_execution_effect_MSE", "E_REGIONAL_POLICY_MSE",
            "policy_selection_gap_vs_variant_oracle_MSE", "component_identity_abs_residual_MSE"
        ))
    _write_csv(tables_dir / "denoiser_policy_decomposition_trajectory_summary.csv", policy_trajectory)
    policy_scene_groups: dict[tuple, list[dict]] = defaultdict(list)
    policy_scene_keys = (
        "scene_id", "coverage_set", "budget_regions", "reference_variant",
        "reference_fixed_seed", "policy", "halo_each_side_pixels"
    )

    for row in policy_trajectory:
        policy_scene_groups[tuple(row.get(key) for key in policy_scene_keys)].append(row)

    policy_scene = []

    for key, trajectories in policy_scene_groups.items():
        row = dict(zip(policy_scene_keys, key))
        row["trajectory_count"] = len(trajectories)
        row["validity"] = ("VALIDATED_REFERENCE" if all((item.get('validity') == 'VALIDATED_REFERENCE' for item in trajectories)) else "INCONCLUSIVE")
        row["trajectory_ids"] = ";".join(sorted(str(item["sequence_id"]) for item in trajectories))

        for field in (
                "support_floor_E_PERFECT_SUPPORT_MSE", "best_possible_refresh_quota_increment_MSE",
                "selected_set_refresh_increment_MSE", "fullframe_denoiser_residual_MSE",
                "regional_execution_effect_MSE", "E_REGIONAL_POLICY_MSE",
                "policy_selection_gap_vs_variant_oracle_MSE", "component_identity_abs_residual_MSE"
        ):
            values = [float(item[f"mean_{field}"]) for item in trajectories if item.get(f"mean_{field}") is not None]
            row[f"scene_mean_{field}"] = float(np.mean(values)) if values else None
            row[f"between_trajectory_sd_{field}"] = float(np.std(values, ddof=1)) if len(values) > 1 else None

        policy_scene.append(row)

    _write_csv(tables_dir / "denoiser_policy_decomposition_scene_summary.csv", policy_scene)

    reference_sensitivity = [row for row in matched_trajectory
                             if row.get("selection_source") == "AgeMotion"
                             and row.get("coverage_set") == "full_grid"
                             and str(row.get("budget_regions")) == "8"]
    _write_csv(tables_dir / "denoiser_reference_sensitivity.csv", reference_sensitivity)
    reference_sign_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)

    for row in reference_sensitivity:
        reference_sign_groups[(row["scene_id"], row["sequence_id"], "D_REGIONAL_48")].append(row)
        reference_sign_groups[(row["scene_id"], row["sequence_id"], "D_REGIONAL_96")].append(row)

    reference_sign_consistency = {}

    for (scene, sequence, effect), rows in reference_sign_groups.items():
        signs_by_reference = {str(row["reference_variant"]): int(np.sign(float(row[f"mean_{effect}"])))
                              for row in rows}
        signs = set(signs_by_reference.values())
        reference_sign_consistency[f"{scene}/{sequence}/{effect}"] = {
            "same_sign_across_references": len(signs) == 1,
            "same_sign_across_individual_seeds": (
                len({signs_by_reference.get("seed_a_64spp"), signs_by_reference.get("seed_b_64spp")}) == 1
                and "seed_a_64spp" in signs_by_reference and "seed_b_64spp" in signs_by_reference),
            "reference_count": len(rows), "signs": sorted(signs),
            "sign_by_reference": signs_by_reference,
        }

    reference_consistent_48 = sum(
        value['same_sign_across_references']
        for key, value in reference_sign_consistency.items()
        if key.endswith('D_REGIONAL_48')
    )
    reference_consistent_96 = sum(
        value['same_sign_across_references']
        for key, value in reference_sign_consistency.items()
        if key.endswith('D_REGIONAL_96')
    )
    reference_seed_consistent_48 = sum(
        value['same_sign_across_individual_seeds']
        for key, value in reference_sign_consistency.items()
        if key.endswith('D_REGIONAL_48')
    )
    reference_seed_consistent_96 = sum(
        value['same_sign_across_individual_seeds']
        for key, value in reference_sign_consistency.items()
        if key.endswith('D_REGIONAL_96')
    )

    figure_records = []
    report_status = str(phase_status.get("denoiser_error_decomposition", {}).get("status", "NOT_RUN"))
    identity_ok = max_identity_residual <= 1e-10
    anchor_ok = (len(anchor_summaries) == 6 and all(row.get("status") == "MATCHED" for row in anchor_summaries))
    status_text = (
        "VALIDATED_REFERENCE"
        if report_status == "VALIDATED_REFERENCE" and identity_ok and anchor_ok
           and valid_sequence_count == 6 and not integrity_issues
        else ("INCONCLUSIVE" if valid_units else "BLOCKED")
    )
    common_metadata = {
        "experiment_id": exp_dir.name, "quality_design_fingerprint": design_fingerprint,
        "status": status_text,
        "reference": "two independent 64-SPP PathTracer seeds and their registered exact mean; not exact ground truth",
        "metric": "global pixel-weighted linear RGB HDR MSE",
        "cost_status": "not measured; no GPU profiling in this phase",
        "source_quality_validation": run_state.get("phases", {}).get("quality_limit_validation", {}).get("status"),
    }

    def save_chart(
        name: str,
        title: str,
        rows: list[dict],
        draw,
        width: float = 8.4,
        height: float = 4.4,
    ) -> None:
        source_path = tables_dir / f"denoiser_{name}_source.csv"
        _write_csv(source_path, rows)
        fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)

        if rows:
            draw(fig, ax)
        else:
            ax.text(.5, .5, "No valid paired observations", ha="center", va="center", transform=ax.transAxes)

        fig.suptitle(title)
        output_paths = {}

        for suffix, dpi in (("pdf", None), ("svg", None), ("png", 300)):
            path = figures_dir / f"denoiser_{name}.{suffix}"
            kwargs = {"bbox_inches": "tight"}

            if dpi:
                kwargs["dpi"] = dpi

            fig.savefig(path, **kwargs)
            output_paths[suffix] = str(path.resolve())

        plt.close(fig)
        metadata_path = metadata_dir / f"denoiser_{name}.json"
        experimental_units = sorted(
            {str(row.get('sequence_id')) for row in rows if row.get('sequence_id')}
            | {
                part
                for row in rows
                for part in str(row.get('trajectory_ids', '')).split(';')
                if part
            }
        )

        atomic_write_json(metadata_path, {
            **common_metadata, "figure": name, "source_csv": str(source_path.resolve()),
            "source_csv_sha256": sha256_file(source_path),
            "source_record_count": len(rows), "experimental_unit_level": "trajectory-level or higher",
            "experimental_units": experimental_units,
            "state_sha256_values": sorted({str(row.get('state_sha256')) for row in rows if row.get('state_sha256')}),
            "outputs": output_paths,
            "output_sha256": {key: sha256_file(Path(path)) for key, path in output_paths.items()},
        })
        figure_records.append({
            "name": name, "source_csv": str(source_path.resolve()),
            "metadata": str(metadata_path.resolve()), "outputs": output_paths,
            "status": status_text
        })

    main_matched = [row for row in matched_trajectory
                    if row.get("selection_source") == "RegionalOIDN48Oracle"
                    and row.get("coverage_set") == "full_grid"
                    and str(row.get("budget_regions")) == "8"
                    and row.get("reference_variant") == "mean_128spp"]

    def draw_matched_quality(fig, ax):
        scenes = sorted({row["scene_id"] for row in main_matched})
        axes = fig.subplots(1, max(1, len(scenes)), squeeze=False)[0]
        ax.remove()
        fig.set_size_inches(12.2, 4.0)
        labels = ("PerfectRepair", "FullRUNPatch", "RegionalOIDN48", "RegionalOIDN96")
        fields = ("mean_E_PERFECT_MSE", "mean_E_FULLPATCH_MSE", "mean_E_REGIONAL_48_MSE", "mean_E_REGIONAL_96_MSE")

        for axis, scene in zip(axes, scenes):
            for trajectory in sorted({row["sequence_id"] for row in main_matched if row["scene_id"] == scene}):
                row = next(r for r in main_matched if r["scene_id"] == scene and r["sequence_id"] == trajectory)
                axis.plot(labels, [float(row[field]) for field in fields], marker="o", label=trajectory)

            axis.set_title(scene)
            axis.set_ylabel("Global linear RGB HDR MSE")
            axis.tick_params(axis="x", rotation=35)
            axis.grid(True, alpha=.25)
            axis.legend(fontsize=7)

    save_chart("matched_variant_quality", "Update variants on identical selected cores",
        main_matched, draw_matched_quality,
        12.2, 4.0)

    def draw_error_components(fig, ax):
        axes = fig.subplots(1, 2, squeeze=False)[0]
        ax.remove()
        fig.set_size_inches(11, 4.2)
        scenes = sorted({row["scene_id"] for row in main_matched})
        den = []
        reg48 = []
        reg96 = []

        for scene in scenes:
            values = [row for row in main_matched if row["scene_id"] == scene]
            den.append(np.mean([float(r["mean_D_DENOISER"]) for r in values]))
            reg48.append(np.mean([float(r["mean_D_REGIONAL_48"]) for r in values]))
            reg96.append(np.mean([float(r["mean_D_REGIONAL_96"]) for r in values]))

        indices = np.arange(len(scenes))
        width = .26
        axes[0].bar(indices - width, den, width, label="Full-frame denoiser error")
        axes[0].bar(indices, reg48, width, label="Regional effect, halo 48")
        axes[0].bar(indices + width, reg96, width, label="Regional effect, halo 96")
        axes[0].axhline(0, color="black", linewidth=.8)
        axes[0].set_xticks(indices, scenes)
        axes[0].set_ylabel("MSE increment vs PerfectRepair")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, axis="y", alpha=.25)

        for scene in scenes:
            values = [row for row in main_matched if row["scene_id"] == scene]
            axes[1].scatter(
                [scene] * len(values),
                [float(r['mean_D_REGIONAL_48_MINUS_96']) for r in values],
                alpha=0.7,
                label=scene,
            )

        axes[1].axhline(0, color="black", linewidth=.8)
        axes[1].set_ylabel("Regional 48 MSE â’ Regional 96 MSE")
        axes[1].set_xlabel("Scene (trajectory means)")
        axes[1].grid(True, axis="y", alpha=.25)

    save_chart("denoiser_vs_regional_error", "Full-frame denoiser error and regional processing effect",
        main_matched, draw_error_components,
        11, 4.2)

    def draw_halo_matched(fig, ax):
        sequences = sorted({row["sequence_id"] for row in main_matched})

        for sequence in sequences:
            row = next(r for r in main_matched if r["sequence_id"] == sequence)
            ax.plot(
                [48, 96],
                [float(row['mean_D_REGIONAL_48']), float(row['mean_D_REGIONAL_96'])],
                marker='o',
                label=f"{row['scene_id']} Â· {sequence}",
            )

        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks([48, 96])
        ax.set_xlabel("Halo per side (px)")
        ax.set_ylabel("Regional MSE â’ FullRUN Patch MSE")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=7)

    save_chart("matched_halo_sensitivity", "Halo sensitivity with fixed selected region IDs",
        main_matched, draw_halo_matched)

    transfer_plot = [row for row in transfer_scene
                     if row.get("coverage_set") == "full_grid" and str(row.get("budget_regions")) == "8"
                     and row.get("reference_variant") == "mean_128spp"]

    def draw_transfer(fig, ax):
        scenes = sorted({row["scene_id"] for row in transfer_plot})
        axes = fig.subplots(1, max(1, len(scenes)), squeeze=False)[0]
        ax.remove()
        sources = ["PerfectRepairOracle", "FullRUNPatchOracle", "RegionalOIDN48Oracle", "RegionalOIDN96Oracle"]
        targets = list(target_names)
        fig.set_size_inches(13, 4.4)

        for axis, scene in zip(axes, scenes):
            matrix = np.full((len(sources), len(targets)), np.nan)

            for i, source in enumerate(sources):
                for j, target in enumerate(targets):
                    records = [row for row in transfer_plot if row["scene_id"] == scene
                               and row["selection_source"] == source and row["evaluation_variant"] == target]

                    if records:
                        matrix[i, j] = float(np.mean([float(row['scene_mean_selection_regret_MSE']) for row in records]))

            finite = matrix[np.isfinite(matrix)]
            vmax = float(np.max(finite)) if finite.size else 1.0
            im = axis.imshow(matrix, cmap="viridis", vmin=0, vmax=max(vmax, 1e-15), aspect="auto")
            axis.set_xticks(range(len(targets)), targets, rotation=35, ha="right")
            axis.set_yticks(range(len(sources)), sources)
            axis.set_title(f"{scene}: MSE regret")

            for i in range(len(sources)):
                for j in range(len(targets)):
                    if np.isfinite(matrix[i, j]):
                        axis.text(
                            j,
                            i,
                            f'{matrix[i, j]:.2g}',
                            ha='center',
                            va='center',
                            fontsize=7,
                            color='white' if matrix[i, j] > vmax * 0.45 else 'black',
                        )

            fig.colorbar(im, ax=axis, fraction=.046, pad=.04)

    save_chart("oracle_selection_transfer_matrix", "Oracle selection transfer regret by scene",
        transfer_plot, draw_transfer,
        13, 4.4)

    decomp_plot = [row for row in policy_scene
                   if row.get("policy") == "AgeMotion" and row.get("coverage_set") == "full_grid"
                   and str(row.get("budget_regions")) == "8" and row.get("reference_variant") == "mean_128spp"
                   and str(row.get("halo_each_side_pixels")) == "48"]

    def draw_scene_decomposition(fig, ax):
        scenes = sorted({row["scene_id"] for row in decomp_plot})
        axes = fig.subplots(1, max(1, len(scenes)), squeeze=False)[0]
        ax.remove()
        fields = (
            "support_floor_E_PERFECT_SUPPORT_MSE", "selected_set_refresh_increment_MSE",
            "fullframe_denoiser_residual_MSE", "regional_execution_effect_MSE"
        )
        labels = (
            "Support floor", "Refresh omission for AgeMotion set", "Full-frame denoiser residual",
            "Regional execution effect"
        )
        fig.set_size_inches(13, 4.3)

        for axis, scene in zip(axes, scenes):
            row = next(r for r in decomp_plot if r["scene_id"] == scene)
            values = [float(row[f"scene_mean_{field}"]) for field in fields]
            axis.bar(np.arange(len(values)), values, color=("#4477AA", "#EE6677", "#228833", "#AA3377"))
            axis.axhline(0, color="black", linewidth=.8)
            axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
            axis.set_title(scene)
            axis.set_ylabel("Linear RGB HDR MSE component")
            axis.grid(True, axis="y", alpha=.25)

    save_chart("scene_error_decomposition", "Scene-wise error components for AgeMotion (full grid, K=8)",
        decomp_plot, draw_scene_decomposition,
        13, 4.3)

    budget_plot = [row for row in matched_scene
                   if row.get("selection_source") == "AgeMotion" and row.get("coverage_set") == "full_grid"
                   and row.get("reference_variant") == "mean_128spp"]

    def draw_budget(fig, ax):
        scenes = sorted({row["scene_id"] for row in budget_plot})
        axes = fig.subplots(1, max(1, len(scenes)), squeeze=False)[0]
        ax.remove()
        fig.set_size_inches(12.4, 4.2)

        for axis, scene in zip(axes, scenes):
            values = sorted(
                (row for row in budget_plot if row['scene_id'] == scene),
                key=lambda row: int(row['budget_regions']),
            )
            x = [int(row["budget_regions"]) for row in values]

            for field, label, marker in (
                    ("scene_mean_E_PERFECT_MSE", "Perfect Repair", "o"),
                    ("scene_mean_E_FULLPATCH_MSE", "FullRUN Patch", "s"),
                    ("scene_mean_E_REGIONAL_48_MSE", "Regional 48", "^"),
                    ("scene_mean_E_REGIONAL_96_MSE", "Regional 96", "D")
            ):
                axis.plot(x, [float(row[field]) for row in values], marker=marker, label=label)

            axis.set_title(scene)
            axis.set_xticks([1, 4, 8])
            axis.set_xlabel("K refreshed cores")
            axis.set_ylabel("Global linear RGB HDR MSE")
            axis.grid(True, alpha=.25)
            axis.legend(fontsize=7)

    save_chart("refresh_budget_sensitivity", "Matched variant quality across refresh budgets",
        budget_plot, draw_budget,
        12.4, 4.2)

    visual_figure_records = []

    for record in visual_records:
        if record.get("worker_status") != "VALIDATED_REFERENCE":
            continue

        sample_path = Path(record["sample_path"])

        try:
            with np.load(sample_path) as data:
                images = {key: data[key].copy() for key in data.files}
        except (OSError, ValueError):
            continue

        reference = images["reference_mean"].astype(np.float64)
        luminance = np.maximum(0.0, reference[..., 0] * .2126 + reference[..., 1] * .7152 + reference[..., 2] * .0722)
        percentile = float(np.percentile(luminance, 99.5)) if luminance.size else 1.0
        exposure = 0.9 / percentile if percentile > 1e-20 else 1.0
        method_order = (
            ("fullrun", "FullRUN"), ("always_reuse", "AlwaysReuse"),
            ("perfect_repair", "Perfect Repair"), ("fullrun_patch", "FullRUN Patch"),
            ("regional_oidn_48", "Regional OIDN 48"), ("regional_oidn_96", "Regional OIDN 96")
        )
        errors = [images[f"error_mse_{key}"].astype(np.float64) for key, _ in method_order]
        positive = (
            np.concatenate([value[value > 0] for value in errors if np.any(value > 0)])
            if errors
            else np.array([1e-12])
        )
        error_vmax = max(float(np.max(positive)), 1e-12)
        error_vmin = max(float(np.min(positive)), error_vmax * 1e-6, 1e-12)

        def tone_map(image):
            linear = np.maximum(0.0, image.astype(np.float64) * exposure)
            mapped = linear / (1.0 + linear)
            return np.clip(
                np.where(
                    mapped <= 0.0031308,
                    12.92 * mapped,
                    1.055 * np.power(mapped, 1 / 2.4) - 0.055,
                ),
                0,
                1,
            )

        fig, axes = plt.subplots(2, 7, figsize=(15.5, 5.5), constrained_layout=True)
        axes[0, 0].imshow(tone_map(images["reference_mean"]))
        axes[0, 0].set_title("PathTracer mean")

        for col, (key, label) in enumerate(method_order, start=1):
            axes[0, col].imshow(tone_map(images[key]))
            axes[0, col].set_title(label)

        axes[1, 0].text(.02, .95, "Per-pixel MSE\nlog10 scale\nshared within sample\nselected cores in white",
            va="top", transform=axes[1, 0].transAxes)
        map_image = None

        for col, (key, label) in enumerate(method_order, start=1):
            err = np.maximum(images[f"error_mse_{key}"].astype(np.float64), error_vmin)
            map_image = axes[1, col].imshow(
                np.log10(err),
                cmap='magma',
                vmin=np.log10(error_vmin),
                vmax=np.log10(error_vmax),
            )
            axes[1, col].set_title(f"{label} error")

        mask = images["selected_region_mask"].astype(bool)

        for axis in axes.ravel():
            axis.set_xticks([])
            axis.set_yticks([])

        for axis in axes[1, 1:]:
            axis.contour(mask.astype(float), levels=[.5], colors=["cyan"], linewidths=.35)

        if map_image is not None:
            fig.colorbar(
                cast(AxesImage, map_image),
                ax=axes[1, 1:].tolist(),
                fraction=0.018,
                pad=0.015,
                label='log10 per-pixel HDR MSE',
            )

        figure_name = f"denoiser_sample_{record['scene_id']}_{record['sequence_id']}_frame{record['frame']}"
        sample_paths = {}

        for suffix, dpi in (("pdf", None), ("svg", None), ("png", 300)):
            path = figures_dir / f"{figure_name}.{suffix}"
            fig.savefig(path, bbox_inches="tight", dpi=dpi) if dpi else fig.savefig(path, bbox_inches="tight")
            sample_paths[suffix] = str(path.resolve())

        plt.close(fig)
        visual_metadata = metadata_dir / f"{figure_name}.json"

        atomic_write_json(visual_metadata, {
            **common_metadata, "figure": figure_name, "sample_npz": str(sample_path.resolve()),
            "sample_sha256": record["sample_sha256"], "dataset_id": record["dataset_id"],
            "scene_id": record["scene_id"], "sequence_id": record["sequence_id"],
            "frame": record["frame"], "state_sha256": record["state_sha256"],
            "selection_source": record["selection_source"],
            "selected_region_ids": record["selected_region_ids"],
            "selected_core_coordinates": record["selected_core_coordinates"],
            "cache_hash_match": record["cache_hash_match"], "shared_exposure": exposure,
            "reference_luminance_p99_5": percentile, "error_map_log10_vmin": float(np.log10(error_vmin)),
            "error_map_log10_vmax": float(np.log10(error_vmax)),
            "display_transform": "linear exposure normalization, Reinhard tone curve, sRGB OETF",
            "outputs": sample_paths,
        })
        visual_figure_records.append({
            "name": figure_name, "metadata": str(visual_metadata.resolve()),
            "source_csv": str((tables_dir / "denoiser_visual_sample_metadata.csv").resolve()),
            "outputs": sample_paths, "status": record["worker_status"]
        })

    figure_records.extend(visual_figure_records)

    diagnostic_gate_path = exp_dir / "reports" / "quality_limit_validation" / "tables" / "quality_limit_halo_gate_summary.csv"
    gate_rows = _quality_read_rows(diagnostic_gate_path)
    summary_path = reports_dir / "denoiser_error_decomposition_summary.json"

    atomic_write_json(summary_path, {
        "schema": "research_denoiser_error_decomposition_report_v1",
        "status": status_text, "valid_trajectory_count": valid_sequence_count,
        "valid_scene_count": len({row.get("scene_id") for row in anchor_summaries}),
        "matched_selection_state_rows": len(matched_rows),
        "transfer_rows": len(transfer_rows), "visual_sample_count": len(visual_records),
        "fullpatch_core_metric_rows": len(fullpatch_all_rows),
        "max_paired_identity_abs_residual": max_identity_residual,
        "reference_sign_consistency": reference_sign_consistency,
        "anchor_validation": anchor_summaries,
        "integrity_issue_count": len(integrity_issues), "integrity_issue_examples": integrity_issues[:30],
        "figures": figure_records, "outputs": [str(path.resolve()) for path in output_root.rglob("*") if path.is_file()],
    })
    return {
        "summary": str(summary_path.resolve()),
        "status": status_text, "valid_trajectory_count": valid_sequence_count,
        "integrity_issues": integrity_issues,
        "outputs": [str(path.resolve()) for path in output_root.rglob("*") if path.is_file()]
    }
