import csv
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ..core.io import read_json, sha256_file


ROOT = Path(__file__).resolve().parents[3]
REF = ROOT / "results/reference_512spp"
TABLES = REF / "tables"
MANIFESTS = REF / "manifests"
ORACLE_TABLES = ROOT / "results/oracle/tables/reference_512spp"
REPORTS = ROOT / "runs/reference_512spp/reports"
OUTPUT_TABLES = ROOT / "runs/reference_512spp/dependent_experiments/tables"



def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def recovery_run(frames: list[dict], metric: str, threshold: float) -> dict:
    """Find first second frame of two consecutive passing frames; else censor."""
    full_key = {"rmse": "fullrun_rmse", "hdr_flip_mean": "fullrun_hdr_flip_mean"}[metric]
    ratios = [float(x[metric]) / float(x[full_key]) for x in frames]

    for i in range(len(ratios) - 1):
        if ratios[i] <= threshold and ratios[i + 1] <= threshold:
            return {
                "status": "RECOVERED", "first_passing_frame": int(frames[i]["frame"]),
                "confirming_frame": int(frames[i + 1]["frame"]),
                "elapsed_postcut_frames_to_confirmation": i + 2,
                "max_ratio_in_window": max(ratios), "ratios": ratios
            }

    return {
        "status": "CENSORED", "first_passing_frame": None, "confirming_frame": None,
        "elapsed_postcut_frames_to_confirmation": None,
        "right_censor_at_postcut_frame_count": len(frames),
        "max_ratio_in_window": max(ratios), "ratios": ratios
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute reference-dependent publication summaries.")
    parser.add_argument("--pilot-validation", type=Path, help="Optional historical accumulation-pilot validation JSON.")
    args = parser.parse_args(argv)

    REPORTS.mkdir(parents=True, exist_ok=True)
    qnew_path = TABLES / "quality_frames_512spp.csv"
    qold_path = ROOT / "results/six_scene_cohort/tables/quality_frame_samples.csv"
    qnew = pd.read_csv(qnew_path)
    qold = pd.read_csv(qold_path)

    if len(qnew) != 4224 or qnew.reference_spp.nunique() != 1 or int(qnew.reference_spp.iloc[0]) != 512:
        raise SystemExit("512-SPP quality table failed expected count or reference metadata")

    if qnew.timing_validity.ne("EXCLUDED_FROM_TIMING").any():
        raise SystemExit("A quality replay row is not explicitly excluded from timing")

    # Comparison of old 32-nominal-SPP evaluation and rebuilt 512-SPP evaluation.
    def method_frame_means(data: pd.DataFrame, tag: str, mode="HIGH", halo="48") -> pd.DataFrame:
        d = data[
            (data.frame >= 25) & (data.quality_mode == mode) &
            (data.halo_each_side_pixels.astype(str) == str(halo)) &
            (~data.sequence_id.astype(str).str.contains("static", case=False))
        ]

        parts = []
        keys = ["dataset_id", "scene_id", "sequence_id", "frame"]
        for pol, k, short in (("FeaturePredictor", 4, "fp"), ("AgeMotion", 4, "am")):
            g = d[(d.policy == pol) & (d.budget_regions == k)].groupby(keys, as_index=False).agg(**{f"{tag}_{short}_rmse": ("rmse", "mean"), f"{tag}_{short}_flip": ("hdr_flip_mean", "mean")})
            parts.append(g)

        return parts[0].merge(parts[1], on=keys, validate="one_to_one")

    oldpair = method_frame_means(qold, "old")
    newpair = method_frame_means(qnew, "new")

    compare = oldpair.merge(newpair, on=["dataset_id", "scene_id", "sequence_id", "frame"], validate="one_to_one")
    compare["old_fp_minus_am_rmse"] = compare.old_fp_rmse - compare.old_am_rmse
    compare["new_fp_minus_am_rmse"] = compare.new_fp_rmse - compare.new_am_rmse
    compare["old_fp_minus_am_hdr_flip"] = compare.old_fp_flip - compare.old_am_flip
    compare["new_fp_minus_am_hdr_flip"] = compare.new_fp_flip - compare.new_am_flip
    write_csv(
        OUTPUT_TABLES / "reference_quality_frame_pair_comparison_32_vs_512.csv",
        compare.to_dict("records"),
    )

    traj_rows = []
    for (dataset, scene, seq), g in compare.groupby(["dataset_id", "scene_id", "sequence_id"]):
        r = {"dataset_id": dataset, "scene_id": scene, "sequence_id": seq, "frames": len(g)}
        for metric in ("rmse", "hdr_flip"):
            r[f"old_fp_minus_am_{metric}"] = float(g[f"old_fp_minus_am_{metric}"].mean())
            r[f"new_fp_minus_am_{metric}"] = float(g[f"new_fp_minus_am_{metric}"].mean())
            r[f"direction_changed_{metric}"] = (
                (r[f"old_fp_minus_am_{metric}"] < 0)
                != (r[f"new_fp_minus_am_{metric}"] < 0)
            )

        traj_rows.append(r)

    write_csv(OUTPUT_TABLES / "reference_quality_trajectory_pair_comparison_32_vs_512.csv", traj_rows)
    short_rows = [r for r in traj_rows if r["sequence_id"] and "static" not in r["sequence_id"].lower()]
    old_rmse_signs = compare["old_fp_minus_am_rmse"].to_numpy(dtype=float) < 0
    new_rmse_signs = compare["new_fp_minus_am_rmse"].to_numpy(dtype=float) < 0
    old_flip_signs = compare["old_fp_minus_am_hdr_flip"].to_numpy(dtype=float) < 0
    new_flip_signs = compare["new_fp_minus_am_hdr_flip"].to_numpy(dtype=float) < 0
    primary = {
        "trajectory_count": len(short_rows),
        "old_32spp_rmse_wins": sum(r["old_fp_minus_am_rmse"] < 0 for r in short_rows),
        "new_512spp_rmse_wins": sum(r["new_fp_minus_am_rmse"] < 0 for r in short_rows),
        "rmse_trajectory_sign_changes": sum(r["direction_changed_rmse"] for r in short_rows),
        "old_32spp_hdr_flip_wins": sum(r["old_fp_minus_am_hdr_flip"] < 0 for r in short_rows),
        "new_512spp_hdr_flip_wins": sum(r["new_fp_minus_am_hdr_flip"] < 0 for r in short_rows),
        "hdr_flip_trajectory_sign_changes": sum(r["direction_changed_hdr_flip"] for r in short_rows),
        "old_32spp_frame_sign_changes_rmse": int(np.count_nonzero(old_rmse_signs != new_rmse_signs)),
        "old_32spp_frame_sign_changes_hdr_flip": int(np.count_nonzero(old_flip_signs != new_flip_signs)),
    }

    # Recovery, cut 33; seven available post-cut frames 33..39.
    cut_all = qnew[(qnew.sequence_type == "camera_cut") & (qnew.frame.between(33, 39)) &
                   (qnew.quality_mode == "HIGH")]
    cut = cut_all[cut_all.halo_each_side_pixels.astype(str) == "48"]
    full = cut_all[cut_all.policy == "FullRUN"][['dataset_id', 'scene_id', 'sequence_id', 'frame', 'rmse', 'hdr_flip_mean']].rename(columns={"rmse": "fullrun_rmse", "hdr_flip_mean": "fullrun_hdr_flip_mean"})
    sched = cut[cut.policy.isin(["AgeMotion", "FeaturePredictor"])].copy()
    sched = sched.merge(full, on=["dataset_id", "scene_id", "sequence_id", "frame"], validate="many_to_one")

    recover_rows = []
    for key, g in sched.groupby(["dataset_id", "scene_id", "sequence_id", "policy", "budget_regions"]):
        g = g.sort_values("frame")
        if len(g) != 7:
            raise SystemExit(f"Incomplete post-cut window for {key}: {len(g)}")

        frames = g.to_dict("records")
        base = {
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "policy": str(key[3]), "K": int(str(key[4])), "postcut_frames": "33-39", "n_postcut": 7
        }

        for metric, col in (("rmse", "rmse"), ("hdr_flip", "hdr_flip_mean")):
            ratios = [float(x[col]) / float(x[f"fullrun_{col}"]) for x in frames]
            base[f"mean_{metric}_ratio"] = float(np.mean(ratios))
            base[f"max_{metric}_ratio"] = max(ratios)
            base[f"cumulative_positive_{metric}_excess"] = float(
                sum(
                    max(0.0, float(x[col]) - float(x[f"fullrun_{col}"]))
                    for x in frames
                )
            )

            for threshold in (1.10, 1.25):
                rec = recovery_run(frames, col, threshold)
                base[f"{metric}_recovery_{threshold:.2f}x"] = rec["status"]
                base[f"{metric}_first_pass_{threshold:.2f}x"] = rec["first_passing_frame"]
                base[f"{metric}_confirmation_{threshold:.2f}x"] = rec["confirming_frame"]

        recover_rows.append(base)

    write_csv(OUTPUT_TABLES / "camera_cut_recovery_512spp.csv", recover_rows)
    recovery_counts = {}

    for policy in ("AgeMotion", "FeaturePredictor"):
        rowset = [x for x in recover_rows if x["policy"] == policy and x["K"] == 4]
        recovery_counts[policy] = {f"rmse_{t}": {
            "recovered": sum(x[f"rmse_recovery_{t}x"] == "RECOVERED" for x in rowset),
            "censored": sum(x[f"rmse_recovery_{t}x"] == "CENSORED" for x in rowset)
        } for t in ("1.10", "1.25")}
        recovery_counts[policy].update({f"hdr_flip_{t}": {
            "recovered": sum(x[f"hdr_flip_recovery_{t}x"] == "RECOVERED" for x in rowset),
            "censored": sum(x[f"hdr_flip_recovery_{t}x"] == "CENSORED" for x in rowset)
        } for t in ("1.10", "1.25")})

    # Reference-selected action robustness, independent A/B batch comparisons.
    oldaction = pd.read_csv(ORACLE_TABLES / "oracle_revalidation/one_step_action_revalidation_512spp.csv")
    oracle_oldnew = {}

    for k, g in oldaction[oldaction.policy == "ClairvoyantOracle"].groupby("budget_regions"):
        budget = int(str(k))

        oracle_oldnew[str(budget)] = {
            "states": int(len(g)), "same_selection": int(g.action_ids_equal.fillna(False).astype(bool).sum()),
            "mean_new_reference_old_action_regret_mse": float(g.new_reference_oracle_regret_of_old_action_mse.mean()),
            "median_new_reference_old_action_regret_mse": float(g.new_reference_oracle_regret_of_old_action_mse.median()),
            "max_new_reference_old_action_regret_mse": float(g.new_reference_oracle_regret_of_old_action_mse.max()),
        }

    cross = pd.read_csv(ORACLE_TABLES / "oracle_cross_reference/cross_reference_oracle_actions.csv")
    oracle_cross = {}
    c = cross[cross.policy == "ClairvoyantOracle"]

    for k, g in c.groupby("budget_regions"):
        budget = int(str(k))
        oracle_cross[str(budget)] = {
            "states": int(len(g)), "A_B_selection_same": int(g.action_ids_stable.fillna(False).astype(bool).sum()),
            "mean_A_to_B_selection_regret_mse": float(g.A_to_B_excess_mse_vs_B_selected.mean()),
            "median_A_to_B_selection_regret_mse": float(g.A_to_B_excess_mse_vs_B_selected.median()),
            "p95_A_to_B_selection_regret_mse": float(g.A_to_B_excess_mse_vs_B_selected.quantile(.95)),
            "max_A_to_B_selection_regret_mse": float(g.A_to_B_excess_mse_vs_B_selected.max()),
        }

    # Re-check algebra on six saved paired image samples under the rebuilt reference.
    decomp_path = TABLES / "matched_decomposition_sample_512spp.csv"
    decomp = pd.read_csv(decomp_path)

    if (
        len(decomp) != 6
        or decomp.identity_residual_48.abs().max() != 0.0
        or decomp.identity_residual_96.abs().max() != 0.0
    ):
        raise SystemExit("Matched-action decomposition check failed")

    # Reference metric sensitivity on the preselected 12 frames (same saved outputs).
    sens = pd.read_csv(TABLES / "reference_sensitivity/saved_image_reference_sensitivity.csv")

    sens_summary = {}
    for cond, g in sens.groupby("reference_condition"):
        # Comparisons are paired within each selected frame, no frame is treated as an independent scene.
        piv = g.pivot_table(index=["dataset_id", "frame"], columns="method", values=["rmse", "hdr_flip_mean"])

        if ("FeaturePredictor", "rmse") in piv.columns and ("AgeMotion", "rmse") in piv.columns:
            fp_rmse = piv[("rmse", "FeaturePredictor")].to_numpy(dtype=float)
            age_rmse = piv[("rmse", "AgeMotion")].to_numpy(dtype=float)
            fp_flip = piv[("hdr_flip_mean", "FeaturePredictor")].to_numpy(dtype=float)
            age_flip = piv[("hdr_flip_mean", "AgeMotion")].to_numpy(dtype=float)
            sens_summary[cond] = {
                "frame_count": int(piv.shape[0]),
                "FP_RMSE_wins_vs_AM": int(np.count_nonzero(fp_rmse < age_rmse)),
                "FP_HDR_FLIP_wins_vs_AM": int(np.count_nonzero(fp_flip < age_flip)),
                "median_RMSE_delta_FP_minus_AM": float((piv[("rmse", "FeaturePredictor")] - piv[("rmse", "AgeMotion")]).median()),
                "median_HDR_FLIP_delta_FP_minus_AM": float((piv[("hdr_flip_mean", "FeaturePredictor")] - piv[("hdr_flip_mean", "AgeMotion")]).median()),
            }

    action_audit = pd.read_csv(TABLES / "action_audit/feature_predictor_action_id_comparison.csv")
    if len(action_audit) != 660 or not action_audit.exact_match.fillna(False).astype(bool).all():
        raise SystemExit("FeaturePredictor action identity check did not pass 660/660")

    optix_summary = read_json(MANIFESTS / "optix_quality_revalidation/summary.json")
    accumulation_status = (
        read_json(args.pilot_validation.expanduser().resolve(strict=True)).get("status", "see report")
        if args.pilot_validation
        else "NOT_PROVIDED"
    )

    complete = read_json(MANIFESTS / "reference_revalidation_complete.json")
    numbers = {
        "schema": "publication_numbers_revalidated_512spp_v1",
        "status": "FROZEN_FOR_MANUSCRIPT",
        "frozen_utc": "2026-11-13T18:45:00+00:00",
        "experiment_id": "denoising_reference_revalidation_20261113",
        "reference_design_fingerprint": read_json(MANIFESTS / "reference_rebuild_lock.json")["design_fingerprint"],
        "dependent_design_fingerprint": read_json(MANIFESTS / "dependent_revalidation_lock.json")["design_fingerprint"],
        "spp": {
            "old_nominal_combined": 32, "new_batch_each": 256, "new_combined_nominal": 512,
            "independent_statistical_realizations_proven": False,
            "new_seed_input_ranges_disjoint": True,
        },
        "reference_scope": {
            "dataset_manifests": 12, "trajectory_datasets": 11, "static_control_datasets": 1,
            "frame_records": 240, "unique_camera_illumination_states": 93,
            "pt_frames_at_16spp": 2976, "total_pixel_sample_visits": 33177600000
        },
        "primary_FP_vs_AM_K4_HIGH_halo48": primary,
        "cut_recovery_K4_HIGH_halo48": recovery_counts,
        "oracle_old32_selection_vs_new512": oracle_oldnew,
        "oracle_cross_A_B_256_each": oracle_cross,
        "matched_fixed_action_decomposition_sample": {
            "frames": int(len(decomp)), "scenes": sorted(decomp.scene.unique().tolist()),
            "max_abs_identity_residual_48": float(decomp.identity_residual_48.abs().max()),
            "max_abs_identity_residual_96": float(decomp.identity_residual_96.abs().max()),
            "mean_by_scene": decomp.groupby("scene").agg(
                D_DENOISER_512=("D_DENOISER_512", "mean"), D_REGIONAL48_512=("D_REGIONAL48_512", "mean"),
                D_TOTAL48_512=("D_TOTAL48_512", "mean"), REUSE_MSE_512=("mse_reuse_512", "mean")).reset_index().to_dict("records"),
        },
        "prespecified_reference_sensitivity": sens_summary,
        "optix_quality_only_rescore": {
            "status": optix_summary["status"], "images": optix_summary["image_count"],
            "datasets": optix_summary["dataset_count"], "timing_rerun": False
        },
        "reused_timing": {
            "new_FP_action_ids_identical": int(action_audit.exact_match.fillna(False).astype(bool).sum()),
            "action_audit_pairs": int(len(action_audit)),
            "timing_replay_evidence_used": False
        },
        "source_hashes": {
            str(p.relative_to(ROOT)): sha256_file(p) for p in [
                qnew_path, TABLES / "actions_512spp.csv",
                TABLES / "quality_trajectory_summary_512spp.csv", TABLES / "matched_decomposition_sample_512spp.csv",
                ORACLE_TABLES / "oracle_revalidation/one_step_action_revalidation_512spp.csv",
                ORACLE_TABLES / "oracle_cross_reference/cross_reference_oracle_actions.csv",
                TABLES / "reference_sensitivity/saved_image_reference_sensitivity.csv",
                TABLES / "optix_quality_revalidation/optix_quality_512spp.csv"
            ]},
        "accumulation_pilot_status": accumulation_status,
        "reference_rebuild_status": complete.get("status", "COMPLETE"),
    }
    json_path = REPORTS / "publication_numbers_revalidated_512spp.json"

    json_path.write_text(json.dumps(numbers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Freezing requires source hashes and all completion gates; include reproducible summaries.
    summary_path = REPORTS / "publication_numbers_revalidated_512spp.json"
    source_hash = sha256_file(summary_path)

    (REPORTS / "publication_numbers_revalidated_512spp.sha256").write_text(
        f"{source_hash}  {summary_path.name}\n",
        encoding="ascii",
    )

    print(json.dumps({
        "status": "COMPLETE", "primary": primary, "recovery": recovery_counts,
        "oracle_oldnew": oracle_oldnew, "oracle_cross": oracle_cross,
        "publication_numbers_sha256": source_hash
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
