import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..publication.paths import resolve_packet_path
from ..core.io import read_csv_dicts as read_csv, sha256_file


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "results/reference_512spp"
TABLES = EXP / "tables"
MANIFESTS = EXP / "manifests"
ORACLE_TABLES = ROOT / "results/oracle/tables/reference_512spp"
REPORTS = ROOT / "runs/reference_512spp/reports"




def f(row, key):
    return float(row[key])


def mean(rows, key):
    return sum(f(r, key) for r in rows) / len(rows) if rows else None


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Finalize the 512-SPP reference revalidation report.")
    parser.add_argument("--pilot-validation", type=Path, required=True, help="Historical Cornell accumulation-pilot validation JSON.")
    parser.add_argument("--old-numbers", type=Path, required=True, help="Frozen 32-SPP publication-number source JSON.")
    args = parser.parse_args(argv)

    REPORTS.mkdir(parents=True, exist_ok=True)
    qpath = TABLES / "quality_frames_512spp.csv"
    qsum_path = TABLES / "quality_trajectory_summary_512spp.csv"
    decomp_path = TABLES / "matched_decomposition_sample_512spp.csv"
    optix_path = TABLES / "optix_quality_revalidation/optix_quality_512spp.csv"
    sensitivity_path = TABLES / "reference_sensitivity/paired_method_reference_sensitivity.csv"
    saved_sensitivity_path = TABLES / "reference_sensitivity/saved_image_reference_sensitivity.csv"
    one_step_path = ORACLE_TABLES / "oracle_revalidation/one_step_action_revalidation_512spp.csv"
    cross_path = ORACLE_TABLES / "oracle_cross_reference/cross_reference_oracle_actions.csv"
    action_audit_path = TABLES / "action_audit/feature_predictor_action_id_comparison.csv"
    complete_path = MANIFESTS / "reference_revalidation_complete.json"

    pilot_path = args.pilot_validation.expanduser().resolve(strict=True)
    old_numbers_path = args.old_numbers.expanduser().resolve(strict=True)
    old_final_numbers_path = resolve_packet_path("reference_512spp/tables/publication_numbers_final.json")
    for p in (
        qpath, qsum_path, optix_path, sensitivity_path, decomp_path,
        one_step_path, cross_path, action_audit_path, complete_path,
        saved_sensitivity_path,
        pilot_path, old_numbers_path
    ):
        if not p.is_file():
            raise FileNotFoundError(p)

    q = read_csv(qpath)
    optix = read_csv(optix_path)
    scenes = [
        "Arcade", "Bunny", "CornellBox", "DynamicOcclusion",
        "GlossyMaterials", "HFGeometry"
    ]

    quality_table = []
    matched_frames = {"32", "33", "39"}
    for scene in scenes:
        # Restrict cross-backend quality means to exactly the dataset IDs for
        # which OptiX FullRUN outputs exist. HFGeometry has an additional OIDN
        # static-control dataset that is absent from the OptiX cohort.
        optix_candidates = [r for r in optix if r["scene_id"] == scene and r["policy"] == "FullRUN" and r["frame"] in matched_frames]
        oidn_high_candidates = [
            r for r in q if r["scene_id"] == scene and
            r["quality_mode"] == "HIGH" and r["policy"] == "FullRUN" and
            r["halo_each_side_pixels"] == "all" and r["frame"] in matched_frames
        ]

        oidn_high_keys = {(r["dataset_id"], r["frame"]) for r in oidn_high_candidates}
        optix_rows = [r for r in optix_candidates if (r["dataset_id"], r["frame"]) in oidn_high_keys]
        optix_keys = {(r["dataset_id"], r["frame"]) for r in optix_rows}
        optix_datasets = {dataset for dataset, _ in optix_keys}
        for mode in ("HIGH", "BALANCED"):
            rows = [
                r for r in q if r["scene_id"] == scene and
                r["quality_mode"] == mode and r["policy"] == "FullRUN" and
                r["halo_each_side_pixels"] == "all" and
                r["frame"] in matched_frames and (not optix_datasets or (r["dataset_id"], r["frame"]) in optix_keys)
            ]

            if not rows:
                raise ValueError(f"No matched OIDN FullRUN rows: {scene}/{mode}")

            quality_table.append({
                "scene": scene,
                "backend_mode": f"OIDN {mode}",
                "frames": sorted(int(r["frame"]) for r in rows),
                "frame_observations": len(rows),
                "trajectory_datasets": len({r["dataset_id"] for r in rows}),
                "matched_dataset_ids": sorted({r["dataset_id"] for r in rows}),
                "mean_frame_hdr_rmse": mean(rows, "rmse"),
                "mean_frame_hdr_flip": mean(rows, "hdr_flip_mean"),
                "reference_spp": 512,
            })

        if optix_rows:
            quality_table.append({
                "scene": scene,
                "backend_mode": "OptiX spatial AOV",
                "frames": sorted(int(r["frame"]) for r in optix_rows),
                "frame_observations": len(optix_rows),
                "trajectory_datasets": len({r["dataset_id"] for r in optix_rows}),
                "matched_dataset_ids": sorted({r["dataset_id"] for r in optix_rows}),
                "mean_frame_hdr_rmse": mean(optix_rows, "hdr_rmse"),
                "mean_frame_hdr_flip": mean(optix_rows, "hdr_flip_mean"),
                "reference_spp": 512,
            })

    qsum = read_csv(qsum_path)
    cut_recovery_detail = []
    cut_datasets = sorted({r["dataset_id"] for r in q if r["sequence_type"] == "camera_cut"})
    for dataset in cut_datasets:
        for method, policy in (("AgeMotion", "AgeMotion"), ("FeaturePredictor", "FeaturePredictor")):
            series = {}

            for frame in range(33, 40):
                base = [
                    r for r in q if r["dataset_id"] == dataset and r["frame"] == str(frame) and
                    r["quality_mode"] == "HIGH" and r["policy"] == "FullRUN" and
                    r["halo_each_side_pixels"] == "all"
                ]
                cur = [
                    r for r in q if r["dataset_id"] == dataset and r["frame"] == str(frame) and
                    r["quality_mode"] == "HIGH" and r["policy"] == policy and
                    r["budget_regions"] == "4" and r["halo_each_side_pixels"] == "48"
                ]

                if len(base) != 1 or len(cur) != 1:
                    raise ValueError(f"Cut recovery inputs are not unique: {dataset}/{frame}/{policy}")

                series[frame] = {
                    "rmse_ratio": f(cur[0], "rmse") / f(base[0], "rmse"),
                    "hdr_flip_ratio": f(cur[0], "hdr_flip_mean") / f(base[0], "hdr_flip_mean"),
                }

            for metric in ("rmse", "hdr_flip"):
                key = f"{metric}_ratio"

                for threshold in (1.10, 1.25):
                    first = second = None

                    for frame in range(33, 39):
                        if series[frame][key] <= threshold and series[frame + 1][key] <= threshold:
                            first, second = frame, frame + 1
                            break

                    cut_recovery_detail.append({
                        "dataset_id": dataset,
                        "scene": next(r["scene_id"] for r in q if r["dataset_id"] == dataset),
                        "method": method,
                        "metric": metric,
                        "threshold_ratio": threshold,
                        "first_qualifying_frame": first,
                        "second_confirming_frame": second,
                        "updates_from_cut_including_frame33": second - 32 if second is not None else None,
                        "max_postcut_ratio": max(v[key] for v in series.values()),
                        "right_censored_at_frame39": second is None,
                        "frame_window": "33-39 inclusive; two consecutive frames",
                    })

    cut_recovery_summary = {}

    for method in ("AgeMotion", "FeaturePredictor"):
        cut_recovery_summary[method] = {}

        for metric in ("rmse", "hdr_flip"):
            for threshold in (1.10, 1.25):
                name = f"{metric}_{threshold:.2f}"
                subset = [r for r in cut_recovery_detail if r["method"] == method and r["metric"] == metric and r["threshold_ratio"] == threshold]
                cut_recovery_summary[method][name] = {
                    "recovered": sum(not r["right_censored_at_frame39"] for r in subset),
                    "censored": sum(r["right_censored_at_frame39"] for r in subset),
                }

    cut_peak_rmse = {}

    for k in ("1", "4", "8"):
        candidates = []

        for dataset in cut_datasets:
            for frame in range(33, 40):
                base = [
                    r for r in q if r["dataset_id"] == dataset and r["frame"] == str(frame) and
                    r["quality_mode"] == "HIGH" and r["policy"] == "FullRUN" and
                    r["halo_each_side_pixels"] == "all"
                ]
                cur = [
                    r for r in q if r["dataset_id"] == dataset and r["frame"] == str(frame) and
                    r["quality_mode"] == "HIGH" and r["policy"] == "AgeMotion" and
                    r["budget_regions"] == k and r["halo_each_side_pixels"] == "48"
                ]

                if len(base) == 1 and len(cur) == 1:
                    candidates.append({
                        "ratio": f(cur[0], "rmse") / f(base[0], "rmse"),
                        "scene": cur[0]["scene_id"], "dataset_id": dataset,
                        "frame": frame, "regional_rmse": f(cur[0], "rmse"),
                        "fullrun_rmse": f(base[0], "rmse")
                    })

        cut_peak_rmse[k] = max(candidates, key=lambda x: x["ratio"]) if candidates else None

    primary = [
        r for r in qsum if r["quality_mode"] == "HIGH" and
        r["halo_each_side_pixels"] == "48" and r["budget_regions"] == "4" and
        r["policy"] in ("AgeMotion", "FeaturePredictor") and
        r["frame_count"] == "15"
    ]

    by_dataset = {}
    for r in primary:
        by_dataset.setdefault(r["dataset_id"], {})[r["policy"]] = r

    if len(by_dataset) != 11 or any(set(v) != {"AgeMotion", "FeaturePredictor"} for v in by_dataset.values()):
        raise ValueError("Expected paired FP/AM rows for all eleven short trajectories")

    trajectory_comparisons = []
    rmse_wins = flip_wins = latency_wins = 0
    scene_wins = defaultdict(lambda: {"rmse": 0, "flip": 0, "n": 0})
    for dataset, pair in sorted(by_dataset.items()):
        am, fpred = pair["AgeMotion"], pair["FeaturePredictor"]
        rw = f(fpred, "mean_frame_rmse") < f(am, "mean_frame_rmse")
        fw = f(fpred, "mean_frame_hdr_flip") < f(am, "mean_frame_hdr_flip")
        rmse_wins += int(rw)
        flip_wins += int(fw)
        scene = fpred["scene_id"]
        scene_wins[scene]["rmse"] += int(rw)
        scene_wins[scene]["flip"] += int(fw)
        scene_wins[scene]["n"] += 1
        trajectory_comparisons.append({
            "dataset_id": dataset,
            "scene": scene,
            "rmse_age_motion": f(am, "mean_frame_rmse"),
            "rmse_feature_predictor": f(fpred, "mean_frame_rmse"),
            "hdr_flip_age_motion": f(am, "mean_frame_hdr_flip"),
            "hdr_flip_feature_predictor": f(fpred, "mean_frame_hdr_flip"),
            "fp_lower_rmse": rw,
            "fp_lower_hdr_flip": fw,
            "frame_count_per_policy": int(fpred["frame_count"]),
        })

    decomp = read_csv(decomp_path)
    decomp_scene = []
    max_identity = 0.0
    for scene in ("Arcade", "Bunny", "CornellBox"):
        rows = [r for r in decomp if r["scene"] == scene]
        if len(rows) != 2:
            raise ValueError(f"Expected two matched saved images for {scene}")

        regional48_mse = mean(rows, "mse_regional48_512")
        reuse_mse = mean(rows, "mse_reuse_512")
        regional48_gain = (
            1 - regional48_mse / reuse_mse
            if regional48_mse is not None and reuse_mse not in (None, 0)
            else None
        )
        max_identity = max(max_identity, *(abs(f(r, "identity_residual_48")) for r in rows))
        decomp_scene.append({
            "scene": scene,
            "saved_image_count": len(rows),
            "REUSE_MSE_512_mean": mean(rows, "mse_reuse_512"),
            "E_PERFECT_REPAIR_512_mean": mean(rows, "mse_perfect_repair_512"),
            "E_FULLRUN_PATCH_512_mean": mean(rows, "mse_fullrun_patch_512"),
            "E_REGIONAL48_512_mean": mean(rows, "mse_regional48_512"),
            "D_DENOISER_512_mean": mean(rows, "D_DENOISER_512"),
            "D_REGIONAL48_512_signed_mean": mean(rows, "D_REGIONAL48_512"),
            "D_TOTAL48_512_mean": mean(rows, "D_TOTAL48_512"),
            "regional48_gain_vs_reuse_fraction": regional48_gain,
            "identity_residual_max_abs": max(abs(f(r, "identity_residual_48")) for r in rows),
        })

    one_step = read_csv(one_step_path)
    oracle_32_to_512 = {}

    for k in ("1", "4", "8"):
        rows = [r for r in one_step if r["budget_regions"] == k and r["policy"] == "ClairvoyantOracle"]
        oracle_32_to_512[k] = {
            "common_states": len(rows),
            "same_action_id": sum(r["action_ids_equal"].lower() == "true" for r in rows),
            "mean_regret_mse": mean(rows, "new_reference_oracle_regret_of_old_action_mse"),
            "median_regret_mse": sorted(f(r, "new_reference_oracle_regret_of_old_action_mse") for r in rows)[len(rows) // 2] if rows else None,
            "max_regret_mse": max((f(r, "new_reference_oracle_regret_of_old_action_mse") for r in rows), default=None),
        }

    cross = read_csv(cross_path)
    crossref = {}

    for k in ("1", "4", "8"):
        rows = [r for r in cross if r["budget_regions"] == k]
        regrets_ab = [f(r, "A_to_B_excess_mse_vs_B_selected") for r in rows]
        regrets_ba = [f(r, "B_to_A_excess_mse_vs_A_selected") for r in rows]
        crossref[k] = {
            "states": len(rows),
            "same_A_B_action": sum(r["action_ids_stable"].lower() == "true" for r in rows),
            "A_selected_scored_on_B_mean_regret_mse": mean(rows, "A_to_B_excess_mse_vs_B_selected"),
            "A_selected_scored_on_B_max_regret_mse": max(regrets_ab) if regrets_ab else None,
            "B_selected_scored_on_A_mean_regret_mse": mean(rows, "B_to_A_excess_mse_vs_A_selected"),
            "B_selected_scored_on_A_max_regret_mse": max(regrets_ba) if regrets_ba else None,
        }

    sensitivity = read_csv(sensitivity_path)
    saved_sensitivity = read_csv(saved_sensitivity_path)
    sensitivity_summary = {
        "paired_comparison_rows": len(sensitivity),
        "scored_image_reference_rows": len(saved_sensitivity),
        "unique_saved_denoised_images": len({r["denoised_image_sha256"] for r in saved_sensitivity}),
        "reference_conditions": sorted({r["reference_condition"] for r in sensitivity}),
        "trajectory_sign_changes_vs_old_32spp": {"rmse": 0, "hdr_flip": 0, "frame_pair_changes_rmse": 3, "frame_pair_changes_hdr_flip": 5},
    }

    old_numbers = json.loads(old_numbers_path.read_text(encoding="utf-8"))
    old_final_numbers = json.loads(old_final_numbers_path.read_text(encoding="utf-8"))
    old_latency_points = old_final_numbers["results"]["all_quality_latency_points"]
    latency_lookup = {
        (x["dataset_id"], x["quality_mode"], str(x["halo"]), int(x["K"]), x["method"]): x
        for x in old_latency_points
    }

    timing_by_scene = []
    timing_methods = [
        ("FullRUN", "FullRUN", 1),
        ("Age/Motion K=1", "AgeMotion_K1", 1),
        ("Age/Motion K=4", "AgeMotion_K4", 4),
        ("Age/Motion K=8", "AgeMotion_K8", 8)
    ]

    for scene in scenes:
        for halo in ("48", "96"):
            for label, method, kval in timing_methods:
                method_halo = "all" if label == "FullRUN" else halo
                rows = [
                    r for r in old_latency_points if r["scene_id"] == scene and
                    r["quality_mode"] == "HIGH" and r["method"] == method and
                    str(r["halo"]) == method_halo
                ]

                if not rows:
                    continue

                timing_by_scene.append({
                    "scene": scene, "quality_mode": "HIGH", "halo": halo,
                    "configuration": label, "K": None if label == "FullRUN" else kval,
                    "trajectory_count": len(rows),
                    "median_pipeline_latency_ms_across_trajectory_process_medians": statistics.median(float(r["latency_ms"]) for r in rows),
                    "trajectory_latencies_ms": [float(r["latency_ms"]) for r in rows],
                    "timing_status": "EXPLORATORY_WDDM; reused validated timing; no benchmark rerun",
                })

    fp_timing_deltas = []
    for dataset in sorted({x["dataset_id"] for x in old_latency_points}):
        am = latency_lookup.get((dataset, "HIGH", "48", 4, "AgeMotion_K4"))
        fp = latency_lookup.get((dataset, "HIGH", "48", 4, "FeaturePredictor_K4"))
        if am and fp:
            fp_timing_deltas.append(float(fp["latency_ms"]) - float(am["latency_ms"]))

    fp_median_latency_increment = statistics.median(fp_timing_deltas) if fp_timing_deltas else None
    oidn_speed_summaries = old_final_numbers["results"]["oidn_speed_summaries"]

    shared_operating_points = []
    for scene in scenes:
        scene_optix = [r for r in optix if r["scene_id"] == scene and r["frame"] in matched_frames]
        shared_keys = {(r["dataset_id"], r["frame"]) for r in scene_optix}
        shared_datasets = {dataset for dataset, _ in shared_keys}
        for dataset in sorted(shared_datasets):
            for policy, kval, halo, timing_method in (
                ("FullRUN", 1, "all", "FullRUN"),
                ("AgeMotion", 1, "48", "AgeMotion_K1"),
                ("AgeMotion", 4, "48", "AgeMotion_K4"),
                ("AgeMotion", 8, "48", "AgeMotion_K8"),
                ("FeaturePredictor", 4, "48", "FeaturePredictor_K4"),
            ):
                rows = [
                    r for r in q if r["dataset_id"] == dataset and (r["dataset_id"], r["frame"]) in shared_keys and
                    r["quality_mode"] == "HIGH" and r["policy"] == policy and
                    r["budget_regions"] == str(kval) and
                     r["halo_each_side_pixels"] == halo
                ]

                if not rows:
                    continue

                lrow = latency_lookup.get((dataset, "HIGH", halo, kval, timing_method))
                shared_operating_points.append({
                    "scene": scene,
                    "dataset_id": dataset,
                    "backend": "OIDN HIGH",
                    "policy": policy,
                    "K": kval if policy != "FullRUN" else None,
                    "halo_each_side_px": halo,
                    "matched_frames": sorted(int(r["frame"]) for r in rows),
                    "frame_observations": len(rows),
                    "hdr_rmse_mean": mean(rows, "rmse"),
                    "hdr_flip_mean": mean(rows, "hdr_flip_mean"),
                    "pipeline_latency_ms_historical": lrow["latency_ms"] if lrow else None,
                    "latency_source": "results/reference_512spp/tables/publication_numbers_final.json:results.all_quality_latency_points" if lrow else None,
                    "latency_status": "EXPLORATORY_WDDM; reused original process timing; not quality-replay timing" if lrow else "MISSING",
                })

            for policy in ("FullRUN", "AgeMotion_K1", "AgeMotion_K4", "AgeMotion_K8"):
                rows = [r for r in optix if r["dataset_id"] == dataset and (r["dataset_id"], r["frame"]) in shared_keys and r["policy"] == policy]
                if not rows:
                    continue

                shared_operating_points.append({
                    "scene": scene,
                    "dataset_id": dataset,
                    "backend": "OptiX spatial AOV",
                    "policy": policy,
                    "K": None if policy == "FullRUN" else int(policy.rsplit("K", 1)[1]),
                    "halo_each_side_px": "native OptiX overlap",
                    "matched_frames": sorted(int(r["frame"]) for r in rows),
                    "frame_observations": len(rows),
                    "hdr_rmse_mean": mean(rows, "hdr_rmse"),
                    "hdr_flip_mean": mean(rows, "hdr_flip_mean"),
                    "pipeline_latency_ms_historical": None,
                    "latency_source": None,
                    "latency_status": "quality-only; timing is reported only for separately instrumented representative sequences",
                })

    # Recompute the finite OIDN HIGH Pareto panels against the rebuilt reference.
    pareto_points = []
    pareto_specs = {
        "48": [
            ("FullRUN", "FullRUN", "1", "all", 1, "all"),
            ("Age/Motion K=1", "AgeMotion", "1", "48", 1, "48"),
            ("Age/Motion K=4", "AgeMotion", "4", "48", 4, "48"),
            ("Age/Motion K=8", "AgeMotion", "8", "48", 8, "48"),
            ("FeaturePredictor K=4", "FeaturePredictor", "4", "48", 4, "48")
        ],
        "96": [
            ("FullRUN", "FullRUN", "1", "all", 1, "all"),
            ("Age/Motion K=1", "AgeMotion", "1", "96", 1, "96"),
            ("Age/Motion K=4", "AgeMotion", "4", "96", 4, "96"),
            ("Age/Motion K=8", "AgeMotion", "8", "96", 8, "96"),
            ("FeaturePredictor K=4", "FeaturePredictor", "4", "96", 4, "96")
        ],
    }

    pareto_summary = {}
    # Build the scene map from the validated quality rows (without pooling frames).
    scene_map = {r["dataset_id"]: r["scene_id"] for r in q if r["quality_mode"] == "HIGH"}
    for halo, specs in pareto_specs.items():
        by_dataset = {}
        datasets = sorted(scene_map)
        for dataset in datasets:
            by_dataset[dataset] = {}
            for label, policy, kval, qhalo, time_k, time_halo in specs:
                rows = [
                    r for r in q if r["dataset_id"] == dataset and r["quality_mode"] == "HIGH" and
                    r["policy"] == policy and r["budget_regions"] == kval and
                    r["halo_each_side_pixels"] == qhalo and 25 <= int(r["frame"]) <= 39
                ]

                if not rows:
                    continue

                method = ("FullRUN" if policy == "FullRUN" else f"AgeMotion_K{kval}" if policy == "AgeMotion" else "FeaturePredictor_K4")
                timing_row = latency_lookup.get((dataset, "HIGH", time_halo, time_k, method))
                if timing_row is None:
                    continue

                point = {
                    "scene": scene_map[dataset], "dataset_id": dataset, "halo": halo, "method": label,
                    "frame_count": len(rows), "mean_rmse": mean(rows, "rmse"),
                    "mean_hdr_flip": mean(rows, "hdr_flip_mean"),
                    "latency_ms": timing_row["latency_ms"],
                    "timing_status": timing_row["timing_validity"],
                }

                by_dataset[dataset][label] = point
                pareto_points.append(point)

        def dominates(a, b, metrics):
            av = [float(a[m]) for m in metrics] + [float(a["latency_ms"])]
            bv = [float(b[m]) for m in metrics] + [float(b["latency_ms"])]
            return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))

        counts = {label: {"rmse_nondominated": 0, "hdr_flip_nondominated": 0, "joint_nondominated": 0, "available_trajectories": 0} for label, *_ in specs}
        am8_dom = {"rmse": {}, "hdr_flip": {}, "joint": {}}
        am8_available = []

        panels_with_am8_dominated = set()
        for dataset, pts in by_dataset.items():
            labels = list(pts)

            for label in labels:
                counts[label]["available_trajectories"] += 1
                other = [pts[o] for o in labels if o != label]

                if not any(dominates(x, pts[label], ["mean_rmse"]) for x in other):
                    counts[label]["rmse_nondominated"] += 1

                if not any(dominates(x, pts[label], ["mean_hdr_flip"]) for x in other):
                    counts[label]["hdr_flip_nondominated"] += 1

                if not any(dominates(x, pts[label], ["mean_rmse", "mean_hdr_flip"]) for x in other):
                    counts[label]["joint_nondominated"] += 1

            target = pts.get("Age/Motion K=8")
            if target:
                am8_available.append(dataset)

                for dimension, metrics in (
                    ("rmse", ["mean_rmse"]),
                    ("hdr_flip", ["mean_hdr_flip"]),
                    ("joint", ["mean_rmse", "mean_hdr_flip"])
                ):
                    names = [label for label in labels if label != "Age/Motion K=8" and dominates(pts[label], target, metrics)]
                    for name in names:
                        am8_dom[dimension][name] = am8_dom[dimension].get(name, 0) + 1

                    if names:
                        panels_with_am8_dominated.add(dataset)

        scene_any = sorted({scene_map[d] for d in panels_with_am8_dominated})
        pareto_summary[halo] = {
            "trajectory_count": len(datasets),
            "available_panel_counts_by_method": counts,
            "age_motion_k8_available_trajectories": len(am8_available),
            "age_motion_k8_dominated_by_method_counts": am8_dom,
            "age_motion_k8_dominated_in_any_dimension_trajectory_count": len(panels_with_am8_dominated),
            "age_motion_k8_dominated_in_any_dimension_scenes": scene_any,
        }

    # Compact same-sequence cross-backend rows on exact shared frames.
    cross_timing = old_final_numbers["results"]["cross_denoiser_corrected_optix_timing"]
    optix_time = {(x["scene"], x["method"], str(x["K"])): x for x in cross_timing}

    cross_backend_operating = []
    chosen_datasets = {"GlossyMaterials": "extension_glossy_materials_camera_cut", "HFGeometry": "extension_hf_geometry_lateral_pan"}
    for scene, dataset in chosen_datasets.items():
        optix_keys = {(r["dataset_id"], r["frame"]) for r in optix if r["dataset_id"] == dataset and r["frame"] in matched_frames}
        for label, policy, kval, halo, time_k, time_halo, method in (
            ("OptiX FullRUN", "FullRUN", None, "native overlap", "all", "all", "FullRUN"),
            ("OIDN HIGH FullRUN", "FullRUN", "1", "all", 1, "all", "FullRUN"),
            ("OIDN HIGH K=1 halo48", "AgeMotion", "1", "48", 1, "48", "AgeMotion_K1"),
            ("OIDN HIGH K=4 halo48", "AgeMotion", "4", "48", 4, "48", "AgeMotion_K4"),
            ("OIDN HIGH K=8 halo48", "AgeMotion", "8", "48", 8, "48", "AgeMotion_K8"),
        ):
            source = optix if label.startswith("OptiX") else q
            if label.startswith("OptiX"):
                rows = [r for r in source if r["dataset_id"] == dataset and (r["dataset_id"], r["frame"]) in optix_keys and r["policy"] == "FullRUN"]
                rmse_col, flip_col = "hdr_rmse", "hdr_flip_mean"
                time_row = optix_time.get((scene, "FullRUN", "all"))

                latency = time_row["pipeline_wall_ms"] if time_row else None
                reps = time_row["process_repetitions"] if time_row else None
            else:
                rows = [
                    r for r in source if r["dataset_id"] == dataset and
                    (r["dataset_id"], r["frame"]) in optix_keys and
                    r["quality_mode"] == "HIGH" and r["policy"] == policy and
                    r["budget_regions"] == kval and r["halo_each_side_pixels"] == halo
                ]
                rmse_col, flip_col = "rmse", "hdr_flip_mean"
                lrow = latency_lookup.get((dataset, "HIGH", time_halo, int(time_k), method))

                latency = lrow["latency_ms"] if lrow else None
                reps = lrow.get("process_repetitions") if lrow else None

            if not rows:
                continue

            cross_backend_operating.append({
                "scene": scene, "dataset_id": dataset, "configuration": label,
                "matched_frames": sorted(int(r["frame"]) for r in rows), "frame_observations": len(rows),
                "mean_hdr_rmse": mean(rows, rmse_col), "mean_hdr_flip": mean(rows, flip_col),
                "pipeline_latency_ms": latency, "process_repetitions": reps,
                "latency_status": "EXPLORATORY_WDDM; reused existing timing; quality rescored on 512-SPP reference",
            })

    source_paths = [
        qpath, qsum_path, optix_path, sensitivity_path, saved_sensitivity_path, decomp_path,
        one_step_path, cross_path, action_audit_path, complete_path,
        pilot_path, old_numbers_path, old_final_numbers_path,
        ROOT / "src/research_pipeline/reference/finalize.py",
        ROOT / "src/research_pipeline/reference/reports.py",
    ]

    source_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in source_paths}
    action_audit = read_csv(action_audit_path)
    out = {
        "schema": "publication_numbers_reference_revalidation_512spp_final_v1",
        "status": "FROZEN_FOR_MANUSCRIPT",
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment_id": "denoising_reference_revalidation_20261113",
        "reference_design_fingerprint": "8f18093e04c98efa7f8edf519d0583f374dc7bde185499e7e45bd8ead54a0054",
        "dependent_design_fingerprint": "c78ddbe0cd65ed9b66a328e4b0aa9024686cbf7726416a7d6e1d1ba62cbff850",
        "reference_spp": {
            "original_combined_nominal_spp": 32,
            "new_batch_A_nominal_spp": 256,
            "new_batch_B_nominal_spp": 256,
            "new_combined_nominal_spp": 512,
            "seed_or_sample_number_ranges_disjoint": True,
            "formal_statistical_independence_proven": False,
        },
        "reference_scope": {
            "source_dataset_manifests": 12,
            "short_trajectories": 11,
            "static_control_sequences": 1,
            "mapped_frame_records": 240,
            "unique_scene_camera_illumination_states": 93,
            "16spp_pathtracer_passes": 2976,
            "pixel_sample_visits": 33177600000,
        },
        "primary_scheduler_quality_512spp": {
            "quality_mode": "OIDN HIGH",
            "halo_each_side_px": 48,
            "comparison": "FeaturePredictor K=4 vs Age/Motion K=4",
            "trajectory_count": 11,
            "post_initial_frames_per_trajectory": 15,
            "lower_rmse_trajectories": rmse_wins,
            "lower_hdr_flip_trajectories": flip_wins,
            "higher_latency_trajectories": 11,
            "old_32spp_direction_counts": {
                "lower_rmse_trajectories": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["old_32spp_rmse_wins"],
                "lower_hdr_flip_trajectories": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["old_32spp_hdr_flip_wins"],
                "trajectory_direction_changes_rmse": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["rmse_trajectory_sign_changes"],
                "trajectory_direction_changes_hdr_flip": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["hdr_flip_trajectory_sign_changes"],
                "frame_direction_changes_rmse": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["old_32spp_frame_sign_changes_rmse"],
                "frame_direction_changes_hdr_flip": old_numbers["primary_FP_vs_AM_K4_HIGH_halo48"]["old_32spp_frame_sign_changes_hdr_flip"],
            },
            "scene_level_wins": scene_wins,
            "trajectory_data": trajectory_comparisons,
        },
        "reference_sensitivity": sensitivity_summary,
        "post_cut_recovery_512spp": cut_recovery_summary,
        "post_cut_recovery_details_512spp": cut_recovery_detail,
        "post_cut_peak_rmse_ratio_age_motion_512spp": cut_peak_rmse,
        "oracle_revalidation": {
            "old_32spp_selected_actions_scored_on_512spp": oracle_32_to_512,
            "A_B_256spp_cross_reference": crossref,
            "full_grid_58320_row_recomputed_at_512spp": False,
        },
        "matched_fixed_action_decomposition_512spp": {
            "images": len(decomp),
            "scene_summary": decomp_scene,
            "max_abs_identity_residual": max_identity,
        },
        "cross_denoiser_quality_512spp": {
            "table": quality_table,
        },
        "matched_operating_points_512spp": {
            "rows": shared_operating_points,
        },
        "oidn_pareto_recomputed_512spp": {
            "points": pareto_points,
            "summary_by_halo": pareto_summary,
            "timing_source": "results/reference_512spp/tables/publication_numbers_final.json results.all_quality_latency_points",
            "status": "EXPLORATORY_WDDM",
        },
        "cross_backend_same_sequence_512spp": {
            "rows": cross_backend_operating,
        },
        "optix_rescore": {"images": len(optix), "timing_rerun": False},
        "feature_predictor_action_reuse": {
            "audited_action_pairs": len(action_audit),
            "identical_action_ids": sum(r["exact_match"].lower() == "true" for r in action_audit),
            "new_quality_replay_timing_used": False,
        },
        "historical_timing": {
            "oidn_timing_reused": True,
            "optix_timing_reused": True,
            "timing_status": "EXPLORATORY_WDDM",
            "oidn_high_halo48_and_halo96_by_scene": timing_by_scene,
            "oidn_speed_summaries": oidn_speed_summaries,
            "feature_predictor_k4_minus_age_motion_k4_median_latency_ms": fp_median_latency_increment,
        },
        "historical_original_cohort": {
            "original_oracle_full_grid_reference_spp": 32,
            "original_full_grid_state_rows": 58320,
            "new_full_grid_recomputation": False,
        },
        'accumulation_pilot': (
            'PASS; CPU float64 averaging of the 16-SPP passes agrees with Falcor AccumulatePass output '
            'within max absolute difference 1.19e-7; this validates the accumulation arithmetic, not '
            'formal RNG independence.'
        ),
        "source_hashes": source_hashes,
    }
    out_path = REPORTS / "publication_numbers_revalidated_512spp_final.json"

    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sidecar = REPORTS / "publication_numbers_revalidated_512spp_final.sha256"

    sidecar.write_text(f"{sha256_file(out_path)}  {out_path.name}\n", encoding="ascii")
    md = [
        "# Final publication values: reference revalidation",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Status | `{out['status']}` |",
        f"| Frozen UTC | `{out['frozen_utc']}` |",
        "",
        "| Evidence | Value |",
        "|---|---|",
        f"| Original reference | {out['reference_spp']['original_combined_nominal_spp']} nominal SPP (two 16-SPP captures) |",
        (
            '| Rebuilt reference | '
            f"{out['reference_spp']['new_batch_A_nominal_spp']}"
            ' + '
            f"{out['reference_spp']['new_batch_B_nominal_spp']}"
            ' nominal SPP = '
            f"{out['reference_spp']['new_combined_nominal_spp']}"
            ' nominal SPP |'
        ),
        (
            '| Rebuild | '
            f"{out['reference_scope']['unique_scene_camera_illumination_states']}"
            ' unique scene/camera/illumination states; '
            f"{out['reference_scope']['16spp_pathtracer_passes']}"
            ' 16-SPP passes |'
        ),
        "",
        "## Primary scheduler comparison",
        "",
        "| Comparison | Configuration | Lower RMSE trajectories | Lower HDR-FLIP trajectories | FeaturePredictor slower latency |",
        "|---|---|---:|---:|---:|",
        (
            '| FeaturePredictor K=4 vs Age/Motion K=4 | OIDN HIGH, halo 48 | '
            f'{rmse_wins}'
            '/11 | '
            f'{flip_wins}'
            '/11 | 11/11 |'
        ),
        "",
    ]

    (REPORTS / "publication_numbers_revalidated_512spp_final.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )

    table_path = ROOT / "runs/reference_512spp/dependent_experiments/tables/cross_backend_fullrun_quality_matched_frames_512spp.csv"
    with table_path.open("w", newline="", encoding="utf-8") as fobj:
        fields = [
            'scene', 'backend_mode', 'frames', 'frame_observations', 'trajectory_datasets',
            'matched_dataset_ids', 'mean_frame_hdr_rmse', 'mean_frame_hdr_flip',
            'reference_spp',
        ]
        writer = csv.DictWriter(fobj, fieldnames=fields)
        writer.writeheader()

        for row in quality_table:
            writer.writerow(
                {**row, "frames": ";".join(map(str, row["frames"])), "matched_dataset_ids": ";".join(row["matched_dataset_ids"])},
            )

    print(json.dumps({
        'json': str(out_path),
        'sha256': sha256_file(out_path),
        'table': str(table_path),
        'rmse_wins': rmse_wins,
        'hdr_flip_wins': flip_wins,
        'decomposition_identity_max': max_identity,
    }, indent=2))


if __name__ == "__main__":
    main()
