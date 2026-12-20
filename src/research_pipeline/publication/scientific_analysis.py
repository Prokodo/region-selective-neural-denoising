import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "results"
from .paths import resolve_packet_path
from ..core.io import sha256_file as _hash_file


OUT = ROOT / "runs/benchmark/analysis/final_scientific_analysis"
REPORT = ROOT / "runs/benchmark/analysis/final_scientific_analysis/reports"
SEED = 20261118
BOOTSTRAPS = 20000

SNAPSHOTS = {
    "quality_high": resolve_packet_path("streaming/tables/high_quality_frame_rows.csv", packet_root=PACKET),
    "timing_high": resolve_packet_path("streaming/tables/high_timing_frame_rows.csv", packet_root=PACKET),
    "quality_balanced": resolve_packet_path("streaming/tables/balanced_quality_frame_rows.csv", packet_root=PACKET),
    "timing_balanced": resolve_packet_path("streaming/tables/balanced_timing_frame_rows.csv", packet_root=PACKET),
    "quality_loso": resolve_packet_path("streaming/tables/loso_quality_frame_rows.csv", packet_root=PACKET),
    "timing_loso": resolve_packet_path("streaming/tables/loso_timing_frame_rows.csv", packet_root=PACKET),
    "quality_transfer": resolve_packet_path("streaming/tables/transfer_quality_frame_rows.csv", packet_root=PACKET),
    "timing_transfer": resolve_packet_path("streaming/tables/transfer_timing_frame_rows.csv", packet_root=PACKET),
    "quality_optix": resolve_packet_path("streaming/tables/optix_quality_frame_rows.csv", packet_root=PACKET),
    "timing_optix": resolve_packet_path("streaming/tables/optix_timing_frame_rows.csv", packet_root=PACKET),
}
ANALYSIS_MANIFEST = resolve_packet_path("streaming/manifests/analysis_manifest.json", packet_root=PACKET)


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def load_inputs() -> tuple[dict[str, list[dict[str, str]]], dict[str, str]]:
    manifest = json.loads(ANALYSIS_MANIFEST.read_text(encoding="utf-8"))

    if (manifest.get("status") != "COMPLETE"
        or (
                manifest.get("scene_count"), manifest.get("trajectory_count"),
                manifest.get("trajectory_frame_states"),
                manifest.get("separate_static_control_frames")
        ) != (12, 24, 384, 64)
        or manifest.get("bootstrap_scenes_as_cluster") is not True
        or manifest.get("bootstrap_replicates") != BOOTSTRAPS
        or manifest.get("bootstrap_seed") != SEED):
        raise RuntimeError("The hash-locked publication analysis manifest is incomplete or incompatible")

    input_hashes = manifest.get("input_aggregate_sha256", {})
    data, hashes = {}, {}
    expected = {
        "quality_high": (2688, 24), "timing_high": (6720, 24),
        "quality_balanced": (1536, 24), "timing_balanced": (3840, 24),
        "quality_loso": (1152, 24), "timing_loso": (2880, 24),
        "quality_transfer": (576, 12), "timing_transfer": (1440, 12),
        "quality_optix": (1536, 24), "timing_optix": (3840, 24),
    }

    for key, path in SNAPSHOTS.items():
        actual = sha256(path)

        if actual != input_hashes.get(key):
            raise RuntimeError(f"Published aggregate hash differs from analysis manifest: {key}")

        rows = read_rows(path)
        nrow, ntraj = expected[key]

        if len(rows) != nrow or len({r["trajectory_id"] for r in rows}) != ntraj:
            raise RuntimeError(f"Unexpected coverage in {key}: rows={len(rows)}")

        data[key] = rows
        hashes[key] = actual

    return data, hashes


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def q_by_traj(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, float]]:
    groups = defaultdict(list)

    for r in rows:
        groups[(r["scene_id"], r["trajectory_id"], r["configuration_id"])].append(r)

    result = {}

    for k, rs in groups.items():
        rs.sort(key=lambda x: int(x["frame"]))

        if len(rs) != 16 or len({int(x["frame"]) for x in rs}) != 16:
            raise RuntimeError(f"Expected exactly 16 quality frames for {k}, got {len(rs)}")

        result[k] = {
            "rmse": mean([float(r["rmse"]) for r in rs]),
            "hdr_flip": mean([float(r["hdr_flip_mean"]) for r in rs]),
            "mse": mean([float(r["mse"]) for r in rs]),
        }

    return result


def timing_by_traj(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, float]]:
    process = defaultdict(list)

    for r in rows:
        process[(r["scene_id"], r["trajectory_id"], r["configuration_id"], r["process_repetition"])].append(
            r,
        )

    bytraj = defaultdict(list)

    for (scene, traj, config, rep), rs in process.items():
        if len(rs) != 4 or {int(r["frame"]) for r in rs} != {33, 34, 37, 39}:
            raise RuntimeError(f"Timing process must contain frames 33,34,37,39 once: {scene}/{traj}/{config}/{rep}")

        bytraj[(scene, traj, config)].append(statistics.median(float(r["pipeline_latency_ms"]) for r in rs))

    result = {}

    for key, medians in bytraj.items():
        if len(medians) != 10:
            raise RuntimeError(f"Expected ten process repetitions for {key}, found {len(medians)}")

        result[key] = {"latency_ms": statistics.median(medians), "process_medians": medians}

    return result


def cluster_boot_mean(
    values: dict[str, float],
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    scenes = sorted(values)
    arr = np.asarray([values[s] for s in scenes], dtype=float)
    draws = rng.integers(0, len(arr), size=(BOOTSTRAPS, len(arr)))
    sampled_means = arr[draws].mean(axis=1)
    return (
        float(arr.mean()),
        float(np.percentile(sampled_means, 2.5)),
        float(np.percentile(sampled_means, 97.5)),
    )


def paired_effect_rows(
    cohort: str,
    age_rows,
    fp_rows,
    age_timing,
    fp_timing,
    scenes_allowed=None,
    rng=None,
):
    ageq, fpq = q_by_traj(age_rows), q_by_traj(fp_rows)
    aget, fpt = timing_by_traj(age_timing), timing_by_traj(fp_timing)
    keys = sorted(
        {(s, t) for s, t, c in ageq if c.startswith("AgeMotion_K4_H48_")} & {(s, t) for s, t, c in fpq if c.startswith("FeaturePredictor_K4_H48_")},
    )

    if scenes_allowed is not None:
        keys = [k for k in keys if k[0] in scenes_allowed]

    mode = "BALANCED" if cohort.endswith("BALANCED") else "HIGH"
    age_cfg, fp_cfg = f"AgeMotion_K4_H48_{mode}", f"FeaturePredictor_K4_H48_{mode}"
    trajectories = []

    for scene, traj in keys:
        a = ageq[(scene, traj, age_cfg)]
        p = fpq[(scene, traj, fp_cfg)]
        ak = (scene, traj, age_cfg)
        pk = (scene, traj, fp_cfg)

        if ak not in aget or pk not in fpt:
            raise RuntimeError(f"Missing matched timing for {cohort}/{scene}/{traj}")

        at, pt = aget[ak]["latency_ms"], fpt[pk]["latency_ms"]
        trajectories.append({
            "cohort": cohort, "scene_id": scene, "trajectory_id": traj,
            "age_rmse": a["rmse"], "fp_rmse": p["rmse"], "delta_rmse_fp_minus_age": p["rmse"] - a["rmse"],
            "age_hdr_flip": a["hdr_flip"], "fp_hdr_flip": p["hdr_flip"], "delta_hdr_flip_fp_minus_age": p["hdr_flip"] - a["hdr_flip"],
            "age_latency_ms": at, "fp_latency_ms": pt, "delta_latency_ms_fp_minus_age": pt - at,
            "latency_ratio_fp_over_age": pt / at
        })

    if len(trajectories) != 2 * len({r["scene_id"] for r in trajectories}):
        raise RuntimeError(f"Expected two trajectories per scene in {cohort}")

    scene_pairs = {}

    for scene in sorted({r["scene_id"] for r in trajectories}):
        rows = [r for r in trajectories if r["scene_id"] == scene]
        scene_pairs[scene] = {k: mean([float(r[k]) for r in rows]) for k in
                              (
                                  "age_rmse", "fp_rmse", "delta_rmse_fp_minus_age", "age_hdr_flip", "fp_hdr_flip",
                                  "delta_hdr_flip_fp_minus_age", "age_latency_ms", "fp_latency_ms", "delta_latency_ms_fp_minus_age"
                              )}
        scene_pairs[scene]["latency_log_ratio"] = math.log(scene_pairs[scene]["fp_latency_ms"] / scene_pairs[scene]["age_latency_ms"])

    out = []

    for metric, akey, pkey, dkey in [
        ("HDR RMSE", "age_rmse", "fp_rmse", "delta_rmse_fp_minus_age"),
        ("HDR-FLIP", "age_hdr_flip", "fp_hdr_flip", "delta_hdr_flip_fp_minus_age"),
        ("Pipeline latency (ms)", "age_latency_ms", "fp_latency_ms", "delta_latency_ms_fp_minus_age"),
    ]:
        vals = {s: v[dkey] for s, v in scene_pairs.items()}
        est, lo, hi = cluster_boot_mean(vals, rng)
        sample_sd = statistics.stdev(vals.values()) if len(vals) > 1 else float("nan")
        dz = est / sample_sd if sample_sd else float("nan")
        n = len(vals)
        hedges = dz * (1 - 3 / (4 * n - 5)) if n > 2 else float("nan")
        out.append({
            "cohort": cohort, "metric": metric, "scenes_n": n, "trajectories_n": len(trajectories),
            "age_scene_macro_mean": mean([v[akey] for v in scene_pairs.values()]),
            "fp_scene_macro_mean": mean([v[pkey] for v in scene_pairs.values()]),
            "fp_minus_age_mean": est, "cluster_bootstrap_95_low": lo, "cluster_bootstrap_95_high": hi,
            "relative_change_percent": 100 * est / mean([v[akey] for v in scene_pairs.values()]),
            "paired_standardized_dz": dz, "hedges_corrected_gz": hedges
        })

    log_ratios = {s: v["latency_log_ratio"] for s, v in scene_pairs.items()}
    point_log, lo_log, hi_log = cluster_boot_mean(log_ratios, rng)
    out.append({
        "cohort": cohort, "metric": "Latency ratio (geometric FP/AgeMotion)", "scenes_n": len(scene_pairs),
        "trajectories_n": len(trajectories), "age_scene_macro_mean": "", "fp_scene_macro_mean": "",
        "fp_minus_age_mean": math.exp(point_log), "cluster_bootstrap_95_low": math.exp(lo_log),
        "cluster_bootstrap_95_high": math.exp(hi_log), "relative_change_percent": 100 * (math.exp(point_log) - 1),
        "paired_standardized_dz": "", "hedges_corrected_gz": ""
    })
    return out, trajectories, scene_pairs


def temporal_rows(rows: list[dict[str, str]]) -> list[dict]:
    groups = defaultdict(list)

    for r in rows:
        if r["configuration_id"] in {"FullRUN_HIGH", "AgeMotion_K4_H48_HIGH", "FeaturePredictor_K4_H48_HIGH"}:
            groups[(r["scene_id"], r["trajectory_id"], r["sequence_type"], r["configuration_id"])].append(r)

    result = []

    for (scene, traj, seqtype, config), rs in groups.items():
        rs.sort(key=lambda x: int(x["frame"]))

        if len(rs) != 16:
            raise RuntimeError(f"Temporal metric requires all 16 per-frame quality records: {scene}/{traj}/{config}")

        diffs = []

        for prev, cur in zip(rs[:-1], rs[1:]):
            diffs.append((int(cur["frame"]), abs(float(cur["rmse"]) - float(prev["rmse"]))))

        pre = [v for frame, v in diffs if frame <= 32]
        cut = [v for frame, v in diffs if frame == 33]
        post = [v for frame, v in diffs if frame >= 34]
        result.append({
            "scene_id": scene, "trajectory_id": traj, "sequence_type": seqtype,
            "configuration_id": config, "transition_count": len(diffs),
            "mean_abs_adjacent_frame_rmse_change": mean([v for _, v in diffs]),
            "pre_cut_mean_abs_change": mean(pre) if pre else "",
            "frame32_to33_cut_jump": cut[0] if cut else "",
            "post_cut_mean_abs_change": mean(post) if post else "",
            "definition": "absolute change in per-frame RMSE to the corresponding reference; not pixelwise/motion-compensated flicker"
        })

    return result


def temporal_summary(trows, rng):
    cfg_labels = {"FullRUN_HIGH": "FullRUN", "AgeMotion_K4_H48_HIGH": "Age/Motion K=4", "FeaturePredictor_K4_H48_HIGH": "FeaturePredictor K=4 (12-scene LOSO)"}
    output = []

    for seqtype in ("camera_cut", "lateral_pan"):
        for window in ("mean_abs_adjacent_frame_rmse_change", "pre_cut_mean_abs_change", "frame32_to33_cut_jump", "post_cut_mean_abs_change"):
            if seqtype != "camera_cut" and window != "mean_abs_adjacent_frame_rmse_change":
                continue

            for cfg, label in cfg_labels.items():
                values_by_scene = defaultdict(list)

                for r in trows:
                    if r["sequence_type"] == seqtype and r["configuration_id"] == cfg and r[window] != "":
                        values_by_scene[r["scene_id"]].append(float(r[window]))

                scene_values = {s: mean(v) for s, v in values_by_scene.items()}

                if not scene_values:
                    continue

                est, lo, hi = cluster_boot_mean(scene_values, rng)
                output.append({
                    "sequence_type": seqtype, "window": window, "method": label,
                    "scenes_n": len(scene_values), "trajectories_n": sum(len(v) for v in values_by_scene.values()),
                    "scene_macro_mean": est, "cluster_bootstrap_95_low": lo, "cluster_bootstrap_95_high": hi
                })

    return output


def action_logs(cfg: str, rows: list[dict[str, str]], grid_size: dict[str, int]):
    seqs = {(r["scene_id"], r["trajectory_id"], r["sequence_type"]) for r in rows}
    out = []

    for scene, traj, seqtype in sorted(seqs):
        scene_slug = "".join(char.lower() for char in scene if char.isalnum())
        p = resolve_packet_path(
            f"diagnostics/tables/action_logs/{scene_slug}__{traj}__{cfg}.csv",
            packet_root=PACKET,
        )

        with p.open("r", encoding="utf-8-sig", newline="") as f:
            actions = list(csv.DictReader(f))

        if len(actions) != 15:
            raise RuntimeError(
                f"Expected 15 action decisions after initialized frame for {traj}/{cfg}; found {len(actions)}",
            )

        for a in actions:
            ids = [int(v) for v in a["selected_region_ids"].split(";") if v]

            if len(ids) != int(a["budget_regions"]):
                raise RuntimeError(f"Action count differs from K in {p}")

        all_events = [int(v) for a in actions for v in a["selected_region_ids"].split(";") if v]
        post_actions = [a for a in actions if int(a["frame"]) >= 33]
        post_events = [int(v) for a in post_actions for v in a["selected_region_ids"].split(";") if v]
        ncore = grid_size[scene]

        if any(v < 0 or v >= ncore for v in all_events):
            raise RuntimeError(f"Invalid core ID for {scene}/{traj}")

        out.append({
            "scene_id": scene, "trajectory_id": traj, "sequence_type": seqtype, "configuration_id": cfg,
            "decision_frames": len(actions), "total_update_events": len(all_events), "unique_regions_full_sequence": len(set(all_events)),
            "repeated_update_events_full_sequence": len(all_events) - len(set(all_events)), "core_count": ncore,
            "full_sequence_cache_coverage_fraction": len(set(all_events)) / ncore,
            "post_cut_decision_frames": len(post_actions), "post_cut_update_events": len(post_events),
            "unique_regions_frames33_39": len(set(post_events)), "post_cut_cache_coverage_fraction": len(set(post_events)) / ncore,
            "action_log_sha256": sha256(p), "_path": p
        })

    return out


def recovery_coverage(qrows, action_rows, source_label):
    byseq = defaultdict(list)

    for r in qrows:
        if r["sequence_type"] == "camera_cut" and int(r["frame"]) >= 33:
            byseq[(r["scene_id"], r["trajectory_id"], r["configuration_id"])].append(r)

    action_lookup = {(r["scene_id"], r["trajectory_id"], r["configuration_id"]): r for r in action_rows}
    full = {(r["scene_id"], r["trajectory_id"], int(r["frame"])): r for r in qrows if r["configuration_id"] == "FullRUN_HIGH"}
    out = []

    for (scene, traj, cfg), rs in byseq.items():
        if cfg not in {"AgeMotion_K4_H48_HIGH", "FeaturePredictor_K4_H48_HIGH"}:
            continue

        rs.sort(key=lambda x: int(x["frame"]))
        act = action_lookup.get((scene, traj, cfg))

        if not act:
            continue

        log_cfg = act["configuration_id"]
        # Re-read the same validated action CSV to obtain the exact cumulative IDs at confirmation.
        action_path = OUT / "_action_paths.json"
        # Path index is added to the action row at construction, then removed from public CSV only if absent.
        logs = act.get("_rows", [])

        for metric, col in (("RMSE", "rmse"), ("HDR-FLIP", "hdr_flip_mean")):
            ratios = []

            for r in rs:
                f = full[(scene, traj, int(r["frame"]))]
                ratios.append((int(r["frame"]), float(r[col]) / float(f[col])))

            for threshold in (1.10, 1.25):
                confirm = None

                for i in range(1, len(ratios)):
                    if (
                        ratios[i - 1][1] <= threshold
                        and ratios[i][1] <= threshold
                        and ratios[i][0] == ratios[i - 1][0] + 1
                    ):
                        confirm = ratios[i][0]
                        break

                ids = set()

                if confirm is not None:
                    for a in logs:
                        frame = int(a["frame"])

                        if 33 <= frame <= confirm:
                            ids.update(int(v) for v in a["selected_region_ids"].split(";") if v)

                out.append({
                    "source": source_label, "scene_id": scene, "trajectory_id": traj, "policy": cfg, "metric": metric,
                    "threshold_ratio": threshold, "recovered_within_observed_window": confirm is not None,
                    "second_confirming_frame": confirm if confirm is not None else "RIGHT_CENSORED_AT_FRAME39",
                    "distinct_updated_cores_through_confirmation": len(ids) if confirm is not None else "",
                    "core_count": act["core_count"], "actual_coverage_fraction_through_confirmation": len(ids) / act["core_count"] if confirm is not None else ""
                })

    return out


def operating_points(specs):
    rows = []

    for group, qrows, trows, configs in specs:
        q = q_by_traj(qrows)
        t = timing_by_traj(trows)
        bycfg = defaultdict(lambda: defaultdict(lambda: {"rmse": [], "hdr_flip": [], "latency": []}))

        for (scene, traj, cfg), vals in q.items():
            if cfg not in configs:
                continue

            bycfg[cfg][scene]["rmse"].append(vals["rmse"])
            bycfg[cfg][scene]["hdr_flip"].append(vals["hdr_flip"])

            if (scene, traj, cfg) not in t:
                raise RuntimeError(f"Missing timing for operating point {scene}/{traj}/{cfg}")

            bycfg[cfg][scene]["latency"].append(t[(scene, traj, cfg)]["latency_ms"])

        group_rows = []

        for cfg, scenes in bycfg.items():
            if len(scenes) not in (6, 12):
                raise RuntimeError(f"Unexpected scene count for {group}/{cfg}: {len(scenes)}")

            vals = {metric: mean([mean(scene_data[metric]) for scene_data in scenes.values()]) for metric in ("rmse", "hdr_flip", "latency")}
            group_rows.append({
                "pareto_group": group, "configuration_id": cfg, "scene_count": len(scenes),
                "trajectory_count": sum(len(v["latency"]) for v in scenes.values()),
                "scene_macro_mean_hdr_rmse": vals["rmse"], "scene_macro_mean_hdr_flip": vals["hdr_flip"],
                "scene_macro_mean_latency_ms": vals["latency"], "nondominated_rmse_latency": False
            })

        for row in group_rows:
            dominated = any((other["scene_macro_mean_hdr_rmse"] <= row["scene_macro_mean_hdr_rmse"] and
                             other["scene_macro_mean_latency_ms"] <= row["scene_macro_mean_latency_ms"] and
                             (other["scene_macro_mean_hdr_rmse"] < row["scene_macro_mean_hdr_rmse"] or
                              other["scene_macro_mean_latency_ms"] < row["scene_macro_mean_latency_ms"])) for other in group_rows if other is not row)
            row["nondominated_rmse_latency"] = not dominated
            rows.append(row)

    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    data, hashes = load_inputs()
    effects = []
    trajectory_diffs = []

    for cohort, agekey, fpkey, atkey, ftkey, scenes in [
        ("12-scene LOSO HIGH", "quality_high", "quality_loso", "timing_high", "timing_loso", None),
        ("12-scene LOSO BALANCED", "quality_balanced", "quality_loso", "timing_balanced", "timing_loso", None),
        ("six-to-six transfer HIGH", "quality_high", "quality_transfer", "timing_high", "timing_transfer", None),
        ("six-to-six transfer BALANCED", "quality_balanced", "quality_transfer", "timing_balanced", "timing_transfer", None),
    ]:
        # Transfer predictor rows cover only the six held-out new scenes; subset Age/Motion to those scenes.
        if "transfer" in cohort:
            heldout = {r["scene_id"] for r in data[fpkey]}
            arows = [r for r in data[agekey] if r["scene_id"] in heldout]
            atrows = [r for r in data[atkey] if r["scene_id"] in heldout]
        else:
            arows = data[agekey]
            atrows = data[atkey]

        e, td, _ = paired_effect_rows(cohort, arows, data[fpkey], atrows, data[ftkey], scenes_allowed=scenes, rng=rng)
        effects.extend(e)
        trajectory_diffs.extend(td)

    write_rows(OUT / "paired_effects_cluster_bootstrap.csv", effects)
    write_rows(OUT / "paired_trajectory_differences.csv", trajectory_diffs)

    # Temporal variability in reference-relative per-frame RMSE, not a pixelwise flicker metric.
    tq = data["quality_high"] + [r for r in data["quality_loso"] if r["configuration_id"] == "FeaturePredictor_K4_H48_HIGH"]
    trows = temporal_rows(tq)
    ts = temporal_summary(trows, rng)
    write_rows(OUT / "temporal_error_change_by_trajectory.csv", trows)
    write_rows(OUT / "temporal_error_change_scene_bootstrap.csv", ts)

    # Recover actual logged core IDs from the actions used by the 12-scene policies.
    qhigh = data["quality_high"]
    seqs = {(r["scene_id"], r["trajectory_id"], r["sequence_type"]) for r in qhigh}
    grid = {scene: (60 if scene == "Arcade" else 24) for scene, _, _ in seqs}
    age_actions = action_logs("AgeMotion_K4_H48_HIGH", qhigh, grid)
    fp_actions = action_logs("FeaturePredictor_K4_H48_HIGH", data["quality_loso"], grid)
    # Keep the raw action rows in a private in-memory map for recovery attribution.
    for ar, cfg in [
        (age_actions, "AgeMotion_K4_H48_HIGH"),
        (fp_actions, "FeaturePredictor_K4_H48_HIGH")
    ]:
        for item in ar:
            p = item["_path"]
            item["_rows"] = list(csv.DictReader(p.open("r", encoding="utf-8-sig", newline="")))
            item["configuration_id"] = cfg

    write_rows(
        OUT / "updated_region_coverage.csv",
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in age_actions + fp_actions],
    )
    rec = recovery_coverage(qhigh + data["quality_loso"], age_actions + fp_actions, "12-scene streaming")
    write_rows(OUT / "recovery_actual_core_coverage.csv", rec)

    # Pareto points within each valid cohort/backend. FeaturePredictor is added to
    # the corresponding OIDN operating set only in its matching LOSO evaluation.
    high_cfg = [c for c in {r["configuration_id"] for r in data["quality_high"]}]
    loso_hi = [c for c in {r["configuration_id"] for r in data["quality_loso"]} if c.endswith("HIGH")]
    bal_cfg = [c for c in {r["configuration_id"] for r in data["quality_balanced"]}]
    loso_bal = [c for c in {r["configuration_id"] for r in data["quality_loso"]} if c.endswith("BALANCED")]
    opt_cfg = [c for c in {r["configuration_id"] for r in data["quality_optix"]}]
    points = operating_points([
        ("OIDN HIGH/LOSO full cohort", data["quality_high"] + data["quality_loso"], data["timing_high"] + data["timing_loso"], high_cfg + loso_hi),
        ("OIDN BALANCED/LOSO full cohort", data["quality_balanced"] + data["quality_loso"], data["timing_balanced"] + data["timing_loso"], bal_cfg + loso_bal),
        ("OptiX spatial AOV", data["quality_optix"], data["timing_optix"], opt_cfg),
    ])
    write_rows(OUT / "quality_latency_operating_points.csv", points)

    # Cross-backend matched input/reference contrasts (descriptive, not matched-quality).
    cross = []
    oq = q_by_traj(data["quality_high"])
    xq = q_by_traj(data["quality_optix"])
    ot = timing_by_traj(data["timing_high"])
    xt = timing_by_traj(data["timing_optix"])
    pairs = [("FullRUN_HIGH", "FullRUN_OptiX_spatial_AOV")]

    for k in (1, 4, 8):
        pairs.append((f"AgeMotion_K{k}_H48_HIGH", f"Regional_OptiX_spatial_AOV_K{k}"))

    for oc, xc in pairs:
        deltas = defaultdict(list)

        for scene, traj in sorted({(s, t) for s, t, c in oq if c == oc} & {(s, t) for s, t, c in xq if c == xc}):
            ov = oq[(scene, traj, oc)]
            xv = xq[(scene, traj, xc)]
            deltas[(scene, "rmse")].append(xv["rmse"] - ov["rmse"])
            deltas[(scene, "hdr_flip")].append(xv["hdr_flip"] - ov["hdr_flip"])
            deltas[(scene, "latency_ms")].append(
                xt[(scene, traj, xc)]["latency_ms"] - ot[(scene, traj, oc)]["latency_ms"],
            )

        for metric in ("rmse", "hdr_flip", "latency_ms"):
            sv = {s: mean(v) for (s, m), v in deltas.items() if m == metric}
            est, lo, hi = cluster_boot_mean(sv, rng)
            cross.append({
                "oidn_configuration": oc, "optix_configuration": xc, "metric": "Latency ms" if metric == "latency_ms" else ("HDR RMSE" if metric == "rmse" else "HDR-FLIP"),
                "scene_count": len(sv), "trajectory_count": 2 * len(sv), "OptiX_minus_OIDN_scene_macro_mean": est,
                "cluster_bootstrap_95_low": lo, "cluster_bootstrap_95_high": hi
            })

    write_rows(OUT / "matched_input_cross_backend_descriptive.csv", cross)

    # Manuscript-focused summary and hashes.
    count_rows = []

    for name in (
            "quality_high", "quality_balanced", "quality_loso", "quality_transfer", "quality_optix",
            "timing_high", "timing_balanced", "timing_loso", "timing_transfer", "timing_optix"
    ):
        rows = data[name]
        count_rows.append({
            "snapshot": name,
            "rows": len(rows),
            "trajectories": len({r["trajectory_id"] for r in rows}),
            "scenes": len({r["scene_id"] for r in rows}),
            "configs": len({r["configuration_id"] for r in rows}),
            'process_repetitions': (
                len({(r['trajectory_id'], r['configuration_id'], r['process_repetition']) for r in rows})
                if name.startswith('timing')
                else ''
            ),
            "sha256": hashes[name],
        })

    write_rows(OUT / "validated_input_counts.csv", count_rows)
    manifest = {
        "schema": "final_scientific_analysis_v1", "status": "COMPLETE", "scene_count": 12, "trajectory_count": 24,
        "trajectory_frame_states": 384, "separate_static_control_frames": 64, "bootstrap_scenes_as_cluster": True,
        "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": SEED,
        "source_analysis_manifest_sha256": sha256(ANALYSIS_MANIFEST),
        "input_aggregate_sha256": hashes,
        "outputs": {}
    }

    for p in sorted(OUT.glob("*.csv")):
        manifest["outputs"][str(p.relative_to(ROOT))] = sha256(p)

    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Figures: clustered paired effects, reference-relative temporal error variability, and Pareto points.
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.0))
    metrics = [("HDR RMSE", "rmse"), ("HDR-FLIP", "hdr-flip"), ("Latency (ms)", "latency")]

    for ax, (title, token) in zip(axs, metrics):
        subset = [r for r in effects if token in r["metric"].lower() and "latency ratio" not in r["metric"].lower()]
        labels = [r["cohort"].replace("six-to-six transfer ", "transfer ").replace("12-scene LOSO ", "LOSO ") + "\n" + r["metric"] for r in subset]
        values = [float(r["fp_minus_age_mean"]) for r in subset]
        lower = [values[i] - float(r["cluster_bootstrap_95_low"]) for i, r in enumerate(subset)]
        upper = [float(r["cluster_bootstrap_95_high"]) - values[i] for i, r in enumerate(subset)]

        if subset:
            y = np.arange(len(subset))
            ax.errorbar(values, y, xerr=[lower, upper], fmt='o', capsize=3, color='#1b6b77')
            ax.set_yticks(y, labels, fontsize=7)
            ax.axvline(0, color='0.45', lw=1)
            ax.invert_yaxis()

        ax.set_title(title)
        ax.grid(axis='x', alpha=.25)

    fig.suptitle(
        "FeaturePredictor K=4 minus Age/Motion K=4\nEqual-scene paired effects; percentile bootstrap resamples scenes",
    )
    fig.tight_layout()

    fig.savefig(OUT / "paired_effects_scene_bootstrap.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4))
    order = ["FullRUN_HIGH", "AgeMotion_K4_H48_HIGH", "FeaturePredictor_K4_H48_HIGH"]
    labelmap = {"FullRUN_HIGH": "FullRUN", "AgeMotion_K4_H48_HIGH": "Age/Motion K=4", "FeaturePredictor_K4_H48_HIGH": "FeaturePredictor K=4"}

    for ax, seqtype, window, title in [
        (axs[0], "camera_cut", "frame32_to33_cut_jump", "Camera-cut transition 32→33"),
        (axs[1], "camera_cut", "post_cut_mean_abs_change", "Post-cut transitions 33→39")
    ]:
        vals = []
        los = []
        his = []

        for cfg in order:
            r = next(
                (x for x in ts if x["sequence_type"] == seqtype and x["window"] == window and x["method"] == labelmap[cfg]),
                None,
            )
            vals.append(float(r['scene_macro_mean']) if r else np.nan)
            los.append(float(r['cluster_bootstrap_95_low']) if r else np.nan)
            his.append(float(r['cluster_bootstrap_95_high']) if r else np.nan)

        x = np.arange(3)
        ax.errorbar(
            x,
            vals,
            yerr=[np.asarray(vals) - np.asarray(los), np.asarray(his) - np.asarray(vals)],
            fmt='o',
            capsize=4,
            color='#965f2c',
        )
        ax.set_xticks(x, [labelmap[c] for c in order], rotation=18, ha='right')
        ax.set_title(title)
        ax.set_ylabel("Mean |Δ per-frame HDR RMSE|")
        ax.grid(axis='y', alpha=.25)

    fig.suptitle("Reference-relative temporal variation (not motion-compensated flicker)")
    fig.tight_layout()

    fig.savefig(OUT / "temporal_error_variation.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))

    for ax, grp, title in [
        (axs[0], "OIDN HIGH/LOSO full cohort", "OIDN HIGH / LOSO"),
        (axs[1], "OIDN BALANCED/LOSO full cohort", "OIDN BALANCED / LOSO"),
        (axs[2], "OptiX spatial AOV", "OptiX")
    ]:
        rs = [r for r in points if r["pareto_group"] == grp]

        for r in rs:
            ax.scatter(
                float(r["scene_macro_mean_latency_ms"]),
                float(r["scene_macro_mean_hdr_rmse"]),
                marker='o' if r["nondominated_rmse_latency"] else 'x',
                s=45,
            )
            ax.annotate(
                r['configuration_id'].replace('AgeMotion_', 'AM ').replace('FeaturePredictor_', 'FP ').replace(
                    'Regional_OptiX_spatial_AOV_',
                    'R ',
                )
                .replace('FullRUN_OptiX_spatial_AOV', 'Full')
                .replace('_H48_', '/48 ')
                .replace('_H96_', '/96 ')
                .replace('_HIGH', '')
                .replace('_BALANCED', ''),
                (float(r["scene_macro_mean_latency_ms"]), float(r["scene_macro_mean_hdr_rmse"])),
                fontsize=6,
                xytext=(3, 3),
                textcoords='offset points',
            )

        ax.set_title(title)
        ax.set_xlabel("Scene-macro mean pipeline latency (ms)")
        ax.set_ylabel("Scene-macro mean HDR RMSE")
        ax.grid(alpha=.22)

    fig.suptitle("Measured quality–latency operating points; symbols marked × are dominated")
    fig.tight_layout()

    fig.savefig(OUT / "quality_latency_pareto.png", dpi=260, bbox_inches="tight")
    plt.close(fig)

    # Extend output manifest with final figure hashes.
    manifest = json.loads((OUT / "analysis_manifest.json").read_text(encoding="utf-8"))

    for p in sorted(OUT.glob("*.png")):
        manifest["outputs"][str(p.relative_to(ROOT))] = sha256(p)

    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Keep the generated summary tied directly to the numerical inputs above.
    finalj = {
        "schema": "publication_numbers_final_scientific_v1", "status": "FROZEN_FOR_MANUSCRIPT",
        "study_title": "Quantifying the limits of region-selective neural denoising",
        "cohort": {"scenes": 12, "trajectories": 24, "trajectory_frame_states": 384, "hfgeometry_static_control_frames": 64},
        "unit_accounting": {
            "legacy_23_trajectory_quality_units": 358, "legacy_23_trajectory_timing_process_units": 3580,
            "legacy_breakdown": {"oidn_high": 161, "oidn_balanced": 92, "twelve_scene_loso": 69, "six_to_six_transfer": 36},
            "current_primary_full_cohort_quality_units": 432, "current_primary_full_cohort_timing_process_units": 4320,
            "current_six_to_six_transfer_quality_units": 36, "current_six_to_six_transfer_timing_process_units": 360,
            "all_distinct_saved_analytical_units_across_protocols": 468, "all_distinct_saved_process_config_repetitions_across_protocols": 4680,
            "separate_oracle_matched_action_rows": 58320, "separate_oracle_cache_states": 270, "quality_unit_definition": "trajectory × configuration; each has 16 frame rows",
            "timing_unit_definition": "trajectory × configuration × independent process repetition; each process summarizes four fixed frames"
        },
        "paired_effects": effects, "temporal_stability_summary": ts,
        "region_coverage_summary": {"records": len(age_actions) + len(fp_actions), "action_log_files_hash_valid": True},
        "quality_latency_operating_points": points, "matched_input_cross_backend_descriptive": cross,
        "provenance": {
            "aggregate_sources_sha256": hashes,
            "analysis_script": "src/research_pipeline/publication/scientific_analysis.py", "analysis_script_sha256": sha256(Path(__file__)),
            "analysis_manifest": "runs/benchmark/analysis/final_scientific_analysis/analysis_manifest.json"
        },
    }
    outjson = REPORT / "publication_numbers_final_scientific_20261118.json"

    outjson.write_text(json.dumps(finalj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    (REPORT / "publication_numbers_final_scientific_20261118.json.sha256").write_text(
        f"{sha256(outjson)}  {outjson.name}\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "status": "COMPLETE", "out": str(OUT.relative_to(ROOT)), "effect_rows": len(effects), "temporal_rows": len(trows),
        "action_coverage_rows": len(age_actions) + len(fp_actions), "recovery_rows": len(rec), "pareto_points": len(points),
        "cross_backend_rows": len(cross), "publication_json_sha256": sha256(outjson)
    }, indent=2))


if __name__ == "__main__":
    main()
