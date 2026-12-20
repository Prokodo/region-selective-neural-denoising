import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from ...core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


SEED = 20261118
BOOTSTRAPS = 20_000
FRAMES = list(range(24, 40))
POST_CUT = list(range(33, 40))
METHODS = ("RoundRobinK4", "FeaturePredictor", "AgeMotion", "FullRUN")

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    ),
).resolve()
MANIFEST = OUT / "manifests/experiment_manifest.json"
RUN_STATE = OUT / "manifests/quality_run_state.json"


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict]:
    return _shared_read_csv(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to create empty result CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def parse_ids(text: str) -> list[int]:
    if not text:
        return []

    return [int(part) for part in text.split(";") if part]


def mean(values: list[float | int]) -> float | int:
    return float(statistics.fmean(values))


def scene_bootstrap(
    values: list[float | int],
    rng: np.random.Generator,
) -> tuple[float | int, float | int]:
    x = np.asarray(values, dtype=np.float64)
    draws = rng.choice(x, size=(BOOTSTRAPS, len(x)), replace=True).mean(axis=1)
    return tuple(map(float, np.quantile(draws, [0.025, 0.975])))


def read_methods(manifest: dict) -> tuple[dict, dict, dict, dict]:
    q = {m: {} for m in METHODS}
    acts = {m: {} for m in METHODS}

    sources = {}
    rr_state = json.loads(RUN_STATE.read_text(encoding="utf-8-sig"))

    if rr_state.get("status") != "COMPLETE" or rr_state.get("jobs_validated") != 24:
        raise ValueError("Round-Robin campaign is not complete and validated")

    rr_by_traj = {r["trajectory_id"]: r for r in rr_state["jobs"]}

    if len(rr_by_traj) != 24 or any(v.get("status") != "VALIDATED" for v in rr_by_traj.values()):
        raise ValueError("Round-Robin checkpoint set is incomplete")

    for rec in manifest["jobs"]:
        traj = rec["trajectory_id"]
        rr = rr_by_traj[traj]
        out = Path(rr["output_dir"])
        rrq, rra = out / "streaming_quality.csv", out / "streaming_actions.csv"

        for path in (rrq, rra):
            if not path.is_file():
                raise FileNotFoundError(path)

        qrows = read_csv(rrq)
        if len(qrows) != 16 or {int(r["frame"]) for r in qrows} != set(FRAMES):
            raise ValueError(f"Round-Robin quality rows incomplete: {traj}")

        q["RoundRobinK4"][traj] = {int(r["frame"]): r for r in qrows}
        acts["RoundRobinK4"][traj] = read_csv(rra)

        for method in ("FeaturePredictor", "AgeMotion", "FullRUN"):
            source = rec["source_jobs"][method]
            quality_path = Path(source["quality_path"])

            if sha(quality_path) != source["quality_sha256"]:
                raise ValueError(f"Frozen quality source hash mismatch: {quality_path}")

            summary_path = Path(source["summary_path"])

            if sha(summary_path) != source["summary_sha256"]:
                raise ValueError(f"Frozen summary source hash mismatch: {summary_path}")

            baseline = read_csv(quality_path)

            if len(baseline) != 16 or {int(r["frame"]) for r in baseline} != set(FRAMES):
                raise ValueError(f"Frozen baseline is not matched on frames 24-39: {method}/{traj}")

            q[method][traj] = {int(r["frame"]): r for r in baseline}
            summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))

            action_path = Path(summary["action_log"])
            acts[method][traj] = read_csv(action_path)
            sources[(method, traj)] = {
                "quality_path": str(quality_path.resolve()),
                "quality_sha256": source["quality_sha256"],
                "summary_path": str(summary_path.resolve()),
                "summary_sha256": source["summary_sha256"],
                "action_path": str(action_path.resolve()),
                "action_sha256": sha(action_path)
            }

        sources[("RoundRobinK4", traj)] = {
            "quality_path": str(rrq.resolve()),
            "quality_sha256": sha(rrq),
            "summary_path": str((out / "summary.json").resolve()),
            "summary_sha256": sha(out / "summary.json"),
            "action_path": str(rra.resolve()),
            "action_sha256": sha(rra)
        }

    return q, acts, rr_by_traj, sources


def exact_coverage(
    action_rows: list[dict],
    geometry: list[dict],
    window: list[int],
    *,
    fullrun: bool = False,
) -> dict:
    by_id = {int(r["region_id"]): tuple(map(int, r["core_rect"])) for r in geometry}

    if not by_id:
        raise ValueError("Missing core geometry")

    selected_events = []
    if fullrun:
        selected_events = [(frame, list(sorted(by_id))) for frame in window]
    else:
        action_by_frame = {int(r["frame"]): parse_ids(r.get("selected_region_ids", "")) for r in action_rows}

        for frame in window:
            if frame not in action_by_frame:
                raise ValueError(f"Missing selected core log for frame {frame}")

            ids = action_by_frame[frame]
            if len(ids) != 4 or len(set(ids)) != 4 or any(rid not in by_id for rid in ids):
                raise ValueError(f"Invalid four-core action at frame {frame}")

            selected_events.append((frame, ids))

    all_ids = [rid for _, ids in selected_events for rid in ids]
    unique_ids = sorted(set(all_ids))

    area_by_id = {rid: by_id[rid][2] * by_id[rid][3] for rid in unique_ids}
    unique_pixels = sum(area_by_id.values())
    refresh_pixels = sum(by_id[rid][2] * by_id[rid][3] for rid in all_ids)

    w = max(x + rw for x, y, rw, rh in by_id.values())
    h = max(y + rh for x, y, rw, rh in by_id.values())

    if unique_pixels > w * h:
        raise ValueError("Unique core area exceeds frame area")

    return {
        "window_start": window[0], "window_end": window[-1],
        "update_frame_count": len(window), "refresh_event_count": len(all_ids),
        "unique_core_count": len(unique_ids), "core_count": len(by_id),
        "unique_core_fraction": unique_pixels / (w * h),
        "unique_refreshed_pixels": unique_pixels, "image_pixels": w * h,
        "unique_pixel_coverage_fraction": unique_pixels / (w * h),
        "cumulative_refreshed_pixels_including_repeats": refresh_pixels,
        "repeated_core_refresh_events": len(all_ids) - len(unique_ids),
        "repeated_refreshed_pixels": refresh_pixels - unique_pixels,
        "unique_core_ids": ";".join(map(str, unique_ids))
    }


def recovery_record(
    method: str,
    scene: str,
    traj: str,
    q: dict,
    actions: list[dict],
    geometry: list[dict],
    metric: str,
    threshold: float | int,
) -> dict:
    col = "rmse" if metric == "HDR RMSE" else "hdr_flip_mean"
    full = q["FullRUN"][traj]
    method_rows = q[method][traj]
    ratios = [(frame, float(method_rows[frame][col]) / float(full[frame][col])) for frame in POST_CUT]

    confirm = None

    for (f0, r0), (f1, r1) in zip(ratios, ratios[1:]):
        if f1 == f0 + 1 and r0 <= threshold and r1 <= threshold:
            confirm = f1
            break

    ids_through = []

    if confirm is not None and method != "FullRUN":
        for row in actions:
            frame = int(row["frame"])

            if 33 <= frame <= confirm:
                ids_through.extend(parse_ids(row.get("selected_region_ids", "")))

    return {
        "scene_id": scene, "trajectory_id": traj, "sequence_type": "camera_cut",
        "method": method, "metric": metric, "threshold_ratio": threshold,
        "first_post_cut_frame": 33,
        "second_confirming_frame": confirm if confirm is not None else "RIGHT_CENSORED_AT_FRAME39",
        "recovered_within_window": confirm is not None,
        "recovery_latency_frames_after_cut": (confirm - 33 + 1) if confirm is not None else "",
        "post_cut_ratio_series": ";".join(f"{f}:{v:.9g}" for f, v in ratios),
        "unique_core_ids_through_confirmation": ";".join(map(str, sorted(set(ids_through)))) if confirm is not None else "",
        "core_count": len(geometry)
    }


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    q, actions, rr_states, sources = read_methods(manifest)
    job_by_traj = {r["trajectory_id"]: r for r in manifest["jobs"]}

    trajectories = sorted(job_by_traj)

    if len(trajectories) != 24 or set(q) != set(METHODS):
        raise ValueError("Matched 12-scene/24-trajectory quality set is incomplete")

    per_frame, quality_summary = [], []

    for traj in trajectories:
        jobrec = job_by_traj[traj]
        scene = jobrec["scene_id"]

        for frame in FRAMES:
            row = {"scene_id": scene, "trajectory_id": traj, "sequence_type": jobrec["sequence_type"], "frame": frame}

            for method in METHODS:
                metrics = q[method][traj][frame]
                row[f"{method}_hdr_rmse"] = float(metrics["rmse"])
                row[f"{method}_hdr_flip"] = float(metrics["hdr_flip_mean"])

            per_frame.append(row)

        for method in METHODS:
            rvals = [float(q[method][traj][f]["rmse"]) for f in FRAMES]
            fvals = [float(q[method][traj][f]["hdr_flip_mean"]) for f in FRAMES]
            quality_summary.append({
                "scene_id": scene, "trajectory_id": traj,
                "sequence_type": jobrec["sequence_type"], "method": method,
                "frames_in_mean": len(FRAMES), "frame_start": FRAMES[0],
                "frame_end": FRAMES[-1], "mean_hdr_rmse": mean(rvals),
                "mean_hdr_flip": mean(fvals),
                "source_quality_sha256": sources[(method, traj)]["quality_sha256"],
                "source_action_sha256": sources[(method, traj)]["action_sha256"]
            })

    write_csv(OUT / "quality/round_robin_per_frame.csv", per_frame)

    write_csv(OUT / "quality/round_robin_quality_results.csv", quality_summary)

    scene_rows = []
    summary_lookup = {(r["trajectory_id"], r["method"]): r for r in quality_summary}

    for scene in sorted({v["scene_id"] for v in job_by_traj.values()}):
        tr = sorted(t for t in trajectories if job_by_traj[t]["scene_id"] == scene)

        if len(tr) != 2:
            raise ValueError(f"Expected two trajectories in scene {scene}, found {len(tr)}")

        row = {"scene_id": scene, "trajectory_count": 2}

        for method in METHODS:
            row[f"{method}_hdr_rmse"] = mean([summary_lookup[(t, method)]["mean_hdr_rmse"] for t in tr])
            row[f"{method}_hdr_flip"] = mean([summary_lookup[(t, method)]["mean_hdr_flip"] for t in tr])

        for other in ("FeaturePredictor", "AgeMotion", "FullRUN"):
            row[f"RR_minus_{other}_hdr_rmse"] = row["RoundRobinK4_hdr_rmse"] - row[f"{other}_hdr_rmse"]
            row[f"RR_minus_{other}_hdr_flip"] = row["RoundRobinK4_hdr_flip"] - row[f"{other}_hdr_flip"]

        scene_rows.append(row)

    write_csv(OUT / "quality/round_robin_scene_comparison.csv", scene_rows)
    rng = np.random.default_rng(SEED)

    comparison = []

    for other in ("FeaturePredictor", "AgeMotion", "FullRUN"):
        traj_deltas = defaultdict(lambda: {"rmse": [], "flip": []})

        for traj in trajectories:
            for endpoint, key in (("HDR RMSE", "mean_hdr_rmse"), ("HDR-FLIP", "mean_hdr_flip")):
                rr = summary_lookup[(traj, "RoundRobinK4")][key]
                base = summary_lookup[(traj, other)][key]
                traj_deltas[endpoint]["rmse" if endpoint == "HDR RMSE" else "flip"].append((traj, rr - base))

        for endpoint, metric in (("HDR RMSE", "rmse"), ("HDR-FLIP", "flip")):
            td = {traj: delta for traj, delta in traj_deltas[endpoint][metric]}

            per_scene = []
            trajectory_wins = trajectory_reg = 0

            for traj in trajectories:
                d = td[traj]
                trajectory_wins += d < 0
                trajectory_reg += d > 0

            for row in scene_rows:
                per_scene.append(row[f"RR_minus_{other}_{metric_key(metric)}"])

            low, high = scene_bootstrap(per_scene, rng)
            comparison.append({
                "comparison": f"RoundRobinK4 minus {other}", "metric": endpoint,
                "scene_count": 12, "trajectory_count": 24,
                "scene_macro_mean_difference": mean(per_scene),
                "scene_cluster_bootstrap_95_low": low,
                "scene_cluster_bootstrap_95_high": high,
                "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": SEED,
                "trajectory_wins_lower_error": trajectory_wins,
                "trajectory_regressions_higher_error": trajectory_reg,
                "scene_wins_lower_error": sum(v < 0 for v in per_scene),
                "scene_regressions_higher_error": sum(v > 0 for v in per_scene)
            })

    write_csv(OUT / "quality/round_robin_paired_comparisons.csv", comparison)

    coverage_rows = []
    recovery_rows = []
    recovery_summary = []

    for traj in trajectories:
        jobrec = job_by_traj[traj]
        geometry = jobrec["regions"]
        scene, seqtype = jobrec["scene_id"], jobrec["sequence_type"]

        for method in METHODS:
            arows = actions[method][traj]

            if method != "FullRUN" and len(arows) != 15:
                raise ValueError(f"Expected 15 regional actions for {method}/{traj}")

            if method == "FullRUN" and len(arows) != 15:
                raise ValueError(f"Expected 15 FullRUN action records for {traj}")
            # FullRUN refreshes the whole frame at every post-initialization update.
            for label, window in (("sequence_frames25_39", list(range(25, 40))), ("late_window_frames33_39", POST_CUT)):
                cov = exact_coverage(arows, geometry, window, fullrun=method == "FullRUN")
                row = {
                    "scene_id": scene, "trajectory_id": traj, "sequence_type": seqtype,
                    "method": method, "window": label, **cov
                }

                coverage_rows.append(row)

            for metric in ("HDR RMSE", "HDR-FLIP"):
                for threshold in (1.10, 1.25):
                    if seqtype == "camera_cut":
                        rec = recovery_record(method, scene, traj, q, arows, geometry, metric, threshold)
                        recovery_rows.append(rec)

    write_csv(OUT / "quality/round_robin_coverage.csv", coverage_rows)

    write_csv(OUT / "quality/round_robin_recovery.csv", recovery_rows)

    for method in METHODS:
        for metric in ("HDR RMSE", "HDR-FLIP"):
            for threshold in (1.10, 1.25):
                rows = [r for r in recovery_rows if r["method"] == method and r["metric"] == metric and r["threshold_ratio"] == threshold]
                recovery_summary.append({
                    "method": method, "metric": metric, "threshold_ratio": threshold,
                    "camera_cut_trajectories": len(rows),
                    "recovered": sum(bool(r["recovered_within_window"]) for r in rows),
                    "right_censored_at_frame39": sum(not bool(r["recovered_within_window"]) for r in rows),
                    "median_second_confirming_frame": (
                        float(np.median([int(r["second_confirming_frame"]) for r in rows if r["recovered_within_window"]]))
                        if any(r["recovered_within_window"] for r in rows) else ""
                    )
                })

    write_csv(OUT / "quality/round_robin_recovery_summary.csv", recovery_summary)

    coverage_summary = []

    for method in METHODS:
        for seqtype in ("camera_cut", "lateral_pan"):
            for window in ("sequence_frames25_39", "late_window_frames33_39"):
                rows = [r for r in coverage_rows if r["method"] == method and r["sequence_type"] == seqtype and r["window"] == window]

                if not rows:
                    continue

                coverage_summary.append({
                    "method": method, "sequence_type": seqtype, "window": window,
                    "trajectory_count": len(rows),
                    "scene_macro_mean_unique_pixel_coverage": mean([
                        mean([float(x["unique_pixel_coverage_fraction"]) for x in rows if x["scene_id"] == scene])
                        for scene in sorted({x["scene_id"] for x in rows})
                    ]),
                    'scene_macro_mean_unique_core_count': mean([
                        mean([float(x['unique_core_count']) for x in rows if x['scene_id'] == scene])
                        for scene in sorted({x['scene_id'] for x in rows})
                    ]),
                    "scene_macro_mean_repeated_core_refresh_events": mean([
                        mean([float(x["repeated_core_refresh_events"]) for x in rows if x["scene_id"] == scene])
                        for scene in sorted({x["scene_id"] for x in rows})
                    ])
                })

    write_csv(OUT / "quality/round_robin_coverage_summary.csv", coverage_summary)
    generate_figure(scene_rows, recovery_summary, coverage_summary)
    report = build_report(
        quality_summary,
        comparison,
        recovery_summary,
        coverage_summary,
    )

    (OUT / "reports/round_robin_vs_existing_methods.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "status": "ANALYSIS_COMPLETE", "trajectories": 24,
        "per_frame_rows": len(per_frame), "quality_summary_rows": len(quality_summary),
        "scene_rows": len(scene_rows), "recovery_rows": len(recovery_rows),
        "coverage_rows": len(coverage_rows),
        "report": str((OUT / 'reports/round_robin_vs_existing_methods.md').resolve())
    }, indent=2))
    return 0


def metric_key(metric: str) -> str:
    return "hdr_rmse" if metric == "rmse" else "hdr_flip"


def generate_figure(
    scene_rows: list[dict],
    recoveries: list[dict],
    coverage: list[dict],
) -> None:
    path = OUT / "round_robin_figures.pdf"
    methods = ("FeaturePredictor", "AgeMotion", "FullRUN")
    colors = {"FeaturePredictor": "#3569a8", "AgeMotion": "#e17c05", "FullRUN": "#4d4d4d"}
    display = {"RoundRobinK4": "Round-Robin", "FeaturePredictor": "FeaturePredictor", "AgeMotion": "Age/Motion", "FullRUN": "FullRUN"}

    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

        for ax, metric, title, _ in (
            (axes[0], "hdr_rmse", "HDR RMSE by scene", "Round-Robin minus comparator"),
            (axes[1], "hdr_flip", "HDR-FLIP by scene", "Round-Robin minus comparator"),
        ):
            x = np.arange(len(scene_rows))

            for method in methods:
                delta = [float(row[f"RR_minus_{method}_{metric}"]) for row in scene_rows]
                ax.plot(x, delta, marker="o", linewidth=1.4, label=method, color=colors[method])

            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x, [r["scene_id"] for r in scene_rows], rotation=65, ha="right")
            ax.set_title(title)
            ax.set_ylabel("Δ error (lower favors Round-Robin)")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False)

        fig.suptitle("Round-Robin K=4: scene-macro paired quality differences")
        fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.30, wspace=0.28)

        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

        for ax, metric in zip(axes, ("HDR RMSE", "HDR-FLIP")):
            for method in ("RoundRobinK4", "FeaturePredictor", "AgeMotion"):
                rows = [
                    r
                    for r in recoveries
                    if r["method"] == method
                    and r["metric"] == metric
                    and float(r["threshold_ratio"]) == 1.10
                ]

                recovered = int(rows[0]["recovered"]) if rows else 0
                denom = int(rows[0]["camera_cut_trajectories"]) if rows else 12
                ax.bar(
                    display[method],
                    recovered,
                    color={"RoundRobinK4": "#3a923a", "FeaturePredictor": "#3569a8", "AgeMotion": "#e17c05"}[method],
                )
                ax.text(display[method], recovered + 0.15, f"{recovered}/{denom}", ha="center", va="bottom")

            ax.set_ylim(0, 13)
            ax.set_ylabel("Camera-cut trajectories recovered by frame 39")
            ax.set_title(f"{metric}, 1.10× diagnostic threshold")
            ax.tick_params(axis="x", rotation=12, labelsize=9)
            ax.grid(axis="y", alpha=0.25)

        fig.suptitle("Seven-frame post-cut recovery (right-censored at frame 39)")
        fig.subplots_adjust(left=0.10, right=0.98, top=0.82, bottom=0.18, wspace=0.28)

        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5.2))
        x = np.arange(4)

        for seqtype, color in (("camera_cut", "#4267a9"), ("lateral_pan", "#b64b4b")):
            values = []

            for method in METHODS:
                row = next(
                    r
                    for r in coverage
                    if r["method"] == method
                    and r["sequence_type"] == seqtype
                    and r["window"] == "late_window_frames33_39"
                )
                values.append(float(row["scene_macro_mean_unique_pixel_coverage"]) * 100)

            ax.plot(x, values, marker="o", linewidth=2, label=seqtype.replace("_", " "), color=color)

        ax.set_xticks(x, [display[m] for m in METHODS], rotation=15, ha="right")
        ax.set_ylabel("Mean unique clipped pixel area refreshed (%)")
        ax.set_title("Unique spatial coverage in stored frames 33–39")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.20)

        pdf.savefig(fig)
        plt.close(fig)


def build_report(
    quality: list[dict],
    comparisons: list[dict],
    recovery: list[dict],
    coverage: list[dict],
) -> str:
    lines = [
        "# Round-Robin K=4 quality results", "",
        "## Scene-macro quality summary", "",
        "| Method | HDR RMSE | HDR-FLIP |", "|---|---:|---:|"
    ]

    for method in METHODS:
        subset = [r for r in quality if r["method"] == method]
        byscene = defaultdict(lambda: {"rmse": [], "flip": []})

        for r in subset:
            byscene[r["scene_id"]]["rmse"].append(float(r["mean_hdr_rmse"]))
            byscene[r["scene_id"]]["flip"].append(float(r["mean_hdr_flip"]))

        lines.append(
            f"| {method} | {mean([mean(v['rmse']) for v in byscene.values()]):.6f} | {mean([mean(v['flip']) for v in byscene.values()]):.6f} |",
        )

    lines += [
        "", "## Paired comparisons", "",
        (
            '| Comparator | Metric | Mean paired scene difference | Scene-cluster 95% interval | '
            'Trajectory wins / regressions | Scene wins / regressions |'
        ), '|---|---|---:|---:|---:|---:|'
    ]

    for r in comparisons:
        lines.append((
            '| '
            f"{r['comparison'].split('minus ', 1)[1]}"
            ' | '
            f"{r['metric']}"
            ' | '
            f"{r['scene_macro_mean_difference']:.6f}"
            ' | ['
            f"{r['scene_cluster_bootstrap_95_low']:.6f}"
            ', '
            f"{r['scene_cluster_bootstrap_95_high']:.6f}"
            '] | '
            f"{r['trajectory_wins_lower_error']}"
            '/'
            f"{r['trajectory_regressions_higher_error']}"
            ' | '
            f"{r['scene_wins_lower_error']}"
            '/'
            f"{r['scene_regressions_higher_error']}"
            ' |'
        ))

    lines += [
        "", "## Camera-cut recovery", "",
        "| Method | Metric | Threshold | Recovered / cut trajectories | Median confirming frame |", "|---|---|---:|---:|---:|"
    ]

    for r in recovery:
        lines.append((
            '| '
            f"{r['method']}"
            ' | '
            f"{r['metric']}"
            ' | '
            f"{float(r['threshold_ratio']):.2f}"
            '× | '
            f"{r['recovered']}"
            '/'
            f"{r['camera_cut_trajectories']}"
            ' | '
            f"{(r['median_second_confirming_frame'] if r['median_second_confirming_frame'] != '' else '—')}"
            ' |'
        ))

    lines += [
        "", "## Actual clipped pixel coverage", "",
        "| Method | Sequence | Window | Mean unique pixel coverage | Mean unique cores | Mean repeated core refreshes |", "|---|---|---|---:|---:|---:|"
    ]

    for r in coverage:
        lines.append((
            '| '
            f"{r['method']}"
            ' | '
            f"{r['sequence_type']}"
            ' | '
            f"{r['window']}"
            ' | '
            f"{float(r['scene_macro_mean_unique_pixel_coverage']) * 100:.2f}"
            '% | '
            f"{r['scene_macro_mean_unique_core_count']:.2f}"
            ' | '
            f"{r['scene_macro_mean_repeated_core_refresh_events']:.2f}"
            ' |'
        ))

    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
