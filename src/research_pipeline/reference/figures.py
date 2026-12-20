import csv
import json
from pathlib import Path
from ..publication.paths import resolve_packet_path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "results/reference_512spp"
OUT = ROOT / "runs/reference_512spp/figures_revalidated_512spp"
REPORT = ROOT / "runs/reference_512spp/reports/publication_numbers_revalidated_512spp_final.json"
OLD = resolve_packet_path("reference_512spp/tables/publication_numbers_final.json")
Q = EXP / "tables/quality_frames_512spp.csv"
QSUM = EXP / "tables/quality_trajectory_summary_512spp.csv"
OPT = EXP / "tables/optix_quality_revalidation/optix_quality_512spp.csv"

SCENES = ["Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"]
COLORS = {
    "FullRUN": "#252525", "Age/Motion K=1": "#2878B5", "Age/Motion K=4": "#F28E2B",
    "Age/Motion K=8": "#4E9F50", "FeaturePredictor K=4": "#B05AA1"
}
MARKERS = {"FullRUN": "o", "Age/Motion K=1": "s", "Age/Motion K=4": "^", "Age/Motion K=8": "D", "FeaturePredictor K=4": "P"}


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path):
    return _shared_read_csv(path)


def write_csv(path: Path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def savefig(fig, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=240, bbox_inches="tight")

    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(REPORT.read_text(encoding="utf-8"))

    if frozen.get("status") != "FROZEN_FOR_MANUSCRIPT":
        raise RuntimeError("Publication evidence is not frozen for manuscript use")

    source_hashes = frozen["source_hashes"]

    for p in (Q, QSUM, OPT, OLD):
        rel = p.relative_to(ROOT).as_posix()
        expected = source_hashes.get(rel)

        if expected and sha(p) != expected:
            raise RuntimeError(f"Source hash mismatch: {rel}")

    q, qsum, opt = read_csv(Q), read_csv(QSUM), read_csv(OPT)
    old = json.loads(OLD.read_text(encoding="utf-8"))
    timing = old["results"]["all_quality_latency_points"]
    time_index = {(r["dataset_id"], r["quality_mode"], str(r["halo"]), int(r["K"]), r["method"]): r for r in timing}
    q_index = {}

    for r in q:
        if r["quality_mode"] == "HIGH" and 25 <= int(r["frame"]) <= 39:
            q_index.setdefault(
                (r["dataset_id"], r["policy"], r["budget_regions"], r["halo_each_side_pixels"]),
                [],
            ).append(
                r,
            )

    dataset_scene = {}

    for r in q:
        if r["quality_mode"] == "HIGH":
            dataset_scene[r["dataset_id"]] = r["scene_id"]

    # Figure 2: FP minus Age/Motion at matched K=4, normalized by same-frame FullRUN.
    diffs = []

    for dataset, scene in dataset_scene.items():
        if scene not in SCENES:
            continue

        am = [r for r in q_index.get((dataset, "AgeMotion", "4", "48"), []) if 25 <= int(r["frame"]) <= 39]
        fp = [r for r in q_index.get((dataset, "FeaturePredictor", "4", "48"), []) if 25 <= int(r["frame"]) <= 39]
        full = [r for r in q_index.get((dataset, "FullRUN", "1", "all"), []) if 25 <= int(r["frame"]) <= 39]
        amap = {r["frame"]: r for r in am}
        fpmap = {r["frame"]: r for r in fp}
        fmap = {r["frame"]: r for r in full}
        shared = sorted(set(amap) & set(fpmap) & set(fmap), key=int)

        if not shared:
            continue

        for metric, col in (("RMSE", "rmse"), ("HDR-FLIP", "hdr_flip_mean")):
            am_mean = np.mean([float(amap[f][col]) for f in shared])
            fp_mean = np.mean([float(fpmap[f][col]) for f in shared])
            full_mean = np.mean([float(fmap[f][col]) for f in shared])
            diffs.append({
                "scene": scene, "dataset_id": dataset, "metric": metric,
                "AM_mean": am_mean, "FP_mean": fp_mean, "FullRUN_mean": full_mean,
                "FP_minus_AM_relative_to_FullRUN_percent": 100.0 * (fp_mean - am_mean) / full_mean,
                "matched_frames": ";".join(shared), "reference_spp": 512
            })

    write_csv(OUT / "figure2_fp_am_quality_delta_source.csv", diffs,
        [
            "scene", "dataset_id", "metric", "AM_mean", "FP_mean", "FullRUN_mean",
            "FP_minus_AM_relative_to_FullRUN_percent", "matched_frames", "reference_spp"
        ])
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=False)

    for ax, metric in zip(axes, ("RMSE", "HDR-FLIP")):
        sub = [r for r in diffs if r["metric"] == metric]

        for i, scene in enumerate(SCENES):
            vals = [r["FP_minus_AM_relative_to_FullRUN_percent"] for r in sub if r["scene"] == scene]

            if not vals:
                continue

            ax.scatter(np.full(len(vals), i), vals, color="#B05AA1", alpha=.7, s=28, zorder=3)
            ax.plot([i - .17, i + .17], [np.mean(vals)] * 2, color="#252525", lw=2.2, zorder=4)

        ax.axhline(0, color="#555555", lw=1, ls="--")
        ax.set_xticks(range(len(SCENES)), SCENES, rotation=28, ha="right")
        ax.set_title(metric)
        ax.set_ylabel("FP minus Age/Motion, % of FullRUN error")

        if metric == "RMSE":
            ax.set_ylim(-600, 35)
        else:
            ax.set_ylim(-12, 12)

        ax.grid(axis="y", alpha=.22)

    fig.suptitle(
        "Quality change at equal K=4 against the 512-SPP reference\nNegative values favor FeaturePredictor",
    )
    fig.tight_layout()

    savefig(fig, "figure2_fp_am_quality_delta_512spp")

    # Figure 3: the discrete OIDN HIGH/halo 48 quality-latency points by trajectory.
    points = []
    configs = [
        ("FullRUN", "FullRUN", "1", "all", 1, "FullRUN"),
        ("Age/Motion K=1", "AgeMotion", "1", "48", 1, "AgeMotion_K1"),
        ("Age/Motion K=4", "AgeMotion", "4", "48", 4, "AgeMotion_K4"),
        ("Age/Motion K=8", "AgeMotion", "8", "48", 8, "AgeMotion_K8"),
        ("FeaturePredictor K=4", "FeaturePredictor", "4", "48", 4, "FeaturePredictor_K4")
    ]
    datasets = sorted(dataset_scene)

    for dataset in datasets:
        scene = dataset_scene[dataset]

        if scene not in SCENES:
            continue

        full_rows = [r for r in q_index.get((dataset, "FullRUN", "1", "all"), []) if 25 <= int(r["frame"]) <= 39]

        if not full_rows:
            continue

        full_rmse = np.mean([float(r["rmse"]) for r in full_rows])

        for name, policy, kval, halo, tk, tmethod in configs:
            rows = [r for r in q_index.get((dataset, policy, kval, halo), []) if 25 <= int(r["frame"]) <= 39]

            if not rows:
                continue

            key_halo = halo
            timing_row = time_index.get((dataset, "HIGH", key_halo, tk, tmethod))

            if not timing_row:
                continue

            points.append({
                "scene": scene, "dataset_id": dataset, "method": name, "K": tk if name != "FullRUN" else 0,
                "latency_ms": float(timing_row["latency_ms"]),
                "rmse_normalized_to_fullrun": float(np.mean([float(r["rmse"]) for r in rows]) / full_rmse),
                "hdr_rmse_mean": float(np.mean([float(r["rmse"]) for r in rows])),
                "hdr_flip_mean": float(np.mean([float(r["hdr_flip_mean"]) for r in rows])),
                "matched_frames": ";".join(sorted({r["frame"] for r in rows}, key=int)),
                "reference_spp": 512, "timing_status": timing_row["timing_validity"]
            })

    write_csv(OUT / "figure3_quality_latency_source.csv", points,
        [
            "scene", "dataset_id", "method", "K", "latency_ms", "rmse_normalized_to_fullrun",
            "hdr_rmse_mean", "hdr_flip_mean", "matched_frames", "reference_spp", "timing_status"
        ])
    fig, axs = plt.subplots(2, 3, figsize=(12.8, 7.3), sharey=True)

    for ax, scene in zip(axs.flat, SCENES):
        sub = [r for r in points if r["scene"] == scene]

        for method, _, _, _, _, _ in configs:
            vals = [r for r in sub if r["method"] == method]
            ax.scatter([r["latency_ms"] for r in vals], [r["rmse_normalized_to_fullrun"] for r in vals],
                marker=MARKERS[method], color=COLORS[method], s=42, label=method, alpha=.88)

        ax.axhline(1, color="#555555", lw=1, ls="--")
        ax.set_title(scene)
        ax.set_xlabel("Pipeline latency (ms)")
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0.75)

        if scene == "HFGeometry" and not any(r["scene"] == scene and r["dataset_id"].endswith("camera_cut") and r["method"] == "FullRUN" for r in points):
            ax.text(
                .02,
                .03,
                "FullRUN timing missing for cut sequence",
                transform=ax.transAxes,
                fontsize=8,
                color="#555555",
            )

    axs[0, 0].set_ylabel("HDR RMSE / FullRUN HDR RMSE")
    axs[1, 0].set_ylabel("HDR RMSE / FullRUN HDR RMSE")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.015), frameon=False)
    fig.suptitle(
        "Discrete OIDN HIGH / halo 48 operating points\nQuality rescored at 512 nominal SPP; timing reused from validated process runs",
        y=1.08,
    )
    fig.tight_layout()

    savefig(fig, "figure3_quality_latency_512spp")

    # Figure 4/5: per-frame cut recovery ratios on the new reference.
    for metric, col, stem, ylabel in (
            ("RMSE", "rmse", "figure4_camera_cut_rmse_ratio_512spp", "HDR RMSE / same-frame FullRUN"),
            ("HDR-FLIP", "hdr_flip_mean", "figure5_camera_cut_hdr_flip_ratio_512spp", "HDR-FLIP / same-frame FullRUN")
    ):
        cut_datasets = {}

        for r in q:
            if r["sequence_type"] == "camera_cut" and r["quality_mode"] == "HIGH" and r["frame"] in {str(i) for i in range(33, 40)}:
                cut_datasets.setdefault(r["dataset_id"], r["scene_id"])

        source = []
        fig, axs = plt.subplots(2, 3, figsize=(12.7, 7.4), sharey=True)

        for ax, scene in zip(axs.flat, SCENES):
            dataset = next((ds for ds, sc in cut_datasets.items() if sc == scene), None)

            if dataset is None:
                ax.set_visible(False)
                continue

            baseline = {}

            for r in q:
                if (
                    r["dataset_id"] == dataset
                    and r["policy"] == "FullRUN"
                    and r["quality_mode"] == "HIGH"
                    and r["halo_each_side_pixels"] == "all"
                    and 33 <= int(r["frame"]) <= 39
                ):
                    baseline[int(r["frame"])] = float(r[col])

            for method, policy, budget, halo in (
                    ("Age/Motion K=4", "AgeMotion", "4", "48"),
                    ("FeaturePredictor K=4", "FeaturePredictor", "4", "48")
            ):
                vals = [
                    r
                    for r in q
                    if r['dataset_id'] == dataset
                       and r['policy'] == policy
                       and r['budget_regions'] == budget
                       and r['halo_each_side_pixels'] == halo
                       and r['quality_mode'] == 'HIGH'
                       and 33 <= int(r['frame']) <= 39
                ]
                by_frame = {int(r["frame"]): float(r[col]) / baseline[int(r["frame"])] for r in vals if int(r["frame"]) in baseline}
                xs = sorted(by_frame)
                ys = [by_frame[x] for x in xs]
                ax.plot(xs, ys, marker="o", lw=1.8, ms=4, color=COLORS[method], label=method)

                for frame, ratio in by_frame.items():
                    source.append({
                        "scene": scene, "dataset_id": dataset, "metric": metric, "method": method,
                        "frame": frame, "ratio_to_fullrun": ratio, "reference_spp": 512
                    })

            ax.axvline(33, color="#202020", lw=1.2, ls="--")
            ax.axhline(1, color="#555555", lw=1, ls=":")
            ax.axhline(1.10, color="#777777", lw=.8, ls="--")
            ax.axhline(1.25, color="#999999", lw=.8, ls="-.")
            ax.set_yscale("log")
            ax.set_ylim(.8, 25)
            ax.set_yticks([1, 1.25, 2, 5, 10, 20], labels=["1.0", "1.25", "2", "5", "10", "20"])
            ax.set_xticks(range(33, 40))
            ax.set_title(scene)
            ax.set_xlabel("Frame (cut at 33)")
            ax.grid(axis="y", alpha=.2, which="both")

        axs[0, 0].set_ylabel(ylabel)
        axs[1, 0].set_ylabel(ylabel)
        handles, labels = axs[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.02), frameon=False)
        fig.suptitle(f"{metric} after camera cut: 512-SPP reference, seven observed frames", y=1.08)
        fig.tight_layout()

        savefig(fig, stem)

        write_csv(
            OUT / f"{stem}_source.csv",
            source,
            ["scene", "dataset_id", "metric", "method", "frame", "ratio_to_fullrun", "reference_spp"],
        )

    # Every plot records inputs and the method/limitation statement.
    source_files = [Q, QSUM, OPT, OLD, REPORT]
    meta = {
        "schema": "revalidated_publication_figures_512spp_v1",
        "reference_id": frozen["experiment_id"],
        "reference_spp": 512,
        "quality_replay_timing_used": False,
        "timing_source": "results/reference_512spp/tables/publication_numbers_final.json results.all_quality_latency_points; prior validated timing; EXPLORATORY_WDDM",
        "figures": [
            "figure2_fp_am_quality_delta_512spp", "figure3_quality_latency_512spp",
            "figure4_camera_cut_rmse_ratio_512spp", "figure5_camera_cut_hdr_flip_ratio_512spp"
        ],
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in source_files},
        "generation_script_sha256": sha(Path(__file__)),
    }

    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    manifest = []

    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            manifest.append(f"{sha(p)}  {p.name}")

    (OUT / "SHA256SUMS.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")

    print(json.dumps({
        "figure_dir": str(OUT), "source_rows": {"figure2": len(diffs), "figure3": len(points)},
        "sha256_manifest_entries": len(manifest)
    }, indent=2))


if __name__ == "__main__":
    main()
