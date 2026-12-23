import json
import os
import re
from pathlib import Path
from typing import Any

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .paths import resolve_packet_path
from ..core.io import sha256_file


ROOT = Path(__file__).resolve().parents[3]
PACKET = Path(os.environ.get("RESEARCH_REPRO_DATA_ROOT", ROOT / "results")).expanduser().resolve()
DEFAULT_OUT = Path(os.environ.get("RESEARCH_OUTPUT_DIR", ROOT / "runs/publication/exports/figures")).expanduser().resolve()
PACKET_MANIFEST = PACKET / "manifest.json"
ANALYSIS_MANIFEST = PACKET / "streaming/manifests/analysis_manifest.json"

SCENES = [
    "Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry",
    "IrregularAtrium", "ReflectiveTransitHall", "FiligreeWorkshop", "LayeredMesaVista",
    "ChiaroscuroStudio", "MovingOcclusionGallery",
]
FIGURE_INPUTS = {
    "timing_high": ("streaming/tables/high_timing_frame_rows.csv", "8e0622991dcf6a0ac4fa5155549e720ab22c64ac8eb463d173ab363d6b13aff7"),
    "timing_balanced": ("streaming/tables/balanced_timing_frame_rows.csv", "76a1cb60eea87e8ad9b7a27c18db11297484261a14da053f8a78aa7d2d265bcb"),
    "timing_loso": ("streaming/tables/loso_timing_frame_rows.csv", "0e5136b14b6b81bf6ad41adef03bb370124322db6dff99e1828cdadf4db11904"),
    "timing_optix": ("streaming/tables/optix_timing_frame_rows.csv", "46287fcce933918d1661845ae648f63495301ee0b169968bc9bfadf4ea422ce3"),
    "quality_high": ("streaming/tables/high_quality_frame_rows.csv", "aa818fe299421290630771aed0289f9b41ba964bf276fdf609d738837c9147b5"),
    "quality_loso": ("streaming/tables/loso_quality_frame_rows.csv", "17efe7492002e4a71c99fe497d47a56404652b84bc430f73cd4ff45471e72469"),
}
ANALYSIS_OUTPUTS = {
    "quality_latency": ("backend_timing/tables/scientific_quality_latency_operating_points.csv", "backend_timing/tables/scientific_quality_latency_operating_points.csv"),
    "cross_backend": ("backend_timing/tables/matched_input_cross_backend.csv", "backend_timing/tables/matched_input_cross_backend.csv"),
    "paired_effects": ("streaming/tables/paired_effects_cluster_bootstrap.csv", "streaming/tables/paired_effects_cluster_bootstrap.csv"),
}
OUTPUT_ROWS = {
    "figure_3": ("Figure 3", "figure_3_quality_latency_pareto.png"),
    "figure_S1": ("Supplementary Figure S1", "figure_S1_camera_cut_hdr_rmse.png"),
    "figure_S2": ("Supplementary Figure S2", "figure_S2_camera_cut_hdr_flip.png"),
    "figure_S3": ("Supplementary Figure S3", "figure_S3_cross_backend_paired_differences.png"),
    "figure_S4": ("Supplementary Figure S4", "figure_S4_oidn_high_quality_latency.png"),
    "figure_S5": ("Supplementary Figure S5", "figure_S5_oracle_residuals.png"),
    "figure_S6": ("Supplementary Figure S6", "figure_S6_latency_distributions.png"),
    "figure_S7": ("Supplementary Figure S7", "figure_S7_paired_effects.png"),
}



def _packet_records() -> dict[str, dict[str, Any]]:
    document = json.loads(PACKET_MANIFEST.read_text(encoding="utf-8"))
    return {str(row["path"]): row for row in document.get("files", [])}


def _locked_csv(rel: str, expected: str | None = None) -> tuple[pd.DataFrame, str]:
    path = resolve_packet_path(rel, packet_root=PACKET)
    records = _packet_records()
    record = records.get(rel)

    if record is None:
        raise RuntimeError(f"Figure input is not recorded in the packet manifest: {rel}")

    locked_hash = str(record.get("sha256", ""))
    actual = sha256_file(path)

    if not locked_hash or actual != locked_hash:
        raise RuntimeError(f"Packet SHA-256 mismatch for {rel}: expected {locked_hash}, got {actual}")

    if expected is not None and actual != expected:
        raise RuntimeError(f"Historical figure source changed for {rel}: expected {expected}, got {actual}")

    return pd.read_csv(path), actual


def _analysis_csv(name: str) -> tuple[pd.DataFrame, str]:
    rel, manifest_key = ANALYSIS_OUTPUTS[name]
    frame, digest = _locked_csv(rel)
    manifest = json.loads(ANALYSIS_MANIFEST.read_text(encoding="utf-8"))
    expected = manifest.get("outputs", {}).get(manifest_key)

    if not expected or expected != digest:
        raise RuntimeError(f"Analysis manifest does not lock the current {name} figure source")

    return frame, digest


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "figure.dpi": 150, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _finish(fig: plt.Figure, out: Path, key: str, metadata: dict[str, Any]) -> dict[str, Any]:
    label, filename = OUTPUT_ROWS[key]
    path = out / filename

    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "label": label, "path": path.relative_to(ROOT).as_posix(), "sha256": sha256_file(path),
        "bytes": path.stat().st_size, **metadata
    }


def figure_1(out: Path) -> dict[str, Any]:
    rel = "oracle/tables/full_grid_matched_actions_512spp.csv"
    data, digest = _locked_csv(rel)
    selected = data[(data.reference_variant == "reference_combined_512spp")
                    & (data.coverage_set == "full_grid") & (data.budget_regions.astype(int) == 8)]
    scenes = ["Arcade", "Bunny", "CornellBox"]
    method_sources = [
        ("PerfectRepairOracle", "E_PERFECT_MSE", "Perfect repair"),
        ("FullRUNPatchOracle", "E_FULLPATCH_MSE", "Full-frame patch"),
        ("AgeMotion", "E_REGIONAL_48_MSE", "Age/Motion"),
        ("FeaturePredictor", "E_REGIONAL_48_MSE", "FeaturePredictor"),
        ("RegionalOIDN48Oracle", "E_REGIONAL_48_MSE", "Regional OIDN oracle"),
    ]
    residuals: dict[str, list[float]] = {label: [] for _, _, label in method_sources}
    context_counts: dict[str, int] = {}

    for scene in scenes:
        for source, field, label in method_sources:
            rows = selected[(selected.scene_id == scene) & (selected.selection_source == source)]
            context_keys = rows[["dataset_id", "state_schedule", "state_sha256", "frame"]].drop_duplicates()

            if len(rows) != 90 or len(context_keys) != 90:
                raise RuntimeError(
                    f"Figure 1 needs 90 distinct full_grid K=8 contexts for {scene}/{source}; found {len(rows)}",
                )

            baseline = rows.E_REUSE_MSE.astype(float).mean()
            residuals[label].append(100.0 * rows[field].astype(float).mean() / baseline)
            context_counts[f"{scene}/{source}"] = int(len(rows))

    labels = ["Perfect\nrepair", "Full-frame\npatch", "Age/\nMotion", "Feature\nPredictor", "Regional\nOIDN oracle"]
    titles = ["Perfect repair", "Full-frame patch", "Age/Motion", "FeaturePredictor", "Regional OIDN oracle"]
    colors = ["#8795A1", "#303A52", "#E09F3E", "#6F4E9C", "#007F73"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.8), sharey=True)
    x = np.arange(len(titles))

    for ax, scene_index, scene in zip(axes, range(3), scenes):
        values = [residuals[label][scene_index] for label in titles]
        ax.bar(x, values, color=colors, edgecolor="#303A52", linewidth=.45)
        ax.set_title(scene)
        ax.set_xticks(x, labels, fontsize=7)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Residual MSE (% of REUSE MSE)")
    fig.suptitle("Three-scene K=8 oracle residuals against the combined 512-SPP reference", fontsize=11)
    fig.tight_layout()
    return _finish(fig, out, "figure_S5", {
        "source": rel, "source_sha256": digest, "source_rows": int(len(data)),
        "reference": "combined 512 nominal SPP", "candidate_support": "full_grid", "K": 8,
        "scene_order": scenes, "method_order": titles, "contexts_by_scene_and_method": context_counts,
        "values_residual_percent_of_reuse": {scene: {method: residuals[method][i] for method in titles}
                                             for i, scene in enumerate(scenes)},
    })


def _process_medians(frame_rows: pd.DataFrame) -> pd.DataFrame:
    required = {"scene_id", "trajectory_id", "configuration_id", "process_repetition", "frame", "pipeline_latency_ms"}

    if not required.issubset(frame_rows.columns):
        raise RuntimeError(f"Timing table lacks fields: {sorted(required - set(frame_rows.columns))}")

    selected = frame_rows[frame_rows.frame.astype(int).isin([33, 34, 37, 39])]
    keys = ["scene_id", "trajectory_id", "configuration_id", "process_repetition"]
    counts = selected.groupby(keys).size()

    if counts.empty or not bool(np.all(counts.to_numpy(dtype=int) == 4)):
        raise RuntimeError("Each process summary must contain exactly frames 33, 34, 37 and 39")

    return selected.groupby(keys, as_index=False).agg(
        pipeline_latency_ms=("pipeline_latency_ms", "median"),
    )


def figure_3(out: Path) -> dict[str, Any]:
    inputs: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}

    for key, (rel, expected) in FIGURE_INPUTS.items():
        inputs[key], hashes[key] = _locked_csv(rel, expected)

    high = _process_medians(inputs["timing_high"])
    balanced = _process_medians(inputs["timing_balanced"])
    loso = _process_medians(inputs["timing_loso"])
    optix = _process_medians(inputs["timing_optix"])
    high = pd.concat([high, loso[loso.configuration_id.str.endswith("HIGH")]], ignore_index=True)
    balanced = pd.concat([balanced, loso[loso.configuration_id.str.endswith("BALANCED")]], ignore_index=True)
    specs = [
        ("OIDN HIGH", high, ["FullRUN_HIGH", "AgeMotion_K1_H48_HIGH", "AgeMotion_K4_H48_HIGH", "AgeMotion_K8_H48_HIGH", "FeaturePredictor_K4_H48_HIGH"]),
        (
            "OIDN BALANCED", balanced,
            ["FullRUN_BALANCED", "AgeMotion_K1_H48_BALANCED", "AgeMotion_K4_H48_BALANCED", "AgeMotion_K8_H48_BALANCED", "FeaturePredictor_K4_H48_BALANCED"]
        ),
        ("OptiX spatial-AOV", optix, ["FullRUN_OptiX_spatial_AOV", "Regional_OptiX_spatial_AOV_K1", "Regional_OptiX_spatial_AOV_K4", "Regional_OptiX_spatial_AOV_K8"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), constrained_layout=True)
    palette = ["#17324d", "#277da1", "#4194b1", "#75b7c4", "#d9822b"]
    process_counts = {}

    for ax, (title, data, configurations) in zip(axes, specs):
        for index, configuration in enumerate(configurations):
            values = data.loc[data.configuration_id.eq(configuration), "pipeline_latency_ms"].to_numpy(dtype=float)

            if len(values) != 240:
                raise RuntimeError(f"Expected 240 trajectory-process summaries for {configuration}, got {len(values)}")

            low, median, high_value = np.quantile(values, [0.1, 0.5, 0.9])
            ax.errorbar(median, index, xerr=[[median - low], [high_value - median]], fmt="o",
                color=palette[min(index, 4)], capsize=3, markersize=4)
            process_counts[configuration] = int(len(values))

        labels = ["Full-frame", "Age K1", "Age K4", "Age K8", "FeaturePredictor K4"] if "OIDN" in title else ["Full-frame", "Regional K1", "Regional K4", "Regional K8"]
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("End-to-end pipeline latency (ms)")
        ax.grid(axis="x", alpha=0.22)

    fig.suptitle(
        "Latency distributions across trajectory-process summaries\nBars show empirical P10–P90, not confidence intervals",
        fontsize=11,
    )
    return _finish(fig, out, "figure_S6", {
        "source_sha256": hashes, "summaries_per_operating_point": process_counts,
        "campaign": "17 November 2026 original timing campaign", "reporting_frames": [33, 34, 37, 39],
    })


def _pareto_3d(rows: pd.DataFrame) -> set[str]:
    fields = ["scene_macro_mean_hdr_rmse", "scene_macro_mean_hdr_flip", "scene_macro_mean_latency_ms"]
    values = {str(getattr(row, "configuration_id")): np.array([float(getattr(row, field)) for field in fields])
              for row in rows.itertuples()}
    keep: set[str] = set()

    for name, point in values.items():
        dominated = any(np.all(other <= point) and np.any(other < point)
                        for other_name, other in values.items() if other_name != name)

        if not dominated:
            keep.add(name)

    return keep


def _shape(configuration: str) -> str:
    if "FullRUN" in configuration:
        return "*"

    if "FeaturePredictor" in configuration:
        return "D"

    match = re.search(r"_K([148])(?:_|$)", configuration)
    return {"1": "o", "4": "s", "8": "^"}.get(match.group(1) if match else "", "o")


def figure_4(out: Path) -> dict[str, Any]:
    data, digest = _analysis_csv("quality_latency")

    if len(data) != 18 or data.configuration_id.nunique() != 18:
        raise RuntimeError(f"Figure 4 requires the 18 original-campaign operating points; got {len(data)}")

    oidn = data[data.pareto_group.str.startswith("OIDN")].copy()
    oidn_nd = _pareto_3d(oidn)
    global_nd = _pareto_3d(data)
    expected_oidn_nd_count = 8

    if len(oidn_nd) != expected_oidn_nd_count or len(global_nd) != 1:
        raise RuntimeError(
            f"Original point estimates no longer reproduce Table 5's Pareto counts: OIDN={len(oidn_nd)}, global={len(global_nd)}",
        )

    colors = {"OIDN HIGH/LOSO full cohort": "#2584a0", "OIDN BALANCED/LOSO full cohort": "#df8428", "OptiX spatial AOV": "#654b98"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.5), constrained_layout=False)
    metric_fields = [
        ("scene_macro_mean_hdr_rmse", "HDR RMSE", "Scene-macro HDR RMSE (lower is better)"),
        ("scene_macro_mean_hdr_flip", "HDR-FLIP", "Scene-macro HDR-FLIP (lower is better)")
    ]

    for ax, (field, title, ylabel) in zip(axes, metric_fields):
        for row in data.itertuples():
            configuration = str(getattr(row, "configuration_id"))
            group = str(getattr(row, "pareto_group"))
            color = colors[group]
            h96 = "_H96_" in configuration
            marker = _shape(configuration)
            edge = "#111111" if configuration in oidn_nd else color
            ax.scatter(
                float(getattr(row, "scene_macro_mean_latency_ms")),
                float(getattr(row, field)),
                marker=marker,
                s=95 if marker == "*" else 48,
                facecolors="none" if h96 else color,
                edgecolors=edge,
                linewidths=1.6 if configuration in oidn_nd else 1.25,
                zorder=3,
            )

        ax.set_title(title)
        ax.set_xlabel("Scene-macro mean pipeline latency (ms)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.22)

    backend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color,
            markeredgecolor=color,
            label=label,
            linestyle="None",
        )
        for label, color in [
            ("OIDN HIGH", colors["OIDN HIGH/LOSO full cohort"]),
            ("OIDN BALANCED", colors["OIDN BALANCED/LOSO full cohort"]),
            ("OptiX", colors["OptiX spatial AOV"]),
        ]
    ]
    style_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="#2584a0",
            markerfacecolor="none",
            label="OIDN H96",
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#111111",
            markerfacecolor="#2584a0",
            label="OIDN-only non-dominated",
            linestyle="None",
        ),
    ]
    shape_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="#555555",
            markerfacecolor="#555555",
            label=label,
            linestyle="None",
        )
        for marker, label in [
            ("*", "Full-frame"),
            ("o", "Regional K=1"),
            ("s", "Regional K=4"),
            ("^", "Regional K=8"),
            ("D", "FeaturePredictor K=4"),
        ]
    ]
    fig.suptitle("Measured quality-latency operating points", fontsize=12)
    fig.legend(handles=backend_handles + style_handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.075), fontsize=8)
    fig.legend(handles=shape_handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.015), fontsize=8)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.24, wspace=0.18)
    return _finish(fig, out, "figure_3", {
        "source": ANALYSIS_OUTPUTS["quality_latency"][0], "source_sha256": digest,
        "campaign": "17 November 2026 original timing and quality aggregates", "operating_points": int(len(data)),
        "pareto_dimensions": ["HDR RMSE", "HDR-FLIP", "end-to-end latency"],
        "oidn_only_non_dominated": sorted(oidn_nd), "global_non_dominated": sorted(global_nd),
        "distinct_timing_campaigns_pooled": False,
    })


def figure_5(out: Path) -> dict[str, Any]:
    data, digest = _analysis_csv("paired_effects")
    cohorts = ["12-scene LOSO HIGH", "12-scene LOSO BALANCED", "six-to-six transfer HIGH", "six-to-six transfer BALANCED"]
    labels = ["12-scene LOSO HIGH", "12-scene LOSO BALANCED", "Six-to-six HIGH", "Six-to-six BALANCED"]
    metrics = ["HDR RMSE", "HDR-FLIP", "Pipeline latency (ms)"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), constrained_layout=True)
    counts = {}

    for ax, metric in zip(axes, metrics):
        subset = data[(data.metric == metric) & data.cohort.isin(cohorts)].copy()
        subset["order"] = subset.cohort.map({name: i for i, name in enumerate(cohorts)})

        subset = subset.sort_values("order")
        if len(subset) != 4:
            raise RuntimeError(f"Figure 5 requires four {metric} cohort effects; found {len(subset)}")

        for y, row in enumerate(subset.itertuples()):
            color = "#277da1" if metric != "Pipeline latency (ms)" else "#c26b25"
            center = float(str(row.fp_minus_age_mean))
            ax.errorbar(center, y, xerr=[
                [center - float(str(row.cluster_bootstrap_95_low))],
                [float(str(row.cluster_bootstrap_95_high)) - center]
            ],
                fmt="o", color=color, capsize=3)

        ax.axvline(0, color="#333333", lw=1, ls="--")
        ax.set_yticks(range(4), labels)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.set_xlabel("FeaturePredictor − Age/Motion")
        ax.grid(axis="x", alpha=0.22)
        counts[metric] = len(subset)

    fig.suptitle(
        "Scene-cluster bootstrap of paired K=4 effects\n95% percentile intervals; trajectories remain nested within resampled scenes",
        fontsize=11,
    )
    return _finish(fig, out, "figure_S7", {
        "source": ANALYSIS_OUTPUTS["paired_effects"][0], "source_sha256": digest,
        "cohorts": cohorts, "metrics": metrics, "effects_per_metric": counts,
        "bootstrap_resamples": 20000, "cluster_unit": "scene",
    })


def _camera_cut_ratios(
    metric: str,
) -> tuple[dict[str, dict[tuple[str, int], float]], dict[str, str], dict[str, int]]:
    shared = {}
    hashes = {}

    for name in ("quality_high", "quality_loso"):
        rel, expected = FIGURE_INPUTS[name]
        shared[name], hashes[name] = _locked_csv(rel, expected)

    frames = list(range(33, 40))

    def frame_index(table: pd.DataFrame, configuration: str) -> dict[tuple[str, int], float]:
        rows = table[(table.sequence_type == "camera_cut") & table.configuration_id.eq(configuration) & table.frame.astype(int).isin(frames)]
        result = {
            (str(row.scene_id), int(str(row.frame))): float(str(getattr(row, metric)))
            for row in rows.itertuples()
        }
        expected_pairs = {(scene, frame) for scene in SCENES for frame in frames}

        if set(result) != expected_pairs:
            raise RuntimeError(
                f"Camera-cut source coverage for {configuration}/{metric} is {len(result)}/{len(expected_pairs)}",
            )

        return result

    full = frame_index(shared["quality_high"], "FullRUN_HIGH")
    age = frame_index(shared["quality_high"], "AgeMotion_K4_H48_HIGH")
    feature = frame_index(shared["quality_loso"], "FeaturePredictor_K4_H48_HIGH")

    if any(value <= 0 for value in full.values()):
        raise RuntimeError("Supplementary camera-cut figure has a non-positive Full-frame denominator")

    ratios = {name: {key: values[key] / full[key] for key in full} for name, values in (
        ("Age/Motion K=4", age), ("FeaturePredictor K=4 (LOSO)", feature)
    )}
    return ratios, hashes, {"Full-frame": len(full), "AgeMotion": len(age), "FeaturePredictor_LOSO": len(feature)}


def _camera_cut_figure(
    out: Path,
    metric: str,
    key: str,
    ylabel: str,
    title_metric: str,
) -> dict[str, Any]:
    ratios, hashes, counts = _camera_cut_ratios(metric)
    frames = list(range(33, 40))
    colors = {"Age/Motion K=4": "#E09F3E", "FeaturePredictor K=4 (LOSO)": "#6F4E9C"}
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 7.0), sharex=True, sharey=True)

    for ax, scene in zip(axes.flat, SCENES):
        for label, values in ratios.items():
            ax.plot(frames, [values[(scene, frame)] for frame in frames], marker="o", linewidth=1.35,
                markersize=3.2, color=colors[label], label=label)

        ax.axhline(1.0, color="#555555", linewidth=0.8, linestyle="--")
        ax.axhline(1.10, color="#777777", linewidth=0.65, linestyle=":")
        ax.axhline(1.25, color="#999999", linewidth=0.65, linestyle="-.")
        ax.axvline(33, color="#555555", linewidth=0.7, linestyle="--", alpha=0.65)
        ax.set_title(scene, fontsize=9)
        ax.set_xticks(frames)
        ax.grid(alpha=0.17)
        ax.set_axisbelow(True)

    fig.supylabel(ylabel, x=0.015, fontsize=9)
    fig.supxlabel("Stored frame (first post-cut frame = 33)", y=0.025, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(
        f"Per-frame {title_metric} relative to matched Full-frame across 12 camera-cut trajectories",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0.06, 0.045, 0.995, 0.95))
    return _finish(fig, out, key, {
        "source_sha256": hashes, "source_rows_used": counts, "scene_order": SCENES, "frames": frames,
        "fullrun_denominator": "same scene and stored frame; shared OIDN HIGH full-frame rows",
        "relative_value": "method metric divided by same-frame full-frame metric",
        "methods": list(ratios), "diagnostic_thresholds": [1.0, 1.10, 1.25],
    })


def figure_s1(out: Path) -> dict[str, Any]:
    return _camera_cut_figure(out, "rmse", "figure_S1", "HDR RMSE / same-frame Full-frame", "HDR RMSE")


def figure_s2(out: Path) -> dict[str, Any]:
    return _camera_cut_figure(
        out,
        "hdr_flip_mean",
        "figure_S2",
        "HDR-FLIP / same-frame Full-frame",
        "HDR-FLIP",
    )


def figure_s3(out: Path) -> dict[str, Any]:
    data, digest = _analysis_csv("cross_backend")
    metrics = ["HDR RMSE", "HDR-FLIP", "Latency ms"]
    labels = ["Full-frame", "Regional K1", "Regional K4", "Regional K8"]
    config_map = {
        "FullRUN_HIGH": "Full-frame", "AgeMotion_K1_H48_HIGH": "Regional K1",
        "AgeMotion_K4_H48_HIGH": "Regional K4", "AgeMotion_K8_H48_HIGH": "Regional K8"
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), constrained_layout=True)

    for ax, metric in zip(axes, metrics):
        subset = data[data.metric.eq(metric)].copy()
        subset["label"] = subset.oidn_configuration.map(config_map)
        subset = subset.set_index("label").reindex(labels)

        if subset.isna().any().any():
            raise RuntimeError(f"Cross-backend source is incomplete for {metric}")

        for y, row in enumerate(subset.itertuples()):
            center = float(str(row.OptiX_minus_OIDN_scene_macro_mean))
            low = float(str(row.cluster_bootstrap_95_low))
            high = float(str(row.cluster_bootstrap_95_high))
            ax.errorbar(center, y, xerr=[[center - low], [high - center]], fmt="o", color="#286f83", capsize=3)

        ax.axvline(0, color="#8b3434", lw=1, ls="--")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title(metric)
        ax.set_xlabel("OptiX minus OIDN HIGH")
        ax.grid(axis="x", alpha=0.22)

    fig.suptitle(
        "Paired scene-cluster differences on the same inputs and references\n"
        "Negative values favor OptiX numerically; different models and contexts, not matched quality",
        fontsize=11,
    )
    return _finish(fig, out, "figure_S3", {
        "source": ANALYSIS_OUTPUTS["cross_backend"][0], "source_sha256": digest,
        "metrics": metrics, "configurations": labels, "paired_scene_cluster_resampling": True,
    })


def figure_s4(out: Path) -> dict[str, Any]:
    rel = "backend_timing/tables/unified_campaign_quality_latency_operating_points.csv"
    data, digest = _locked_csv(rel)

    if len(data) != 4 or data.method.nunique() != 4 or set(data.scene_count.astype(int)) != {12}:
        raise RuntimeError("Supplementary Figure S4 requires four OIDN HIGH operating points over 12 scenes")

    method_ids = ["FullRUN", "Age/Motion", "FeaturePredictor", "Round-Robin"]
    method_labels = {
        "FullRUN": "Full-frame", "Age/Motion": "Age/Motion",
        "FeaturePredictor": "FeaturePredictor", "Round-Robin": "Round-Robin"
    }
    data = data.set_index("method").loc[method_ids].reset_index()
    colors = {"FullRUN": "#1f77b4", "Age/Motion": "#ff7f0e", "FeaturePredictor": "#2ca02c", "Round-Robin": "#9467bd"}
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), constrained_layout=False)
    metric_fields = [
        ("scene_macro_hdr_rmse", "Scene-macro HDR RMSE (lower is better)", "Numerical error"),
        ("scene_macro_hdr_flip", "Scene-macro HDR-FLIP (lower is better)", "Perceptually motivated metric")
    ]

    for ax, (field, ylabel, title) in zip(axes, metric_fields):
        for row in data.itertuples():
            method = str(row.method)
            latency = float(str(row.scene_macro_host_wall_latency_ms))
            quality = float(str(getattr(row, field)))
            ax.scatter(latency, quality, s=90, color=colors[method], zorder=3)
            offset = (7, 7) if method != "Round-Robin" else (7, -13)
            ax.annotate(
                method_labels[method],
                (latency, quality),
                xytext=offset,
                textcoords="offset points",
                fontsize=9,
            )

        ax.set_xlabel("Host-wall pipeline latency (ms)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.22)

    fig.suptitle("OIDN HIGH, K=4, halo 48 — 12-scene macro quality and fresh timing", fontsize=12)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.13, wspace=0.22)
    return _finish(fig, out, "figure_S4", {
        "source": rel, "source_sha256": digest, "methods": [method_labels[name] for name in method_ids],
        "quality_source": "fresh 26 November 2026 validated quality outputs",
        "timing_source": "separate fresh 26 November 2026 unified K4 timing campaign",
        "configuration": "OIDN HIGH; regional K=4; 48-pixel halo", "scene_macro_equal_weighting": True,
    })


figure_S1 = figure_s1
figure_S2 = figure_s2
figure_S3 = figure_s3
figure_S4 = figure_s4


def build(output_dir: Path | None = None) -> dict[str, Any]:
    out = (output_dir or DEFAULT_OUT).expanduser().resolve()

    if not out.is_relative_to(ROOT):
        raise ValueError("Figure output must be inside this checkout")

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty figure output directory: {out}")

    out.mkdir(parents=True, exist_ok=True)
    _style()
    outputs = [
        figure_4(out),
        figure_s1(out), figure_s2(out), figure_s3(out), figure_s4(out),
        figure_1(out), figure_3(out), figure_5(out),
    ]
    record = {
        "schema": "publication_plot_build_v3",
        "included_figures": ["Figure 3", "Supplementary Figures S1-S7"],
        "packet_manifest_sha256": sha256_file(PACKET_MANIFEST),
        "outputs": outputs,
        "original_timing_campaigns_kept_separate": True,
    }

    (out / "figure_manifest.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return record


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
