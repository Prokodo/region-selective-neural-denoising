import csv
import json
import math
from pathlib import Path
from typing import Any, cast

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.image import AxesImage
import numpy as np

from ..denoising.hdr_flip import evaluate_hdr_flip
from ..denoising.native_runtime import read_pfm


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/benchmark/analysis/final_scientific_analysis/arcade_metric_case_study"
HISTORIC_QUALITY = ROOT / "results/reference_512spp/tables/quality_frames_512spp.csv"
PACKET = ROOT / "results"
from .paths import resolve_packet_path

import argparse
from ..core.io import read_csv_dicts as _read_csv, sha256_file


CURRENT_PAIRED_ID = "streaming/tables/paired_trajectory_differences.csv"
CURRENT_PAIRED = resolve_packet_path(CURRENT_PAIRED_ID, packet_root=PACKET)
CURRENT_PAIRED_MANIFEST_KEY = "streaming/tables/paired_trajectory_differences.csv"
CURRENT_ANALYSIS = resolve_packet_path("streaming/manifests/analysis_manifest.json", packet_root=PACKET)
PIXEL_FRAMES = (31, 32, 33, 39)
PUBLISHED_FRAMES = tuple(range(25, 40))
SEQUENCES = {"camera_cut": "arcade_camera_cut_independent_128spp", "lateral_pan": "arcade_lateral_pan_independent_128spp"}
BIN_NAMES = ("bottom_90pct", "90_to_95pct", "95_to_99pct", "99_to_99.9pct", "brightest_0.1pct")



def exact_luminance_rank_masks(luminance: np.ndarray) -> dict[str, np.ndarray]:
    """Disjoint rank bins; ties resolve deterministically in row-major order."""
    flat = np.asarray(luminance).reshape(-1)

    if flat.size == 0 or not np.isfinite(flat).all():
        raise ValueError("Reference luminance must be nonempty and finite")

    order = np.argsort(flat, kind="stable")
    ranks = np.empty(flat.size, dtype=np.int64)
    ranks[order] = np.arange(flat.size, dtype=np.int64)

    n = flat.size
    p90 = n - math.ceil(n * .10)
    p95 = n - math.ceil(n * .05)
    p99 = n - math.ceil(n * .01)
    p999 = n - math.ceil(n * .001)
    shape = np.asarray(luminance).shape
    return {
        "bottom_90pct": np.asarray(ranks < p90, dtype=bool).reshape(shape),
        "90_to_95pct": ((ranks >= p90) & (ranks < p95)).reshape(shape),
        "95_to_99pct": ((ranks >= p95) & (ranks < p99)).reshape(shape),
        "99_to_99.9pct": ((ranks >= p99) & (ranks < p999)).reshape(shape),
        "brightest_0.1pct": np.asarray(ranks >= p999, dtype=bool).reshape(shape),
        "brightest_1pct": np.asarray(ranks >= p99, dtype=bool).reshape(shape),
    }


def signed_contributions(delta: np.ndarray, mask: np.ndarray) -> dict[str, float | int]:
    """Summarize a per-pixel FP-minus-AM map over one mask.

    Negative delta is beneficial to FeaturePredictor; positive delta is harm.
    Contributions are normalized by the total number of pixels in one image,
    so disjoint-bin contributions sum to the global image-mean delta.
    """
    delta = np.asarray(delta, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    if delta.shape != mask.shape or delta.size == 0 or not np.isfinite(delta).all():
        raise ValueError("Finite delta and aligned nonempty mask are required")

    selected = delta[mask]
    total = float(delta.size)
    return {
        "pixel_count": int(mask.sum()),
        "pixel_fraction": float(mask.mean()),
        "mean_delta_fp_minus_age": float(selected.mean()) if selected.size else float("nan"),
        "net_contribution_to_global_mean": float(selected.sum() / total),
        "benefit_contribution_to_global_mean": float(np.maximum(-selected, 0.0).sum() / total),
        "harm_contribution_to_global_mean": float(np.maximum(selected, 0.0).sum() / total),
        "fraction_fp_lower": float(np.mean(selected < 0.0)) if selected.size else float("nan"),
        "fraction_fp_higher": float(np.mean(selected > 0.0)) if selected.size else float("nan"),
    }



def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _source_path(source_root: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (source_root / candidate).resolve()


def _load_lock(lock_path: Path, source_root: Path) -> dict[str, Any]:
    lock_path = lock_path.expanduser().resolve(strict=True)
    source_root = source_root.expanduser().resolve(strict=True)

    if not lock_path.is_file():
        raise FileNotFoundError(f"Required Arcade source lock is missing: {lock_path}")

    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    if lock.get("schema") != "arcade_metric_case_study_source_lock_v1":
        raise ValueError("Unexpected Arcade diagnostic source lock schema")

    for record in lock["source_files"]:
        path = _source_path(source_root, record["path"])

        if not path.is_file():
            raise FileNotFoundError(f"Hash-locked Arcade source is missing: {path}")

        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Hash-locked Arcade source changed: {path}")

    return lock


def _validate_historical_scope(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    selected = [
        row for row in rows
        if row.get("scene_id") == "Arcade"
        and row.get("dataset_id") in SEQUENCES.values()
        and row.get("replay_mode") == "actual_streaming"
        and row.get("quality_mode") == "HIGH"
        and row.get("halo_each_side_pixels") == "48"
        and row.get("budget_regions") == "4"
        and row.get("reference_spp") == "512"
        and row.get("frame") in {str(frame) for frame in PUBLISHED_FRAMES}
        and row.get("policy") in {"AgeMotion", "FeaturePredictor"}
    ]

    keys = {(row["dataset_id"], int(row["frame"]), row["policy"]) for row in selected}
    expected = {(seq, frame, policy) for seq in SEQUENCES.values() for frame in PUBLISHED_FRAMES for policy in ("AgeMotion", "FeaturePredictor")}
    if len(selected) != 60 or keys != expected:
        raise ValueError(
            f"Historical Arcade metric scope must be 60 method-frame rows (30 pairs), found {len(selected)}",
        )

    summaries = []
    for seq_type, sequence in SEQUENCES.items():
        seq_rows = [row for row in selected if row["dataset_id"] == sequence]

        pairs: dict[int, dict[str, dict[str, str]]] = {}
        for row in seq_rows:
            pairs.setdefault(int(row["frame"]), {})[row["policy"]] = row

        deltas_rmse = [float(pair["FeaturePredictor"]["rmse"]) - float(pair["AgeMotion"]["rmse"]) for pair in pairs.values()]
        deltas_flip = [float(pair["FeaturePredictor"]["hdr_flip_mean"]) - float(pair["AgeMotion"]["hdr_flip_mean"]) for pair in pairs.values()]
        summaries.append({
            "scope": "historical_original_arcade_30_frame_records",
            "sequence_type": seq_type,
            "trajectory_id": sequence,
            "frame_comparisons": len(pairs),
            "fp_lower_rmse_frames": sum(value < 0 for value in deltas_rmse),
            "fp_lower_hdr_flip_frames": sum(value < 0 for value in deltas_flip),
            "mean_delta_rmse_fp_minus_age": float(np.mean(deltas_rmse)),
            "mean_delta_hdr_flip_fp_minus_age": float(np.mean(deltas_flip)),
            "age_mean_rmse": float(np.mean([float(pair["AgeMotion"]["rmse"]) for pair in pairs.values()])),
            "fp_mean_rmse": float(np.mean([float(pair["FeaturePredictor"]["rmse"]) for pair in pairs.values()])),
            "age_mean_hdr_flip": float(np.mean([float(pair["AgeMotion"]["hdr_flip_mean"]) for pair in pairs.values()])),
            "fp_mean_hdr_flip": float(np.mean([float(pair["FeaturePredictor"]["hdr_flip_mean"]) for pair in pairs.values()])),
        })

    return selected, {
        "rows": len(selected), "paired_frame_records": 30, "frames_per_trajectory": 15,
        "sequences": list(SEQUENCES.values()), "summaries": summaries
    }


def _load_current_loso() -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest = json.loads(CURRENT_ANALYSIS.read_text(encoding="utf-8"))
    expected = manifest.get("outputs", {}).get(CURRENT_PAIRED_MANIFEST_KEY)

    if not expected or sha256_file(CURRENT_PAIRED) != expected:
        raise ValueError("Current 12-scene paired-effects source does not match its analysis manifest")

    rows = [row for row in _read_csv(CURRENT_PAIRED)
            if row.get("scene_id") == "Arcade" and row.get("cohort") == "12-scene LOSO HIGH"]
    expected_ids = set(SEQUENCES.values())

    if len(rows) != 2 or {row["trajectory_id"] for row in rows} != expected_ids:
        raise ValueError(
            "Current corrected-geometry Arcade LOSO scope must contain exactly its two trajectory means",
        )

    mean_rmse = float(np.mean([float(row["delta_rmse_fp_minus_age"]) for row in rows]))
    mean_flip = float(np.mean([float(row["delta_hdr_flip_fp_minus_age"]) for row in rows]))
    return rows, {
        "scope": "current_corrected_geometry_12_scene_loso_high",
        "scene": "Arcade", "trajectory_means": len(rows),
        "mean_delta_rmse_fp_minus_age": mean_rmse,
        "mean_delta_hdr_flip_fp_minus_age": mean_flip,
        "rows": rows, "source_path": str(CURRENT_PAIRED.relative_to(ROOT)),
        "source_sha256": expected
    }


def _image_record(lock: dict[str, Any], seq_type: str, sequence: str, frame: int,
                  quality_index: dict[tuple[str, int, str], dict[str, str]], source_root: Path) -> dict[str, Any]:
    key = f"{sequence}:{frame}"
    source = lock["pixel_sources"][key]
    expected_names = {"reference", "input", "FullRUN", "AgeMotion", "FeaturePredictor"}
    if set(source["files"]) != expected_names:
        raise ValueError(f"Incomplete locked pixel-source set for {key}")

    paths = {name: _source_path(source_root, rec["path"]) for name, rec in source["files"].items()}
    arrays = {name: read_pfm(paths[name]) for name in ("reference", "input", "AgeMotion", "FeaturePredictor")}

    reference = arrays["reference"]
    if reference.shape != (900, 1600, 3) or not all(np.isfinite(image).all() for image in arrays.values()):
        raise ValueError(f"Expected aligned finite 1600x900 RGB PFM inputs for {key}")

    if any(image.shape != reference.shape for image in arrays.values()):
        raise ValueError(f"Image dimensions differ in locked source group {key}")

    paired_rows = {method: quality_index[(sequence, frame, method)]
                   for method in ("AgeMotion", "FeaturePredictor")}

    if any(row["reference_spp"] != "512" for row in paired_rows.values()):
        raise ValueError(f"Pixel source is not paired to nominal 512-SPP quality rows: {key}")

    params_a = json.loads(paired_rows["AgeMotion"]["hdr_flip_parameters_json"])
    params_f = json.loads(paired_rows["FeaturePredictor"]["hdr_flip_parameters_json"])
    if params_a != params_f:
        raise ValueError(f"HDR-FLIP exposure parameters differ between methods: {key}")

    # Recompute the official spatial maps from the exact hash-locked PFM files.
    # A previously retained NPZ map was found not to match its paired quality
    # row, so it is deliberately not used as evidence.
    ref_flip = evaluate_hdr_flip(reference, reference, ppd=67.0)
    params = ref_flip["parameters"]
    if params != params_a:
        raise ValueError(f"Official HDR-FLIP exposure parameters do not match source quality rows: {key}")

    am_flip_result = evaluate_hdr_flip(reference, arrays["AgeMotion"], ppd=67.0, parameters=params)
    fp_flip_result = evaluate_hdr_flip(reference, arrays["FeaturePredictor"], ppd=67.0, parameters=params)
    flip_a = np.asarray(am_flip_result["error_map"], dtype=np.float32).squeeze()
    flip_f = np.asarray(fp_flip_result["error_map"], dtype=np.float32).squeeze()

    if abs(float(am_flip_result["mean"]) - float(paired_rows["AgeMotion"]["hdr_flip_mean"])) > 2e-6:
        raise ValueError(f"Recomputed official HDR-FLIP map mean differs from source quality row: {key}/AgeMotion; "
                         f"computed={float(am_flip_result['mean'])}, stored={paired_rows['AgeMotion']['hdr_flip_mean']}, "
                         f"parameters={params}")

    if abs(float(fp_flip_result["mean"]) - float(paired_rows["FeaturePredictor"]["hdr_flip_mean"])) > 2e-6:
        raise ValueError(
            f"Recomputed official HDR-FLIP map mean differs from source quality row: {key}/FeaturePredictor",
        )

    if flip_a.shape != reference.shape[:2] or flip_f.shape != reference.shape[:2]:
        raise ValueError(f"HDR-FLIP maps are not aligned with their matched image pair: {key}")

    am = arrays["AgeMotion"].astype(np.float64)
    fp = arrays["FeaturePredictor"].astype(np.float64)
    ref = reference.astype(np.float64)
    mse_am = np.mean(np.square(am - ref), axis=2)
    mse_fp = np.mean(np.square(fp - ref), axis=2)
    # Verify the retained image pixels reproduce the stored global MSE rows.
    for method, computed, image in (("AgeMotion", mse_am, am), ("FeaturePredictor", mse_fp, fp)):
        row = paired_rows[method]

        if abs(float(computed.mean()) - float(row["mse"])) > max(2e-6, abs(float(row["mse"])) * 2e-6):
            raise ValueError(f"PFM-derived global MSE differs from the historical quality row: {key}/{method}")

    luminance = ref[..., 0] * .2126 + ref[..., 1] * .7152 + ref[..., 2] * .0722
    masks = exact_luminance_rank_masks(luminance)
    return {
        "key": key, "sequence_type": seq_type, "sequence_id": sequence, "frame": frame,
        "paths": paths, "arrays": arrays, "mse_am": mse_am, "mse_fp": mse_fp,
        "delta_mse": mse_fp - mse_am, "flip_am": flip_a.astype(np.float64),
        "flip_fp": flip_f.astype(np.float64), "delta_flip": flip_f.astype(np.float64) - flip_a.astype(np.float64),
        "luminance": luminance, "masks": masks, "flip_parameters": params,
        "flip_map_age": flip_a, "flip_map_fp": flip_f,
        "quality_rows": paired_rows,
    }


def _display_hdr(image: np.ndarray, exposure: float) -> np.ndarray:
    x = np.maximum(np.asarray(image, dtype=np.float64) * exposure, 0.0)
    x = x / (1.0 + x)
    x = np.clip(np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - .055), 0.0, 1.0)
    return x


def _make_figure(records: dict[tuple[str, int], dict[str, Any]], output: Path) -> dict[str, Any]:
    shown = [records[("lateral_pan", frame)] for frame in (33, 39)]
    mse_values = np.concatenate([record["delta_mse"].ravel() for record in shown])
    flip_values = np.concatenate([record["delta_flip"].ravel() for record in shown])
    mse_limit = max(float(np.percentile(np.abs(mse_values), 99.5)), 1e-10)
    flip_limit = max(float(np.percentile(np.abs(flip_values), 99.5)), 1e-10)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.0, "axes.titlesize": 9.2, "figure.titlesize": 13.0},
    )
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(13.0, 6.35),
        gridspec_kw={"height_ratios": [1, 1], "wspace": .025, "hspace": .24},
    )
    col_titles = (
        "512-SPP reference\n(yellow: brightest 1% Y)", "Age/Motion K=4", "FeaturePredictor K=4",
        "Pixel MSE difference (HDR²)\n(FP − Age/Motion)", "HDR-FLIP map difference\n(unitless; FP − Age/Motion)"
    )

    for ax, title in zip(axes[0], col_titles):
        ax.set_title(title, pad=7)

    mse_image = flip_image = None

    for row_index, frame in enumerate((33, 39)):
        record = records[("lateral_pan", frame)]
        p995 = float(np.percentile(record["luminance"], 99.5))
        exposure = .9 / p995 if p995 > 1e-20 else 1.0

        for col, name in enumerate(("reference", "AgeMotion", "FeaturePredictor")):
            ax = axes[row_index, col]
            ax.imshow(_display_hdr(record["arrays"][name], exposure), interpolation="nearest")

            if name == "reference":
                # Draw the exact stable-rank set used by the quantitative bins,
                # so tied luminance values cannot silently enlarge the outline.
                bright_mask = record["masks"]["brightest_1pct"].astype(np.uint8)
                ax.contourf(bright_mask, levels=[0.5, 1.5], colors=['#ffe34d'], alpha=0.28, antialiased=False)
                ax.contour(bright_mask, levels=[.5], colors=["#ffe34d"], linewidths=.65, alpha=1.0)

            ax.set_axis_off()

        mse_ax = axes[row_index, 3]
        mse_image = mse_ax.imshow(
            record["delta_mse"],
            cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-mse_limit, vcenter=0.0, vmax=mse_limit),
            interpolation="nearest",
        )
        mse_ax.set_axis_off()
        flip_ax = axes[row_index, 4]
        flip_image = flip_ax.imshow(
            record["delta_flip"],
            cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-flip_limit, vcenter=0.0, vmax=flip_limit),
            interpolation="nearest",
        )
        flip_ax.set_axis_off()
        axes[row_index, 0].text(-.035, .5, f"Frame {frame}", transform=axes[
            row_index, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9, fontweight="bold")

    fig.subplots_adjust(left=.035, right=.985, top=.84, bottom=.24)
    mse_bbox = axes[1, 3].get_position()
    flip_bbox = axes[1, 4].get_position()
    # Keep the adjacent colorbar endpoint labels apart.  The image panels remain
    # full width; only the bars are inset and centered within their respective
    # error-map columns.
    bar_width = .78
    mse_cax = fig.add_axes((
        mse_bbox.x0 + mse_bbox.width * (1 - bar_width) / 2,
        .175,
        mse_bbox.width * bar_width,
        .018,
    ))
    flip_cax = fig.add_axes((
        flip_bbox.x0 + flip_bbox.width * (1 - bar_width) / 2,
        .175,
        flip_bbox.width * bar_width,
        .018,
    ))

    if mse_image is None or flip_image is None:
        raise RuntimeError("Both error-map images are required to create their colorbars")

    mse_cb = fig.colorbar(cast(AxesImage, mse_image), cax=mse_cax, orientation="horizontal")
    flip_cb = fig.colorbar(cast(AxesImage, flip_image), cax=flip_cax, orientation="horizontal")

    mse_cb.set_ticks([-mse_limit, 0.0, mse_limit])
    flip_cb.set_ticks([-flip_limit, 0.0, flip_limit])

    mse_cb.ax.tick_params(labelsize=7, length=2)
    flip_cb.ax.tick_params(labelsize=7, length=2)

    fig.text(
        .5,
        .133,
        "Blue = FP lower error; red = FP higher error. Scales are symmetric, shared across frames, "
        "and limited at the pooled 99.5th percentile.",
        ha="center",
        va="center",
        fontsize=7.8,
    )
    fig.text(
        .5,
        .088,
        "Image display uses per-frame reference-Y p99.5 exposure with Reinhard and sRGB transforms, "
        "applied identically to reference and methods.",
        ha="center",
        va="center",
        fontsize=7.4,
    )
    fig.text(
        .5,
        .047,
        "Historical pixel diagnostic: 8 image sets (frames 31, 32, 33, 39 in two trajectories); "
        "this panel shows lateral-pan frames 33 and 39.",
        ha="center",
        va="center",
        fontsize=7.3,
    )
    fig.suptitle("Arcade: bright-pixel HDR-MSE gains and spatial HDR-FLIP differences", y=.965, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    png_path, pdf_path = output.with_suffix(".png"), output.with_suffix(".pdf")

    fig.savefig(png_path, dpi=300, bbox_inches="tight")

    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "png": png_path, "pdf": pdf_path, "mse_color_limit": mse_limit,
        'hdr_flip_color_limit': flip_limit, 'display_transform': (
            'linear exposure from per-frame reference Y p99.5; Reinhard x/(1+x); sRGB transfer; '
            'identical across three image panels'
        )
    }


def build(lock_path: Path, source_root: Path) -> dict[str, Any]:
    lock_path = lock_path.expanduser().resolve(strict=True)
    source_root = source_root.expanduser().resolve(strict=True)
    lock = _load_lock(lock_path, source_root)

    if sha256_file(HISTORIC_QUALITY) != lock["historical_quality_sha256"]:
        raise ValueError("Historical quality source does not match the case-study lock")

    if sha256_file(CURRENT_ANALYSIS) != lock["current_analysis_manifest_sha256"]:
        raise ValueError("Current scientific analysis manifest differs from the case-study lock")

    historical_rows = _read_csv(HISTORIC_QUALITY)
    historical_selected, historical_scope = _validate_historical_scope(historical_rows)
    current_rows, current_summary = _load_current_loso()
    quality_index: dict[tuple[str, int, str], dict[str, str]] = {}

    for row in historical_selected:
        frame_key = (row["dataset_id"], int(row["frame"]), row["policy"])

        if frame_key in quality_index:
            raise ValueError(f"Duplicate historical quality key: {frame_key}")

        quality_index[frame_key] = row

    OUT.mkdir(parents=True, exist_ok=True)
    per_image_rows: list[dict[str, Any]] = []
    flip_mean_differences: list[float] = []
    pooled: dict[str, dict[str, float]] = {name: {key: 0.0 for key in
                                                  ("mse_net", "mse_benefit", "mse_harm", "flip_net", "flip_benefit", "flip_harm")}
                                           for name in BIN_NAMES}
    pooled_pixels = 0
    figure_records: dict[tuple[str, int], dict[str, Any]] = {}
    image_keys = []

    for seq_type, sequence in SEQUENCES.items():
        for frame in PIXEL_FRAMES:
            record = _image_record(lock, seq_type, sequence, frame, quality_index, source_root)
            flip_mean_differences.extend([
                abs(
                    float(record["flip_map_age"].mean()) - float(record["quality_rows"]["AgeMotion"]["hdr_flip_mean"]),
                ),
                abs(
                    float(record["flip_map_fp"].mean()) - float(record["quality_rows"]["FeaturePredictor"]["hdr_flip_mean"]),
                ),
            ])
            image_keys.append(record["key"])
            height, width = record["luminance"].shape
            n_pixels = height * width
            pooled_pixels += n_pixels
            mse_net_image = float(record["delta_mse"].mean())

            for bin_name in BIN_NAMES:
                mask = record["masks"][bin_name]
                mse = signed_contributions(record["delta_mse"], mask)
                flip = signed_contributions(record["delta_flip"], mask)
                mse_net = float(mse["net_contribution_to_global_mean"])
                mse_benefit = float(mse["benefit_contribution_to_global_mean"])
                mse_harm = float(mse["harm_contribution_to_global_mean"])
                flip_net = float(flip["net_contribution_to_global_mean"])
                flip_benefit = float(flip["benefit_contribution_to_global_mean"])
                flip_harm = float(flip["harm_contribution_to_global_mean"])
                pooled[bin_name]["mse_net"] += mse_net * n_pixels
                pooled[bin_name]["mse_benefit"] += mse_benefit * n_pixels
                pooled[bin_name]["mse_harm"] += mse_harm * n_pixels
                pooled[bin_name]["flip_net"] += flip_net * n_pixels
                pooled[bin_name]["flip_benefit"] += flip_benefit * n_pixels
                pooled[bin_name]["flip_harm"] += flip_harm * n_pixels
                row = {
                    "scope": "historical_eight_image_pixel_diagnostic", "sequence_type": seq_type,
                    "trajectory_id": sequence, "frame": frame, "bin": bin_name,
                    "reference_spp_nominal": 512, "width": width, "height": height,
                    "reference_luminance_definition": "0.2126R + 0.7152G + 0.0722B in linear RGB",
                    "mse_definition": "per-pixel mean of squared linear-RGB channel errors",
                    "mse_delta_sign": "FP minus Age/Motion; negative favors FeaturePredictor",
                    "flip_delta_sign": "official spatial HDR-FLIP FP minus Age/Motion; negative favors FeaturePredictor"
                }
                row.update({f"mse_{key}": value for key, value in mse.items()})
                row.update({f"hdr_flip_{key}": value for key, value in flip.items()})
                row["mse_global_image_delta_fp_minus_age"] = mse_net_image
                row["hdr_flip_global_image_mean_delta_fp_minus_age"] = float(record["delta_flip"].mean())
                per_image_rows.append(row)

            map_dir = OUT / "hdr_flip_maps" / seq_type
            map_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                map_dir / f"AgeMotion_frame{frame:04d}.npz",
                error_map=record["flip_map_age"].astype(np.float32),
                parameters_json=json.dumps(record["flip_parameters"], sort_keys=True),
            )
            np.savez_compressed(
                map_dir / f"FeaturePredictor_frame{frame:04d}.npz",
                error_map=record["flip_map_fp"].astype(np.float32),
                parameters_json=json.dumps(record["flip_parameters"], sort_keys=True),
            )
            if seq_type == "lateral_pan" and frame in (33, 39):
                figure_records[(seq_type, frame)] = record

            del record

    # Each of the eight retained images is 1600x900; denominators are explicit.
    pooled_rows = []
    for bin_name in BIN_NAMES:
        values = pooled[bin_name]
        net_mse = values["mse_net"] / pooled_pixels
        net_flip = values["flip_net"] / pooled_pixels
        pooled_fractions = {"bottom_90pct": .90, "90_to_95pct": .05, "95_to_99pct": .04, "99_to_99.9pct": .009, "brightest_0.1pct": .001}
        pooled_rows.append({
            "scope": "historical_eight_image_pixel_diagnostic",
            "bin": bin_name,
            "pooled_pixel_fraction": pooled_fractions[bin_name],
            "mse_net_contribution_to_pooled_global_mean_fp_minus_age": net_mse,
            "mse_benefit_contribution_to_pooled_global_mean": values["mse_benefit"] / pooled_pixels,
            "mse_harm_contribution_to_pooled_global_mean": values["mse_harm"] / pooled_pixels,
            "share_of_pooled_net_mse_improvement": None,
            "hdr_flip_net_map_contribution_to_pooled_mean_fp_minus_age": net_flip,
            "hdr_flip_benefit_contribution_to_pooled_mean": values["flip_benefit"] / pooled_pixels,
            "hdr_flip_harm_contribution_to_pooled_mean": values["flip_harm"] / pooled_pixels,
        })

    pooled_mse_delta = sum(row["mse_net_contribution_to_pooled_global_mean_fp_minus_age"] for row in pooled_rows)
    pooled_flip_delta = sum(row["hdr_flip_net_map_contribution_to_pooled_mean_fp_minus_age"] for row in pooled_rows)
    total_net_mse_improvement = -pooled_mse_delta

    for row in pooled_rows:
        row["share_of_pooled_net_mse_improvement"] = (
            -row["mse_net_contribution_to_pooled_global_mean_fp_minus_age"] / total_net_mse_improvement
            if total_net_mse_improvement else None
        )

    brightest_1_mse_share = sum(row["share_of_pooled_net_mse_improvement"] for row in pooled_rows[-2:])
    # The two archived 99th-percentile bins must independently reproduce the
    # prior scope-aware audit; lock values are copied from that validated run.
    for row in pooled_rows:
        expected = lock["archived_pooled_crosscheck"][row["bin"]]
        if abs(row["mse_net_contribution_to_pooled_global_mean_fp_minus_age"] - expected["mse_net_contribution"]) > 1e-6:
            raise ValueError(f"Recomputed pooled MSE attribution disagrees with locked audit: {row['bin']}")

        if abs(row["hdr_flip_net_map_contribution_to_pooled_mean_fp_minus_age"] - expected["flip_net_contribution"]) > 1e-6:
            raise ValueError(f"Recomputed pooled HDR-FLIP attribution disagrees with locked audit: {row['bin']}")

    # Retained historical image scope and current LOSO are reported separately.
    scope_rows: list[dict[str, Any]] = []
    for summary in historical_scope["summaries"]:
        scope_rows.append(summary)

    metric_pairs: dict[tuple[str, int], dict[str, dict[str, str]]] = {}
    for row in historical_selected:
        metric_pairs.setdefault((row["dataset_id"], int(row["frame"])), {})[row["policy"]] = row

    rmse_deltas = [float(pair["FeaturePredictor"]["rmse"]) - float(pair["AgeMotion"]["rmse"]) for pair in metric_pairs.values()]
    flip_deltas = [float(pair["FeaturePredictor"]["hdr_flip_mean"]) - float(pair["AgeMotion"]["hdr_flip_mean"]) for pair in metric_pairs.values()]
    scope_rows.append({
        "scope": "historical_original_arcade_30_frame_records",
        "sequence_type": "both_sequences_pooled_frame_counts",
        "trajectory_id": "two trajectories; frames nested within trajectories",
        "frame_comparisons": 30,
        "fp_lower_rmse_frames": sum(x["fp_lower_rmse_frames"] for x in historical_scope["summaries"]),
        "fp_lower_hdr_flip_frames": sum(x["fp_lower_hdr_flip_frames"] for x in historical_scope["summaries"]),
        "mean_delta_rmse_fp_minus_age": float(np.mean(rmse_deltas)),
        "mean_delta_hdr_flip_fp_minus_age": float(np.mean(flip_deltas))
    })
    scope_rows.append({
        "scope": "historical_eight_image_pixel_diagnostic", "sequence_type": "two trajectories",
        "trajectory_id": "frames 31, 32, 33, 39 per trajectory", "frame_comparisons": 8,
        "brightest_1pct_share_of_pooled_net_mse_improvement": brightest_1_mse_share,
        "pooled_net_delta_hdr_flip_map_mean": pooled_flip_delta,
        "pixel_sets_are_independent_replicates": False
    })
    scope_rows.append({
        "scope": current_summary["scope"], "sequence_type": "two current LOSO trajectory means",
        "trajectory_id": "Arcade held-out scene in 12-scene LOSO", "frame_comparisons": 2,
        "mean_delta_rmse_fp_minus_age": current_summary["mean_delta_rmse_fp_minus_age"],
        "mean_delta_hdr_flip_fp_minus_age": current_summary["mean_delta_hdr_flip_fp_minus_age"],
        "source_sha256": current_summary["source_sha256"]
    })

    figure = _make_figure(figure_records, OUT / "supplementary_figure_s1_arcade_metric_disagreement")
    _write_csv(OUT / "arcade_luminance_signed_breakdown.csv", per_image_rows)
    _write_csv(OUT / "arcade_luminance_pooled_breakdown.csv", pooled_rows)
    _write_csv(OUT / "arcade_scope_summary.csv", scope_rows)
    source_files = [{"path": rec["path"], "sha256": rec["sha256"]} for rec in lock["source_files"]]
    outputs = {}
    map_outputs = sorted((OUT / "hdr_flip_maps").glob("*/*.npz"))

    for path in (
            OUT / "arcade_luminance_signed_breakdown.csv", OUT / "arcade_luminance_pooled_breakdown.csv",
            OUT / "arcade_scope_summary.csv", figure["png"], figure["pdf"], *map_outputs
    ):
        outputs[str(path.relative_to(ROOT))] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}

    result = {
        "schema": "arcade_metric_case_study_v1",
        "status": "REPRODUCED_FROM_HASH_LOCKED_HISTORICAL_IMAGES_AND_CURRENT_LOSO_SUMMARY",
        "rendering": False, "gpu_inference": False,
        "historical_metric_scope": historical_scope,
        "historical_pixel_scope": {
            "image_sets": 8, "frames_per_trajectory": list(PIXEL_FRAMES),
            "sequences": list(SEQUENCES.values()), "nominal_reference_spp": 512,
            "luminance_bins": list(BIN_NAMES),
            "brightest_1_percent_share_of_pooled_net_hdr_mse_improvement": brightest_1_mse_share,
            "pooled_global_delta_mse_fp_minus_age": pooled_mse_delta,
            "pooled_hdr_flip_map_delta_mean_fp_minus_age": pooled_flip_delta,
        },
        "current_12_scene_loso_scope": current_summary,
        "figure": {
            "png": str(figure["png"].relative_to(ROOT)), "pdf": str(figure["pdf"].relative_to(ROOT)),
            "mse_color_limit": figure["mse_color_limit"], "hdr_flip_color_limit": figure["hdr_flip_color_limit"],
            "display_transform": figure["display_transform"],
            "shown_frames": ["lateral_pan:33", "lateral_pan:39"],
            "brightest_1_percent_overlay": "reference linear luminance rank threshold; outline only"
        },
        "metric_definitions": {
            "pixel_mse": "per-pixel mean squared error across three linear RGB channels",
            "reference_luminance": "Y=0.2126R+0.7152G+0.0722B in linear RGB",
            "rank_ties": "stable row-major flat-index ordering",
            "mse_delta_sign": "FeaturePredictor minus Age/Motion; negative favors FeaturePredictor",
            'hdr_flip': (
                'official NVlabs HDR-FLIP v1.7 spatial error maps recomputed from hash-locked PFM inputs, '
                'HDR, ACES, 67 PPD, identical per-frame reference-self-derived parameters for paired '
                'methods'
            )
        },
        "hdr_flip_spatial_map_mean_minus_official_scalar_score_max_abs": max(flip_mean_differences),
        "source_lock_sha256": sha256_file(lock_path), "source_files": source_files, "outputs": outputs,
        "image_sets": image_keys,
    }
    manifest_path = OUT / "arcade_metric_case_study_manifest.json"

    manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result["manifest_path"] = str(manifest_path.relative_to(ROOT))
    result["manifest_sha256"] = sha256_file(manifest_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute the saved Arcade pixel diagnostic from hash-locked images.")
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.source_lock, args.source_root)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
