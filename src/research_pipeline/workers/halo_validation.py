import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..analysis.metrics import image_metrics
from ..core.io import atomic_write_json, sha256_file
from ..data.geometry import Rect
from ..denoising.native_runtime import classify_environment, nvidia_snapshot, read_pfm as read_pfm_generic
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation


def metrics_by_mask(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> dict:
    if not np.any(mask):
        return {"pixel_count": 0, "mae": None, "rmse": None, "max_abs": None}

    diff = np.asarray(a, dtype=np.float64)[mask] - np.asarray(b, dtype=np.float64)[mask]
    return {
        "pixel_count": int(mask.sum()), "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))), "max_abs": float(np.max(np.abs(diff))),
    }


def save_diagnostics(path: Path, arrays: dict[str, np.ndarray], halo_results: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)
    selected = next((row for row in halo_results if row["halo_each_side"] == 48), halo_results[0])
    reference = arrays["reference_crop"]
    full = arrays["full_oidn_crop"]
    regional = arrays[f"regional_halo_{selected['halo_each_side']}"]
    error = np.sqrt(np.mean((regional.astype(np.float64) - full.astype(np.float64)) ** 2, axis=-1))
    figure, axes = plt.subplots(1, 4, figsize=(12.0, 3.2), constrained_layout=True)

    for ax, image, title in (
        (axes[0], reference, "Independent high-SPP reference"),
        (axes[1], full, "Full-frame OIDN"),
        (axes[2], regional, f"Regional OIDN, halo {selected['halo_each_side']} px/side"),
        (axes[3], error, "Regional vs full OIDN RMSE map"),
    ):
        if image.ndim == 2:
            shown = np.log1p(np.maximum(image, 0)) if title.endswith("RMSE map") else image
            ax.imshow(shown, cmap="magma")
        else:
            scale = max(float(np.percentile(image, 99.5)), 1e-6)
            ax.imshow(np.clip(image / scale, 0, 1) ** (1 / 2.2))

        ax.set_title(title, fontsize=8)
        ax.set_axis_off()

    png = path.with_name("halo_validation_diagnostic.png")

    figure.savefig(png, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare manual OIDN crop halos against full-frame output and an independent reference.",
    )
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    input_dir, out_dir = Path(job["input_dir"]), Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    validate_oidn_implementation(job["oidn_implementation"])
    frame = int(job["frame"])
    width, height = map(int, job["resolution"])
    read_pfm = read_pfm_generic
    arrays = {
        name: read_pfm(input_dir / job["input_patterns"][name].format(frame=frame))
        for name in ("color", "albedo", "normal", "reference")
    }

    if any(value.shape != (height, width, 3) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Halo validation requires finite, aligned RGB PFM inputs and independent reference")

    core = Rect(*map(int, job["core_rect"]))
    core.validate(width, height)
    halos = list(map(int, job["halos_each_side"]))

    if any(h < 0 or h % int(job["tile_alignment"]) for h in halos):
        raise ValueError("All halo values must be nonnegative multiples of OIDN tile alignment")

    for halo in halos:
        if (
            core.x - halo < 0
            or core.y - halo < 0
            or core.x + core.width + halo > width
            or core.y + core.height + halo > height
        ):
            raise ValueError(f"Halo {halo} puts the test crop outside the frame")

        if any(
            v % int(job["tile_alignment"])
            for v in (core.x - halo, core.y - halo, core.width + 2 * halo, core.height + 2 * halo)
        ):
            raise ValueError(f"Core plus halo {halo} does not meet OIDN input alignment")

    before = nvidia_snapshot()
    start_ns = time.perf_counter_ns()
    device = DefaultDeviceOIDN(Path(job["binary_dir"]))
    filters = []

    try:
        full_filter, full_buffer, _, _ = device.make_filter(arrays["color"], arrays["albedo"], arrays["normal"])
        filters.append((None, full_filter, full_buffer))

        for halo in halos:
            x, y = core.x - halo, core.y - halo
            crop_rect = Rect(x, y, core.width + 2 * halo, core.height + 2 * halo)
            crop = {
                name: value[y : y + crop_rect.height, x : x + crop_rect.width]
                for name, value in arrays.items()
                if name in ("color", "albedo", "normal")
            }
            filt, outbuf, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
            filters.append((halo, filt, outbuf))

        for _ in range(int(job["warmup_groups"])):
            device.execute_group([item[1] for item in filters])

        timings = [float(device.execute_group([item[1] for item in filters]))
                   for _ in range(int(job["measured_groups"]))]

        if not timings or any(not np.isfinite(value) or value <= 0 for value in timings):
            raise ValueError(f"Invalid OIDN synchronized measurements: {timings}")

        full = device.read_output(full_buffer, width, height)
        full_core = full[core.y:core.y + core.height, core.x:core.x + core.width]
        reference_core = arrays["reference"][core.y:core.y + core.height, core.x:core.x + core.width]
        results = []
        saved_arrays = {"reference_crop": reference_core, "full_oidn_crop": full_core}

        for halo, _filt, outbuf in filters[1:]:
            crop_width, crop_height = core.width + 2 * halo, core.height + 2 * halo
            crop_output = device.read_output(outbuf, crop_width, crop_height)
            regional_core = crop_output[halo:halo + core.height, halo:halo + core.width]
            difference = np.abs(regional_core.astype(np.float64) - full_core.astype(np.float64))
            band = min(16, max(1, min(core.width, core.height) // 4))
            boundary = np.zeros((core.height, core.width), dtype=bool)
            boundary[:band] = True
            boundary[-band:] = True
            boundary[:, :band] = True
            boundary[:, -band:] = True
            interior = ~boundary
            results.append({
                "halo_each_side": halo,
                "total_context_width": 2 * halo,
                "input_rect": [core.x - halo, core.y - halo, crop_width, crop_height],
                "core_rect": [core.x, core.y, core.width, core.height],
                "input_pixels": crop_width * crop_height,
                "core_pixels": core.width * core.height,
                "core_vs_full_oidn": image_metrics(regional_core, full_core),
                "core_vs_independent_reference": image_metrics(regional_core, reference_core),
                "full_oidn_vs_independent_reference": image_metrics(full_core, reference_core),
                "regional_vs_full_boundary_band_16px": metrics_by_mask(regional_core, full_core, boundary),
                "regional_vs_full_interior": metrics_by_mask(regional_core, full_core, interior),
                "boundary_band_width_pixels": band,
            })
            saved_arrays[f"regional_halo_{halo}"] = regional_core
            saved_arrays[f"abs_error_full_halo_{halo}"] = difference.astype(np.float32)

        reference_full_metrics = image_metrics(full, arrays["reference"])
    finally:
        device.close()

    after = nvidia_snapshot()
    environment = classify_environment(before, after, os.getpid())
    summary_path = Path(job["out_path"])
    maps_path = out_dir / "halo_validation_maps.npz"
    save_diagnostics(maps_path, saved_arrays, results)
    record = {
        "schema": "research_oidn_halo_validation_v1", "status": "COMPLETE",
        "frame": frame, "scene_id": job["scene_id"], "sequence_id": job["sequence_id"],
        "dataset_id": job.get("dataset_id"), "region_label": job.get("region_label"),
        "reference_kind": job["reference_kind"], "independent_reference_available": True,
        "resolution": [width, height], "model": "OIDN RT 2.5.1 CUDA", "quality": "high",
        "hdr": True, "inputScale": 1.0,
        "tile_alignment": int(job["tile_alignment"]), "queried_tile_overlap": int(job["tile_overlap"]),
        "queried_tile_overlap_semantics": ("OIDN documents tileOverlap as the overlap between adjacent manually denoised tiles. "
                                           "For abutting output cores, symmetric halo h yields 2h pixels of input overlap; "
                                           "tileOverlap=96 therefore corresponds to 48 px per side geometrically, but does not certify numerical equivalence to full-frame OIDN."),
        "manual_halo_sweep_each_side": halos, "core_rect": [core.x, core.y, core.width, core.height],
        "warmup_groups": int(job["warmup_groups"]), "measured_groups": len(timings),
        "timings_ms": timings,
        "timing_summary_ms": {
            "median": float(statistics.median(timings)), "p95": float(np.percentile(timings, 95)),
            "mean": float(statistics.mean(timings)),
            "sd": float(statistics.stdev(timings)) if len(timings) > 1 else 0.0
        },
        "full_frame_quality_vs_independent_reference": reference_full_metrics,
        "halo_results": results,
        "input_sha256": {name: sha256_file(input_dir / job["input_patterns"][name].format(frame=frame))
                         for name in ("color", "albedo", "normal", "reference")},
        "oidn_runtime_sha256": {name: sha256_file(Path(job["binary_dir"]) / name)
                                for name in ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")},
        "environment_before": before, "environment_after": after, "environment": environment,
        "elapsed_wall_ms": (time.perf_counter_ns() - start_ns) / 1e6,
        "diagnostic_arrays": str(maps_path.resolve()), "diagnostic_arrays_sha256": sha256_file(maps_path),
        "diagnostic_figure": str((out_dir / "halo_validation_diagnostic.png").resolve()),
        "diagnostic_figure_sha256": sha256_file(out_dir / "halo_validation_diagnostic.png"),
        "sample_outputs": [str(maps_path.resolve()), str((out_dir / "halo_validation_diagnostic.png").resolve())],
    }

    atomic_write_json(summary_path, record)

    print(
        json.dumps({"record": str(summary_path.resolve()), "environment": environment["classification"]}),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
