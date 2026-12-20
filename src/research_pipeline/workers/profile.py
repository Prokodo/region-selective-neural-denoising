import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..analysis.metrics import image_metrics
from ..core.io import atomic_write_json, sha256_file
from ..data.geometry import Rect, Region
from ..denoising.native_runtime import classify_environment, nvidia_snapshot, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation


def load_pfm(path: Path) -> np.ndarray:
    return read_pfm(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="One isolated OIDN regional batch measurement")
    parser.add_argument("--job", required=True, type=Path)

    args = parser.parse_args()
    wall_start_ns = time.perf_counter_ns()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    validate_oidn_implementation(job["oidn_implementation"])
    input_dir = Path(job["input_dir"])
    out_path = Path(job["out_path"])

    frame = int(job["frame"])
    width, height = map(int, job["resolution"])
    case = str(job["case_id"])
    reference_kind = str(job.get("reference_kind", "same_frame_full_oidn_proxy"))
    sources = {
        key: input_dir / pattern.format(frame=frame)
        for key, pattern in job["input_patterns"].items()
    }

    reference_path = input_dir / job["reference_pattern"].format(frame=frame)
    input_hashes = {str(path.resolve()): sha256_file(path) for path in [*sources.values(), reference_path]}
    arrays = {key: load_pfm(path) for key, path in sources.items()}

    reference = load_pfm(reference_path)
    if any(array.shape != (height, width, 3) for array in [*arrays.values(), reference]):
        raise ValueError("Input/reference dimensions do not match the profile configuration")

    before = nvidia_snapshot()
    device = DefaultDeviceOIDN(Path(job["binary_dir"]))
    output_images: list[np.ndarray] = []
    regions = [
        Region(
            region_id=int(item["region_id"]),
            input_rect=Rect(*map(int, item["input_rect"])),
            core_rect=Rect(*map(int, item["core_rect"])),
        )
        for item in job.get("regions", [])
    ]

    filter_buffers: list[tuple[int, int]] = []
    try:
        if case == "full_frame":
            h, w = arrays["color"].shape[:2]
            filt, outbuf, _, _ = device.make_filter(arrays["color"], arrays["albedo"], arrays["normal"])
            filters = [filt]
            filter_buffers = [(outbuf, 0)]
        else:
            if not regions:
                raise ValueError("regional profile case has no regions")

            filters = []

            for idx, region in enumerate(regions):
                r = region.input_rect
                crop = {
                    name: array[r.y : r.y + r.height, r.x : r.x + r.width]
                    for name, array in arrays.items()
                }
                filt, outbuf, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                filters.append(filt)
                filter_buffers.append((outbuf, idx))

        for _ in range(int(job["warmup_groups"])):
            device.execute_group(filters)

        timing_ms = [float(device.execute_group(filters)) for _ in range(int(job["measured_groups"]))]

        if any(not np.isfinite(x) or x <= 0 for x in timing_ms):
            raise ValueError(f"Invalid GPU synchronized wall timings: {timing_ms}")

        for outbuf, _idx in filter_buffers:
            if case == "full_frame":
                output_images.append(device.read_output(outbuf, width, height))
            else:
                r = regions[_idx].input_rect
                output_images.append(device.read_output(outbuf, r.width, r.height))
    finally:
        device.close()

    after = nvidia_snapshot()

    full_metrics = image_metrics(output_images[0], reference) if case == "full_frame" else None
    region_metrics = []

    if case != "full_frame":
        for region, out in zip(regions, output_images):
            core, inp = region.core_rect, region.input_rect
            sx, sy = core.x - inp.x, core.y - inp.y
            actual_core = out[sy:sy + core.height, sx:sx + core.width]
            target = reference[core.y:core.y + core.height, core.x:core.x + core.width]
            region_metrics.append({
                "region_id": region.region_id,
                "reference_kind": reference_kind,
                "quality_reference_metrics": image_metrics(actual_core, target),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays_path = out_path.with_suffix(".npz")

    if job.get("save_outputs", False):
        tmp_path = arrays_path.with_name(f".{arrays_path.name}.{os.getpid()}.tmp")
        with tmp_path.open("wb") as stream:
            np.savez_compressed(stream, *output_images)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(tmp_path, arrays_path)

    elapsed = {
        "median_ms": float(statistics.median(timing_ms)),
        "p95_ms": float(np.percentile(timing_ms, 95)),
        "mean_ms": float(statistics.mean(timing_ms)),
        "sd_ms": float(statistics.stdev(timing_ms)) if len(timing_ms) > 1 else 0.0,
        "min_ms": float(min(timing_ms)), "max_ms": float(max(timing_ms)),
    }
    environment = classify_environment(before, after, os.getpid())
    wall_clock_from_worker_start_ms = (time.perf_counter_ns() - wall_start_ns) / 1e6
    record = {
        "schema": "research_oidn_profile_v1", "status": "COMPLETE",
        "case_id": case, "frame": frame, "replicate": int(job["replicate"]),
        "profile_extension_batch_id": job.get("profile_extension_batch_id"),
        "profile_execution_order_index": job.get("profile_execution_order_index"),
        "profile_subset_seed": job.get("profile_subset_seed"),
        "pid": os.getpid(), "host": os.environ.get("COMPUTERNAME", "unknown"),
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Open Image Denoise RT 2.5.1", "device": "CUDA",
        "resolution": [width, height], "hdr": True, "quality": "high", "inputScale": 1.0,
        "tileAlignment": int(job["tile_alignment"]), "tileOverlap": int(job["tile_overlap"]),
        "halo_each_side": int(job["halo_each_side"]),
        "profile_crop_size": job.get("profile_crop_size"),
        "warmup_groups": int(job["warmup_groups"]), "measured_groups": int(job["measured_groups"]),
        "timings_ms": timing_ms, "summary_ms": elapsed,
        "wall_clock_from_worker_start_ms": wall_clock_from_worker_start_ms,
        "invocation_count": 1 if case == "full_frame" else len(regions),
        "total_input_pixels": width * height if case == "full_frame" else sum(r.input_pixels for r in regions),
        "total_active_core_pixels": width * height if case == "full_frame" else sum(r.core_pixels for r in regions),
        "regions": [{
            "region_id": r.region_id,
            "input_rect": [r.input_rect.x, r.input_rect.y, r.input_rect.width, r.input_rect.height],
            "core_rect": [r.core_rect.x, r.core_rect.y, r.core_rect.width, r.core_rect.height],
            "input_pixels": r.input_pixels, "core_pixels": r.core_pixels,
        } for r in regions],
        "reference_kind": reference_kind,
        "independent_reference_available": bool(job.get("independent_reference_available", False)),
        "quality_reference_metrics": full_metrics,
        "same_frame_full_oidn_proxy_metrics": full_metrics if not job.get("independent_reference_available", False) else None,
        "regional_consistency": region_metrics,
        "input_sha256": input_hashes,
        "oidn_runtime_sha256": {name: sha256_file(Path(job["binary_dir"]) / name)
                                for name in ["OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll"]},
        "environment_before": before, "environment_after": after,
        "environment": environment,
        "saved_outputs": str(arrays_path.resolve()) if job.get("save_outputs", False) else None,
        "saved_outputs_sha256": sha256_file(arrays_path) if job.get("save_outputs", False) else None,
    }

    atomic_write_json(out_path, record)

    print(
        json.dumps(
            {"record": str(out_path.resolve()), "pid": os.getpid(), "case_id": case, "measurement_environment": environment["classification"]},
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
