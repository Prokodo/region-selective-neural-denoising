import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import cast


# OpenEXR is enabled before importing the native OpenCV reader.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import numpy as np

from ..analysis.metrics import image_metrics
from ..core.io import sha256_file as _hash_file
from ..data.geometry import Rect, Region
from ..denoising.backends import BackendConfig, OptixDirectBackend
from ..denoising.hdr_flip import evaluate_hdr_flip
from ..denoising.native_runtime import classify_environment, nvidia_snapshot, read_exr, read_pfm
from ..scheduling.region_selection import RegionObservation, select_regions


def _sha256(path: Path) -> str:
    return _hash_file(Path(path))


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def _load_manifest(job: dict) -> tuple[dict, dict]:
    path = Path(job["input_manifest"])

    if not path.is_file() or _sha256(path) != job["input_manifest_sha256"]:
        raise ValueError(f"Registered dataset manifest hash mismatch: {path}")

    manifest = json.loads(path.read_text(encoding="utf-8"))

    if (
        manifest.get("reference_kind") != "independent_pathtracer_monte_carlo_mean"
        or manifest.get("independent_reference_available") is not True
    ):
        raise ValueError("OptiX confirmatory units require an independent PathTracer reference")

    return manifest, {"path": str(path.resolve()), "sha256": _sha256(path)}


def _load_frame(
    job: dict,
    manifest: dict,
    frame: int,
    *,
    include_reference: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray | None, Path | None]:
    frame_record = manifest.get("frames", {}).get(str(frame))

    if not frame_record:
        raise ValueError(f"Frame {frame} is missing from the input manifest")

    width, height = map(int, job["resolution"])
    expected_shape = (height, width, 3)
    arrays: dict[str, np.ndarray] = {}

    for channel in ("color", "albedo", "normal"):
        item = frame_record.get("outputs", {}).get(channel)
        if not item:
            raise ValueError(f"Frame {frame} has no registered {channel} output")

        path = Path(item["path"])
        if not path.is_file():
            raise FileNotFoundError(path)

        expected_hash = item.get("sha256")
        if not expected_hash or _sha256(path) != expected_hash:
            raise ValueError(f"Registered {channel} input hash mismatch for frame {frame}: {path}")

        image = read_pfm(path)
        if image.shape != expected_shape or not np.isfinite(image).all():
            raise ValueError(f"Invalid {channel} image shape or values for frame {frame}: {image.shape}")

        arrays[channel] = image

    motion_path = Path(frame_record.get("source_file_paths", {}).get("motion", ""))
    expected_motion_hash = frame_record.get("source_files_sha256", {}).get("motion")

    if not motion_path.is_file() or not expected_motion_hash or _sha256(motion_path) != expected_motion_hash:
        raise ValueError(
            f"Registered motion-vector source is missing or changed for frame {frame}: {motion_path}",
        )

    motion_raw = read_exr(motion_path)
    channels = list(map(int, job.get("motion_vector_channels", [0, 1])))

    if motion_raw.ndim != 3 or max(channels) >= motion_raw.shape[2]:
        raise ValueError(f"Motion-vector channel contract is invalid for frame {frame}")

    motion = np.linalg.norm(motion_raw[..., channels], axis=-1).astype(np.float32)

    if motion.shape != (height, width) or not np.isfinite(motion).all():
        raise ValueError(f"Motion-vector array is invalid for frame {frame}")

    reference = None
    reference_path = None

    if include_reference:
        item = frame_record.get("outputs", {}).get("reference")
        if not item:
            raise ValueError(f"Frame {frame} has no registered independent reference")

        reference_path = Path(item["path"])
        if not reference_path.is_file():
            raise FileNotFoundError(reference_path)

        if not item.get("sha256") or _sha256(reference_path) != item["sha256"]:
            raise ValueError(f"Registered independent reference hash mismatch for frame {frame}: {reference_path}")

        reference = read_pfm(reference_path)
        if reference.shape != expected_shape or not np.isfinite(reference).all():
            raise ValueError(f"Invalid independent reference shape or values for frame {frame}")

    return arrays, motion, reference, reference_path


def _regions(width: int, height: int, overlap: int) -> list[Region]:
    regions = []
    for y in range(0, height, 160):
        for x in range(0, width, 160):
            core = Rect(x, y, min(160, width - x), min(160, height - y))
            ix, iy = max(0, x - overlap), max(0, y - overlap)
            ir, ib = min(width, x + core.width + overlap), min(height, y + core.height + overlap)
            regions.append(Region(len(regions), Rect(ix, iy, ir - ix, ib - iy), core))

    return regions


def _observations(
    regions: list[Region],
    last_refresh: dict[int, int],
    frame: int,
    current_color: np.ndarray,
    previous_color: np.ndarray,
    motion: np.ndarray,
) -> list[RegionObservation]:
    delta = np.abs(current_color.astype(np.float32) - previous_color.astype(np.float32))

    rows = []
    for region in regions:
        core = region.core_rect
        ys = slice(core.y, core.y + core.height)
        xs = slice(core.x, core.x + core.width)
        rows.append(RegionObservation(region.region_id, frame - last_refresh[region.region_id],
            float(np.mean(motion[ys, xs], dtype=np.float64)),
            float(np.mean(delta[ys, xs], dtype=np.float64))))

    return rows


def _write_pfm(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("wb") as stream:
        stream.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))

        stream.write(np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def _quality_row(job: dict, method: str, budget: int | None, frame: int,
                 image: np.ndarray, reference: np.ndarray, reference_path: Path,
                 flip_parameters: dict | None) -> tuple[dict, dict]:
    metrics = image_metrics(image, reference)
    flip = evaluate_hdr_flip(reference, image, ppd=float(job.get("hdr_flip_ppd", 67.0)), parameters=flip_parameters)
    row = {
        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "sequence_type": job["sequence_type"],
        "frame": frame, "policy": "FullRUN" if method == "FullRUN" else "AgeMotion",
        "budget_regions": "all" if budget is None else budget,
        "halo_each_side_pixels": "all" if method == "FullRUN" else job["region_overlap_pixels"],
        "hdr_mse": float(metrics["mse"]), "hdr_rmse": float(metrics["rmse"]),
        "hdr_max_abs": float(metrics["max_abs"]), "hdr_flip_mean": flip["mean"],
        "hdr_flip_parameters_json": json.dumps(flip["parameters"], sort_keys=True),
        "reference_path": str(reference_path.resolve()),
        "input_manifest_sha256": job["input_manifest_sha256"],
        "validity": "VALIDATED_REFERENCE"
    }
    return row, flip


def run_job(job_path: Path) -> int:
    job_path = Path(job_path)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    before_gpu = nvidia_snapshot()
    manifest, manifest_meta = _load_manifest(job)
    width, height = map(int, job["resolution"])
    frames = list(map(int, job["frames"]))
    if len(frames) != 16:
        raise ValueError(f"Expected one 16-frame sequence, received {len(frames)} frames")

    backend = OptixDirectBackend(Path(job["shared_library"]))
    error = None
    full_repeatability = []
    timing_rows: list[dict] = []
    action_rows: list[dict] = []
    sample_paths: list[str] = []
    quality_rows: list[dict] = []
    try:
        backend.initialize(BackendConfig(width, height, 160, 160))
        if backend.metadata["device"] != "NVIDIA GeForce RTX 5060 Ti":
            raise RuntimeError(f"Cross-denoiser study is pinned to RTX 5060 Ti, found {backend.metadata['device']}")

        overlap = int(backend.metadata["region_overlap_pixels"])
        if overlap != int(job["region_overlap_pixels"]):
            raise RuntimeError(f"OptiX overlap changed after protocol lock: {overlap}")

        regions = _regions(width, height, overlap)
        region_by_id = {region.region_id: region for region in regions}
        first, first_motion, first_reference, first_reference_path = _load_frame(
            job,
            manifest,
            frames[0],
            include_reference=(int(job["replicate"]) == 1),
        )

        initial = backend.denoise_full(first["color"], first["albedo"], first["normal"])
        repeat = backend.denoise_full(first["color"], first["albedo"], first["normal"])
        full_repeatability.append({
            "frame": frames[0],
            "bitwise_equal": bool(np.array_equal(initial, repeat)),
            "max_abs_difference": float(np.max(np.abs(initial.astype(np.float64) - repeat.astype(np.float64))))
        })

        caches = {"FullRUN": initial.copy(), **{f"AgeMotion_K{k}": initial.copy() for k in (1, 4, 8)}}
        last_refresh = {f"AgeMotion_K{k}": {region.region_id: frames[0] for region in regions} for k in (1, 4, 8)}
        if int(job["replicate"]) == 1:
            if first_reference is None or first_reference_path is None:
                raise ValueError("Replicate 1 must compute reference quality")

            reference_self = evaluate_hdr_flip(first_reference, first_reference, ppd=float(job.get("hdr_flip_ppd", 67.0)))
            flip_params_by_frame = {frames[0]: reference_self["parameters"]}
            row, _ = _quality_row(
                job,
                "FullRUN",
                None,
                frames[0],
                initial,
                first_reference,
                first_reference_path,
                reference_self["parameters"],
            )
            quality_rows.append(row)
        else:
            flip_params_by_frame = {}

        # Warm every route without allowing warm-up calls to mutate the policy caches.
        if len(frames) > 1:
            warm, warm_motion, _, _ = _load_frame(job, manifest, frames[1], include_reference=False)

            for k in (1, 4, 8):
                obs = _observations(
                    regions,
                    last_refresh[f"AgeMotion_K{k}"],
                    frames[1],
                    warm["color"],
                    first["color"],
                    warm_motion,
                )
                selected = select_regions("AgeMotion", obs, k, np.random.default_rng(0))
                backend.denoise_regions(
                    warm["color"],
                    warm["albedo"],
                    warm["normal"],
                    [region_by_id[i] for i in selected],
                    caches[f"AgeMotion_K{k}"],
                )

            backend.denoise_full(first["color"], first["albedo"], first["normal"])

        previous_color = first["color"]

        for frame in frames[1:]:
            include_reference = int(job["replicate"]) == 1
            current, motion, reference, reference_path = _load_frame(
                job,
                manifest,
                frame,
                include_reference=include_reference,
            )

            methods = ["FullRUN", "AgeMotion_K1", "AgeMotion_K4", "AgeMotion_K8"]
            order_seed = int(job["measurement_order_seed"]) + frame
            np.random.default_rng(order_seed).shuffle(methods)
            frame_outputs: dict[str, np.ndarray] = {}

            for method in methods:
                budget = None if method == "FullRUN" else int(method.rsplit("K", 1)[1])

                if method == "FullRUN":
                    start = time.perf_counter_ns()
                    output = backend.denoise_full(current["color"], current["albedo"], current["normal"])
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    selected: list[int] = []
                    policy_wall_ms = 0.0
                    cache_age_before = None
                else:
                    state_key = method
                    start = time.perf_counter_ns()
                    observations = _observations(
                        regions,
                        last_refresh[state_key],
                        frame,
                        current["color"],
                        previous_color,
                        motion,
                    )
                    cache_age_before = float(np.mean([item.age for item in observations]))
                    selected = select_regions("AgeMotion", observations, int(cast(int, budget)), np.random.default_rng(0))
                    output = backend.denoise_regions(
                        current["color"],
                        current["albedo"],
                        current["normal"],
                        [region_by_id[region_id] for region_id in selected],
                        caches[state_key],
                    )
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    policy_wall_ms = elapsed - float(backend.last_timings["pipeline_wall_ms"])
                    last_refresh[state_key] = {region_id: (frame if region_id in selected else old) for region_id, old in last_refresh[state_key].items()}

                caches[method] = output
                frame_outputs[method] = output
                timing_rows.append({
                    "experiment_id": job["experiment_id"], "dataset_id": job["dataset_id"],
                    "scene_id": job["scene_id"], "sequence_id": job["sequence_id"],
                    "sequence_type": job["sequence_type"], "frame": frame,
                    "policy": "FullRUN" if budget is None else "AgeMotion",
                    "budget_regions": "all" if budget is None else budget,
                    "region_overlap_pixels": overlap, "replicate": int(job["replicate"]),
                    "selected_region_ids": ";".join(map(str, selected)),
                    "updated_core_pixels": int(sum(region_by_id[i].core_rect.width * region_by_id[i].core_rect.height for i in selected)),
                    "pipeline_latency_ms": elapsed,
                    "backend_pipeline_wall_ms": backend.last_timings["pipeline_wall_ms"],
                    "native_host_wall_ms": backend.last_timings["native_host_wall_ms"],
                    "cuda_event_denoiser_ms": backend.last_timings["cuda_event_denoiser_ms"],
                    "policy_and_selection_wall_ms": policy_wall_ms,
                    "optix_breakdown_schema": "optix_timing_breakdown_v1",
                    **{f"component_{key}": value for key, value in backend.last_timings.items() if isinstance(value, (int, float))},
                    **{f"setup_{key}": value for key, value in (backend.metadata.get("setup_timing") or {}).items()},
                    "timing_validity": "EXPLORATORY_WDDM",
                    "input_manifest_sha256": job["input_manifest_sha256"]
                })
                action_rows.append({
                    "dataset_id": job["dataset_id"], "sequence_id": job["sequence_id"],
                    "frame": frame, "replicate": int(job["replicate"]),
                    "policy": "FullRUN" if budget is None else "AgeMotion", "budget_regions": budget,
                    "selected_region_ids": ";".join(map(str, selected)),
                    "mean_cache_age_before_decision": cache_age_before,
                    "decision_inputs": "cache age, current-frame motion-vector magnitude; no reference/future data"
                })

                if include_reference:
                    assert reference is not None and reference_path is not None
                    flip_params = flip_params_by_frame.get(frame)
                    if flip_params is None:
                        flip_params = evaluate_hdr_flip(reference, reference, ppd=float(job.get("hdr_flip_ppd", 67.0)))["parameters"]
                        flip_params_by_frame[frame] = flip_params

                    row, _ = _quality_row(job, method, budget, frame, output, reference, reference_path, flip_params)
                    row["replicate"] = int(job["replicate"])
                    quality_rows.append(row)

                    if frame in {32, 33, 39}:
                        sample_path = Path(job["out_dir"]) / "samples" / f"{method}_frame{frame:04d}.pfm"
                        _write_pfm(sample_path, output)
                        sample_paths.append(str(sample_path.resolve()))

            previous_color = current["color"]

        backend.synchronize()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        backend.close()

    after_gpu = nvidia_snapshot()
    timing_environment = classify_environment(before_gpu, after_gpu, os.getpid())

    for row in timing_rows:
        row["gpu_environment_classification"] = timing_environment["classification"]
        row["other_gpu_pids_observed"] = ";".join(map(str, timing_environment["other_gpu_pids_observed"]))

    _write_csv(out / "streaming_timings.csv", timing_rows)
    _write_csv(out / "sequence_quality.csv", quality_rows)
    _write_csv(out / "policy_actions.csv", action_rows)
    artifacts = []

    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in {"summary.json", "summary.metadata.json"}:
            artifacts.append(
                {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size},
            )

    status = "COMPLETE" if error is None and len(timing_rows) == 60 else "BLOCKED"
    if status == "COMPLETE":
        expected_methods = {"FullRUN": 15, "AgeMotion_K1": 15, "AgeMotion_K4": 15, "AgeMotion_K8": 15}
        observed = {}

        for row in timing_rows:
            label = "FullRUN" if row["policy"] == "FullRUN" else f"AgeMotion_K{int(row['budget_regions'])}"
            observed[label] = observed.get(label, 0) + 1

            if not np.isfinite(float(row["pipeline_latency_ms"])) or float(row["pipeline_latency_ms"]) <= 0:
                error = {"type": "InvalidTiming", "message": f"Non-positive/non-finite latency in {label}, frame {row['frame']}"}
                break

            if row["policy"] == "AgeMotion":
                selected = [int(value) for value in row["selected_region_ids"].split(";") if value]

                if len(selected) != int(row["budget_regions"]) or len(set(selected)) != len(selected):
                    error = {"type": "InvalidSelection", "message": f"Selected region count does not match K in {label}, frame {row['frame']}"}
                    break

        if error is None and observed != expected_methods:
            error = {"type": "InvalidTimingRows", "message": f"Unexpected timing row counts: {observed}"}

        expected_quality = 61 if int(job["replicate"]) == 1 else 0

        if error is None and len(quality_rows) != expected_quality:
            error = {"type": "InvalidQualityRows", "message": f"Expected {expected_quality} quality rows, observed {len(quality_rows)}"}

        if error is not None:
            status = "BLOCKED"

    summary = {
        "schema": "optix_cross_denoiser_process_v1", "status": status,
        "experiment_id": job["experiment_id"], "design_fingerprint": job["design_fingerprint"],
        "unit_fingerprint": job["unit_fingerprint"], "job_sha256": _sha256(job_path),
        "unit_key": job["unit_key"], "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "sequence_type": job["sequence_type"],
        "replicate": job["replicate"], "input_manifest": manifest_meta,
        "backend_metadata": backend.metadata or {}, "timing_validity": "EXPLORATORY_WDDM",
        "gpu_before": before_gpu, "gpu_after": after_gpu,
        "gpu_environment": timing_environment,
        "timing_sample_count": len(timing_rows), "quality_sample_count": len(quality_rows),
        "fullrun_repeatability": full_repeatability,
        "sample_paths": sample_paths, "artifacts": artifacts,
        "error": error, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    _atomic_json(out / "summary.json", summary)
    _atomic_json(
        out / "summary.metadata.json",
        {"summary_sha256": _sha256(out / "summary.json"), "artifacts": artifacts, "status": status},
    )
    return 0 if status == "COMPLETE" else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Single-process unit worker for OptiX cross-denoiser validation",
    )
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    return run_job(args.job)


if __name__ == "__main__":
    raise SystemExit(main())
