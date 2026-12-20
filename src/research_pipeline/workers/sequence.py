import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..analysis.metrics import image_metrics, region_mse
from ..core.io import atomic_write_json, sha256_file
from ..data.geometry import Rect, Region, validate_regions
from ..denoising.cache import RegionalCache
from ..denoising.native_runtime import classify_environment, nvidia_snapshot, read_exr, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation
from ..scheduling.oracle import fixed_cardinality_oracle
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def write_pfm_atomic(path: Path, rgb: np.ndarray) -> None:
    h, w = rgb.shape[:2]
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        stream.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))

        stream.write(np.ascontiguousarray(rgb[::-1], dtype="<f4").tobytes())
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def crop_arrays(arrays: dict[str, np.ndarray], rect: Rect) -> dict[str, np.ndarray]:
    return {
        key: value[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        for key, value in arrays.items()
    }


def output_core(output: np.ndarray, region: Region) -> np.ndarray:
    core, inp = region.core_rect, region.input_rect
    x, y = core.x - inp.x, core.y - inp.y
    return output[y:y + core.height, x:x + core.width]


def detect_input_change_cut(
    history: list[float],
    current_change: float,
    window: int = 3,
    multiplier: float = 5.0,
    floor: float = 1e-6,
) -> tuple[bool, float | None]:
    """Causal detector using only the current and preceding noisy-color deltas."""
    if window < 1 or multiplier <= 0 or floor < 0:
        raise ValueError("invalid camera-cut detector settings")

    if len(history) < window:
        return False, None

    reference = float(np.median(np.asarray(history[-window:], dtype=np.float64)))
    threshold = max(reference * multiplier, floor)
    return bool(float(current_change) > threshold), threshold


def main() -> int:
    parser = argparse.ArgumentParser(description="Causal sequential policy run with actual OIDN crop inference")
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()

    job = json.loads(args.job.read_text(encoding="utf-8"))
    validate_oidn_implementation(job["oidn_implementation"])
    input_dir, out_dir = Path(job["input_dir"]), Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = map(int, job["resolution"])
    frames = [int(x) for x in job["frames"]]

    policy = str(job["policy"])
    budget = int(job["budget_regions"])
    predictor = RidgeFeaturePredictor.from_dict(job["feature_predictor_model"]) if job.get("feature_predictor_model") else None
    if policy == "FeaturePredictor" and predictor is None:
        raise ValueError("FeaturePredictor run is missing its trained model artifact")

    regions = [
        Region(
            int(item["region_id"]),
            Rect(*map(int, item["input_rect"])),
            Rect(*map(int, item["core_rect"])),
        )
        for item in job["regions"]
    ]
    validate_regions(regions, width, height, int(job.get("tile_alignment", 1)))

    if len(regions) < budget:
        raise ValueError("budget exceeds region candidate set")

    def file_for(kind: str, frame: int) -> Path:
        return input_dir / job["input_patterns"][kind].format(frame=frame)

    source_paths: list[Path] = []
    motion: dict[int, np.ndarray] = {}
    source_hashes: dict[str, str] = {}
    references: dict[int, np.ndarray] = {}
    inputs: dict[int, dict[str, np.ndarray]] = {}
    reference_kind = str(job.get("reference_kind", "same_frame_full_oidn_proxy"))
    independent_reference = bool(job.get("independent_reference_available", False))

    for frame in frames:
        paths = {key: file_for(key, frame) for key in ("color", "albedo", "normal")}
        ref_path = file_for("reference", frame)
        motion_path = Path(job["motion_vector_pattern"].format(frame=frame))
        source_paths.extend([*paths.values(), ref_path, motion_path])
        source_hashes.update(
            {
                str(path.resolve()): sha256_file(path)
                for path in [*paths.values(), ref_path, motion_path]
            }
        )
        inputs[frame] = {key: read_pfm(path) for key, path in paths.items()}
        references[frame] = read_pfm(ref_path)

        mvec = read_exr(motion_path)
        if mvec.shape[:2] != (height, width):
            raise ValueError(f"Motion vector dimensions mismatch at frame {frame}: {mvec.shape}")

        channels = [int(v) for v in job.get("motion_vector_channels", [0, 1])]
        if max(channels) >= mvec.shape[2] or len(channels) != 2:
            raise ValueError(f"Invalid motion-vector channel selection: {channels}")

        motion[frame] = np.linalg.norm(mvec[..., channels], axis=-1).astype(np.float32)
        if any(a.shape != (height, width, 3) for a in [*inputs[frame].values(), references[frame]]):
            raise ValueError(f"Frame input/reference dimension mismatch at frame {frame}")

    cache = None
    initial_cache_sha256 = None
    before = nvidia_snapshot()
    device = DefaultDeviceOIDN(Path(job["binary_dir"])) if policy != "AlwaysReuse" or independent_reference else None

    warmup_count = 0
    initial_cache_ms = 0.0
    rng = np.random.default_rng(int(job["seed"]))
    action_rows: list[dict] = []
    quality_rows: list[dict] = []
    age_error_rows: list[dict] = []
    detected_cut_frames: list[int] = []
    all_invocation_ms: list[float] = []
    input_change_history: list[float] = []
    cut_invalidation = bool(job.get("camera_cut_invalidation", False))
    cut_config = job.get("camera_cut_detector", {})
    cut_window = int(cut_config.get("history_frames", 3))
    cut_multiplier = float(cut_config.get("threshold_multiplier", 5.0))
    cut_floor = float(cut_config.get("threshold_floor", 1e-6))

    try:
        if independent_reference:
            if device is None:
                raise RuntimeError("Independent-reference runs require a fresh Full OIDN cache initialization")

            init_start = time.perf_counter_ns()
            init_filter, init_buffer, _, _ = device.make_filter(
                inputs[frames[0]]["color"],
                inputs[frames[0]]["albedo"],
                inputs[frames[0]]["normal"],
            )
            device.execute_group([init_filter])
            initial_image = device.read_output(init_buffer, width, height)
            initial_cache_ms = (time.perf_counter_ns() - init_start) / 1e6
            cache = RegionalCache.initialized(initial_image, [r.region_id for r in regions], frames[0])
        else:
            cache = RegionalCache.initialized(references[frames[0]], [r.region_id for r in regions], frames[0])

        if job.get("save_samples", True):
            initial_cache_path = out_dir / f"cache_frame{frames[0]:04d}.pfm"
            write_pfm_atomic(initial_cache_path, cache.image)
            initial_cache_sha256 = sha256_file(initial_cache_path)

        if device is not None:
            warm_region = regions[0]

            if policy == "FullRUN":
                warm_filter, _, _, _ = device.make_filter(
                    inputs[frames[0]]["color"],
                    inputs[frames[0]]["albedo"],
                    inputs[frames[0]]["normal"],
                )
            else:
                warm_crop = crop_arrays(inputs[frames[0]], warm_region.input_rect)
                warm_filter, _, _, _ = device.make_filter(warm_crop["color"], warm_crop["albedo"], warm_crop["normal"])

            device.execute_group([warm_filter])
            warmup_count = 1

        for frame in frames[1:]:
            frame_start = time.perf_counter_ns()
            previous_frame_color = inputs[frame - 1]["color"]
            current_frame_color = inputs[frame]["color"]
            frame_input_change = float(
                np.mean(
                    np.abs(
                        current_frame_color.astype(np.float64)
                        - previous_frame_color.astype(np.float64)
                    )
                )
            )
            cut_detected, cut_threshold = (
                detect_input_change_cut(
                    input_change_history,
                    frame_input_change,
                    cut_window,
                    cut_multiplier,
                    cut_floor,
                )
                if cut_invalidation
                else (False, None)
            )

            if cut_detected:
                detected_cut_frames.append(frame)

            input_change_history.append(frame_input_change)
            observations = []

            for region in regions:
                core = region.core_rect
                current_motion = float(np.mean(motion[frame][core.y:core.y + core.height, core.x:core.x + core.width]))
                change = float(
                    np.mean(
                        np.abs(
                            current_frame_color[core.y:core.y + core.height, core.x:core.x + core.width]
                            - previous_frame_color[core.y:core.y + core.height, core.x:core.x + core.width]
                        )
                    )
                )
                observations.append(
                    RegionObservation(
                        region.region_id,
                        cache.age(region.region_id, frame),
                        current_motion,
                        change,
                    )
                )

            decision_start = time.perf_counter_ns()
            gains: dict[int, float] = {}
            output_by_id: dict[int, np.ndarray] = {}
            candidate_ids: list[int]
            prepare_ms = 0.0
            inference_sync_ms = 0.0
            readback_ms = 0.0
            cut_fullrun = cut_invalidation and cut_detected and policy not in ("FullRUN", "ClairvoyantOracle")

            if cut_fullrun or policy == "FullRUN":
                prep_start = time.perf_counter_ns()
                filt, outbuf, _, _ = device.make_filter(inputs[frame]["color"], inputs[frame]["albedo"], inputs[frame]["normal"])
                prepare_ms = (time.perf_counter_ns() - prep_start) / 1e6
                inference_sync_ms = float(device.execute_group([filt]))
                all_invocation_ms.append(inference_sync_ms)
                readback_start = time.perf_counter_ns()
                full_output = device.read_output(outbuf, width, height)
                readback_ms = (time.perf_counter_ns() - readback_start) / 1e6
                candidate_ids = list(cache.last_refresh)
                output_by_id[-1] = full_output
            elif policy == "AlwaysReuse":
                candidate_ids = []
            elif policy == "ClairvoyantOracle":
                # This upper-bound branch alone reads the proxy reference before choosing.
                prep_start = time.perf_counter_ns()
                filters, handles, selected_regions = [], [], []
                current = inputs[frame]

                for region in regions:
                    crop = crop_arrays(current, region.input_rect)
                    filt, outbuf, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                    filters.append(filt)
                    handles.append((region, outbuf))
                    selected_regions.append(region)

                prepare_ms = (time.perf_counter_ns() - prep_start) / 1e6
                inference_sync_ms = float(device.execute_group(filters))
                all_invocation_ms.append(inference_sync_ms)
                readback_start = time.perf_counter_ns()

                for region, outbuf in handles:
                    out = device.read_output(outbuf, region.input_rect.width, region.input_rect.height)
                    output_by_id[region.region_id] = out
                    core_out = output_core(out, region)
                    rect = region.core_rect
                    ref = references[frame][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width]
                    reuse = cache.image[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width]
                    reuse_mse = float(np.mean((reuse.astype(np.float64) - ref.astype(np.float64)) ** 2))
                    run_mse = float(np.mean((core_out.astype(np.float64) - ref.astype(np.float64)) ** 2))
                    gains[region.region_id] = reuse_mse - run_mse

                readback_ms = (time.perf_counter_ns() - readback_start) / 1e6
                candidate_ids = fixed_cardinality_oracle(gains, budget)
            else:
                candidate_ids = select_regions(policy, observations, budget, rng, predictor)
                selected = [next(r for r in regions if r.region_id == i) for i in candidate_ids]
                prep_start = time.perf_counter_ns()
                handles, filters = [], []

                for region in selected:
                    crop = crop_arrays(inputs[frame], region.input_rect)
                    filt, outbuf, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                    filters.append(filt)
                    handles.append((region, outbuf))

                prepare_ms = (time.perf_counter_ns() - prep_start) / 1e6
                inference_sync_ms = float(device.execute_group(filters))
                all_invocation_ms.append(inference_sync_ms)
                readback_start = time.perf_counter_ns()

                for region, outbuf in handles:
                    output_by_id[region.region_id] = device.read_output(
                        outbuf,
                        region.input_rect.width,
                        region.input_rect.height,
                    )

                readback_ms = (time.perf_counter_ns() - readback_start) / 1e6

            decision_ms = (time.perf_counter_ns() - decision_start) / 1e6

            # Evaluation happens after the baseline decision. The policy only received
            # RegionObservation values; reference pixels and gains are evaluator data.
            pre_errors = {r.region_id: region_mse(cache.image, references[frame], r.core_rect) for r in regions}

            if policy == "FullRUN" or cut_fullrun:
                cache.image = np.array(output_by_id[-1], copy=True)
                cache.last_refresh = {region_id: frame for region_id in cache.last_refresh}
            else:
                for region_id in candidate_ids:
                    region = next(r for r in regions if r.region_id == region_id)
                    cache.update(region, output_by_id[region_id], frame)

            e2e_ms = (time.perf_counter_ns() - frame_start) / 1e6
            metrics = image_metrics(cache.image, references[frame])
            ages_now = {r.region_id: cache.age(r.region_id, frame) for r in regions}
            quality_rows.append({
                "policy": policy, "frame": frame, "budget_regions": budget,
                "quality_mae": metrics["mae"], "quality_mse": metrics["mse"],
                "quality_rmse": metrics["rmse"], "proxy_mae": metrics["mae"],
                "proxy_mse": metrics["mse"], "proxy_rmse": metrics["rmse"],
                "max_abs": metrics["max_abs"],
                "mean_region_age": float(np.mean(list(ages_now.values()))),
                "max_region_age": max(ages_now.values()),
                "frame_input_change_mean": frame_input_change,
                "camera_cut_detected": cut_detected,
                "cache_invalidated_by_fullrun": cut_fullrun,
                "detector_threshold": cut_threshold,
                "reference_kind": reference_kind
            })

            for region, obs in zip(regions, observations):
                age_error_rows.append({
                    "policy": policy, "frame": frame, "region_id": region.region_id,
                    "age_before": obs.age, "motion_magnitude_mean": obs.motion,
                    "cache_mse_before": pre_errors[region.region_id],
                    "cache_mse_after": region_mse(cache.image, references[frame], region.core_rect),
                    "selected": region.region_id in candidate_ids,
                    "oracle_gain": gains.get(region.region_id),
                    "oracle_gain_proxy": gains.get(region.region_id),
                    "reference_kind": reference_kind
                })

            selected_observations = [o for o in observations if o.region_id in candidate_ids]
            action_rows.append({
                "policy": policy, "frame": frame, "budget_regions": budget,
                "selected_region_ids": ";".join(map(str, candidate_ids)),
                "candidate_ages_before": ";".join(f"{o.region_id}:{o.age}" for o in observations),
                "candidate_motion_magnitude": ";".join(f"{o.region_id}:{o.motion:.9g}" for o in observations),
                "selected_motion_mean": float(np.mean([o.motion for o in selected_observations])) if selected_observations else 0.0,
                "oracle_gains_proxy": ";".join(f"{k}:{v:.12g}" for k, v in sorted(gains.items())) if gains else "",
                "prepare_ms": prepare_ms, "execute_sync_ms": inference_sync_ms,
                "readback_ms": readback_ms, "selection_and_inference_wall_ms": decision_ms,
                "end_to_end_policy_step_ms": e2e_ms,
                "frame_input_change_mean": frame_input_change,
                "camera_cut_detected": cut_detected,
                "cache_invalidated_by_fullrun": cut_fullrun,
                "detector_threshold": cut_threshold,
                "action_mode": "FULLRUN_CAMERA_CUT_INVALIDATION" if cut_fullrun else policy,
                "reference_kind": reference_kind
            })

            if job.get("save_samples", True):
                write_pfm_atomic(out_dir / f"cache_frame{frame:04d}.pfm", cache.image)
    finally:
        if device is not None:
            device.close()

    after = nvidia_snapshot()
    environment = classify_environment(before, after, os.getpid())
    actions_path, quality_path, ages_path = (
        out_dir / "actions.csv", out_dir / "quality_metrics.csv",
        out_dir / "error_vs_cache_age.csv"
    )

    write_csv(actions_path, action_rows)

    write_csv(quality_path, quality_rows)

    write_csv(ages_path, age_error_rows)
    sample_paths = sorted(out_dir.glob("cache_frame*.pfm")) if job.get("save_samples", True) else []
    summary = {
        "schema": "research_sequential_policy_v1", "status": "COMPLETE",
        "dataset_id": job.get("dataset_id"), "scene_id": job.get("scene_id"),
        "sequence_id": job.get("sequence_id"),
        "policy": policy, "budget_regions": budget, "replicate": int(job["replicate"]),
        "execution_variant": ("causal_input_change_camera_cut_invalidation" if cut_invalidation else "baseline"),
        "seed": int(job["seed"]), "pid": os.getpid(), "host": os.environ.get("COMPUTERNAME", "unknown"),
        "captured_utc": datetime.now(timezone.utc).isoformat(), "frames": frames,
        "evaluated_frames": [r["frame"] for r in quality_rows], "initial_cache_frame": frames[0],
        "initial_cache_kind": ("fresh Full OIDN output from the first noisy frame" if independent_reference else "same-frame Full OIDN proxy output"),
        "initial_cache_initialization_ms": initial_cache_ms,
        "initial_cache_sha256": initial_cache_sha256,
        "reference_kind": reference_kind, "independent_reference_available": independent_reference,
        "camera_cut_detector": ({
            "signal": "global mean absolute delta of consecutive linear-RGB 1-spp noisy color frames",
            "history_frames": cut_window, "threshold_multiplier": cut_multiplier,
            "threshold_floor": cut_floor,
            "uses_reference_or_future_information": False,
            "detected_frames": detected_cut_frames
        } if cut_invalidation else None),
        "warmup_groups": warmup_count,
        "execute_sync_total_ms": float(sum(all_invocation_ms)),
        "per_frame_quality": quality_rows, "per_frame_actions": action_rows,
        "mean_quality_rmse": float(np.mean([r["quality_rmse"] for r in quality_rows])) if quality_rows else None,
        "max_quality_rmse": float(max(r["quality_rmse"] for r in quality_rows)) if quality_rows else None,
        "mean_proxy_rmse": float(np.mean([r["proxy_rmse"] for r in quality_rows])) if quality_rows else None,
        "max_proxy_rmse": float(max(r["proxy_rmse"] for r in quality_rows)) if quality_rows else None,
        "mean_end_to_end_step_ms": float(np.mean([r["end_to_end_policy_step_ms"] for r in action_rows])) if action_rows else None,
        "mean_region_age": float(np.mean([r["mean_region_age"] for r in quality_rows])) if quality_rows else None,
        "input_sha256": source_hashes,
        "environment_before": before, "environment_after": after, "environment": environment,
        "action_log": str(actions_path.resolve()), "quality_log": str(quality_path.resolve()),
        "error_age_log": str(ages_path.resolve()),
        "sample_outputs": [str(path.resolve()) for path in sample_paths],
        "artifact_sha256": {str(p.resolve()): sha256_file(p) for p in [actions_path, quality_path, ages_path]},
    }
    summary_path = out_dir / "summary.json"

    atomic_write_json(summary_path, summary)

    print(
        json.dumps(
            {"summary": str(summary_path.resolve()), "pid": os.getpid(), "policy": policy, "environment": environment["classification"]},
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
