import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..analysis.metrics import image_metrics
from ..core.io import atomic_write_json, sha256_file
from ..data.geometry import Rect, Region
from ..denoising.cache import RegionalCache
from ..denoising.native_runtime import nvidia_snapshot, read_exr, read_pfm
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


def output_core(output: np.ndarray, region: Region) -> np.ndarray:
    core, inp = region.core_rect, region.input_rect
    x, y = core.x - inp.x, core.y - inp.y
    return output[y:y + core.height, x:x + core.width]


def core_errors(
    reuse_image: np.ndarray,
    crop_output: np.ndarray,
    reference: np.ndarray,
    region: Region,
) -> tuple[float, float, float]:
    """Return aligned core MSEs and RUN gain; crop output uses crop-local coordinates."""
    core = region.core_rect
    sl = np.s_[core.y:core.y + core.height, core.x:core.x + core.width]
    ref_core = reference[sl].astype(np.float64)
    reuse_core = reuse_image[sl].astype(np.float64)
    run_core = output_core(crop_output, region).astype(np.float64)
    reuse_mse = float(np.mean((reuse_core - ref_core) ** 2))
    run_mse = float(np.mean((run_core - ref_core) ** 2))
    return reuse_mse, run_mse, reuse_mse - run_mse


def mse_after_updates(
    base_mse: float,
    gains: dict[int, float],
    selected: list[int],
    regions: list[Region],
    denominator_pixels: int,
) -> float:
    """Exact additive MSE update for disjoint output cores, weighted by core area."""

    if denominator_pixels <= 0:
        raise ValueError("MSE denominator must be positive")

    area_by_id = {region.region_id: region.core_pixels for region in regions}

    if any(region_id not in area_by_id or region_id not in gains for region_id in selected):
        raise ValueError("Selected region is missing its measured gain")

    updated = float(base_mse) - sum(
        float(gains[region_id]) * area_by_id[region_id] for region_id in selected
    ) / denominator_pixels
    return max(0.0, updated)


def cache_digest(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def scheduled_region_ids(schedule: dict, step: int, region_ids: list[int]) -> list[int]:
    mode = str(schedule.get("mode", "hold"))
    if mode == "hold":
        return []

    count = int(schedule.get("refresh_count", 1))
    if count < 1 or count > len(region_ids):
        raise ValueError(f"Invalid refresh_count for common-state schedule {schedule.get('id')}")

    if mode == "round_robin":
        start = (step * count) % len(region_ids)
    elif mode == "block":
        block_frames = int(schedule.get("block_frames", 1))

        if block_frames < 1:
            raise ValueError("block_frames must be positive")

        start = ((step // block_frames) * count) % len(region_ids)
    else:
        raise ValueError(f"Unsupported common-state schedule: {mode}")

    return [region_ids[(start + offset) % len(region_ids)] for offset in range(count)]


def change_phase(frame: int, transition_frame: int) -> str:
    if frame < transition_frame:
        return "before_change"

    if frame == transition_frame:
        return "during_change"

    return "after_change"


def _crop_arrays(arrays: dict[str, np.ndarray], rect: Rect) -> dict[str, np.ndarray]:
    return {
        key: value[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        for key, value in arrays.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate one-step policies on common, deliberately aged cache states",
    )
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))

    if not job.get("independent_reference_available"):
        raise ValueError("Shared-state oracle requires an independent reference")

    validate_oidn_implementation(job["oidn_implementation"])
    width, height = map(int, job["resolution"])
    frames = [int(frame) for frame in job["frames"]]

    if len(frames) < 3 or frames != sorted(set(frames)):
        raise ValueError("Oracle sweep needs at least three unique, increasing frames")

    regions = [Region(int(row["region_id"]), Rect(*map(int, row["input_rect"])), Rect(*map(int, row["core_rect"]))) for row in job["regions"]]
    region_ids = [region.region_id for region in regions]
    candidate_pixels = sum(region.core_pixels for region in regions)
    frame_pixels = width * height
    candidate_fraction = candidate_pixels / frame_pixels
    budgets = [int(value) for value in job["budgets"]]

    if any(budget < 1 or budget > len(regions) for budget in budgets):
        raise ValueError("Every oracle budget must fit the candidate region set")

    schedules = job["state_schedules"]

    if not schedules or len({str(item["id"]) for item in schedules}) != len(schedules):
        raise ValueError("Common-state schedules must have unique IDs")

    input_dir = Path(job["input_dir"])

    def path_for(kind: str, frame: int) -> Path:
        return input_dir / str(job["input_patterns"][kind]).format(frame=frame)

    motion_pattern = str(job["motion_vector_pattern"])
    source_hashes: dict[str, str] = {}
    schedule_caches: dict[str, RegionalCache] = {}
    schedule_steps = {str(item["id"]): 0 for item in schedules}
    device = DefaultDeviceOIDN(Path(job["binary_dir"]))
    predictor = RidgeFeaturePredictor.from_dict(job["feature_predictor_model"]) if job.get("feature_predictor_model") else None
    policy_rows: list[dict] = []
    region_rows: list[dict] = []
    environment_before = nvidia_snapshot()
    total_execute_sync_ms = 0.0

    try:
        first = frames[0]
        first_arrays = {name: read_pfm(path_for(name, first)) for name in ("color", "albedo", "normal")}

        _ = read_pfm(path_for("reference", first))
        for name in ("color", "albedo", "normal", "reference"):
            path = path_for(name, first)
            source_hashes[str(path.resolve())] = sha256_file(path)

        first_motion_path = Path(motion_pattern.format(frame=first))
        source_hashes[str(first_motion_path.resolve())] = sha256_file(first_motion_path)
        init_filter, init_buffer, _, _ = device.make_filter(first_arrays["color"], first_arrays["albedo"], first_arrays["normal"])
        init_ms = float(device.execute_group([init_filter]))
        total_execute_sync_ms += init_ms
        initial_image = device.read_output(init_buffer, width, height)

        for schedule in schedules:
            schedule_caches[str(schedule["id"])] = RegionalCache.initialized(initial_image, region_ids, first)

        # Warm the crop path once. Warm-up outputs are never used in metrics.
        warm_crop = _crop_arrays(first_arrays, regions[0].input_rect)
        warm_filter, _, _, _ = device.make_filter(warm_crop["color"], warm_crop["albedo"], warm_crop["normal"])
        total_execute_sync_ms += float(device.execute_group([warm_filter]))

        previous_color = first_arrays["color"]

        for frame in frames[1:]:
            arrays = {name: read_pfm(path_for(name, frame)) for name in ("color", "albedo", "normal")}
            reference = read_pfm(path_for("reference", frame))
            motion_path = Path(motion_pattern.format(frame=frame))
            motion_array = read_exr(motion_path)

            if motion_array.shape[:2] != (height, width):
                raise ValueError(f"Motion-vector dimensions mismatch at frame {frame}: {motion_array.shape}")

            channels = [int(value) for value in job.get("motion_vector_channels", [0, 1])]

            if len(channels) != 2 or max(channels) >= motion_array.shape[2]:
                raise ValueError(f"Invalid motion-vector channels: {channels}")

            motion_magnitude = np.linalg.norm(motion_array[..., channels], axis=-1).astype(np.float32)
            frame_change = float(np.mean(np.abs(arrays["color"].astype(np.float64) - previous_color.astype(np.float64))))
            observations_by_schedule: dict[str, list[RegionObservation]] = {}
            frame_paths = [path_for(name, frame) for name in ("color", "albedo", "normal", "reference")]
            frame_paths.append(Path(motion_pattern.format(frame=frame)))
            source_hashes.update({str(path.resolve()): sha256_file(path) for path in frame_paths})

            filters, handles = [], []

            for region in regions:
                crop = _crop_arrays(arrays, region.input_rect)
                filt, out_buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                filters.append(filt)
                handles.append((region, out_buffer))

            execute_ms = float(device.execute_group(filters))
            total_execute_sync_ms += execute_ms
            crop_outputs: dict[int, np.ndarray] = {}

            for region, out_buffer in handles:
                crop_outputs[region.region_id] = device.read_output(
                    out_buffer,
                    region.input_rect.width,
                    region.input_rect.height,
                )

            for schedule in schedules:
                schedule_id = str(schedule["id"])
                cache = schedule_caches[schedule_id]
                observations = []

                for region in regions:
                    core = region.core_rect
                    sl = np.s_[core.y:core.y + core.height, core.x:core.x + core.width]
                    region_motion = float(np.mean(motion_magnitude[sl], dtype=np.float64))
                    region_change = float(
                        np.mean(
                            np.abs(
                                arrays["color"][sl].astype(np.float64)
                                - previous_color[sl].astype(np.float64)
                            )
                        )
                    )
                    observations.append(
                        RegionObservation(
                            region.region_id,
                            cache.age(region.region_id, frame),
                            region_motion,
                            region_change,
                        )
                    )

                observations_by_schedule[schedule_id] = observations

            # Every policy is evaluated against a byte-identical snapshot for the
            # same schedule/frame. Only the evaluator below sees reference gains.
            for schedule in schedules:
                schedule_id = str(schedule["id"])
                cache = schedule_caches[schedule_id]
                cache_image = cache.image
                state_hash = cache_digest(cache_image)
                observations = observations_by_schedule[schedule_id]
                observation_by_id = {item.region_id: item for item in observations}
                ages = [item.age for item in observations]
                state_mean_age = float(np.mean(ages))
                state_p95_age = float(np.percentile(ages, 95))
                state_max_age = int(max(ages))
                gains: dict[int, float] = {}
                reuse_mse_by_region: dict[int, float] = {}

                for region in regions:
                    reuse_mse, run_mse, gain = core_errors(
                        cache_image,
                        crop_outputs[region.region_id],
                        reference,
                        region,
                    )
                    gains[region.region_id] = gain
                    reuse_mse_by_region[region.region_id] = reuse_mse
                    region_rows.append({
                        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                        "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                        "state_sha256": state_hash, "frame": frame,
                        "change_phase": change_phase(frame, int(job["transition_frame"])),
                        "frame_input_change_mean": frame_change,
                        "region_id": region.region_id,
                        "cache_age": cache.age(region.region_id, frame),
                        "motion_magnitude_mean": observation_by_id[region.region_id].motion,
                        "input_change_mean": observation_by_id[region.region_id].input_change,
                        "reuse_mse": reuse_mse,
                        "run_mse": run_mse,
                        "gain_mse": gains[region.region_id],
                        "quality_target": "independent_pathtracer_monte_carlo_mean",
                    })

                reuse_metrics = image_metrics(cache_image, reference)
                candidate_reuse_mse = sum(
                    reuse_mse_by_region[r.region_id] * r.core_pixels for r in regions
                ) / candidate_pixels

                for budget in budgets:
                    # Candidate calls have equal execution cost, while clipped
                    # image-edge cores can contain fewer pixels. The global
                    # image-MSE oracle must therefore rank additive pixel
                    # benefit (per-core mean gain × actual core area). The
                    # persisted FeaturePredictor training target remains the
                    # original per-core mean-MSE gain.
                    area_by_id = {region.region_id: region.core_pixels for region in regions}
                    oracle_selected = fixed_cardinality_oracle(gains, budget, area_by_id)
                    oracle_mse = mse_after_updates(reuse_metrics["mse"], gains, oracle_selected, regions, frame_pixels)
                    oracle_rmse = float(np.sqrt(oracle_mse))
                    oracle_candidate_mse = mse_after_updates(
                        candidate_reuse_mse,
                        gains,
                        oracle_selected,
                        regions,
                        candidate_pixels,
                    )
                    oracle_candidate_rmse = float(np.sqrt(oracle_candidate_mse))
                    selected_by_policy = {
                        "Age": select_regions("Age", observations, budget, np.random.default_rng(0)),
                        "Motion": select_regions("Motion", observations, budget, np.random.default_rng(0)),
                        "AgeMotion": select_regions("AgeMotion", observations, budget, np.random.default_rng(0)),
                        "ClairvoyantOracle": oracle_selected,
                    }

                    if predictor is not None:
                        selected_by_policy["FeaturePredictor"] = select_regions(
                            "FeaturePredictor",
                            observations,
                            budget,
                            np.random.default_rng(0),
                            predictor,
                        )

                    random_replicates = int(job.get("random_replicates", 5))
                    policy_names = [("Random", None), *selected_by_policy.items()]

                    for policy, fixed_selection in policy_names:
                        replicate_count = random_replicates if policy == "Random" else 1

                        for replicate in range(1, replicate_count + 1):
                            if policy == "Random":
                                rng_seed = (int(job["random_seed"]) + frame * 1009 + budget * 9176 + schedule_steps[schedule_id] * 65537 + replicate)
                                selected = select_regions(policy, observations, budget, np.random.default_rng(rng_seed))
                            else:
                                selected = list(fixed_selection)

                            quality_mse = mse_after_updates(reuse_metrics["mse"], gains, selected, regions, frame_pixels)
                            candidate_quality_mse = mse_after_updates(
                                candidate_reuse_mse,
                                gains,
                                selected,
                                regions,
                                candidate_pixels,
                            )
                            quality_rmse = float(np.sqrt(quality_mse))
                            candidate_quality_rmse = float(np.sqrt(candidate_quality_mse))
                            row = {
                                "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                                "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                                "state_sha256": state_hash, "frame": frame,
                                "change_phase": change_phase(frame, int(job["transition_frame"])),
                                "frame_input_change_mean": frame_change,
                                "frame_motion_magnitude_mean": float(np.mean(motion_magnitude, dtype=np.float64)),
                                "budget_regions": budget, "policy": policy, "replicate": replicate,
                                "selected_region_ids": ";".join(map(str, selected)),
                                "reuse_rmse": reuse_metrics["rmse"], "oracle_rmse": oracle_rmse,
                                "quality_rmse": quality_rmse,
                                "gap_rmse_vs_oracle": quality_rmse - oracle_rmse,
                                "quality_mse": quality_mse,
                                "gap_mse_vs_oracle": quality_mse - oracle_mse,
                                "candidate_core_coverage_fraction": candidate_fraction,
                                "candidate_reuse_rmse": float(np.sqrt(candidate_reuse_mse)),
                                "candidate_oracle_rmse": oracle_candidate_rmse,
                                "candidate_quality_rmse": candidate_quality_rmse,
                                "candidate_gap_rmse_vs_oracle": candidate_quality_rmse - oracle_candidate_rmse,
                                "cache_mean_age": state_mean_age, "cache_p95_age": state_p95_age,
                                "cache_max_age": state_max_age,
                                "state_shared_across_methods": True,
                                "reference_kind": "independent_pathtracer_monte_carlo_mean",
                            }
                            policy_rows.append(row)

                refresh_ids = scheduled_region_ids(schedule, schedule_steps[schedule_id], region_ids)
                for region_id in refresh_ids:
                    region = next(item for item in regions if item.region_id == region_id)
                    cache.update(region, crop_outputs[region_id], frame)

                schedule_steps[schedule_id] += 1

            previous_color = arrays["color"]
    finally:
        device.close()

    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "oracle_state_metrics.csv"
    regions_path = out_dir / "oracle_state_regions.csv"

    write_csv(metrics_path, policy_rows)

    write_csv(regions_path, region_rows)
    env_after = nvidia_snapshot()
    summary = {
        "schema": "research_shared_state_oracle_v1", "status": "COMPLETE",
        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "frames": frames,
        "transition_frame": int(job["transition_frame"]),
        "state_schedules": schedules, "budgets": budgets,
        "candidate_core_coverage_fraction": candidate_fraction,
        "policies": ["Random", "Age", "Motion", "AgeMotion", "ClairvoyantOracle"] + (["FeaturePredictor"] if predictor is not None else []),
        "feature_predictor_model_sha256": job.get("feature_predictor_model_sha256"),
        "common_state_count": len(schedules) * (len(frames) - 1),
        "frame_phase_counts": {
            phase: sum(
                change_phase(frame, int(job["transition_frame"])) == phase
                for frame in frames[1:]
            )
            for phase in ("before_change", "during_change", "after_change")
        },
        "random_replicates": int(job.get("random_replicates", 5)),
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "initial_fullrun_execute_sync_ms": init_ms,
        "all_candidate_execute_sync_total_ms": total_execute_sync_ms,
        "environment_before": environment_before, "environment_after": env_after,
        "oracle_config_sha256": job["oracle_config_sha256"],
        "worker_sha256": sha256_file(Path(__file__).resolve()),
        "input_sha256": source_hashes,
        "metrics_csv": str(metrics_path.resolve()), "regions_csv": str(regions_path.resolve()),
        "saved_outputs": [str(metrics_path.resolve()), str(regions_path.resolve())],
        "artifact_sha256": {
            str(metrics_path.resolve()): sha256_file(metrics_path),
            str(regions_path.resolve()): sha256_file(regions_path),
        },
        "captured_utc": datetime.now(timezone.utc).isoformat(),
    }
    summary_path = out_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    print(json.dumps({
        "summary": str(summary_path.resolve()), "common_states": summary["common_state_count"],
        "rows": len(policy_rows), "environment": "GPU timings not used for policy comparison"
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
