import json
from pathlib import Path
from typing import cast

import numpy as np

from ..core.io import sha256_file
from ..data.geometry import Rect, patch_region
from ..denoising.native_runtime import nvidia_snapshot, read_exr, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions
from .candidate_coverage_helpers import (
    _at_most_oracle,
    _core_pair,
    _crop_arrays,
    _event_phase,
    _mse,
    _mse_after_updates,
    _rect_key,
    _regions,
    _save_heatmap_data,
    _save_visual_sample,
    _stable_seed,
    _weighted_oracle,
)
from .candidate_coverage_output import _write_outputs
from .shared_state_oracle import cache_digest, scheduled_region_ids


def _run(job: dict) -> dict:
    if job.get("independent_reference_available") is not True:
        raise ValueError("Candidate-coverage sweep requires an independent PathTracer reference")

    width, height = map(int, job["resolution"])
    frames = list(map(int, job["frames"]))

    if frames != sorted(set(frames)) or len(frames) < 3:
        raise ValueError("Coverage sweep frames must be unique, increasing, and contain at least three frames")

    baseline_regions = _regions(job["baseline_regions"])
    candidate_sets = {str(name): _regions(rows) for name, rows in job["candidate_sets"].items()}
    required_sets = {"original", "target_50", "full_grid"}

    if set(candidate_sets) != required_sets:
        raise ValueError(f"Expected candidate sets {sorted(required_sets)}, got {sorted(candidate_sets)}")

    if not job.get("predictor_model"):
        raise ValueError("A scene-held-out FeaturePredictor checkpoint is required for the coverage comparison")

    if [region.region_id for region in candidate_sets["original"]] != [region.region_id for region in baseline_regions]:
        raise ValueError("Original candidate set must preserve the registered common-state cache region IDs")

    if any((int(budget) > min((len(regions) for regions in candidate_sets.values())) for budget in job['budgets'])):
        raise ValueError("A refresh budget exceeds a candidate set")

    schedules = job["state_schedules"]
    expected_hashes = job["expected_state_sha256"]
    validate_oidn_implementation(job["oidn_implementation"])
    device = DefaultDeviceOIDN(Path(job["binary_dir"]))
    env_before = nvidia_snapshot()

    visual_sample = None
    execute_sync_total_ms = 0.0
    source_hashes: dict[str, str] = {}
    cache_images: dict[str, np.ndarray] = {}
    last_refresh_maps: dict[str, np.ndarray] = {}

    state_rows: list[dict] = []
    region_rows: list[dict] = []
    heatmap_rows: list[dict] = []
    break_even_rows: list[dict] = []
    cache_state_rows: list[dict] = []
    candidate_state_rows: list[dict] = []
    schedule_steps = {str(row["id"]): 0 for row in schedules}

    def paths_for(frame: int) -> dict[str, Path]:
        source = Path(job["input_dir"])
        result = {
            name: source / str(pattern).format(frame=frame)
            for name, pattern in job["input_patterns"].items()
        }

        result["motion"] = Path(str(job["motion_vector_pattern"]).format(frame=frame))
        return result

    def load_arrays(frame: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        paths = paths_for(frame)
        loaded = {name: read_pfm(paths[name]) for name in ("color", "albedo", "normal")}
        reference = read_pfm(paths["reference"])
        motion = read_exr(paths["motion"])

        if any(array.shape != (height, width, 3) for array in (*loaded.values(), reference)):
            raise ValueError(f"Image/AOV/reference alignment mismatch at frame {frame}")

        if motion.shape[:2] != (height, width):
            raise ValueError(f"Motion-vector dimensions mismatch at frame {frame}: {motion.shape}")

        channels = list(map(int, job.get("motion_vector_channels", [0, 1])))

        if len(channels) != 2 or max(channels) >= motion.shape[2]:
            raise ValueError(f"Invalid motion-vector channels at frame {frame}: {channels}")

        source_hashes.update({str(path.resolve()): sha256_file(path) for path in paths.values()})
        return loaded, reference, motion

    def denoise_one(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        filt, buffer, _, _ = device.make_filter(arrays["color"], arrays["albedo"], arrays["normal"])
        elapsed = float(device.execute_group([filt]))
        return device.read_output(buffer, width, height), elapsed

    try:
        first = frames[0]
        first_arrays, first_reference, _ = load_arrays(first)
        initial_image, init_ms = denoise_one(first_arrays)
        execute_sync_total_ms += init_ms

        for schedule in schedules:
            schedule_id = str(schedule["id"])
            cache_images[schedule_id] = np.array(initial_image, copy=True)
            last_refresh_maps[schedule_id] = np.full((height, width), first, dtype=np.int32)

        # Match the original worker's warm-up crop and baseline crop batch exactly.
        warm_region = baseline_regions[0]
        warm_crop = _crop_arrays(first_arrays, warm_region.input_rect)
        warm_filter, warm_buffer, _, _ = device.make_filter(warm_crop["color"], warm_crop["albedo"], warm_crop["normal"])
        execute_sync_total_ms += float(device.execute_group([warm_filter]))
        _ = device.read_output(
            warm_buffer,
            warm_region.input_rect.width,
            warm_region.input_rect.height,
        )
        del warm_filter, warm_buffer
        previous_color = first_arrays["color"]
        frame_pixels = width * height
        budgets = list(map(int, job["budgets"]))
        random_replicates = int(job.get("random_replicates", 5))
        batch_size = max(1, int(job.get("candidate_batch_size", 8)))
        transition_frame = int(job["transition_frame"])
        heatmap_frame = int(job.get("heatmap_frame", transition_frame))

        for frame in frames[1:]:
            arrays, reference, motion = load_arrays(frame)
            motion_channels = list(map(int, job.get("motion_vector_channels", [0, 1])))
            motion_magnitude = np.linalg.norm(
                motion[..., motion_channels],
                axis=-1,
            ).astype(np.float32)
            frame_change = float(
                np.mean(np.abs(arrays["color"].astype(np.float64) - previous_color.astype(np.float64)))
            )
            frame_phase = _event_phase(str(job["sequence_id"]), frame, transition_frame, frame_change)

            # Execute the original region batch as one call in its original order,
            # so its cache snapshots can be compared byte-for-byte to old records.
            baseline_filters, baseline_handles = [], []
            baseline_keys = []

            for region in baseline_regions:
                crop = _crop_arrays(arrays, region.input_rect)
                filt, out_buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                baseline_filters.append(filt)
                baseline_handles.append((region, out_buffer))
                baseline_keys.append(_rect_key(region.input_rect))

            execute_sync_total_ms += float(device.execute_group(baseline_filters))
            output_by_crop = {}

            for region, out_buffer in baseline_handles:
                output_by_crop[_rect_key(region.input_rect)] = device.read_output(
                    out_buffer,
                    region.input_rect.width,
                    region.input_rect.height,
                )

            del baseline_filters, baseline_handles

            extra_rects = sorted(
                {
                    _rect_key(region.input_rect)
                    for regions in candidate_sets.values()
                    for region in regions
                    if _rect_key(region.input_rect) not in output_by_crop
                },
                key=lambda values: (values[1], values[0], values[2], values[3]),
            )

            for offset in range(0, len(extra_rects), batch_size):
                rect_keys = extra_rects[offset:offset + batch_size]
                filters, handles = [], []

                for x, y, crop_width, crop_height in rect_keys:
                    rect = Rect(x, y, crop_width, crop_height)
                    crop = _crop_arrays(arrays, rect)

                    if crop["color"].shape[:2] != (crop_height, crop_width):
                        raise ValueError(f"Input crop coordinates do not match requested rectangle: {rect}")

                    filt, out_buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                    filters.append(filt)
                    handles.append((rect_keys[len(handles)], out_buffer))

                execute_sync_total_ms += float(device.execute_group(filters))

                for key, out_buffer in handles:
                    rect = Rect(*key)
                    output_by_crop[key] = device.read_output(out_buffer, rect.width, rect.height)

                del filters, handles

            # Full-frame quality comes from a fresh OIDN result on this exact frame.
            full_output, fullrun_ms = denoise_one(arrays)
            execute_sync_total_ms += fullrun_ms
            fullrun_mse = _mse(full_output, reference)
            fullrun_rmse = float(np.sqrt(fullrun_mse))

            for schedule in schedules:
                schedule_id = str(schedule["id"])
                cache_image = cache_images[schedule_id]
                state_hash = cache_digest(cache_image)
                expected = expected_hashes.get(schedule_id, {}).get(str(frame))
                if not expected:
                    raise ValueError(f"Missing baseline cache hash for {schedule_id}, frame {frame}")

                if state_hash != expected:
                    raise ValueError(
                        f"Reconstructed cache mismatch at {job['dataset_id']} / {schedule_id} / frame {frame}: "
                        f"expected {expected}, reconstructed {state_hash}"
                    )

                snapshot_row = {
                    "dataset_id": job["dataset_id"],
                    "scene_id": job["scene_id"],
                    "sequence_id": job["sequence_id"],
                    "state_schedule": schedule_id,
                    "frame": frame,
                    "cache_sha256": state_hash,
                    "expected_baseline_cache_sha256": expected,
                    "cache_match": True,
                    "event_phase": frame_phase,
                    "spatial_coordinates": "x=column pixels from left; y=row pixels from top; origin at upper-left",
                }
                cache_state_rows.append(snapshot_row)

                difference = cache_image.astype(np.float64) - reference.astype(np.float64)
                reuse_error_map = np.mean(difference * difference, axis=2, dtype=np.float64)
                reuse_mse = float(np.mean(reuse_error_map, dtype=np.float64))
                reuse_rmse = float(np.sqrt(reuse_mse))
                age_map = frame - last_refresh_maps[schedule_id]

                coverage_data = {}
                for coverage_name, regions in candidate_sets.items():
                    mask = np.zeros((height, width), dtype=bool)
                    area_by_id: dict[int, int] = {}
                    gain_by_id: dict[int, float] = {}
                    run_mse_by_id: dict[int, float] = {}
                    reuse_mse_by_id: dict[int, float] = {}
                    observations = []
                    feature_row_by_id = {}

                    for region in regions:
                        core = region.core_rect
                        ys = slice(core.y, core.y + core.height)
                        xs = slice(core.x, core.x + core.width)

                        if mask[ys, xs].any():
                            raise ValueError(f"Overlapping candidate cores in {coverage_name}: {region.region_id}")

                        mask[ys, xs] = True
                        output = output_by_crop[_rect_key(region.input_rect)]
                        run_core, ref_core = _core_pair(output, reference, region)
                        reuse_core = cache_image[ys, xs].astype(np.float64)
                        reuse_region_mse = float(
                            np.mean((reuse_core - ref_core) ** 2, dtype=np.float64)
                        )
                        run_region_mse = float(
                            np.mean((run_core - ref_core) ** 2, dtype=np.float64)
                        )
                        gain = reuse_region_mse - run_region_mse
                        area_by_id[region.region_id] = region.core_pixels
                        gain_by_id[region.region_id] = gain
                        reuse_mse_by_id[region.region_id] = reuse_region_mse
                        run_mse_by_id[region.region_id] = run_region_mse
                        age = float(np.mean(age_map[ys, xs], dtype=np.float64))
                        region_motion = float(np.mean(motion_magnitude[ys, xs], dtype=np.float64))
                        input_change = float(
                            np.mean(
                                np.abs(
                                    arrays["color"][ys, xs].astype(np.float64)
                                    - previous_color[ys, xs].astype(np.float64)
                                ),
                                dtype=np.float64,
                            )
                        )
                        observations.append(
                            RegionObservation(
                                region.region_id,
                                age,
                                region_motion,
                                input_change,
                            )
                        )
                        feature_row_by_id[region.region_id] = {
                            "region_id": region.region_id, "core_x": core.x, "core_y": core.y,
                            "core_width": core.width, "core_height": core.height,
                            "input_x": region.input_rect.x, "input_y": region.input_rect.y,
                            "input_width": region.input_rect.width, "input_height": region.input_rect.height,
                            "halo_left": core.x - region.input_rect.x, "halo_top": core.y - region.input_rect.y,
                            "halo_right": region.input_rect.x + region.input_rect.width - (core.x + core.width),
                            "halo_bottom": region.input_rect.y + region.input_rect.height - (core.y + core.height),
                            "cache_age_mean_frames": age, "motion_magnitude_mean": region_motion,
                            "input_change_mean": input_change,
                            "reuse_region_MSE": reuse_region_mse, "run_region_MSE": run_region_mse,
                            "actual_gain_MSE": gain,
                            "gain_contribution_global_MSE": gain * region.core_pixels / frame_pixels,
                            "reuse_error_mass_global_MSE": reuse_region_mse * region.core_pixels / frame_pixels,
                            "run_error_mass_global_MSE": run_region_mse * region.core_pixels / frame_pixels,
                            "quality_target": "independent_pathtracer_monte_carlo_mean",
                        }

                    coverage_fraction = float(mask.sum() / frame_pixels)
                    reuse_error_mass_inside = float(
                        np.sum(reuse_error_map[mask], dtype=np.float64) / frame_pixels
                    )
                    reuse_error_mass_outside = float(
                        np.sum(reuse_error_map[~mask], dtype=np.float64) / frame_pixels
                    )
                    perfect_fix_mse = reuse_error_mass_outside
                    perfect_fix_gain_mse = reuse_mse - perfect_fix_mse
                    all_gain_mse = sum(
                        gain_by_id[rid] * area_by_id[rid] for rid in gain_by_id
                    ) / frame_pixels
                    all_positive_gain_mse = sum(
                        max(0.0, gain_by_id[rid]) * area_by_id[rid]
                        for rid in gain_by_id
                    ) / frame_pixels
                    all_actual_mse = _mse_after_updates(
                        reuse_mse,
                        gain_by_id,
                        area_by_id,
                        list(gain_by_id),
                        frame_pixels,
                    )
                    all_atmost_mse = max(0.0, reuse_mse - all_positive_gain_mse)
                    all_run_error_inside = sum(
                        run_mse_by_id[rid] * area_by_id[rid] for rid in run_mse_by_id
                    ) / frame_pixels
                    coverage_data[coverage_name] = {
                        "regions": regions,
                        "mask": mask,
                        "gain_by_id": gain_by_id,
                        "area_by_id": area_by_id,
                        "observations": observations,
                        "feature_rows": feature_row_by_id,
                        "coverage_fraction": coverage_fraction,
                        "reuse_error_mass_inside": reuse_error_mass_inside,
                        "reuse_error_mass_outside": reuse_error_mass_outside,
                        "perfect_fix_mse": perfect_fix_mse,
                        "perfect_fix_gain_mse": perfect_fix_gain_mse,
                        "all_gain_mse": all_gain_mse,
                        "all_positive_gain_mse": all_positive_gain_mse,
                        "all_actual_mse": all_actual_mse,
                        "all_atmost_mse": all_atmost_mse,
                        "all_run_error_inside": all_run_error_inside,
                    }

                if frame == heatmap_frame:
                    safe_name = f"{job['dataset_id']}_{job['sequence_id']}_{schedule_id}_frame{frame}_reuse_error.npz"
                    heatmap_path = Path(job["out_dir"]) / "heatmaps" / safe_name
                    _save_heatmap_data(heatmap_path, cast(np.ndarray, reuse_error_map))
                    heatmap_rows.append(
                        {
                            "dataset_id": job["dataset_id"],
                            "scene_id": job["scene_id"],
                            "sequence_id": job["sequence_id"],
                            "state_schedule": schedule_id,
                            "frame": frame,
                            "cache_sha256": state_hash,
                            "reference_sha256": sha256_file(paths_for(frame)["reference"]),
                            "width": width,
                            "height": height,
                            "reuse_error_map_path": str(heatmap_path.resolve()),
                            "reuse_error_map_sha256": sha256_file(heatmap_path),
                            "coordinate_system": "upper-left origin; x rightward and y downward; pixel coordinates",
                        }
                    )

                for coverage_name, item in coverage_data.items():
                    regions = item["regions"]
                    gain_by_id = item["gain_by_id"]
                    area_by_id = item["area_by_id"]
                    observations = item["observations"]
                    geometry_by_id = {region.region_id: region for region in regions}
                    oracle_selection_by_budget = {}
                    predicted_scores: dict[int, float] = {}

                    if job.get("predictor_model"):
                        predictor = RidgeFeaturePredictor.from_dict(job["predictor_model"])
                        feature_names = predictor.feature_names
                        available = {
                            "age": [item.age for item in observations],
                            "motion": [item.motion for item in observations],
                            "input_change": [item.input_change for item in observations],
                        }
                        matrix = np.column_stack([available[name] for name in feature_names])
                        scores = predictor.predict(matrix)
                        predicted_scores = {
                            item.region_id: float(score)
                            for item, score in zip(observations, scores)
                        }

                    for budget in budgets:
                        oracle_selected = _weighted_oracle(gain_by_id, area_by_id, budget)
                        atmost_selected = _at_most_oracle(gain_by_id, area_by_id, budget)
                        oracle_selection_by_budget[budget] = (oracle_selected, atmost_selected)
                        selection_by_policy: dict[str, list[list[int]]] = {"AlwaysReuse": [[]]}
                        selection_by_policy["Age"] = [
                            select_regions("Age", observations, budget, np.random.default_rng(0))
                        ]
                        selection_by_policy["Motion"] = [
                            select_regions("Motion", observations, budget, np.random.default_rng(0))
                        ]
                        selection_by_policy["AgeMotion"] = [
                            select_regions("AgeMotion", observations, budget, np.random.default_rng(0))
                        ]
                        selection_by_policy["FeaturePredictor"] = [
                            select_regions(
                                "FeaturePredictor",
                                observations,
                                budget,
                                np.random.default_rng(0),
                                RidgeFeaturePredictor.from_dict(job["predictor_model"]),
                            )
                        ]
                        selection_by_policy["Random"] = [
                            select_regions(
                                "Random",
                                observations,
                                budget,
                                np.random.default_rng(
                                    _stable_seed(
                                        job["random_seed"],
                                        job["dataset_id"],
                                        schedule_id,
                                        frame,
                                        coverage_name,
                                        budget,
                                        replicate,
                                    )
                                ),
                            )
                            for replicate in range(1, random_replicates + 1)
                        ]
                        selection_by_policy["ClairvoyantOracle"] = [oracle_selected]
                        selection_by_policy["ClairvoyantOracleAtMostK"] = [atmost_selected]
                        oracle_mse = _mse_after_updates(
                            reuse_mse,
                            gain_by_id,
                            area_by_id,
                            oracle_selected,
                            frame_pixels,
                        )
                        oracle_rmse = float(np.sqrt(oracle_mse))
                        oracle_gain_rmse = reuse_rmse - oracle_rmse
                        oracle_gain_mse = reuse_mse - oracle_mse

                        for policy, selections in selection_by_policy.items():
                            for replicate, selected in enumerate(selections, start=1):
                                policy_mse = _mse_after_updates(
                                    reuse_mse,
                                    gain_by_id,
                                    area_by_id,
                                    selected,
                                    frame_pixels,
                                )
                                policy_rmse = float(np.sqrt(policy_mse))
                                selected_pixels = sum(
                                    area_by_id[region_id] for region_id in selected
                                )
                                input_pixels = sum(
                                    geometry_by_id[region_id].input_pixels
                                    for region_id in selected
                                )
                                ideal_fraction = selected_pixels / frame_pixels
                                context_fraction = input_pixels / frame_pixels
                                negative_updates = sum(
                                    gain_by_id[region_id] < 0 for region_id in selected
                                )
                                policy_rows = {
                                    "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                                    "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                                    "state_sha256": state_hash, "frame": frame, "event_phase": frame_phase,
                                    "frame_input_change_mean": frame_change, "coverage_set": coverage_name,
                                    "candidate_region_count": len(regions),
                                    "candidate_core_coverage_fraction": item["coverage_fraction"],
                                    "budget_regions": budget, "policy": policy, "replicate": replicate,
                                    "selected_region_ids": ";".join(map(str, selected)),
                                    "selected_region_count": len(selected),
                                    "selected_core_pixel_fraction": ideal_fraction, "selected_input_pixel_fraction": context_fraction,
                                    "E_REUSE_MSE": reuse_mse, "E_REUSE_RMSE": reuse_rmse,
                                    "E_FULLRUN_MSE": fullrun_mse, "E_FULLRUN_RMSE": fullrun_rmse,
                                    "E_POLICY_MSE": policy_mse, "E_POLICY_RMSE": policy_rmse,
                                    "policy_gain_MSE": reuse_mse - policy_mse,
                                    "policy_gain_RMSE": reuse_rmse - policy_rmse,
                                    "E_ORACLE_FIXED_K_MSE": oracle_mse, "E_ORACLE_FIXED_K_RMSE": oracle_rmse,
                                    "oracle_gain_fixed_k_MSE": oracle_gain_mse, "oracle_gain_fixed_k_RMSE": oracle_gain_rmse,
                                    "policy_oracle_gap_MSE": policy_mse - oracle_mse,
                                    "policy_oracle_gap_RMSE": policy_rmse - oracle_rmse,
                                    "captured_oracle_gain_fraction_MSE": (
                                        (reuse_mse - policy_mse) / oracle_gain_mse
                                        if oracle_gain_mse > float(job["reference_disagreement_rmse"]) ** 2
                                        else None
                                    ),
                                    "captured_oracle_gain_status": (
                                        "STABLE_ABOVE_REFERENCE_SPLIT_MSE"
                                        if oracle_gain_mse > float(job["reference_disagreement_rmse"]) ** 2
                                        else "UNSTABLE_BELOW_REFERENCE_SPLIT_MSE"
                                    ),
                                    "oracle_fixed_k_selected_region_ids": ";".join(map(str, oracle_selected)),
                                    "oracle_at_most_k_selected_region_ids": ";".join(map(str, atmost_selected)),
                                    "E_ORACLE_AT_MOST_K_MSE": (
                                        item["all_atmost_mse"]
                                        if budget == len(regions)
                                        else _mse_after_updates(
                                            reuse_mse,
                                            gain_by_id,
                                            area_by_id,
                                            atmost_selected,
                                            frame_pixels,
                                        )
                                    ),
                                    "oracle_all_candidates_at_most_MSE": item["all_atmost_mse"],
                                    "oracle_all_candidates_at_most_RMSE": float(np.sqrt(item["all_atmost_mse"])),
                                    "ideal_pixel_proportional_cost_fraction": ideal_fraction,
                                    "context_aware_input_area_cost_fraction": context_fraction,
                                    "ideal_cost_time_pass_model": ideal_fraction < 1.0,
                                    "context_cost_time_pass_model": context_fraction < 1.0,
                                    "measured_regional_cost_status": "NOT_MEASURED_IN_COVERAGE_SWEEP",
                                    "time_status": "GEOMETRIC_MODEL_ONLY",
                                    "negative_gain_regions_selected": negative_updates,
                                    "state_shared_across_coverage_and_policies": True,
                                    "state_hash_validated_against_original": True,
                                    "reference_kind": "independent_pathtracer_monte_carlo_mean",
                                }
                                state_rows.append(policy_rows)

                        sample_cfg = job.get("visual_sample") or {}
                        sample_matches = (
                            sample_cfg
                            and str(sample_cfg.get("dataset_id")) == str(job["dataset_id"])
                            and int(sample_cfg.get("frame", -1)) == frame
                            and str(sample_cfg.get("state_schedule")) == schedule_id
                            and str(sample_cfg.get("coverage_set")) == coverage_name
                            and int(sample_cfg.get("budget_regions", -1)) == budget
                        )

                        if sample_matches and visual_sample is None:
                            sample_images = {
                                "reference": reference,
                                "FullRUN": full_output,
                                "AlwaysReuse": cache_image,
                            }
                            sample_policies = (
                                "Random",
                                "Age",
                                "Motion",
                                "AgeMotion",
                                "FeaturePredictor",
                                "ClairvoyantOracleAtMostK",
                            )

                            for sample_policy in sample_policies:
                                selection_rows = selection_by_policy.get(sample_policy, [])

                                if not selection_rows:
                                    continue

                                sample_replicate = int(sample_cfg.get("random_replicate", 1)) - 1
                                selected_for_sample = selection_rows[sample_replicate if sample_policy == "Random" else 0]
                                composed = np.array(cache_image, copy=True)

                                for region_id in selected_for_sample:
                                    region = geometry_by_id[int(region_id)]
                                    output = output_by_crop[_rect_key(region.input_rect)]
                                    core, input_rect = region.core_rect, region.input_rect
                                    local_x, local_y = core.x - input_rect.x, core.y - input_rect.y
                                    ys = slice(core.y, core.y + core.height)
                                    xs = slice(core.x, core.x + core.width)
                                    composed[ys, xs] = output[
                                        local_y : local_y + core.height,
                                        local_x : local_x + core.width,
                                    ]

                                sample_images[sample_policy] = composed

                            sample_path = Path(job["out_dir"]) / "samples" / (
                                f"{job['dataset_id']}_{schedule_id}_frame{frame}_{coverage_name}_k{budget}_visual_comparison.npz"
                            )
                            _save_visual_sample(sample_path, sample_images)
                            visual_sample = {
                                "path": str(sample_path.resolve()),
                                "sha256": sha256_file(sample_path),
                                "dataset_id": job["dataset_id"],
                                "scene_id": job["scene_id"],
                                "sequence_id": job["sequence_id"],
                                "state_schedule": schedule_id,
                                "frame": frame,
                                "state_sha256": state_hash,
                                "coverage_set": coverage_name,
                                "budget_regions": budget,
                                "included_images": list(sample_images),
                                "reference_kind": "independent_pathtracer_monte_carlo_mean",
                                "color_space": "linear_rgb_hdr_float32",
                            }

                        fixed_oracle_set = set(oracle_selected)
                        selected_age = set(selection_by_policy["Age"][0])
                        selected_motion = set(selection_by_policy["Motion"][0])
                        selected_age_motion = set(selection_by_policy["AgeMotion"][0])
                        selected_predictor = set(selection_by_policy["FeaturePredictor"][0])
                        random_selections = selection_by_policy["Random"]

                        for region in regions:
                            region_id = region.region_id
                            region_rows.append(
                                {
                                    "dataset_id": job["dataset_id"],
                                    "scene_id": job["scene_id"],
                                    "sequence_id": job["sequence_id"],
                                    "state_schedule": schedule_id,
                                    "state_sha256": state_hash,
                                    "frame": frame,
                                    "event_phase": frame_phase,
                                    "coverage_set": coverage_name,
                                    "candidate_core_coverage_fraction": item["coverage_fraction"],
                                    "budget_regions": budget,
                                    **item["feature_rows"][region_id],
                                    "FeaturePredictor_predicted_gain_score": predicted_scores.get(region_id),
                                    "selected_by_clairvoyant_oracle": region_id in fixed_oracle_set,
                                    "selected_by_Age": region_id in selected_age,
                                    "selected_by_Motion": region_id in selected_motion,
                                    "selected_by_AgeMotion": region_id in selected_age_motion,
                                    "selected_by_FeaturePredictor": region_id in selected_predictor,
                                    "random_selection_frequency": sum(
                                        region_id in selected for selected in random_selections
                                    )
                                    / len(random_selections),
                                }
                            )

                        candidate_state_rows.append(
                            {
                                "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                                "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                                "state_sha256": state_hash, "frame": frame, "event_phase": frame_phase,
                                "coverage_set": coverage_name, "budget_regions": budget,
                                "candidate_region_count": len(regions),
                                "candidate_core_coverage_fraction": item["coverage_fraction"],
                                "reuse_MSE": reuse_mse, "reuse_RMSE": reuse_rmse,
                                "candidate_reuse_error_mass_inside_MSE": item["reuse_error_mass_inside"],
                                "candidate_reuse_error_mass_outside_MSE": item["reuse_error_mass_outside"],
                                "candidate_error_mass_fraction": item["reuse_error_mass_inside"] / reuse_mse if reuse_mse > 0 else None,
                                "hypothetical_perfect_fix_MSE": item["perfect_fix_mse"],
                                "hypothetical_perfect_fix_RMSE": float(np.sqrt(item["perfect_fix_mse"])),
                                "hypothetical_max_gain_MSE": item["perfect_fix_gain_mse"],
                                "hypothetical_max_gain_RMSE": reuse_rmse - float(np.sqrt(item["perfect_fix_mse"])),
                                "actual_all_candidates_signed_MSE": item["all_actual_mse"],
                                "actual_all_candidates_signed_gain_MSE": item["all_gain_mse"],
                                "actual_all_candidates_at_most_MSE": item["all_atmost_mse"],
                                "actual_all_candidates_at_most_RMSE": float(np.sqrt(item["all_atmost_mse"])),
                                "actual_all_candidates_positive_gain_MSE": item["all_positive_gain_mse"],
                                "actual_all_run_error_inside_MSE": item["all_run_error_inside"],
                                "coverage_limited_unreachable_MSE": item["reuse_error_mass_outside"],
                                "coverage_gap_perfect_vs_actual_all_candidates_MSE": (
                                    item["all_atmost_mse"] - item["perfect_fix_mse"]
                                ),
                                "oracle_fixed_k_MSE_by_budget": json.dumps(
                                    {str(k): _mse_after_updates(reuse_mse, gain_by_id, area_by_id, _weighted_oracle(gain_by_id, area_by_id, k), frame_pixels) for k in budgets},
                                    sort_keys=True,
                                ),
                                "oracle_at_most_k_MSE_by_budget": json.dumps(
                                    {str(k): _mse_after_updates(reuse_mse, gain_by_id, area_by_id, _at_most_oracle(gain_by_id, area_by_id, k), frame_pixels) for k in budgets},
                                    sort_keys=True,
                                ),
                                "oracle_fixed_k_selected_negative_update_count_by_budget": json.dumps(
                                    {
                                        str(k): sum(
                                            gain_by_id[rid] < 0
                                            for rid in _weighted_oracle(gain_by_id, area_by_id, k)
                                        )
                                        for k in budgets
                                    },
                                    sort_keys=True,
                                ),
                                "candidate_region_negative_gain_count": sum(
                                    value < 0 for value in gain_by_id.values()
                                ),
                                "candidate_region_negative_gain_ids": ";".join(
                                    str(rid) for rid, value in gain_by_id.items() if value < 0
                                ),
                                "same_frame_fullrun_MSE": fullrun_mse,
                                "reference_batch_disagreement_RMSE": float(job["reference_disagreement_rmse"]),
                                "quality_tolerance_sweep_scales": ";".join(map(str, job["delta_scales"])),
                            }
                        )

                    for budget, (oracle_selected, atmost_selected) in oracle_selection_by_budget.items():
                        oracle_area = sum(area_by_id[region_id] for region_id in oracle_selected)
                        oracle_fixed_mse = _mse_after_updates(
                            reuse_mse,
                            gain_by_id,
                            area_by_id,
                            oracle_selected,
                            frame_pixels,
                        )
                        oracle_atmost_mse = _mse_after_updates(
                            reuse_mse,
                            gain_by_id,
                            area_by_id,
                            atmost_selected,
                            frame_pixels,
                        )

                        for scale in job["delta_scales"]:
                            delta = float(scale) * float(job["reference_disagreement_rmse"])
                            oracle_pass = float(np.sqrt(oracle_fixed_mse)) <= fullrun_rmse + delta

                            for cost_level, cost_fraction in (
                                ("ideal_pixel_proportional_model", oracle_area / frame_pixels),
                                (
                                    "context_aware_input_area_model",
                                    sum(
                                        geometry_by_id[region_id].input_pixels
                                        for region_id in oracle_selected
                                    )
                                    / frame_pixels,
                                ),
                            ):
                                oracle_time_pass = cost_fraction < 1.0
                                oracle_category = (
                                    "quality_and_time"
                                    if oracle_pass and oracle_time_pass
                                    else "quality_only"
                                    if oracle_pass
                                    else "time_only"
                                    if oracle_time_pass
                                    else "neither"
                                )
                                atmost_cost_fraction = (
                                    sum(
                                        area_by_id[region_id]
                                        for region_id in atmost_selected
                                    )
                                    / frame_pixels
                                    if cost_level == "ideal_pixel_proportional_model"
                                    else sum(
                                        geometry_by_id[region_id].input_pixels
                                        for region_id in atmost_selected
                                    )
                                    / frame_pixels
                                )
                                atmost_time_pass = atmost_cost_fraction < 1.0
                                atmost_quality_pass = (
                                    float(np.sqrt(oracle_atmost_mse))
                                    <= fullrun_rmse + delta
                                )
                                atmost_category = (
                                    "quality_and_time"
                                    if atmost_quality_pass and atmost_time_pass
                                    else "quality_only"
                                    if atmost_quality_pass
                                    else "time_only"
                                    if atmost_time_pass
                                    else "neither"
                                )
                                pass_rows = [
                                    row
                                    for row in state_rows
                                    if row["dataset_id"] == job["dataset_id"]
                                    and row["state_sha256"] == state_hash
                                    and row["state_schedule"] == schedule_id
                                    and int(row["frame"]) == frame
                                    and row["coverage_set"] == coverage_name
                                    and int(row["budget_regions"]) == budget
                                    and row["policy"]
                                    in {
                                        "AlwaysReuse",
                                        "Random",
                                        "Age",
                                        "Motion",
                                        "AgeMotion",
                                        "FeaturePredictor",
                                        "ClairvoyantOracle",
                                        "ClairvoyantOracleAtMostK",
                                    }
                                ]

                                for policy_row in pass_rows:
                                    quality_pass = float(policy_row["E_POLICY_RMSE"]) <= fullrun_rmse + delta
                                    model_fraction = (
                                        policy_row["ideal_pixel_proportional_cost_fraction"]
                                        if cost_level == "ideal_pixel_proportional_model"
                                        else policy_row["context_aware_input_area_cost_fraction"]
                                    )
                                    time_pass = model_fraction < 1.0
                                    break_even_rows.append(
                                        {
                                            "dataset_id": job["dataset_id"],
                                            "scene_id": job["scene_id"],
                                            "sequence_id": job["sequence_id"],
                                            "state_schedule": schedule_id,
                                            "state_sha256": state_hash,
                                            "frame": frame,
                                            "event_phase": frame_phase,
                                            "coverage_set": coverage_name,
                                            "candidate_core_coverage_fraction": item["coverage_fraction"],
                                            "budget_regions": budget,
                                            "policy": policy_row["policy"],
                                            "replicate": policy_row["replicate"],
                                            "cost_level": cost_level,
                                            "cost_fraction_of_full_frame": model_fraction,
                                            "delta_scale_reference_batch_disagreement": scale,
                                            "delta_rmse": delta,
                                            "E_POLICY_RMSE": policy_row["E_POLICY_RMSE"],
                                            "E_FULLRUN_RMSE": fullrun_rmse,
                                            "E_ORACLE_FIXED_K_RMSE": float(np.sqrt(oracle_fixed_mse)),
                                            "E_ORACLE_AT_MOST_K_RMSE": float(np.sqrt(oracle_atmost_mse)),
                                            "policy_quality_pass": quality_pass,
                                            "oracle_quality_pass": oracle_pass,
                                            "oracle_time_pass_model": oracle_time_pass,
                                            "oracle_gate_category_model": oracle_category,
                                            "oracle_cost_fraction_of_full_frame": cost_fraction,
                                            "oracle_at_most_k_quality_pass": atmost_quality_pass,
                                            "oracle_at_most_k_time_pass_model": atmost_time_pass,
                                            "oracle_at_most_k_gate_category_model": atmost_category,
                                            "oracle_at_most_k_cost_fraction_of_full_frame": atmost_cost_fraction,
                                            "time_pass_model": time_pass,
                                            "policy_gate_category_model": (
                                                "quality_and_time"
                                                if quality_pass and time_pass
                                                else "quality_only"
                                                if quality_pass
                                                else "time_only"
                                                if time_pass
                                                else "neither"
                                            ),
                                        }
                                    )

                # The three variants use the same image, reference and exact cache snapshot.
                if frame == heatmap_frame:
                    for coverage_name, item in coverage_data.items():
                        heatmap_rows[-1][f"candidate_coverage_{coverage_name}"] = item["coverage_fraction"]

            # Advance only the original policy-independent cache schedule. Wider
            # candidate grids never modify these common states.
            for schedule in schedules:
                schedule_id = str(schedule["id"])
                refresh_ids = scheduled_region_ids(
                    schedule,
                    schedule_steps[schedule_id],
                    [region.region_id for region in baseline_regions],
                )
                baseline_by_id = {region.region_id: region for region in baseline_regions}

                for region_id in refresh_ids:
                    region = baseline_by_id[region_id]
                    crop_output = output_by_crop[_rect_key(region.input_rect)]
                    patch_region(cache_images[schedule_id], region, crop_output)
                    core = region.core_rect
                    last_refresh_maps[schedule_id][
                        core.y : core.y + core.height,
                        core.x : core.x + core.width,
                    ] = frame

                schedule_steps[schedule_id] += 1

            previous_color = arrays["color"]

    finally:
        device.close()
    return _write_outputs(
        job,
        width,
        height,
        frame_pixels,
        budgets,
        candidate_sets,
        frames,
        schedules,
        source_hashes,
        state_rows,
        region_rows,
        candidate_state_rows,
        cache_state_rows,
        break_even_rows,
        heatmap_rows,
        visual_sample,
        init_ms,
        execute_sync_total_ms,
        env_before,
    )
