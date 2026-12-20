from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.io import atomic_write_json, sha256_file
from ..core.runtime import ROOT
from ..data.geometry import Rect, Region, patch_region
from ..denoising.native_runtime import read_exr, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions
from .candidate_coverage_helpers import (
    _core_pair,
    _crop_arrays,
    _event_phase,
    _quality_error_decomposition,
    _rect_key,
    _regions,
    _run_single_oidn,
    _save_quality_limit_maps,
    _stable_seed,
    _write_csv,
)
from .shared_state_oracle import cache_digest, scheduled_region_ids


def _run_quality_limit_validation(job: dict) -> dict:
    """Evaluate nested fixed-core support, budget, reference, and halo variants."""
    if job.get("independent_reference_available") is not True:
        raise ValueError("Quality-limit validation requires a validated independent reference")

    width, height = map(int, job["resolution"])
    frame_pixels = width * height
    frames = list(map(int, job["frames"]))

    if frames != sorted(set(frames)) or len(frames) < 3:
        raise ValueError("Quality-limit frames must be unique, increasing, and contain at least three frames")

    baseline_regions = _regions(job["baseline_regions"])
    schedules = job["state_schedules"]
    expected_hashes = job["expected_state_sha256"]
    halos = [str(value) for value in job["candidate_sets_by_halo"]]

    if sorted(map(int, halos)) != [48, 96]:
        raise ValueError(f"Expected halo variants 48 and 96, got {halos}")

    candidate_sets = {
        halo: {str(name): _regions(rows) for name, rows in sets.items()}
        for halo, sets in job["candidate_sets_by_halo"].items()
    }
    required_sets = {"original", "target_50", "full_grid"}
    full_signatures = {}

    for halo, sets in candidate_sets.items():
        if set(sets) != required_sets:
            raise ValueError(f"Halo {halo}: expected candidate sets {sorted(required_sets)}")

        full = sets["full_grid"]
        full_signatures[halo] = {(r.region_id, r.core_rect) for r in full}
        id_sets = {name: {r.region_id for r in regions} for name, regions in sets.items()}

        if not id_sets["original"].issubset(id_sets["target_50"]):
            raise ValueError(f"Halo {halo}: original candidate actions are not nested in target_50")

        if not id_sets["target_50"].issubset(id_sets["full_grid"]):
            raise ValueError(f"Halo {halo}: target_50 actions are not nested in full_grid")

        for name, regions in sets.items():
            if not {(r.region_id, r.core_rect) for r in regions}.issubset(full_signatures[halo]):
                raise ValueError(f"Halo {halo}: {name} changes the common grid core geometry")

            validate = np.zeros((height, width), dtype=np.uint8)

            for region in regions:
                core = region.core_rect
                view = validate[core.y:core.y + core.height, core.x:core.x + core.width]

                if view.any():
                    raise ValueError(f"Overlapping candidate cores for halo {halo}, set {name}")

                view[...] = 1

    if full_signatures[halos[0]] != full_signatures[halos[1]]:
        raise ValueError("Halo variants changed core coordinates or dimensions")

    if not job.get("predictor_model"):
        raise ValueError("A fixed scene-disjoint FeaturePredictor checkpoint is required")

    policies = list(map(str, job["policies"]))
    required_policies = {
        "AlwaysReuse",
        "Random",
        "Age",
        "Motion",
        "AgeMotion",
        "FeaturePredictor",
        "ClairvoyantOracleAtMostK",
    }

    if set(policies) != required_policies:
        raise ValueError(f"Expected policies {sorted(required_policies)}, got {policies}")

    budgets = list(map(int, job["budgets"]))

    if any(
        (
            budget <= 0
            or budget > min((len(s) for s in candidate_sets[halos[0]].values()))
            for budget in budgets
        )
    ):
        raise ValueError("A refresh budget exceeds the smallest candidate set")

    references = list(job["reference_variants"])
    reference_ids = {str(item["id"]) for item in references}
    reference_roles = job.get("reference_roles", {"combined": "mean_128spp", "a": "seed_a_64spp", "b": "seed_b_64spp"})

    if set(reference_roles) != {"combined", "a", "b"}:
        raise ValueError("reference_roles must define exactly combined, a, and b")

    role_ids = {role: str(reference_roles[role]) for role in ("combined", "a", "b")}

    if len(set(role_ids.values())) != 3 or reference_ids != set(role_ids.values()):
        raise ValueError(f"Expected exactly the configured combined/A/B references, got {sorted(reference_ids)}")

    reference_by_id = {str(item["id"]): item for item in references}
    source_hashes: dict[str, str] = {}
    reference_integrity_rows: list[dict] = []
    state_rows: list[dict] = []
    region_rows: list[dict] = []
    halo_region_rows: list[dict] = []
    cache_check_rows: list[dict] = []
    geometry_rows: list[dict] = []
    map_manifest_rows: list[dict] = []
    cache_images: dict[str, np.ndarray] = {}
    last_refresh_maps: dict[str, np.ndarray] = {}
    schedule_steps = {str(row["id"]): 0 for row in schedules}
    core_width = int(job["nominal_core_shape"][0])
    core_height = int(job["nominal_core_shape"][1])
    boundary_band = int(job["boundary_band_width_pixels"])

    def paths_for(frame: int) -> dict[str, Path]:
        input_dir = Path(job["input_dir"])
        result = {
            name: input_dir / str(pattern).format(frame=frame)
            for name, pattern in job["input_patterns"].items()
        }
        result["motion"] = Path(str(job["motion_vector_pattern"]).format(frame=frame))
        return result

    def load_references(frame: int) -> dict[str, np.ndarray]:
        loaded = {}
        frame_key = str(frame)

        for variant in references:
            info = variant["frames"].get(frame_key)

            if not info:
                raise ValueError(f"Reference {variant['id']} is missing frame {frame}")

            path = Path(info["path"])

            if not path.is_file() or sha256_file(path) != info["sha256"]:
                raise ValueError(f"Reference hash mismatch for {variant['id']} frame {frame}: {path}")

            if str(variant["format"]).lower() == "pfm":
                array = read_pfm(path)
            elif str(variant["format"]).lower() == "exr_rgb":
                array = read_exr(path)[..., ::-1].copy()
            else:
                raise ValueError(f"Unsupported reference format for {variant['id']}: {variant['format']}")

            if array.shape != (height, width, 3) or not np.isfinite(array).all():
                raise ValueError(f"Reference image is not aligned finite RGB HDR: {variant['id']} frame {frame}")

            loaded[str(variant["id"])] = array.astype(np.float32, copy=False)
            source_hashes[str(path.resolve())] = str(info["sha256"])
            reference_integrity_rows.append({
                "dataset_id": job["dataset_id"], "frame": frame,
                "reference_variant": variant["id"], "kind": variant["kind"],
                "fixed_seed": variant.get("fixed_seed"), "samples_per_pixel": variant.get("samples_per_pixel"),
                "path": str(path.resolve()), "sha256": info["sha256"],
                "width": width, "height": height, "channels": 3,
                "color_space": "linear_rgb_hdr", "status": "HASH_VALIDATED_AND_ALIGNED",
            })

        if set(role_ids.values()).issubset(loaded):
            derived = (
                (loaded[role_ids['a']].astype(np.float64) + loaded[role_ids['b']].astype(np.float64))
                * 0.5
            ).astype(np.float32)

            if not np.array_equal(loaded[role_ids["combined"]], derived):
                max_abs = float(np.max(np.abs(loaded[role_ids['combined']].astype(np.float64) - derived.astype(np.float64))))
                raise ValueError(f"Registered mean reference does not equal the seed mean: max_abs={max_abs}")

        return loaded

    def load_inputs(frame: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
        paths = paths_for(frame)
        arrays = {name: read_pfm(paths[name]) for name in ("color", "albedo", "normal")}
        motion = read_exr(paths["motion"])

        for name, path in paths.items():
            expected = job.get("input_sha256_by_frame", {}).get(str(frame), {}).get(name)
            actual = sha256_file(path)

            if not expected or actual != expected:
                raise ValueError(f"Input hash mismatch at frame {frame}, role {name}: {path}")

            source_hashes[str(path.resolve())] = actual

        if any(array.shape != (height, width, 3) for array in arrays.values()):
            raise ValueError(f"Noisy color/albedo/normal dimensions mismatch at frame {frame}")

        if motion.shape[:2] != (height, width):
            raise ValueError(f"Motion-vector dimensions mismatch at frame {frame}: {motion.shape}")

        return arrays, motion

    def run_filters(
        device,
        arrays: dict[str, np.ndarray],
        regions: list[Region],
    ) -> dict[tuple, np.ndarray]:
        handles = []
        filters = []

        for region in regions:
            crop = _crop_arrays(arrays, region.input_rect)
            filt, buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
            filters.append(filt)
            handles.append((region.input_rect, buffer))

        if not filters:
            return {}

        device.execute_group(filters)
        return {_rect_key(rect): device.read_output(buffer, rect.width, rect.height)
                for rect, buffer in handles}

    def run_rects(
        device,
        arrays: dict[str, np.ndarray],
        rects: list[Rect],
    ) -> dict[tuple, np.ndarray]:
        outputs: dict[tuple, np.ndarray] = {}
        batch_size = max(1, int(job.get("candidate_batch_size", 8)))
        ordered = sorted(
            {_rect_key(rect) for rect in rects},
            key=lambda v: (v[1], v[0], v[2], v[3]),
        )

        for offset in range(0, len(ordered), batch_size):
            keys = ordered[offset:offset + batch_size]
            filters, handles = [], []

            for key in keys:
                rect = Rect(*key)
                crop = _crop_arrays(arrays, rect)

                if crop["color"].shape[:2] != (rect.height, rect.width):
                    raise ValueError(f"Input crop coordinates do not match requested rectangle: {rect}")

                filt, buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                filters.append(filt)
                handles.append((key, buffer))

            device.execute_group(filters)
            outputs.update(
                {
                    key: device.read_output(buffer, key[2], key[3])
                    for key, buffer in handles
                }
            )

        return outputs

    initial_arrays, _ = load_inputs(frames[0])
    validate_oidn_implementation(job["oidn_implementation"])
    warm_device = DefaultDeviceOIDN(Path(job["binary_dir"]))

    try:
        initial_full, init_ms = _run_single_oidn(warm_device, initial_arrays, width, height)
    finally:
        warm_device.close()

    for schedule in schedules:
        schedule_id = str(schedule["id"])
        cache_images[schedule_id] = np.array(initial_full, copy=True)
        last_refresh_maps[schedule_id] = np.full((height, width), frames[0], dtype=np.int32)

    for halo, sets in candidate_sets.items():
        for name, regions in sets.items():
            mask = np.zeros((height, width), dtype=bool)

            for region in regions:
                core = region.core_rect

                if mask[core.y:core.y + core.height, core.x:core.x + core.width].any():
                    raise ValueError(f"Overlapping cores for {name}, halo {halo}")

                mask[core.y:core.y + core.height, core.x:core.x + core.width] = True
                geometry_rows.append({
                    "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                    "sequence_id": job["sequence_id"], "halo_each_side_pixels": int(halo),
                    "coverage_set": name, "candidate_region_count": len(regions),
                    "candidate_core_coverage_fraction": float(mask.sum() / frame_pixels),
                    "region_id": region.region_id,
                    "core_x": region.core_rect.x, "core_y": region.core_rect.y,
                    "core_width": region.core_rect.width, "core_height": region.core_rect.height,
                    "nominal_core_width": core_width, "nominal_core_height": core_height,
                    "input_x": region.input_rect.x, "input_y": region.input_rect.y,
                    "input_width": region.input_rect.width, "input_height": region.input_rect.height,
                    "halo_left": region.core_rect.x - region.input_rect.x,
                    "halo_top": region.core_rect.y - region.input_rect.y,
                    "halo_right": region.input_rect.x + region.input_rect.width
                                  - (region.core_rect.x + region.core_rect.width),
                    "halo_bottom": region.input_rect.y + region.input_rect.height
                                   - (region.core_rect.y + region.core_rect.height),
                    "edge_context_clipped": bool(
                        region.input_rect.x == 0 or region.input_rect.y == 0
                        or region.input_rect.x + region.input_rect.width == width
                        or region.input_rect.y + region.input_rect.height == height),
                })

    previous_color = initial_arrays["color"]
    frames_for_maps = set(map(int, job.get("visual_map_frames", [])))

    for frame in frames[1:]:
        arrays, motion = load_inputs(frame)
        references_at_frame = load_references(frame)
        motion_channels = list(map(int, job.get("motion_vector_channels", [0, 1])))

        if len(motion_channels) != 2 or max(motion_channels) >= motion.shape[2]:
            raise ValueError(f"Invalid motion-vector channels at frame {frame}")

        motion_magnitude = np.linalg.norm(motion[..., motion_channels], axis=-1).astype(np.float32)
        frame_change = float(np.mean(np.abs(arrays['color'].astype(np.float64) - previous_color.astype(np.float64))))

        device = DefaultDeviceOIDN(Path(job["binary_dir"]))

        try:
            base_outputs = run_filters(device, arrays, baseline_regions)
            rects = [region.input_rect for sets in candidate_sets.values()
                     for region in sets["full_grid"]]
            candidate_outputs = run_rects(device, arrays, rects)
            output_by_rect = {**candidate_outputs, **base_outputs}
            full_output, _ = _run_single_oidn(device, arrays, width, height)
            regional_outputs_by_halo = {
                halo: {region.region_id: output_by_rect[_rect_key(region.input_rect)]
                       for region in sets["full_grid"]}
                for halo, sets in candidate_sets.items()
            }
            fullrun_error_by_halo: dict[str, np.ndarray] = {}

            for halo, sets in candidate_sets.items():
                error_map = np.zeros((height, width), dtype=np.float32)

                for region in sets["full_grid"]:
                    core = region.core_rect
                    run_core, _ = _core_pair(
                        regional_outputs_by_halo[halo][region.region_id],
                        full_output,
                        region,
                    )
                    full_core = full_output[
                        core.y:core.y + core.height,
                        core.x:core.x + core.width,
                    ].astype(np.float64)
                    diff = run_core - full_core
                    per_pixel = np.mean(diff * diff, axis=2, dtype=np.float64)
                    error_map[
                        core.y:core.y + core.height,
                        core.x:core.x + core.width,
                    ] = per_pixel.astype(np.float32)
                    border = np.zeros((core.height, core.width), dtype=bool)
                    border[:min(boundary_band, core.height), :] = True
                    border[-min(boundary_band, core.height):, :] = True
                    border[:, :min(boundary_band, core.width)] = True
                    border[:, -min(boundary_band, core.width):] = True
                    interior = ~border
                    halo_region_rows.append({
                        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                        "sequence_id": job["sequence_id"], "frame": frame,
                        "event_phase": _event_phase(str(job['sequence_id']), frame, int(job['transition_frame']), frame_change),
                        "halo_each_side_pixels": int(halo), "region_id": region.region_id,
                        "core_x": core.x, "core_y": core.y,
                        "core_width": core.width, "core_height": core.height,
                        "boundary_band_width_pixels": boundary_band,
                        "regional_vs_fullrun_MSE": float(np.mean(per_pixel, dtype=np.float64)),
                        "regional_vs_fullrun_RMSE": float(np.sqrt(np.mean(per_pixel, dtype=np.float64))),
                        "boundary_band_MSE": float(np.mean(per_pixel[border], dtype=np.float64)),
                        "boundary_band_RMSE": float(np.sqrt(np.mean(per_pixel[border], dtype=np.float64))),
                        "interior_MSE": float(np.mean(per_pixel[interior], dtype=np.float64)) if interior.any() else None,
                        "interior_RMSE": float(np.sqrt(np.mean(per_pixel[interior], dtype=np.float64))) if interior.any() else None,
                        "reference_variant": "none_fullrun_consistency_only",
                    })

                fullrun_error_by_halo[halo] = error_map
        finally:
            device.close()

        for schedule in schedules:
            schedule_id = str(schedule["id"])
            cache_image = cache_images[schedule_id]
            state_hash = cache_digest(cache_image)
            expected = expected_hashes.get(schedule_id, {}).get(str(frame))

            if not expected or state_hash != expected:
                raise ValueError(
                    f"Base shared cache mismatch at {job['dataset_id']} / {schedule_id} / {frame}: " f"expected={expected}, reconstructed={state_hash}",
                )

            cache_check_rows.append({
                "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                "frame": frame, "state_sha256": state_hash,
                "expected_baseline_cache_sha256": expected, "cache_match": True,
            })
            age_map = frame - last_refresh_maps[schedule_id]

            for reference_id, reference in references_at_frame.items():
                difference = cache_image.astype(np.float64) - reference.astype(np.float64)
                reuse_error_map = np.mean(difference * difference, axis=2, dtype=np.float64)
                reuse_mse = float(np.mean(reuse_error_map, dtype=np.float64))
                reuse_rmse = float(np.sqrt(reuse_mse))
                fullrun_difference = full_output.astype(np.float64) - reference.astype(np.float64)
                fullrun_mse = float(
                    np.mean(fullrun_difference * fullrun_difference, dtype=np.float64)
                )
                fullrun_rmse = float(np.sqrt(fullrun_mse))

                if schedule_id == "hold" and reference_id == role_ids["combined"] and frame in frames_for_maps:
                    masks: dict[str, np.ndarray] = {}

                    for name, regions in candidate_sets[halos[0]].items():
                        mask = np.zeros((height, width), dtype=np.uint8)

                        for region in regions:
                            core = region.core_rect
                            mask[core.y:core.y + core.height, core.x:core.x + core.width] = 1

                        masks[f"candidate_mask_{name}"] = mask

                    maps: dict[str, np.ndarray] = {}
                    maps["reuse_error_mse"] = np.asarray(reuse_error_map, dtype=np.float32)
                    maps["fullrun_error_mse"] = np.asarray(
                        np.mean(fullrun_difference * fullrun_difference, axis=2), dtype=np.float32
                    )
                    maps["regional_fullrun_error_halo48"] = np.asarray(
                        fullrun_error_by_halo["48"], dtype=np.float32
                    )
                    maps["regional_fullrun_error_halo96"] = np.asarray(
                        fullrun_error_by_halo["96"], dtype=np.float32
                    )
                    maps.update(masks)
                    map_path = Path(job["out_dir"]) / "maps" / (
                        f"{job['dataset_id']}_{schedule_id}_frame{frame}_coverage_error_maps.npz")
                    _save_quality_limit_maps(map_path, maps)
                    map_manifest_rows.append({
                        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                        "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                        "frame": frame, "state_sha256": state_hash,
                        "reference_variant": reference_id, "reference_kind": "independent_pathtracer_mean",
                        "path": str(map_path.resolve()), "sha256": sha256_file(map_path),
                        "width": width, "height": height,
                        "fields": ";".join(maps),
                        "coordinate_system": "upper-left origin; x rightward and y downward; pixel coordinates",
                    })

                for halo, sets in candidate_sets.items():
                    for coverage_name, regions in sets.items():
                        support_mask = np.zeros((height, width), dtype=bool)
                        area_by_id: dict[int, int] = {}
                        ideal_gain_contribution: dict[int, float] = {}
                        oidn_gain_contribution: dict[int, float] = {}
                        region_observations = []
                        region_data = {}

                        for region in regions:
                            core = region.core_rect
                            ys = slice(core.y, core.y + core.height)
                            xs = slice(core.x, core.x + core.width)

                            if support_mask[ys, xs].any():
                                raise ValueError(f"Overlapping cores for {coverage_name}, halo {halo}")

                            support_mask[ys, xs] = True
                            area = region.core_pixels
                            area_by_id[region.region_id] = area
                            ref_core = reference[ys, xs].astype(np.float64)
                            cache_core = cache_image[ys, xs].astype(np.float64)
                            regional_core, _ = _core_pair(
                                regional_outputs_by_halo[halo][region.region_id],
                                reference,
                                region,
                            )
                            reuse_region_mse = float(
                                np.mean((cache_core - ref_core) ** 2, dtype=np.float64)
                            )
                            fullrun_core = full_output[ys, xs].astype(np.float64)
                            fullrun_region_mse = float(
                                np.mean((fullrun_core - ref_core) ** 2, dtype=np.float64)
                            )
                            run_region_mse = float(
                                np.mean((regional_core - ref_core) ** 2, dtype=np.float64)
                            )
                            actual_gain = reuse_region_mse - run_region_mse
                            ideal_contrib = float(
                                np.sum(reuse_error_map[ys, xs], dtype=np.float64)
                                / frame_pixels
                            )
                            actual_contrib = actual_gain * area / frame_pixels
                            ideal_gain_contribution[region.region_id] = ideal_contrib
                            oidn_gain_contribution[region.region_id] = actual_contrib
                            age = float(np.mean(age_map[ys, xs], dtype=np.float64))
                            region_motion = float(np.mean(motion_magnitude[ys, xs], dtype=np.float64))
                            input_change = float(
                                np.mean(
                                    np.abs(
                                        arrays['color'][ys, xs].astype(np.float64)
                                        - previous_color[ys, xs].astype(np.float64)
                                    ),
                                    dtype=np.float64,
                                )
                            )
                            region_observations.append(
                                RegionObservation(
                                    region.region_id,
                                    age,
                                    region_motion,
                                    input_change,
                                )
                            )
                            region_data[region.region_id] = {
                                "reuse_mse": reuse_region_mse,
                                "run_mse": run_region_mse,
                                "actual_gain": actual_gain,
                                "area": area,
                                "ideal_gain_contribution": ideal_contrib,
                                "oidn_gain_contribution": actual_contrib,
                                "age": age,
                                "motion": region_motion,
                                "input_change": input_change,
                            }
                            region_rows.append({
                                "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                                "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                                "state_sha256": state_hash, "frame": frame,
                                "event_phase": _event_phase(str(job['sequence_id']), frame, int(job['transition_frame']), frame_change),
                                "reference_variant": reference_id,
                                "halo_each_side_pixels": int(halo), "coverage_set": coverage_name,
                                "candidate_region_count": len(regions),
                                "candidate_core_coverage_fraction": float(support_mask.mean()),
                                "region_id": region.region_id, "core_x": core.x, "core_y": core.y,
                                "core_width": core.width, "core_height": core.height,
                                "input_x": region.input_rect.x, "input_y": region.input_rect.y,
                                "input_width": region.input_rect.width,
                                "input_height": region.input_rect.height,
                                "cache_age_mean_frames": age, "motion_magnitude_mean": region_motion,
                                "input_change_mean": input_change,
                                "reuse_region_MSE": reuse_region_mse,
                                "fullrun_region_MSE": fullrun_region_mse,
                                "run_region_MSE": run_region_mse,
                                "actual_gain_MSE": actual_gain,
                                "actual_gain_contribution_global_MSE": actual_contrib,
                                "perfect_repair_gain_contribution_global_MSE": ideal_contrib,
                                "quality_metric": "linear_rgb_hdr_mse",
                            })

                        coverage_fraction = float(support_mask.mean())
                        e_perfect_support = float(
                            np.sum(reuse_error_map[~support_mask], dtype=np.float64)
                            / frame_pixels
                        )
                        perfect_order = sorted(
                            ideal_gain_contribution,
                            key=lambda rid: (-ideal_gain_contribution[rid], rid),
                        )
                        oidn_order = sorted(
                            (rid for rid, gain in oidn_gain_contribution.items() if gain > 0.0),
                            key=lambda rid: (-oidn_gain_contribution[rid], rid),
                        )
                        feature_names = tuple(job["predictor_model"]["feature_names"])
                        predictor = RidgeFeaturePredictor.from_dict(job["predictor_model"])
                        matrix_by_name = {
                            "age": np.asarray([item.age for item in region_observations], dtype=float),
                            "motion": np.asarray([item.motion for item in region_observations], dtype=float),
                            "input_change": np.asarray([item.input_change for item in region_observations], dtype=float),
                        }
                        predicted = predictor.predict(
                            np.column_stack(
                                [matrix_by_name[name] for name in feature_names]
                            )
                        )
                        predictor_selection_scores = {
                            item.region_id: float(score)
                            for item, score in zip(region_observations, predicted)
                        }

                        for budget in budgets:
                            perfect_selected = perfect_order[:budget]
                            oracle_selected = oidn_order[:budget]
                            e_perfect_k = max(
                                0.0,
                                reuse_mse
                                - sum(
                                    ideal_gain_contribution[rid]
                                    for rid in perfect_selected
                                ),
                            )
                            e_oidn_oracle_k = max(
                                0.0,
                                reuse_mse
                                - sum(
                                    oidn_gain_contribution[rid]
                                    for rid in oracle_selected
                                ),
                            )
                            selection_by_policy = {
                                "AlwaysReuse": [[]],
                                "Age": [select_regions('Age', region_observations, budget, np.random.default_rng(0))],
                                "Motion": [select_regions('Motion', region_observations, budget, np.random.default_rng(0))],
                                "AgeMotion": [select_regions('AgeMotion', region_observations, budget, np.random.default_rng(0))],
                                "FeaturePredictor": [select_regions('FeaturePredictor', region_observations, budget, np.random.default_rng(0), predictor)],
                                "ClairvoyantOracleAtMostK": [oracle_selected],
                            }

                            if predictor_selection_scores.keys() != oidn_gain_contribution.keys():
                                raise ValueError("Predecision predictor region IDs do not match the candidate set")

                            selection_by_policy["Random"] = [select_regions(
                                "Random", region_observations, budget,
                                np.random.default_rng(
                                    _stable_seed(
                                        int(job['random_seed']),
                                        job['dataset_id'],
                                        schedule_id,
                                        frame,
                                        coverage_name,
                                        budget,
                                        replicate,
                                    )
                                ))
                                for replicate in range(1, int(job["random_replicates"]) + 1)]

                            for policy, selections in selection_by_policy.items():
                                for replicate, selected in enumerate(selections, start=1):
                                    e_policy = reuse_mse - sum(
                                        oidn_gain_contribution[rid] for rid in selected
                                    )

                                    if e_policy < -1e-10:
                                        raise ValueError("A quality policy reconstructed a negative MSE")

                                    e_policy = max(0.0, e_policy)
                                    decomposition = _quality_error_decomposition(
                                        reuse_mse,
                                        e_perfect_support,
                                        e_perfect_k,
                                        e_oidn_oracle_k,
                                        e_policy,
                                    )
                                    selected_negative = sum(
                                        oidn_gain_contribution[rid] < 0.0
                                        for rid in selected
                                    )
                                    row = {
                                        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                                        "sequence_id": job["sequence_id"], "state_schedule": schedule_id,
                                        "state_sha256": state_hash, "frame": frame,
                                        "event_phase": _event_phase(str(job['sequence_id']), frame, int(job['transition_frame']), frame_change),
                                        "reference_variant": reference_id,
                                        "halo_each_side_pixels": int(halo),
                                        "coverage_set": coverage_name,
                                        "candidate_region_count": len(regions),
                                        "candidate_core_coverage_fraction": coverage_fraction,
                                        "budget_regions": budget, "policy": policy,
                                        "random_replicate": replicate if policy == "Random" else None,
                                        "selected_region_ids": ";".join(map(str, selected)),
                                        "selected_region_count": len(selected),
                                        "perfect_repair_oracle_selected_region_ids": ";".join(map(str, perfect_selected)),
                                        "oidn_oracle_selected_region_ids": ";".join(map(str, oracle_selected)),
                                        "negative_gain_regions_selected": selected_negative,
                                        "negative_gain_candidate_count": sum(v <= 0.0 for v in oidn_gain_contribution.values()),
                                        "E_REUSE_MSE": reuse_mse, "E_REUSE_RMSE": reuse_rmse,
                                        "E_FULLRUN_MSE": fullrun_mse, "E_FULLRUN_RMSE": fullrun_rmse,
                                        "E_PERFECT_SUPPORT_MSE": e_perfect_support,
                                        "E_PERFECT_SUPPORT_RMSE": float(np.sqrt(e_perfect_support)),
                                        "E_PERFECT_K_MSE": e_perfect_k,
                                        "E_PERFECT_K_RMSE": float(np.sqrt(e_perfect_k)),
                                        "E_OIDN_ORACLE_K_MSE": e_oidn_oracle_k,
                                        "E_OIDN_ORACLE_K_RMSE": float(np.sqrt(e_oidn_oracle_k)),
                                        "E_POLICY_K_MSE": e_policy,
                                        "E_POLICY_K_RMSE": float(np.sqrt(e_policy)),
                                        "oracle_gain_MSE": reuse_mse - e_oidn_oracle_k,
                                        "policy_gain_MSE": reuse_mse - e_policy,
                                        "policy_oracle_gap_MSE": e_policy - e_oidn_oracle_k,
                                        "quality_gate_zero_delta_vs_fullrun": bool(np.sqrt(e_policy) <= fullrun_rmse),
                                        "reference_kind": reference_by_id[reference_id]["kind"],
                                        **decomposition,
                                    }
                                    state_rows.append(row)

        # Advance only the registered 48 px cache schedule, independent of the
        # evaluated candidate grid, halo, reference variant, or policy.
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
                output = base_outputs[_rect_key(region.input_rect)]
                patch_region(cache_images[schedule_id], region, output)
                core = region.core_rect
                last_refresh_maps[schedule_id][core.y:core.y + core.height,
                core.x:core.x + core.width] = frame

            schedule_steps[schedule_id] += 1

        previous_color = arrays["color"]

    out_dir = Path(job["out_dir"])
    outputs = {
        "state_metrics": out_dir / "quality_limit_state_metrics.csv",
        "region_metrics": out_dir / "quality_limit_region_metrics.csv",
        "halo_region_comparison": out_dir / "quality_limit_halo_region_comparison.csv",
        "cache_checks": out_dir / "quality_limit_cache_checks.csv",
        "geometry": out_dir / "quality_limit_geometry.csv",
        "reference_integrity": out_dir / "quality_limit_reference_integrity.csv",
        "visual_maps": out_dir / "quality_limit_visual_maps.csv",
    }
    _write_csv(outputs["state_metrics"], state_rows)
    _write_csv(outputs["region_metrics"], region_rows)
    _write_csv(outputs["halo_region_comparison"], halo_region_rows)
    _write_csv(outputs["cache_checks"], cache_check_rows)
    _write_csv(outputs["geometry"], geometry_rows)
    _write_csv(outputs["reference_integrity"], reference_integrity_rows)
    _write_csv(outputs["visual_maps"], map_manifest_rows)
    saved_outputs = [*outputs.values(), *(Path(row["path"]) for row in map_manifest_rows)]
    summary = {
        "schema": "research_quality_limit_validation_v1", "status": "COMPLETE",
        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "frames": frames,
        "cache_state_count": len(cache_check_rows),
        "cache_state_hashes_valid": bool(cache_check_rows)
                                    and all(row["cache_match"] for row in cache_check_rows),
        "reference_variants": sorted(reference_ids),
        "candidate_region_counts": {
            halo: {name: len(regions) for name, regions in sets.items()}
            for halo, sets in candidate_sets.items()},
        "candidate_coverage_fractions": {
            halo: {name: sum(r.core_pixels for r in regions) / frame_pixels
                   for name, regions in sets.items()}
            for halo, sets in candidate_sets.items()},
        "halo_core_geometry_identical": full_signatures[halos[0]] == full_signatures[halos[1]],
        "state_rows": len(state_rows), "region_rows": len(region_rows),
        "halo_region_comparison_rows": len(halo_region_rows),
        "visual_map_count": len(map_manifest_rows),
        "input_hashes": source_hashes,
        "worker_sha256": sha256_file(ROOT / "src/research_pipeline/workers/candidate_coverage.py"),
        "analysis_module_sha256": sha256_file(Path(__file__).resolve()),
        "design_fingerprint": job["design_fingerprint"],
        "saved_outputs": [str(path.resolve()) for path in saved_outputs],
        "artifact_sha256": {str(path.resolve()): sha256_file(path) for path in saved_outputs},
        "reference_integrity_status": "VALIDATED_MEAN_EQUALS_SEED_AVERAGE",
        "reference_roles": role_ids,
        "quality_status": "INDEPENDENT_REFERENCE_MSE",
        "cost_status": "QUALITY_ONLY_NO_GPU_PROFILING_OR_COST_CLAIM",
        "initial_fullrun_execute_sync_ms": init_ms,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
    }

    atomic_write_json(Path(job["out_path"]), summary)
    return summary
