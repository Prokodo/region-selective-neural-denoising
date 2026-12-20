import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.io import atomic_write_json, sha256_file
from ..core.runtime import ROOT
from ..denoising.native_runtime import read_exr, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation
from .candidate_coverage_helpers import (
    _compose_region_patch,
    _core_pair,
    _crop_arrays,
    _derive_fullpatch_metrics_from_halo96,
    _mse,
    _regions,
    _run_single_oidn,
    _save_visual_sample,
    _write_csv,
)
from .shared_state_oracle import cache_digest


def _run_denoiser_error_decomposition(job: dict) -> dict:
    """Measure FullRUN core errors needed to pair existing regional results on fixed actions."""
    if not job.get("independent_reference_available"):
        raise ValueError("Denoiser error decomposition requires validated independent references")

    width, height = map(int, job["resolution"])

    frame_pixels = width * height
    frames = list(map(int, job["frames"]))
    if frames != sorted(set(frames)) or len(frames) < 2:
        raise ValueError("Decomposition frames must be unique, increasing, and include the cache seed frame")

    required_references = {"mean_128spp", "seed_a_64spp", "seed_b_64spp"}
    reference_variants = {str(item["id"]): item for item in job["reference_variants"]}
    if set(reference_variants) != required_references:
        raise ValueError("All three registered independent references are required")

    for source_name in (
        "existing_quality_summary",
        "existing_region_metrics_csv",
        "existing_state_metrics_csv",
        "existing_halo_metrics_csv",
    ):
        source = Path(job[source_name])
        expected = job["source_sha256"].get(str(source.resolve()))
        if not source.is_file() or not expected or sha256_file(source) != expected:
            raise ValueError(f"Hash-invalid quality-limit source {source_name}: {source}")

    candidate_sets = {
        str(halo): {str(name): _regions(rows) for name, rows in sets.items()}
        for halo, sets in job["candidate_sets_by_halo"].items()
    }

    if set(candidate_sets) != {"48", "96"}:
        raise ValueError("Expected fixed halo geometries 48 and 96")

    grid48 = {r.region_id: r for r in candidate_sets["48"]["full_grid"]}
    grid96 = {r.region_id: r for r in candidate_sets["96"]["full_grid"]}

    if set(grid48) != set(grid96) or any(grid48[r].core_rect != grid96[r].core_rect for r in grid48):
        raise ValueError("Halo variants do not share exactly the same output cores")

    core_area = {rid: region.core_pixels for rid, region in grid48.items()}

    if sum(core_area.values()) != frame_pixels:
        raise ValueError("The fixed full grid must partition every output pixel exactly once")

    with Path(job["existing_region_metrics_csv"]).open("r", encoding="utf-8-sig", newline="") as stream:
        quality_region_rows = list(csv.DictReader(stream))

    with Path(job["existing_halo_metrics_csv"]).open("r", encoding="utf-8-sig", newline="") as stream:
        quality_halo_rows = list(csv.DictReader(stream))

    with Path(job["existing_state_metrics_csv"]).open("r", encoding="utf-8-sig", newline="") as stream:
        quality_state_rows = list(csv.DictReader(stream))

    fullpatch_rows, reconstructed_globals, halo96_comparisons_checked = _derive_fullpatch_metrics_from_halo96(
        quality_region_rows,
        quality_halo_rows,
        quality_state_rows,
        frames,
        required_references,
        grid96,
        frame_pixels,
    )

    for row in fullpatch_rows:
        row.update({
            "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
            "sequence_id": job["sequence_id"],
            "reference_fixed_seed": reference_variants[row["reference_variant"]].get("fixed_seed"),
            "quality_metric": "pixel-weighted_linear_rgb_hdr_MSE",
            "source_quality_design": job["quality_design_fingerprint"],
        })

    input_dir = Path(job["input_dir"])
    input_hashes: dict[str, str] = {}
    reference_hashes: dict[str, str] = {}

    def validate_source_hashes(frame: int) -> None:
        expected_roles = job["input_sha256_by_frame"].get(str(frame), {})

        for name in ("color", "albedo", "normal"):
            path = input_dir / str(job["input_patterns"][name]).format(frame=frame)

            if not path.is_file():
                raise ValueError(f"Input file is missing for {name}, frame {frame}: {path}")

            digest = sha256_file(path)
            expected_digest = expected_roles.get(name)

            if not isinstance(expected_digest, str) or digest != expected_digest:
                raise ValueError(f"Input hash mismatch for {name}, frame {frame}: {path}")

            input_hashes[str(path.resolve())] = digest

        motion_path = Path(str(job["motion_vector_pattern"]).format(frame=frame))

        if not motion_path.is_file():
            raise ValueError(f"Motion-vector input is missing at frame {frame}: {motion_path}")

        motion_digest = sha256_file(motion_path)
        expected_motion_digest = expected_roles.get("motion")

        if not isinstance(expected_motion_digest, str) or motion_digest != expected_motion_digest:
            raise ValueError(f"Motion-vector input hash mismatch at frame {frame}: {motion_path}")

        input_hashes[str(motion_path.resolve())] = motion_digest

        for reference_id, entry in reference_variants.items():
            info = entry["frames"].get(str(frame))

            if not info:
                raise ValueError(f"Missing {reference_id} reference frame {frame}")

            path = Path(info["path"])

            if not path.is_file():
                raise ValueError(f"Reference file is missing for {reference_id} frame {frame}: {path}")

            digest = sha256_file(path)
            expected_digest = info.get("sha256")

            if not isinstance(expected_digest, str) or digest != expected_digest:
                raise ValueError(f"Reference hash mismatch for {reference_id} frame {frame}: {path}")

            reference_hashes[str(path.resolve())] = digest

    def load_inputs(frame: int) -> dict[str, np.ndarray]:
        validate_source_hashes(frame)
        arrays = {}
        inputs = {name: input_dir / str(pattern).format(frame=frame) for name, pattern in job["input_patterns"].items()}
        for name in ("color", "albedo", "normal"):
            path = inputs[name]
            arrays[name] = read_pfm(path)
            if arrays[name].shape != (height, width, 3) or not np.isfinite(arrays[name]).all():
                raise ValueError(f"Input {name} is not aligned finite RGB at frame {frame}")

        return arrays

    def load_references(frame: int) -> dict[str, np.ndarray]:
        result = {}

        for reference_id, entry in reference_variants.items():
            info = entry["frames"].get(str(frame))
            if not info:
                raise ValueError(f"Missing {reference_id} reference frame {frame}")

            path = Path(info["path"])
            if not path.is_file() or sha256_file(path) != info["sha256"]:
                raise ValueError(f"Reference hash mismatch for {reference_id} frame {frame}: {path}")

            if str(entry["format"]).lower() == "pfm":
                image = read_pfm(path)
            elif str(entry["format"]).lower() == "exr_rgb":
                image = read_exr(path)[..., ::-1].copy()
            else:
                raise ValueError(f"Unsupported reference format {entry['format']}")

            if image.shape != (height, width, 3) or not np.isfinite(image).all():
                raise ValueError(f"Reference {reference_id} is not aligned finite RGB at frame {frame}")

            result[reference_id] = image.astype(np.float32, copy=False)
            reference_hashes[str(path.resolve())] = info["sha256"]

        mean_from_seeds = ((result['seed_a_64spp'].astype(np.float64) + result['seed_b_64spp'].astype(np.float64)) * 0.5).astype(np.float32,)
        if not np.array_equal(result["mean_128spp"], mean_from_seeds):
            raise ValueError(f"Mean PathTracer reference differs from the exact seed average at frame {frame}")

        return result

    visual_samples = {int(item["frame"]): item for item in job.get("visual_samples", [])}
    if len(visual_samples) != len(job.get("visual_samples", [])):
        raise ValueError("Visual sample frames must be unique")

    if any(frame not in frames[1:] for frame in visual_samples):
        raise ValueError("Visual sample frames must be among measured frames")

    for frame, sample in visual_samples.items():
        selected = list(map(int, sample["selected_region_ids"]))

        if len(selected) != len(set(selected)) or not set(selected).issubset(grid48):
            raise ValueError(f"Visual selection is invalid at frame {frame}")

    sample_outputs = []
    sample_records = []
    fullpatch_by_key = {
        (int(row["frame"]), str(row["reference_variant"]), int(row["region_id"])): float(row["fullpatch_core_MSE"])
        for row in fullpatch_rows
    }
    fullpatch_row_by_key = {
        (int(row["frame"]), str(row["reference_variant"]), int(row["region_id"])): row
        for row in fullpatch_rows
    }
    saved_global_by_key = {}

    for row in fullpatch_rows:
        saved_global_by_key[(int(row["frame"]), str(row["reference_variant"]))] = float(row["fullrun_global_MSE"])

    anchor_rows = len(reconstructed_globals)
    anchor_passes = anchor_rows
    max_global_anchor_abs_diff = max(
        (abs(reconstructed_globals[key] - saved_global_by_key[key]) for key in reconstructed_globals),
        default=0.0,
    )

    max_halo96_core_anchor_abs_diff = 0.0
    current_fullrun_sample_mismatches = []
    current_halo96_pixelwise_mse_values = []
    current_fullrun_sample_reference_rows = 0
    current_fullrun_sample_reference_matches = 0

    initial_full = None
    direct_frames = set(visual_samples)
    if visual_samples:
        direct_frames.add(frames[0])

    if direct_frames:
        validate_oidn_implementation(job["oidn_implementation"])

    device = DefaultDeviceOIDN(Path(job["binary_dir"])) if direct_frames else None

    try:
        for frame in frames:
            validate_source_hashes(frame)
            if frame not in direct_frames:
                continue

            if device is None:
                raise RuntimeError("OIDN device was not initialized for a requested validation frame")

            arrays = load_inputs(frame)
            full_output, _ = _run_single_oidn(device, arrays, width, height)
            if not np.isfinite(full_output).all():
                raise ValueError(f"FullRUN returned non-finite RGB values for frame {frame}")

            if frame == frames[0] and visual_samples:
                initial_full = np.array(full_output, copy=True)

            sample = visual_samples.get(frame)
            if sample is None:
                continue

            if initial_full is None:
                raise RuntimeError("The initialized full-frame output is unavailable for a visual sample")

            references = load_references(frame)
            for reference_id, reference in references.items():
                current_fullrun_sample_reference_rows += 1
                actual_global = _mse(full_output, reference)
                saved_global = reconstructed_globals[(frame, reference_id)]

                global_diff = abs(actual_global - saved_global)
                if global_diff <= 1e-8 * max(1.0, abs(saved_global)):
                    current_fullrun_sample_reference_matches += 1
                else:
                    current_fullrun_sample_mismatches.append({
                        "frame": frame, "reference_variant": reference_id,
                        "scope": "current_fullrun_global_MSE_vs_saved", "saved_value": saved_global,
                        "new_value": actual_global, "absolute_difference": global_diff,
                    })

                for region_id, region in grid48.items():
                    core = region.core_rect
                    ys, xs = slice(core.y, core.y + core.height), slice(core.x, core.x + core.width)
                    actual_core = _mse(full_output[ys, xs], reference[ys, xs])
                    saved_core = fullpatch_by_key[(frame, reference_id, region_id)]
                    core_diff = abs(actual_core - saved_core)
                    max_halo96_core_anchor_abs_diff = max(max_halo96_core_anchor_abs_diff, core_diff)

                    if core_diff > 1e-8 * max(1.0, abs(saved_core)):
                        current_fullrun_sample_mismatches.append({
                            "frame": frame, "reference_variant": reference_id,
                            "region_id": region_id, "scope": "current_fullrun_core_MSE_vs_saved_halo96",
                            "saved_value": saved_core, "new_value": actual_core,
                            "absolute_difference": core_diff,
                        })

                    fullpatch_row_by_key[(frame, reference_id, region_id)][
                        "direct_current_fullrun_core_MSE"] = actual_core

            if isinstance(sample, dict) and sample:
                mean_reference = references["mean_128spp"]
                selected = list(map(int, sample["selected_region_ids"]))
                expected_cache = str(sample["expected_cache_sha256"])
                actual_cache = cache_digest(initial_full)
                cache_match = actual_cache == expected_cache
                regions_by_halo = {
                    halo: {region.region_id: region for region in candidate_sets[halo]["full_grid"]}
                    for halo in ("48", "96")
                }

                patches_by_halo = {}
                for halo in ("48", "96"):
                    handles = []
                    filters = []
                    for region_id in selected:
                        region = regions_by_halo[halo][region_id]
                        crop = _crop_arrays(arrays, region.input_rect)
                        filt, buffer, _, _ = device.make_filter(crop["color"], crop["albedo"], crop["normal"])
                        filters.append(filt)
                        handles.append((region, buffer))

                    if filters:
                        device.execute_group(filters)

                    cores = {}
                    pixelwise_mse = []
                    for region, buffer in handles:
                        local = device.read_output(buffer, region.input_rect.width, region.input_rect.height)
                        core, full_core = _core_pair(local, full_output, region)
                        cores[region.region_id] = core.astype(np.float32)
                        pixelwise_mse.append(
                            float(
                                np.mean(
                                    (core.astype(np.float64) - full_core.astype(np.float64)) ** 2,
                                    dtype=np.float64,
                                )
                            )
                        )

                    patches_by_halo[halo] = cores
                    if halo == "96":
                        current_halo96_pixelwise_mse_values.extend(pixelwise_mse)
                        for region, mse_value in zip((item[0] for item in handles), pixelwise_mse):
                            if mse_value != 0.0:
                                current_fullrun_sample_mismatches.append({
                                    "frame": frame, "region_id": region.region_id,
                                    "scope": "current_halo96_pixels_vs_current_fullrun",
                                    "pixelwise_MSE": mse_value,
                                })

                perfect_cores = {region_id: mean_reference[
                    grid48[region_id].core_rect.y:grid48[region_id].core_rect.y + grid48[region_id].core_rect.height,
                    grid48[region_id].core_rect.x:grid48[region_id].core_rect.x + grid48[region_id].core_rect.width
                ] for region_id in selected}

                full_cores = {region_id: full_output[
                    grid48[region_id].core_rect.y:grid48[region_id].core_rect.y + grid48[region_id].core_rect.height,
                    grid48[region_id].core_rect.x:grid48[region_id].core_rect.x + grid48[region_id].core_rect.width
                ] for region_id in selected}

                images: dict[str, np.ndarray] = {
                    "reference_mean": mean_reference,
                    "always_reuse": initial_full,
                    "fullrun": full_output,
                    "perfect_repair": _compose_region_patch(initial_full, grid48, perfect_cores, selected),
                    "fullrun_patch": _compose_region_patch(initial_full, grid48, full_cores, selected),
                    "regional_oidn_48": _compose_region_patch(initial_full, grid48, patches_by_halo["48"], selected),
                    "regional_oidn_96": _compose_region_patch(initial_full, grid48, patches_by_halo["96"], selected),
                    "selected_region_mask": np.zeros((height, width), dtype=np.uint8),
                }

                for region_id in selected:
                    core = grid48[region_id].core_rect
                    images["selected_region_mask"][core.y:core.y + core.height,
                    core.x:core.x + core.width] = 1

                for method in ("always_reuse", "fullrun", "perfect_repair", "fullrun_patch", "regional_oidn_48", "regional_oidn_96"):
                    diff = images[method].astype(np.float64) - mean_reference.astype(np.float64)
                    images[f"error_mse_{method}"] = np.asarray(np.mean(diff * diff, axis=2, dtype=np.float64))

                errors = {
                    method: _mse(images[method], mean_reference)
                    for method in (
                        "always_reuse", "fullrun", "perfect_repair", "fullrun_patch",
                        "regional_oidn_48", "regional_oidn_96"
                    )
                }
                sample_path = Path(job["out_dir"]) / "samples" / f"{job['scene_id']}_{job['sequence_id']}_frame{frame}_matched_regional48_oracle_k8.npz"

                _save_visual_sample(sample_path, images)
                sample_outputs.append(str(sample_path.resolve()))
                sample_records.append({
                    "frame": frame, "state_schedule": sample["state_schedule"],
                    "state_sha256": sample["state_sha256"],
                    "selection_source": "regional OIDN 48 one-step oracle, K=8, mean reference",
                    "selected_region_ids": selected,
                    "selected_core_coordinates": [
                        {
                            "region_id": region_id, "x": grid48[region_id].core_rect.x,
                            "y": grid48[region_id].core_rect.y,
                            "width": grid48[region_id].core_rect.width,
                            "height": grid48[region_id].core_rect.height
                        }
                        for region_id in selected
                    ],
                    "expected_cache_sha256": expected_cache, "recomputed_cache_sha256": actual_cache,
                    "cache_hash_match": cache_match,
                    'halo96_selected_cores_pixelwise_MSE_vs_fullrun': float(np.mean([
                        np.mean(
                            (
                                patches_by_halo['96'][rid].astype(np.float64)
                                - full_cores[rid].astype(np.float64)
                            ) ** 2,
                            dtype=np.float64,
                        )
                        for rid in selected
                    ])) if selected else 0.0,
                    "global_mse_by_method": errors,
                    "exposure_reference": "99.5th percentile of mean-reference luminance; shared across methods per sample",
                    "error_map_scale": "log10 per-pixel linear RGB HDR MSE; shared min/max across displayed methods per sample",
                    "validity": "VALIDATED_REFERENCE" if cache_match else "INCONCLUSIVE_CACHE_REPRODUCTION",
                })
    finally:
        if device is not None:
            device.close()

    output_dir = Path(job["out_dir"])
    metrics_path = output_dir / "denoiser_fullpatch_region_metrics.csv"

    _write_csv(metrics_path, fullpatch_rows)
    anchor_mismatches = current_fullrun_sample_mismatches
    expected_sample_reference_rows = len(visual_samples) * len(reference_variants)
    if (current_fullrun_sample_reference_rows != expected_sample_reference_rows
        or current_fullrun_sample_reference_matches != expected_sample_reference_rows):
        anchor_mismatches.append({
            "scope": "current_fullrun_sample_reference_count",
            "expected": expected_sample_reference_rows,
            "actual": current_fullrun_sample_reference_rows,
            "matching": current_fullrun_sample_reference_matches,
        })

    summary = {
        "schema": "research_denoiser_error_decomposition_worker_v1",
        "status": "COMPLETE", "dataset_id": job["dataset_id"],
        "scene_id": job["scene_id"], "sequence_id": job["sequence_id"],
        "quality_design_fingerprint": job["quality_design_fingerprint"],
        "source_quality_attempt": job["source_quality_attempt"],
        "source_quality_summary_sha256": job["source_sha256"][str(Path(job["existing_quality_summary"]).resolve())],
        "source_sha256": job["source_sha256"],
        "validated_input_sha256": input_hashes,
        "validated_reference_sha256": reference_hashes,
        "registered_frame_count": len(frames), "fullrun_direct_frame_count": len(direct_frames),
        "fullpatch_region_rows": len(fullpatch_rows),
        "anchor_validation": {
            "status": "MATCHED" if anchor_rows > 0 and not anchor_mismatches else "INCONCLUSIVE",
            "global_reference_frame_rows": anchor_rows,
            "global_reference_frame_rows_with_matching_mse": anchor_passes,
            "fullpatch_core_values_checked_against_saved_halo96": sum(1 for row in fullpatch_rows if row["frame"] != frames[0]),
            "halo96_pixelwise_exact_comparisons_reused": halo96_comparisons_checked,
            "current_fullrun_sample_reference_rows": current_fullrun_sample_reference_rows,
            "current_fullrun_sample_reference_rows_matching_saved_metrics":
                current_fullrun_sample_reference_matches,
            "current_fullrun_sample_validation_status": (
                "MATCHED"
                if not current_fullrun_sample_mismatches and current_fullrun_sample_reference_rows == expected_sample_reference_rows
                else "INCONCLUSIVE"
            ),
            "max_fullrun_global_mse_abs_difference": max_global_anchor_abs_diff,
            "max_fullpatch_vs_saved_halo96_core_mse_abs_difference": max_halo96_core_anchor_abs_diff,
            "max_current_halo96_pixelwise_MSE_vs_fullrun":
                max(current_halo96_pixelwise_mse_values, default=0.0),
            "mismatch_count": len(anchor_mismatches), "mismatch_examples": anchor_mismatches[:12],
            "relative_tolerance": 1e-8,
        },
        "visual_sample_records": sample_records,
        "reference_variants": sorted(reference_variants),
        "saved_outputs": [str(metrics_path.resolve())],
        "sample_outputs": sample_outputs,
        "worker_sha256": sha256_file(ROOT / "src/research_pipeline/workers/candidate_coverage.py"),
        "analysis_module_sha256": sha256_file(Path(__file__).resolve()),
        "captured_utc": datetime.now(timezone.utc).isoformat(),
    }

    atomic_write_json(Path(job["out_path"]), summary)
    return summary
