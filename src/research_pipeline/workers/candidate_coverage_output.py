from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..core.io import atomic_write_json, sha256_file
from ..data.geometry import Region
from ..denoising.native_runtime import nvidia_snapshot
from .candidate_coverage_helpers import _write_csv


def _write_outputs(
    job: dict,
    width: int,
    height: int,
    frame_pixels: int,
    budgets: list[int],
    candidate_sets: dict[str, list[Region]],
    frames: list[int],
    schedules: list[dict],
    source_hashes: dict[str, str],
    state_rows: list[dict],
    region_rows: list[dict],
    candidate_state_rows: list[dict],
    cache_state_rows: list[dict],
    break_even_rows: list[dict],
    heatmap_rows: list[dict],
    visual_sample: dict | None,
    init_ms: float,
    execute_sync_total_ms: float,
    env_before: dict,
) -> dict:
    out_dir = Path(job["out_dir"])
    gates_path = out_dir / "candidate_coverage_break_even.csv"
    states_path = out_dir / "candidate_coverage_state_summary.csv"
    metrics_path = out_dir / "candidate_coverage_state_metrics.csv"
    regions_path = out_dir / "candidate_coverage_region_metrics.csv"
    cache_states_path = out_dir / "candidate_coverage_cache_states.csv"
    heatmap_manifest_path = out_dir / "candidate_coverage_heatmap_manifest.csv"

    _write_csv(metrics_path, state_rows)
    _write_csv(regions_path, region_rows)
    _write_csv(states_path, candidate_state_rows)
    _write_csv(cache_states_path, cache_state_rows)
    _write_csv(gates_path, break_even_rows)
    _write_csv(heatmap_manifest_path, heatmap_rows)
    geometry_path = out_dir / "candidate_coverage_geometry.csv"
    geometry_rows = []

    for coverage_name, regions in candidate_sets.items():
        mask = np.zeros((height, width), dtype=bool)

        for region in regions:
            core = region.core_rect
            mask[core.y:core.y + core.height, core.x:core.x + core.width] = True
            geometry_rows.append(
                {
                    "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
                    "sequence_id": job["sequence_id"], "coverage_set": coverage_name,
                    "candidate_region_count": len(regions), "region_id": region.region_id,
                    "core_x": core.x, "core_y": core.y,
                    "core_width": core.width, "core_height": core.height,
                    "input_x": region.input_rect.x, "input_y": region.input_rect.y,
                    "input_width": region.input_rect.width, "input_height": region.input_rect.height,
                    "halo_left": core.x - region.input_rect.x, "halo_top": core.y - region.input_rect.y,
                    "halo_right": region.input_rect.x + region.input_rect.width - (core.x + core.width),
                    "halo_bottom": region.input_rect.y + region.input_rect.height - (core.y + core.height),
                    "input_extent_clipped_at_image_boundary": (
                        region.input_rect.x == 0 or region.input_rect.y == 0
                        or region.input_rect.x + region.input_rect.width == width
                        or region.input_rect.y + region.input_rect.height == height
                    ),
                    "input_extent_multiple_of_alignment": (
                        region.input_rect.width % int(job["tile_alignment"]) == 0
                        and region.input_rect.height % int(job["tile_alignment"]) == 0
                    ),
                }
            )

        actual_fraction = float(mask.sum() / frame_pixels)

        for row in geometry_rows:
            if row["coverage_set"] == coverage_name:
                row["actual_unique_core_coverage_fraction"] = actual_fraction

    _write_csv(geometry_path, geometry_rows)
    env_after = nvidia_snapshot()
    output_paths = [
        metrics_path, regions_path, states_path, cache_states_path,
        gates_path, heatmap_manifest_path, geometry_path,
        *(Path(row["reuse_error_map_path"]) for row in heatmap_rows),
    ]

    if visual_sample:
        output_paths.append(Path(visual_sample["path"]))

    summary = {
        "schema": "research_candidate_coverage_sweep_v1", "status": "COMPLETE",
        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "frames": frames,
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "state_schedule_ids": [str(row["id"]) for row in schedules],
        "validated_common_state_count": len({(row["state_schedule"], int(row["frame"])) for row in cache_state_rows}),
        "coverage_sets": {
            name: {
                "regions": len(regions),
                "coverage_fraction": float(sum(region.core_pixels for region in regions) / frame_pixels),
                "core_size_range": [
                    [
                        min(region.core_rect.width for region in regions),
                        min(region.core_rect.height for region in regions),
                    ],
                    [
                        max(region.core_rect.width for region in regions),
                        max(region.core_rect.height for region in regions),
                    ],
                ],
            }
            for name, regions in candidate_sets.items()
        },
        "budgets": budgets, "policy_rows": len(state_rows), "region_rows": len(region_rows),
        "quality_tolerance_scales": list(map(float, job["delta_scales"])),
        "cache_snapshots": len({(row["state_schedule"], int(row["frame"])) for row in cache_state_rows}),
        "snapshot_hashes_verified_against_original": bool(cache_state_rows)
        and all(row.get("cache_match") is True for row in cache_state_rows),
        "initial_fullrun_execute_sync_ms": init_ms, "offline_all_candidate_execute_sync_total_ms": execute_sync_total_ms,
        "predictor_checkpoint": job.get("predictor_checkpoint_metadata"),
        "environment_before": env_before, "environment_after": env_after,
        "input_manifest_sha256": job.get("input_manifest_sha256"), "input_hashes": source_hashes,
        "reference_disagreement_rmse": float(job["reference_disagreement_rmse"]),
        "coverage_config_sha256": job["coverage_config_sha256"], "baseline_oracle_record_sha256": job["baseline_oracle_record_sha256"],
        "worker_sha256": sha256_file(Path(__file__).with_name("candidate_coverage.py").resolve()),
        "saved_outputs": [str(path.resolve()) for path in output_paths],
        "sample_outputs": [visual_sample["path"]] if visual_sample else [],
        "visual_sample": visual_sample,
        "artifact_sha256": {str(path.resolve()): sha256_file(path) for path in output_paths},
        "captured_utc": datetime.now(timezone.utc).isoformat(),
    }

    atomic_write_json(Path(job["out_path"]), summary)
    return summary
