import csv
import hashlib
import io
import os
from pathlib import Path

import numpy as np

from ..core.io import atomic_write_bytes
from ..data.geometry import Rect, Region
from ..denoising.oidn_capi import DefaultDeviceOIDN
def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _rect_key(rect: Rect) -> tuple[int, int, int, int]:
    return rect.x, rect.y, rect.width, rect.height


def _regions(rows: list[dict]) -> list[Region]:
    return [
        Region(
            int(row["region_id"]),
            Rect(*map(int, row["input_rect"])),
            Rect(*map(int, row["core_rect"])),
        )
        for row in rows
    ]


def _crop_arrays(arrays: dict[str, np.ndarray], rect: Rect) -> dict[str, np.ndarray]:
    return {
        name: value[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]
        for name, value in arrays.items()
    }


def _core_pair(
    output: np.ndarray,
    reference: np.ndarray,
    region: Region,
) -> tuple[np.ndarray, np.ndarray]:
    core, inp = region.core_rect, region.input_rect
    local_x, local_y = core.x - inp.x, core.y - inp.y
    run = output[local_y:local_y + core.height, local_x:local_x + core.width]
    ref = reference[core.y:core.y + core.height, core.x:core.x + core.width]
    if run.shape != ref.shape:
        raise ValueError(
            f"Region output and reference core mismatch for {region.region_id}: {run.shape} vs {ref.shape}",
        )

    return run.astype(np.float64), ref.astype(np.float64)


def _mse(left: np.ndarray, right: np.ndarray) -> float:
    difference = left.astype(np.float64) - right.astype(np.float64)
    return float(np.mean(difference * difference, dtype=np.float64))


def _run_single_oidn(
    device: DefaultDeviceOIDN,
    arrays: dict[str, np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, float]:
    filt, buffer, _, _ = device.make_filter(arrays["color"], arrays["albedo"], arrays["normal"])
    elapsed_ms = float(device.execute_group([filt]))
    return device.read_output(buffer, width, height), elapsed_ms


def _weighted_oracle(
    gain_by_id: dict[int, float],
    area_by_id: dict[int, int],
    budget: int,
) -> list[int]:
    return sorted(
        gain_by_id,
        key=lambda region_id: (
            -gain_by_id[region_id] * area_by_id[region_id],
            region_id,
        ),
    )[:budget]


def _at_most_oracle(
    gain_by_id: dict[int, float],
    area_by_id: dict[int, int],
    budget: int,
) -> list[int]:
    return [
        region_id
        for region_id in _weighted_oracle(gain_by_id, area_by_id, len(gain_by_id))
        if gain_by_id[region_id] > 0
    ][:budget]


def _mse_after_updates(
    base_mse: float,
    gain_by_id: dict[int, float],
    area_by_id: dict[int, int],
    selected: list[int],
    frame_pixels: int,
) -> float:
    return max(
        0.0,
        base_mse - sum((gain_by_id[region_id] * area_by_id[region_id] for region_id in selected)) / frame_pixels,
    )


def _stable_seed(seed: int, *parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()
    return (int(seed) + int(digest[:8], 16)) % (2**32)


def _event_phase(sequence_id: str, frame: int, transition_frame: int, input_change: float) -> str:
    if "cut" in sequence_id.lower():
        if frame < transition_frame:
            return "pre_cut_static" if input_change <= 1e-6 else "pre_cut_motion"

        if frame == transition_frame:
            return "camera_cut"

        if frame <= transition_frame + 3:
            return "post_cut_frames_1_to_3"

        return "post_cut_frames_4_plus"

    return "static_no_cut" if input_change <= 1e-6 else "continuous_motion_no_cut"


def _save_heatmap_data(path: Path, error_map: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, reuse_error_mse=error_map.astype(np.float32))
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _save_visual_sample(path: Path, images: dict[str, np.ndarray]) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{name: np.asarray(image, dtype=np.float32) for name, image in images.items()})
    atomic_write_bytes(path, buffer.getvalue())


def _save_quality_limit_maps(path: Path, arrays: dict[str, np.ndarray]) -> None:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{name: np.asarray(value) for name, value in arrays.items()})
    atomic_write_bytes(path, buffer.getvalue())


def _quality_error_decomposition(
    e_reuse: float,
    e_perfect_support: float,
    e_perfect_k: float,
    e_oidn_oracle_k: float,
    e_policy_k: float,
) -> dict[str, float]:
    """Return nested lower-bound increments, rejecting inconsistent ordering."""
    components = (
        e_perfect_support,
        e_perfect_k - e_perfect_support,
        e_oidn_oracle_k - e_perfect_k,
        e_policy_k - e_oidn_oracle_k,
    )
    tolerance = 1e-10 * max(1.0, abs(e_reuse))

    if any(value < -tolerance for value in components):
        raise ValueError(f"Quality limit decomposition is not ordered: {components}")

    support, quota, residual, decision = (max(0.0, float(value)) for value in components)
    if abs((support + quota + residual) - e_oidn_oracle_k) > tolerance:
        raise ValueError("Support, quota, and OIDN residual components do not reconstruct the oracle error")

    if abs(support + quota + residual + decision - e_policy_k) > tolerance:
        raise ValueError("Quality error components do not reconstruct the policy error")

    return {
        "support_error_MSE": support,
        "refresh_budget_increment_MSE": quota,
        "oidn_residual_increment_MSE": residual,
        "policy_decision_increment_MSE": decision,
        "reconstruction_abs_error_MSE": abs(support + quota + residual + decision - e_policy_k),
    }


def _compose_region_patch(
    base: np.ndarray,
    regions: dict[int, Region],
    patch_cores: dict[int, np.ndarray],
    selected_ids: list[int],
) -> np.ndarray:
    result = np.array(base, copy=True)
    height, width = result.shape[:2]
    if result.ndim != 3 or result.shape[2] != 3:
        raise ValueError("A regional patch base must be an HxWx3 RGB image")

    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("A region selection contains duplicate IDs")

    occupied = np.zeros((height, width), dtype=np.uint8)
    for region_id in selected_ids:
        if region_id not in regions or region_id not in patch_cores:
            raise ValueError(f"Selected region {region_id} has no registered geometry or patch")

        core = regions[region_id].core_rect
        ys, xs = slice(core.y, core.y + core.height), slice(core.x, core.x + core.width)
        if core.x < 0 or core.y < 0 or core.x + core.width > width or core.y + core.height > height:
            raise ValueError(f"Region {region_id} core is outside the base image")

        if occupied[ys, xs].any():
            raise ValueError("Selected region output cores overlap")

        patch = np.asarray(patch_cores[region_id])

        if patch.shape != (core.height, core.width, 3) or not np.isfinite(patch).all():
            raise ValueError(f"Region {region_id} patch core shape or values are invalid")

        result[ys, xs] = patch.astype(result.dtype, copy=False)
        occupied[ys, xs] = 1

    return result


def _derive_fullpatch_metrics_from_halo96(
    region_rows: list[dict],
    halo_rows: list[dict],
    state_rows: list[dict],
    frames: list[int],
    reference_ids: set[str],
    grid: dict[int, Region],
    frame_pixels: int,
) -> tuple[list[dict], dict[tuple[int, str], float], int]:
    """Reuse hash-validated halo-96 core MSEs only when saved checks prove exact FullRUN equality."""
    measured_frames = set(frames[1:])
    halo_error: dict[tuple[int, int], list[float]] = {}
    expected_core_keys = {(frame, region_id) for frame in measured_frames for region_id in grid}
    for row in halo_rows:
        if str(row.get("halo_each_side_pixels")) != "96":
            continue

        key = (int(row["frame"]), int(row["region_id"]))
        halo_error.setdefault(key, []).append(float(row["regional_vs_fullrun_MSE"]))

    if set(halo_error) != expected_core_keys:
        raise ValueError("Saved halo-96 comparison does not cover each measured frame/core exactly once")

    if any(len(values) != 1 or values[0] != 0.0 for values in halo_error.values()):
        raise ValueError("Saved halo-96 comparisons do not prove exact pixelwise agreement with FullRUN")

    regional_values: dict[tuple[int, str, int], list[tuple[float, dict]]] = {}

    for row in region_rows:
        if (
            str(row.get("coverage_set")) != "full_grid"
            or str(row.get("halo_each_side_pixels")) != "96"
            or int(row["frame"]) not in measured_frames
            or str(row.get("reference_variant")) not in reference_ids
        ):
            continue

        key = (int(row["frame"]), str(row["reference_variant"]), int(row["region_id"]))
        regional_values.setdefault(key, []).append((float(row["run_region_MSE"]), row))

    global_values: dict[tuple[int, str], set[float]] = {}

    for row in state_rows:
        if (
            str(row.get("coverage_set")) != "full_grid"
            or str(row.get("halo_each_side_pixels")) != "96"
            or int(row["frame"]) not in measured_frames
            or str(row.get("reference_variant")) not in reference_ids
        ):
            continue

        key = (int(row["frame"]), str(row["reference_variant"]))
        global_values.setdefault(key, set()).add(float(row["E_FULLRUN_MSE"]))

    expected_metric_keys = {
        (frame, reference_id, region_id)
        for frame in measured_frames
        for reference_id in reference_ids
        for region_id in grid
    }

    if set(regional_values) != expected_metric_keys:
        raise ValueError("Saved halo-96 regional metrics do not cover every measured frame/reference/core")

    expected_global_keys = {
        (frame, reference_id)
        for frame in measured_frames
        for reference_id in reference_ids
    }

    if set(global_values) != expected_global_keys or any(
        len(values) != 1 for values in global_values.values()
    ):
        raise ValueError("Saved FullRUN global metrics are missing or inconsistent across shared states")

    output_rows = []
    reconstructed_globals = {}

    for frame, reference_id in sorted(expected_global_keys):
        weighted_sum = 0.0

        for region_id, region in sorted(grid.items()):
            values = regional_values[(frame, reference_id, region_id)]
            mse_values = {value for value, _ in values}

            if len(mse_values) != 1:
                raise ValueError("Halo-96 core metrics differ across cache schedules for the same frame")

            mse = next(iter(mse_values))
            source_row = values[0][1]
            core = region.core_rect
            expected_geometry = (core.x, core.y, core.width, core.height)
            source_geometry = tuple(
                int(source_row[key]) for key in ("core_x", "core_y", "core_width", "core_height")
            )

            if source_geometry != expected_geometry:
                raise ValueError("Saved halo-96 core geometry differs from the frozen full grid")

            weighted_sum += region.core_pixels * mse / frame_pixels
            output_rows.append(
                {
                    "frame": frame,
                    "reference_variant": reference_id,
                    "region_id": region_id,
                    "core_x": core.x,
                    "core_y": core.y,
                    "core_width": core.width,
                    "core_height": core.height,
                    "core_pixels": region.core_pixels,
                    "fullpatch_core_MSE": mse,
                    "fullrun_global_MSE": next(iter(global_values[(frame, reference_id)])),
                    "fullpatch_source": "hash_validated_halo96_exact_match_to_FullRUN",
                    "direct_current_fullrun_core_MSE": "",
                }
            )

        saved_global = next(iter(global_values[(frame, reference_id)]))
        tolerance = 1e-10 * max(1.0, abs(saved_global))
        if abs(weighted_sum - saved_global) > tolerance:
            raise ValueError("Halo-96 core errors do not reconstruct the saved FullRUN global MSE")

        reconstructed_globals[(frame, reference_id)] = weighted_sum

    return output_rows, reconstructed_globals, len(halo_error)
