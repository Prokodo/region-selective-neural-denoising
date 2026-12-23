import json
import os
from pathlib import Path
from typing import Any, cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from ...core.io import sha256_file, utc_now

from .confirmatory import (
    CONFIG_PATH,
    ROOT,
    all_experiment_entries as _all_experiment_entries,
    atomic_json as _atomic_json,
    compute_design_fingerprint as _design_fingerprint,
    latest_valid_streaming_records as _latest_valid_streaming_records,
    load_config as _load_config,
    output_root as _output_root,
    read_state as _read_state,
    load_registry as _registry,
    sequence_specs as _sequence_specs,
    write_csv as _write_csv,
    write_state as _write_state,
    long_entry_id,
    quality_names_from_config,
    short_dataset_ids,
)
from ...core.io import read_csv_dicts as _read_csv_rows



def _summary_quality_mode(record: dict) -> str:
    """Read the mode from current or legacy summary schema."""
    return str(record.get("quality_name") or record.get("quality_mode") or "HIGH").upper()


def _process_level_speedups(speed_rows: list[dict]) -> list[dict]:
    """Collapse dependent frame ratios within each independently launched process."""
    values: dict[tuple, list[float]] = {}

    for row in speed_rows:
        key = (
            row["dataset_id"],
            row["scene_id"],
            row["sequence_id"],
            row["quality_mode"],
            row["policy"],
            int(float(row["budget_regions"] or 1)),
            str(row["halo_each_side_pixels"]),
            int(float(row["replicate"])),
        )
        values.setdefault(key, []).append(float(row["paired_speedup"]))

    return [
        {
            "dataset_id": k[0],
            "scene_id": k[1],
            "sequence_id": k[2],
            "quality_mode": k[3],
            "policy": k[4],
            "budget_regions": k[5],
            "halo_each_side_pixels": k[6],
            "replicate": k[7],
            "process_median_paired_speedup": float(np.median(v)),
            "paired_frame_count": len(v),
            "timing_validity": "EXPLORATORY_WDDM",
        }
        for k, v in values.items()
    ]


def _matched_quality_latency_rows(
    quality_groups: dict,
    latency_groups: dict,
    speed_groups: dict,
) -> list[dict]:
    """Summarize quality and latency on an exact shared frame set per sequence/mode.

    The common set is the intersection across FullRUN and every executed
    regional policy/configuration group for that dataset, scene, trajectory,
    and OIDN mode. Regional halo="all" records are initialization-only and
    excluded. This prevents the initial cache frame or missing frames from
    changing the Pareto comparison between methods.
    """
    scopes: dict[tuple, dict[tuple, dict[int, dict]]] = {}

    for key, values in quality_groups.items():
        by_frame = {}

        for row in values:
            by_frame[int(row["frame"])] = row

        if by_frame:
            scopes.setdefault(key[:4], {})[key] = by_frame

    output = []

    for scope, config_groups in scopes.items():
        # Regional halo="all" rows represent the shared initialization image,
        # not an executed regional policy configuration.
        comparable_groups = {
            key: frames
            for key, frames in config_groups.items()
            if key[4] == "FullRUN" or key[6] != "all"
        }

        if not any(key[4] == "FullRUN" for key in comparable_groups):
            continue

        common_frames = set.intersection(*(set(frames) for frames in comparable_groups.values()))

        if not common_frames:
            continue

        frame_ids = sorted(common_frames)

        for key, by_frame in comparable_groups.items():
            rows = [by_frame[frame] for frame in frame_ids]
            rmse = [float(row["rmse"]) for row in rows if row.get("rmse") not in (None, "")]
            mse = [float(row["mse"]) for row in rows if row.get("mse") not in (None, "")]
            flip = [
                float(row["hdr_flip_mean"])
                for row in rows
                if row.get("hdr_flip_mean") not in (None, "")
            ]
            latency = latency_groups.get(key, [])
            speed = speed_groups.get(key, [])
            output.append(
                {
                    "dataset_id": key[0],
                    "scene_id": key[1],
                    "sequence_id": key[2],
                    "quality_mode": key[3],
                    "policy": key[4],
                    "budget_regions": key[5],
                    "halo_each_side_pixels": key[6],
                    "matched_frame_count": len(frame_ids),
                    "matched_frame_ids": ";".join(map(str, frame_ids)),
                    "mean_frame_rmse": float(np.mean(rmse)) if rmse else None,
                    "mean_frame_mse": float(np.mean(mse)) if mse else None,
                    "mean_hdr_flip": float(np.mean(flip)) if flip else None,
                    "hdr_flip_frame_count": len(flip),
                    "median_process_latency_ms": float(np.median(latency)) if latency else None,
                    "median_paired_speedup": float(np.median(speed)) if speed else None,
                    "process_replicates_for_latency": len(latency),
                    "pairing_basis": "intersection_of_FullRUN_and_all_executed_method_frames_excluding_initialization_only_rows",
                    "quality_validity": "VALIDATED_REFERENCE" if rmse else "MISSING",
                    "timing_validity": "EXPLORATORY_WDDM" if latency else "MISSING",
                }
            )

    return output


def _long_control_curve_groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Keep quality mode, policy, refresh budget, and halo as separate curves."""
    groups: dict[tuple, list[dict]] = {}

    for row in rows:
        key = (
            row.get("quality_mode", "HIGH"), row.get("policy"),
            int(float(row.get("budget_regions") or 1)),
            str(row.get("halo_each_side_pixels", "all"))
        )
        groups.setdefault(key, []).append(row)

    for values in groups.values():
        values.sort(key=lambda item: int(float(item["frame"])))

    return groups


def _validated_streaming_records(
    state: dict,
) -> tuple[list[dict], list[dict], list[dict]]:
    timing_sources, quality_sources, invalid_units = [], [], []
    # Keep the latest valid timed run and the latest valid quality-only replay
    # separately.  A metrics repair may be newer than the timed run, but must
    # never replace or suppress its latency record.  Earlier attempts remain
    # historical and are never counted twice.
    for unit_key, unit in state.get("units", {}).get("streaming", {}).items():
        chosen_base, chosen_quality_only = _latest_valid_streaming_records(unit.get("attempts", []))

        if chosen_base is None:
            invalid_units.append({"unit_key": unit_key, "validity": "INVALID_OR_INCOMPLETE"})
            continue

        selected_records = [chosen_base]

        if chosen_quality_only is not None:
            selected_records.append(chosen_quality_only)

        for chosen in selected_records:
            if chosen.get("parity_validation", {}).get("status") != "PASS":
                invalid_units.append({
                    "unit_key": unit_key,
                    "validity": "QUALITY_REPLAY_PARITY_FAILED" if chosen.get("analysis_only_quality")
                    else "PARITY_FAILED"
                })
                continue

            common = {
                "dataset_id": chosen["dataset_id"], "scene_id": chosen["scene_id"],
                "sequence_id": chosen["sequence_id"], "sequence_type": chosen["sequence_type"],
                "policy": chosen.get("policy"), "budget_regions": chosen.get("budget_regions"),
                "quality_mode": _summary_quality_mode(chosen), "replicate": int(chosen["replicate"]),
                "analysis_only_quality": bool(chosen.get("analysis_only_quality", False)),
                "validity": "VALIDATED_REFERENCE" if chosen.get("independent_reference_available") else "PROXY_ONLY",
                "timing_validity": "EXPLORATORY_WDDM"
            }
            timing_path, quality_path = Path(chosen["stage_log"]), Path(chosen["quality_log"])

            if not quality_path.is_file() or (not common["analysis_only_quality"] and not timing_path.is_file()):
                invalid_units.append({"unit_key": unit_key, "validity": "MISSING_RAW_TABLE"})
                continue

            if not common["analysis_only_quality"]:
                for raw in _read_csv_rows(timing_path):
                    row = dict(common)
                    row.update(raw)
                    row["quality_mode"] = common["quality_mode"]
                    row["source_summary"] = str((timing_path.parent / "summary.json").resolve())
                    row["source_summary_sha256"] = sha256_file(timing_path.parent / "summary.json")
                    timing_sources.append(row)

            for raw in _read_csv_rows(quality_path):
                row = dict(common)
                row.update(raw)
                row["quality_mode"] = common["quality_mode"]
                row["source_summary"] = str((quality_path.parent / "summary.json").resolve())
                row["source_summary_sha256"] = sha256_file(quality_path.parent / "summary.json")
                quality_sources.append(row)

    # Import only exact HIGH parent units that were individually hash-validated
    # before the extension started. Their original files remain in place.
    for key, reused in state.get("parent_reused", {}).get("units", {}).items():
        summary_path = Path(reused["summary_path"])

        if not summary_path.is_file() or sha256_file(summary_path) != reused.get("summary_sha256"):
            invalid_units.append({"unit_key": key, "validity": "PARENT_HASH_INVALID"})
            continue

        artifacts_valid = all(
            Path(path).is_file() and sha256_file(Path(path)) == digest
            for path, digest in reused.get("artifact_sha256", {}).items()
        )
        if not artifacts_valid:
            invalid_units.append({"unit_key": key, "validity": "PARENT_ARTIFACT_HASH_INVALID"})
            continue

        record = reused["record"]
        common = {
            "dataset_id": record["dataset_id"], "scene_id": record["scene_id"],
            "sequence_id": record["sequence_id"], "sequence_type": record["sequence_type"],
            "policy": record.get("policy"), "budget_regions": record.get("budget_regions"),
            "quality_mode": "HIGH", "replicate": int(record["replicate"]),
            "analysis_only_quality": False, "validity": "VALIDATED_REFERENCE",
            "timing_validity": "EXPLORATORY_WDDM", "reused_from_parent": True
        }

        for raw in _read_csv_rows(Path(record["stage_log"])):
            row = dict(common)
            row.update(raw)
            row["source_summary"] = str(summary_path.resolve())
            row["source_summary_sha256"] = sha256_file(summary_path)
            timing_sources.append(row)
        # The original reference RMSE/RGB MSE remain the quality source for HIGH.
        for raw in _read_csv_rows(Path(record["quality_log"])):
            row = dict(common)
            row.update(raw)
            row["source_summary"] = str(summary_path.resolve())
            row["source_summary_sha256"] = sha256_file(summary_path)
            quality_sources.append(row)

    return timing_sources, quality_sources, invalid_units


def _write_extension_figure(fig, stem: Path, source_csv: Path, metadata: dict) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []

    for suffix, kwargs in (
        (".pdf", {"metadata": {"Creator": "research.py"}}),
        (".svg", {"metadata": {"Date": None, "Creator": "research.py"}}),
        (".png", {"dpi": 300}),
    ):
        tmp = stem.with_name(f".{stem.name}.{os.getpid()}{suffix}")

        fig.savefig(tmp, format=suffix[1:], bbox_inches="tight", **kwargs)
        os.replace(tmp, stem.with_suffix(suffix))
        outputs.append(str(stem.with_suffix(suffix).resolve()))

    plt.close(fig)
    meta = {
        **metadata, "source_csv": str(source_csv.resolve()),
        "source_csv_sha256": sha256_file(source_csv),
        "figure_files": outputs, "figure_status": metadata.get("status", "VALIDATED_REFERENCE")
    }
    _atomic_json(stem.with_suffix(".metadata.json"), meta)
    return outputs


def _hf_hdr_flip_missing_count(summary_rows: list[dict]) -> tuple[int, int]:
    """Count missing HDR-FLIP frame values for the registered HFGeometry camera-cut groups."""
    groups = [row for row in summary_rows
              if row.get("scene_id") == "HFGeometry" and "camera_cut" in str(row.get("sequence_id", ""))]
    missing = 0

    for row in groups:
        try:
            expected = int(row.get("frame_count") or 0)
            actual = int(row.get("hdr_flip_frame_count") or 0)
        except (TypeError, ValueError):
            continue

        missing += max(0, expected - actual)

    return missing, len(groups)


def _reconcile_streaming_completion(
    state: dict,
    invalid_units: list[dict],
    valid_worker_process_count: int,
) -> bool:
    """Recover a stale RUNNING marker only when its final checkpoint and artifacts agree."""
    progress = state.get("progress", {})

    try:
        total = int(progress.get("total_units", -1))
        completed = int(progress.get("completed_units", -2))
        successful = int(progress.get("successful_units", -3))
        failed = int(progress.get("failed_units", -4))
    except (TypeError, ValueError):
        return False

    if (
        total <= 0
        or completed != total
        or successful != total
        or failed != 0
        or invalid_units
        or valid_worker_process_count != successful
    ):
        return False

    stage = state.setdefault("stages", {}).setdefault("streaming", {})

    if stage.get("status") == "COMPLETE":
        return False

    stage["status"] = "COMPLETE"
    stage["finished_utc"] = stage.get("finished_utc") or progress.get("updated_utc") or utc_now()
    stage["completion_reconciled_during_reporting"] = True
    stage["completion_reconciliation_evidence"] = {
        "progress_completed_units": completed,
        "progress_successful_units": successful,
        "progress_failed_units": failed,
        "validated_worker_process_summaries": valid_worker_process_count,
        "invalid_or_incomplete_units": len(invalid_units),
    }
    return True


def generate_dataset_completion_validation(
    config: dict | None = None,
    state: dict | None = None,
    registry: dict | None = None,
    quality_summary: list[dict] | None = None,
    *,
    timing_row_count: int | None = None,
    quality_row_count: int | None = None,
    valid_worker_process_count: int | None = None,
    invalid_unit_count: int | None = None,
) -> dict:
    """Write completion validation metadata for the six-scene extension."""
    config = config or _load_config()
    design_fingerprint = _design_fingerprint(config)
    state = state or _read_state(config)
    registry = registry or _registry(config)
    out = _output_root(config)
    reports_dir = out / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out / "tables" / "quality_frame_summary.csv"

    if quality_summary is None:
        quality_summary = _read_csv_rows(summary_path) if summary_path.is_file() else []

    missing_flip, flip_group_count = _hf_hdr_flip_missing_count(quality_summary)

    expected_short = [row for row in _sequence_specs(config) if len(row.get("frames", [])) == 16]
    expected_short_ids = {str(row["dataset_id"]) for row in expected_short}
    registered = registry.get("datasets", {})
    registered_short_ids = {dataset_id for dataset_id in expected_short_ids if dataset_id in registered}
    missing_short_ids = sorted(expected_short_ids - registered_short_ids)
    valid_fullrun = [row for row in quality_summary
                     if row.get("policy") == "FullRUN" and row.get("quality_validity") == "VALIDATED_REFERENCE"
                     and int(row.get("frame_count") or 0) == 16 and row.get("scene_id") and row.get("dataset_id")]
    main_trajectory_ids = sorted({str(row["dataset_id"]) for row in valid_fullrun})
    scene_ids = sorted({str(row["scene_id"]) for row in valid_fullrun})
    main_frames = 16 * len(main_trajectory_ids)
    static_entry = registered.get(long_entry_id(config), {})
    static_frame_count = len(static_entry.get("frames", []))

    if timing_row_count is None:
        timing_path = out / "tables" / "streaming_timing_samples.csv"
        timing_row_count = (
            max(
                0,
                sum(1 for _ in timing_path.open("r", encoding="utf-8-sig")) - 1,
            )
            if timing_path.is_file()
            else 0
        )

    if quality_row_count is None:
        quality_path = out / "tables" / "quality_frame_samples.csv"
        quality_row_count = (
            max(
                0,
                sum(1 for _ in quality_path.open("r", encoding="utf-8-sig")) - 1,
            )
            if quality_path.is_file()
            else 0
        )

    if valid_worker_process_count is None:
        valid_worker_process_count = int(state.get("progress", {}).get("successful_units", 0) or 0)

    if invalid_unit_count is None:
        invalid_unit_count = len(state.get("stages", {}).get("reporting", {}).get("invalid_units", []))

    protocol_status = ("COMPLETE" if not missing_short_ids and missing_flip == 0
                       else "PARTIALLY_COMPLETE_WITH_DOCUMENTED_FAILURE")

    metadata = {
        "schema": "dataset_completion_validation_v1",
        "experiment_id": config["experiment"]["id"],
        "design_fingerprint": design_fingerprint,
        "status": protocol_status,
        "main_trajectory_dataset_ids": main_trajectory_ids,
        "main_scene_ids": scene_ids,
        "planned_short_frames": 192,
        "validated_short_frames": main_frames,
        "registered_extension_short_dataset_ids": sorted(registered_short_ids),
        "missing_extension_short_dataset_ids": missing_short_ids,
        "static_control_frames": static_frame_count,
        "hf_geometry_camera_cut_hdr_flip_groups": flip_group_count,
        "hf_geometry_camera_cut_hdr_flip_missing_values": missing_flip,
        "quality_row_count": quality_row_count,
        "timing_row_count": timing_row_count,
        "valid_worker_process_count": valid_worker_process_count,
        "invalid_unit_count": invalid_unit_count,
        "dataset_registry_sha256": sha256_file(out / "datasets" / "dataset_registry.json"),
        "quality_summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
    }
    metadata_path = reports_dir / "dataset_completion_validation.metadata.json"
    _atomic_json(metadata_path, metadata)
    return {"status": protocol_status, "metadata_path": str(metadata_path.resolve()), "metadata": metadata}


def generate_extension_report() -> tuple[int, dict]:
    config = _load_config()
    design_fingerprint = _design_fingerprint(config)
    state = _read_state(config)
    entries, registry = _all_experiment_entries(config)
    timing_rows, quality_rows, invalid_units = _validated_streaming_records(state)
    out = _output_root(config)
    tables_dir, figures_dir, reports_dir = out / "tables", out / "figures", out / "reports"

    for folder in (tables_dir, figures_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    _write_csv(tables_dir / "streaming_timing_samples.csv", timing_rows)
    _write_csv(tables_dir / "quality_frame_samples.csv", quality_rows)
    _write_csv(tables_dir / "invalid_or_incomplete_units.csv", invalid_units)

    # Collapse to process-level summaries before comparing latency. Frames within
    # a process are repeated measures, not independent process replicates.
    process_values: dict[tuple, list[float]] = {}

    for row in timing_rows:
        try:
            if row.get("pipeline_latency_ms") in (None, "") or row.get("analysis_only_quality") in (True, "True"):
                continue

            halo = str(row.get("halo_each_side_pixels", "all"))
            key = (
                row["dataset_id"], row["scene_id"], row["sequence_id"], row["quality_mode"],
                row["policy"], int(float(row.get("budget_regions") or 1)), halo,
                int(float(row["replicate"]))
            )
            process_values.setdefault(key, []).append(float(row["pipeline_latency_ms"]))
        except (KeyError, ValueError, TypeError):
            continue

    process_medians = [{
        "dataset_id": k[0], "scene_id": k[1], "sequence_id": k[2],
        "quality_mode": k[3], "policy": k[4], "budget_regions": k[5],
        "halo_each_side_pixels": k[6], "replicate": k[7],
        "process_median_pipeline_latency_ms": float(np.median(v)),
        "process_frame_count": len(v), "timing_validity": "EXPLORATORY_WDDM"
    }
        for k, v in process_values.items()]
    _write_csv(tables_dir / "process_latency_medians.csv", process_medians)

    # Paired frame-level speedups use exact scene/trajectory/mode/frame/replicate
    # keys and never the ratio of independently pooled medians.
    full_by_key = {}

    for row in timing_rows:
        if row.get("policy") != "FullRUN":
            continue

        try:
            full_by_key[(
                row["dataset_id"], row["scene_id"], row["sequence_id"],
                row["quality_mode"], int(float(row["replicate"])),
                int(float(row["frame"]))
            )] = float(row["pipeline_latency_ms"])
        except (TypeError, ValueError, KeyError):
            pass

    speed_rows = []

    for row in timing_rows:
        if row.get("policy") == "FullRUN":
            continue

        try:
            key = (
                row["dataset_id"], row["scene_id"], row["sequence_id"],
                row["quality_mode"], int(float(row["replicate"])), int(float(row["frame"]))
            )
            base = full_by_key[key]
            val = float(row["pipeline_latency_ms"])
            speed_rows.append({
                "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
                "sequence_id": row["sequence_id"], "quality_mode": row["quality_mode"],
                "policy": row["policy"], "budget_regions": row["budget_regions"],
                "halo_each_side_pixels": row.get("halo_each_side_pixels"),
                "frame": row["frame"], "replicate": row["replicate"],
                "fullrun_pipeline_latency_ms": base, "regional_pipeline_latency_ms": val,
                "paired_speedup": base / val if val > 0 else None,
                "pairing_key": "dataset_id+scene_id+sequence_id+quality_mode+frame+replicate",
                "timing_validity": "EXPLORATORY_WDDM"
            })
        except (KeyError, TypeError, ValueError):
            continue

    _write_csv(tables_dir / "paired_streaming_speedups.csv", speed_rows)

    latency_groups: dict[tuple, list[float]] = {}

    for row in process_medians:
        key = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], row["quality_mode"],
            row["policy"], row["budget_regions"], row["halo_each_side_pixels"]
        )
        latency_groups.setdefault(key, []).append(row["process_median_pipeline_latency_ms"])
    # Frames within a process are repeated observations, not replicate units.
    process_speed_rows = _process_level_speedups(speed_rows)
    _write_csv(tables_dir / "process_paired_speedups.csv", process_speed_rows)
    speed_groups: dict[tuple, list[float]] = {}

    for row in process_speed_rows:
        key = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], row["quality_mode"],
            row["policy"], row["budget_regions"], row["halo_each_side_pixels"]
        )
        speed_groups.setdefault(key, []).append(float(row["process_median_paired_speedup"]))

    unique_worker_process_count = len({row.get("source_summary") for row in timing_rows if row.get("source_summary")})
    _reconcile_streaming_completion(state, invalid_units, unique_worker_process_count)

    # Quality values are frame samples from the independent PathTracer mean.
    # One replicate per deterministic policy is retained for quality; timing
    # repetitions do not create additional scene-level observations.
    quality_groups: dict[tuple, list[dict]] = {}

    for row in quality_rows:
        if row.get("analysis_only_quality") in (True, "True"):
            continue

        if (
            row.get("reference_kind") not in (None, "", "independent_pathtracer_monte_carlo_mean")
            and row.get("validity") != "VALIDATED_REFERENCE"
        ):
            continue

        try:
            frame = int(float(row["frame"]))
            rep = int(float(row["replicate"]))

            if rep != 1:
                continue

            halo = str(row.get("halo_each_side_pixels", "all"))
            key = (
                row["dataset_id"], row["scene_id"], row["sequence_id"],
                row.get("quality_mode", "HIGH"), row["policy"],
                int(float(row.get("budget_regions") or 1)), halo
            )
            normalized = dict(row)
            normalized["frame"] = frame
            quality_groups.setdefault(key, []).append(normalized)
        except (KeyError, TypeError, ValueError):
            continue

    # For imported HIGH runs, replace missing HDR-FLIP columns with the paired
    # analysis-only process's official FLIP measurements at the same frames.
    quality_index = {}

    for key, values in quality_groups.items():
        for row in values:
            idx = (key[0], key[3], key[4], key[5], str(row.get("halo_each_side_pixels", key[6])), row["frame"])
            quality_index[idx] = row

    for row in quality_rows:
        if row.get("analysis_only_quality") not in (True, "True"):
            continue

        try:
            k = (
                row["dataset_id"], row.get("quality_mode", "HIGH"), row["policy"],
                int(float(row.get("budget_regions") or 1)), str(row.get("halo_each_side_pixels", "all")),
                int(float(row["frame"]))
            )
            target = quality_index.get(k)

            if target is not None and row.get("hdr_flip_mean") not in (None, ""):
                target["hdr_flip_mean"] = row["hdr_flip_mean"]
                target["hdr_flip_parameters_json"] = row.get("hdr_flip_parameters_json")
                target["hdr_flip_source_summary"] = row.get("source_summary")
        except (KeyError, ValueError, TypeError):
            continue

    quality_summary = []
    quality_latency_rows = []

    for key, values in quality_groups.items():
        rmse = [float(x["rmse"]) for x in values if x.get("rmse") not in (None, "")]
        mse = [float(x["mse"]) for x in values if x.get("mse") not in (None, "")]
        flip = [float(x["hdr_flip_mean"]) for x in values if x.get("hdr_flip_mean") not in (None, "")]
        lkey = key
        latency_vals = latency_groups.get(lkey, [])
        speed_vals = speed_groups.get(lkey, [])
        summary = {
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "quality_mode": key[3], "policy": key[4], "budget_regions": key[5],
            "halo_each_side_pixels": key[6], "frame_count": len(values),
            "mean_frame_rmse": float(np.mean(rmse)) if rmse else None,
            "median_frame_rmse": float(np.median(rmse)) if rmse else None,
            "mean_frame_mse": float(np.mean(mse)) if mse else None,
            "mean_hdr_flip": float(np.mean(flip)) if flip else None,
            "hdr_flip_frame_count": len(flip),
            "median_process_latency_ms": float(np.median(latency_vals)) if latency_vals else None,
            "process_latency_p10_ms": float(np.percentile(latency_vals, 10)) if latency_vals else None,
            "process_latency_p90_ms": float(np.percentile(latency_vals, 90)) if latency_vals else None,
            "median_paired_speedup": float(np.median(speed_vals)) if speed_vals else None,
            "paired_speedup_p10": float(np.percentile(speed_vals, 10)) if speed_vals else None,
            "paired_speedup_p90": float(np.percentile(speed_vals, 90)) if speed_vals else None,
            "process_replicates_for_latency": len(latency_vals),
            "quality_validity": "VALIDATED_REFERENCE" if rmse else "MISSING",
            "timing_validity": "EXPLORATORY_WDDM" if latency_vals else "MISSING"
        }
        quality_summary.append(summary)
        quality_latency_rows.append(summary)

    _write_csv(tables_dir / "quality_latency_by_trajectory.csv", quality_latency_rows)
    _write_csv(tables_dir / "quality_frame_summary.csv", quality_summary)
    matched_quality_summary = _matched_quality_latency_rows(quality_groups, latency_groups, speed_groups)
    _write_csv(tables_dir / "quality_latency_matched_frame_summary.csv", matched_quality_summary)

    # Pair regional MSE/RMSE and HDR-FLIP against same-mode FullRUN frame by frame.
    full_quality = {}

    for row in quality_rows:
        if row.get("analysis_only_quality") in (True, "True"):
            continue

        try:
            if int(float(row.get("replicate", 0))) != 1:
                continue

            if row.get("policy") == "FullRUN":
                full_quality[(
                    row["dataset_id"], row.get("quality_mode", "HIGH"),
                    int(float(row["frame"]))
                )] = row
        except (KeyError, TypeError, ValueError):
            pass
    # Add complete frame source to paired deltas, preferring official FLIP
    # analysis-only records where needed.
    paired_quality = []

    for key, values in quality_groups.items():
        if key[4] == "FullRUN":
            continue

        for row in values:
            full = full_quality.get((key[0], key[3], int(row["frame"])))

            if not full:
                continue

            base_rmse = float(full["rmse"])
            base_flip = full.get("hdr_flip_mean")

            if base_flip in (None, ""):
                fkey = (key[0], key[3], "FullRUN", 1, "all", int(row["frame"]))
                candidate = quality_index.get(fkey)
                base_flip = candidate.get("hdr_flip_mean") if candidate else None

            paired_quality.append({
                "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
                "quality_mode": key[3], "policy": key[4], "budget_regions": key[5],
                "halo_each_side_pixels": key[6], "frame": row["frame"],
                "regional_rmse": float(row["rmse"]), "fullrun_rmse": base_rmse,
                "delta_rmse_vs_fullrun": float(row["rmse"]) - base_rmse,
                "regional_hdr_flip": row.get("hdr_flip_mean"), "fullrun_hdr_flip": base_flip,
                "delta_hdr_flip_vs_fullrun": (
                    float(row["hdr_flip_mean"]) - float(base_flip)
                    if isinstance(row.get("hdr_flip_mean"), (int, float, str))
                    and isinstance(base_flip, (int, float, str))
                    else None
                ),
                "quality_validity": "VALIDATED_REFERENCE"
            })

    _write_csv(tables_dir / "paired_quality_deltas.csv", paired_quality)

    # Compact article table: one descriptive row per scene/mode for the
    # predeclared Age/Motion K=1, halo-48 operating point. Each trajectory is
    # summarized first; dependent frames are not treated as replicates.
    delta_by_trajectory: dict[tuple, list[dict]] = {}

    for row in paired_quality:
        if (row.get("policy") != "AgeMotion" or int(float(row.get("budget_regions") or 0)) != 1
            or str(row.get("halo_each_side_pixels")) != "48"
            or row.get("dataset_id") == long_entry_id(config)):
            continue

        key = (row["scene_id"], row["sequence_id"], row["quality_mode"])
        delta_by_trajectory.setdefault(key, []).append(row)

    quality_by_scene_mode: dict[tuple, list[dict]] = {}

    for key, rows in delta_by_trajectory.items():
        rmse_delta = [float(row["delta_rmse_vs_fullrun"]) for row in rows
                      if row.get("delta_rmse_vs_fullrun") not in (None, "")]
        flip_delta = [float(row["delta_hdr_flip_vs_fullrun"]) for row in rows
                      if row.get("delta_hdr_flip_vs_fullrun") not in (None, "")]
        quality_by_scene_mode.setdefault((key[0], key[2]), []).append({
            "sequence_id": key[1],
            "mean_delta_rmse": float(np.mean(rmse_delta)) if rmse_delta else None,
            "mean_delta_hdr_flip": float(np.mean(flip_delta)) if flip_delta else None,
            "rmse_frame_count": len(rmse_delta), "hdr_flip_frame_count": len(flip_delta)
        })

    speed_by_trajectory: dict[tuple, list[float]] = {}

    for row in process_speed_rows:
        if (row.get("policy") != "AgeMotion" or int(float(row.get("budget_regions") or 0)) != 1
            or str(row.get("halo_each_side_pixels")) != "48"
            or row.get("dataset_id") == long_entry_id(config)):
            continue

        key = (row["scene_id"], row["sequence_id"], row["quality_mode"])
        speed_by_trajectory.setdefault(key, []).append(float(row["process_median_paired_speedup"]))

    speed_by_scene_mode: dict[tuple, list[dict]] = {}

    for key, values in speed_by_trajectory.items():
        speed_by_scene_mode.setdefault((key[0], key[2]), []).append(
            {"sequence_id": key[1], "median_process_paired_speedup": float(np.median(values))},
        )

    scene_quality_latency_rows = []

    for key, quality_trajectories in sorted(quality_by_scene_mode.items()):
        speed_trajectories = speed_by_scene_mode.get(key, [])
        speed_values = [row["median_process_paired_speedup"] for row in speed_trajectories]
        rmse_values = [
            row["mean_delta_rmse"]
            for row in quality_trajectories
            if row["mean_delta_rmse"] is not None
        ]
        flip_values = [
            row["mean_delta_hdr_flip"]
            for row in quality_trajectories
            if row["mean_delta_hdr_flip"] is not None
        ]
        scene_quality_latency_rows.append(
            {
                "scene_id": key[0],
                "quality_mode": key[1],
                "policy": "AgeMotion",
                "budget_regions": 1,
                "halo_each_side_pixels": 48,
                "trajectory_count": len(quality_trajectories),
                "quality_sequence_ids": ";".join(sorted(row["sequence_id"] for row in quality_trajectories)),
                "median_trajectory_paired_speedup": float(np.median(speed_values)) if speed_values else None,
                "speedup_min_trajectory": min(speed_values) if speed_values else None,
                "speedup_max_trajectory": max(speed_values) if speed_values else None,
                "median_trajectory_mean_delta_rmse": float(np.median(rmse_values)) if rmse_values else None,
                "min_trajectory_mean_delta_rmse": min(rmse_values) if rmse_values else None,
                "max_trajectory_mean_delta_rmse": max(rmse_values) if rmse_values else None,
                "rmse_trajectory_count": len(rmse_values),
                "median_trajectory_mean_delta_hdr_flip": float(np.median(flip_values)) if flip_values else None,
                "min_trajectory_mean_delta_hdr_flip": min(flip_values) if flip_values else None,
                "max_trajectory_mean_delta_hdr_flip": max(flip_values) if flip_values else None,
                "hdr_flip_trajectory_count": len(flip_values),
                "quality_validity": "VALIDATED_REFERENCE",
                "timing_validity": "EXPLORATORY_WDDM",
            }
        )

    scene_quality_latency_path = tables_dir / "extension_k1_h48_scene_summary.csv"
    _write_csv(scene_quality_latency_path, scene_quality_latency_rows)
    _atomic_json(
        tables_dir / "extension_k1_h48_scene_summary.metadata.json",
        {
            "status": "VALIDATED_REFERENCE_QUALITY_EXPLORATORY_WDDM_TIMING",
            "design_fingerprint": design_fingerprint,
            "independence": "frames and process repetitions are not independent scene replicates",
            "source_tables": {
                "paired_quality_deltas.csv": sha256_file(tables_dir / "paired_quality_deltas.csv"),
                "process_paired_speedups.csv": sha256_file(tables_dir / "process_paired_speedups.csv"),
            },
            "table_sha256": sha256_file(scene_quality_latency_path),
        },
    )

    figure_paths = []
    # 1: trajectory-specific quality-latency Pareto cloud; scene panels prevent
    # radiometrically incompatible errors from being pooled.
    for metric, label, stemname in (
        ("mean_frame_rmse", "Mean frame HDR RMSE", "quality_latency_rmse_pareto"),
        ("mean_hdr_flip", "Mean HDR-FLIP", "quality_latency_hdrflip_pareto"),
    ):
        usable = [row for row in matched_quality_summary if row.get("median_process_latency_ms") is not None
                  and row.get(metric) is not None and row.get("sequence_id") != long_entry_id(config)]

        if usable:
            scenes = sorted({r["scene_id"] for r in usable})
            fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), squeeze=False)
            axes = cast(Any, axes)
            colors = {"HIGH": "#2B6CB0", "BALANCED": "#D97706"}

            for ax, scene in zip(axes.flat, scenes):
                for row in [r for r in usable if r["scene_id"] == scene]:
                    marker = "o" if row["policy"] == "FullRUN" else "s"
                    ax.scatter(
                        row["median_process_latency_ms"],
                        row[metric],
                        color=colors.get(row["quality_mode"], "#666666"),
                        marker=marker,
                        alpha=0.75,
                        s=28,
                    )

                ax.set_title(scene)
                ax.set_xlabel("Pipeline latency (ms)")
                ax.set_ylabel(label)
                ax.grid(True, alpha=0.25)

            fig.suptitle(f"Scene-wise quality–latency operating points ({label})")
            legend_handles = [
                Line2D([], [], marker="o", linestyle="None", color=colors["HIGH"], label="HIGH"),
                Line2D([], [], marker="o", linestyle="None", color=colors["BALANCED"], label="BALANCED"),
                Line2D([], [], marker="o", linestyle="None", color="#333333", label="FullRUN"),
                Line2D([], [], marker="s", linestyle="None", color="#333333", label="Regional"),
            ]
            fig.legend(
                handles=legend_handles,
                loc="upper center",
                ncol=4,
                bbox_to_anchor=(0.5, 0.94),
                frameon=False,
                fontsize=8,
            )
            fig.tight_layout(rect=(0, 0, 1, 0.88))
            csv_path = tables_dir / f"{stemname}_source.csv"
            _write_csv(csv_path, usable)
            figure_paths.extend(
                _write_extension_figure(
                    fig,
                    figures_dir / stemname,
                    csv_path,
                    {
                        "status": "QUALITY_VALIDATED_REFERENCE_TIMING_EXPLORATORY_WDDM",
                        "metric": metric,
                        "scene_panels": scenes,
                        "point_unit": "scene-trajectory-method-mode",
                        "quality_latency_pairing": (
                            "intersection of frames available for FullRUN and all executed method/configuration groups "
                            "within each scene-trajectory-mode; initialization-only regional rows are excluded"
                        ),
                    },
                )
            )

    # 2: paired speedup distribution by scene, mode, refresh count and halo.
    if process_speed_rows:
        short_process_speed_rows = [row for row in process_speed_rows
                                    if row["dataset_id"] != long_entry_id(config)]
        trajectory_groups: dict[tuple, list[dict]] = {}

        for row in short_process_speed_rows:
            key = (
                row["dataset_id"], row["scene_id"], row["sequence_id"],
                row["quality_mode"], row["policy"], row["budget_regions"],
                row["halo_each_side_pixels"]
            )
            trajectory_groups.setdefault(key, []).append(row)

        trajectory_speed_summary = []

        for key, rows in trajectory_groups.items():
            values = [float(row["process_median_paired_speedup"]) for row in rows]
            trajectory_speed_summary.append({
                "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
                "quality_mode": key[3], "policy": key[4], "budget_regions": key[5],
                "halo_each_side_pixels": key[6],
                "median_process_paired_speedup": float(np.median(values)),
                "process_p10": float(np.percentile(values, 10)),
                "process_p90": float(np.percentile(values, 90)),
                "process_replicate_count": len(values),
                "paired_frame_count": sum(int(row["paired_frame_count"]) for row in rows),
                "timing_validity": "EXPLORATORY_WDDM"
            })

        _write_csv(tables_dir / "paired_speedup_trajectory_summary.csv", trajectory_speed_summary)

        scene_groups: dict[tuple, list[dict]] = {}

        for row in trajectory_speed_summary:
            key = (
                row["scene_id"], row["quality_mode"], row["policy"],
                row["budget_regions"], row["halo_each_side_pixels"]
            )
            scene_groups.setdefault(key, []).append(row)

        speed_summary = []

        for key, rows in scene_groups.items():
            trajectory_values = [float(row["median_process_paired_speedup"]) for row in rows]
            speed_summary.append({
                "scene_id": key[0], "quality_mode": key[1], "policy": key[2],
                "budget_regions": key[3], "halo_each_side_pixels": key[4],
                "median_paired_speedup": float(np.median(trajectory_values)),
                "trajectory_min": min(trajectory_values), "trajectory_max": max(trajectory_values),
                "trajectory_count": len(rows),
                "process_replicate_count": sum(int(row["process_replicate_count"]) for row in rows),
                "paired_frame_count": sum(int(row["paired_frame_count"]) for row in rows),
                "sequence_ids": ";".join(sorted(row["sequence_id"] for row in rows)),
                "timing_validity": "EXPLORATORY_WDDM"
            })

        _write_csv(tables_dir / "paired_speedup_scene_summary.csv", speed_summary)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
        axes = cast(Any, axes)
        colors = {"HIGH": "#2B6CB0", "BALANCED": "#D97706"}
        markers = {"AgeMotion": "o", "FeaturePredictor": "^"}
        scene_names = sorted({row["scene_id"] for row in speed_summary})

        for ax, scene in zip(axes.flat, scene_names):
            scene_rows = [row for row in speed_summary if row["scene_id"] == scene]
            labels, vals, lo, hi = [], [], [], []

            for row in scene_rows:
                labels.append((
                    f"{row['quality_mode'][0]}"
                    "/"
                    f"{row['policy'].replace('FeaturePredictor', 'FP').replace('AgeMotion', 'AM')}"
                    "/K"
                    f"{row['budget_regions']}"
                    "/H"
                    f"{row['halo_each_side_pixels']}"
                ))
                vals.append(row["median_paired_speedup"])
                lo.append(row["trajectory_min"])
                hi.append(row["trajectory_max"])

            x = np.arange(len(scene_rows))

            for index, row in enumerate(scene_rows):
                ax.errorbar(index, vals[index],
                    yerr=[[vals[index] - lo[index]], [hi[index] - vals[index]]],
                    fmt=markers.get(row["policy"], "o"), color=colors.get(row["quality_mode"], "#666666"),
                    capsize=2, markersize=4)

            ax.axhline(1.0, color="#A33", linestyle="--", linewidth=1)
            ax.set_title(scene)
            ax.set_xticks(x, labels, rotation=75, ha="right", fontsize=5.5)
            ax.grid(True, axis="y", alpha=0.25)

        fig.supxlabel("Mode / policy / refresh budget / halo")
        fig.supylabel("Paired FullRUN / regional pipeline latency")
        fig.suptitle("Streaming speedup by scene; ranges show trajectory medians")
        fig.tight_layout()
        figure_paths.extend(
            _write_extension_figure(
                fig,
                figures_dir / "streaming_speedup_by_scene",
                tables_dir / "paired_speedup_scene_summary.csv",
                {
                    "status": "EXPLORATORY_WDDM",
                },
            )
        )

    # 3: HDR-FLIP operating point by policy, quality mode and halo.
    flip_rows = [row for row in quality_summary if row.get("mean_hdr_flip") is not None
                 and row.get("policy") in ("AgeMotion", "FeaturePredictor")
                 and str(row.get("halo_each_side_pixels")) in ("48", "96")]
    _write_csv(tables_dir / "hdr_flip_by_trajectory.csv", flip_rows)

    if flip_rows:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), squeeze=False)
        axes = cast(Any, axes)

        for ax, scene in zip(axes.flat, sorted({r["scene_id"] for r in flip_rows})):
            rows = [r for r in flip_rows if r["scene_id"] == scene]

            for mode, color in (("HIGH", "#2B6CB0"), ("BALANCED", "#D97706")):
                subset = [r for r in rows if r["quality_mode"] == mode]

                for row in subset:
                    policy = row["policy"]
                    halo = str(row["halo_each_side_pixels"])
                    policy_offset = {"AgeMotion": -0.07, "FeaturePredictor": 0.07}[policy]
                    halo_offset = -0.025 if halo == "48" else 0.025
                    marker = "o" if policy == "AgeMotion" else "^"
                    ax.scatter(float(row["budget_regions"]) + policy_offset + halo_offset,
                        float(row["mean_hdr_flip"]), marker=marker,
                        facecolors=color if halo == "48" else "none",
                        edgecolors=color, alpha=0.8, s=28)

            ax.set_title(scene)
            ax.set_xlabel("Refresh budget K")
            ax.set_ylabel("HDR-FLIP")
            ax.set_xticks([1, 4, 8])
            ax.grid(True, alpha=0.25)

        legend_handles = [
            Line2D([], [], marker="o", linestyle="None", color="#2B6CB0", label="HIGH"),
            Line2D([], [], marker="o", linestyle="None", color="#D97706", label="BALANCED"),
            Line2D([], [], marker="o", linestyle="None", color="#333333", label="Age/Motion"),
            Line2D([], [], marker="^", linestyle="None", color="#333333", label="FeaturePredictor"),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                markerfacecolor="#777777",
                markeredgecolor="#333333",
                label="Halo 48",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                markerfacecolor="none",
                markeredgecolor="#333333",
                label="Halo 96",
            ),
        ]
        fig.suptitle("HDR-FLIP by refresh budget, method, halo, and OIDN mode")
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=3,
            frameon=False,
            fontsize=7.5,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        figure_paths.extend(_write_extension_figure(fig, figures_dir / "hdr_flip_by_scene_budget",
                                                         tables_dir / "hdr_flip_by_trajectory.csv",
            {
                "status": "VALIDATED_REFERENCE", "metric": "NVlabs HDR-FLIP 1.7; descriptive, no acceptance threshold",
                "encodings": {"color": "OIDN mode", "marker": "policy", "face_fill": "halo 48 filled, halo 96 open"}
            }))

    # 4: long static control, plotted by actual sequence frame only.
    long_rows = [
        {key: value for key, value in row.items() if key != "source_summary"}
        for row in quality_rows
        if row.get("dataset_id") == long_entry_id(config)
           and int(float(row.get("replicate", 0))) == 1
           and row.get("analysis_only_quality") not in (True, "True")
    ]
    _write_csv(tables_dir / "long_control_quality_time_series.csv", long_rows)

    if long_rows:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
        metrics = (
            ("HIGH", "rmse", "HIGH HDR RMSE"),
            ("BALANCED", "rmse", "BALANCED HDR RMSE"),
            ("HIGH", "hdr_flip_mean", "HIGH HDR-FLIP"),
            ("BALANCED", "hdr_flip_mean", "BALANCED HDR-FLIP")
        )
        policy_colors = {"FullRUN": "#222222", "AgeMotion": "#2B6CB0", "FeaturePredictor": "#D97706"}
        halo_styles = {"48": "-", "96": "--", "all": "-"}
        budget_markers = {1: "o", 4: "s", 8: "^"}
        legend_handles, legend_labels = [], []
        for ax, (mode, metric, axis_label) in zip(axes.flat, metrics):
            mode_rows = [r for r in long_rows if r.get("quality_mode", "HIGH") == mode]
            groups = _long_control_curve_groups(mode_rows)

            for (_, policy, budget, halo), subset in sorted(groups.items()):
                if any(row.get(metric) in (None, "") for row in subset):
                    continue

                label = ("FullRUN" if policy == "FullRUN"
                         else f"{policy} K{budget} H{halo}")
                line_style = halo_styles.get(halo, "-")
                marker = None if policy == "FullRUN" else budget_markers.get(budget)
                line = ax.plot([int(float(r["frame"])) for r in subset],
                    [float(r[metric]) for r in subset], label=label,
                    color=policy_colors.get(policy, "#666666"),
                    linestyle=line_style, linewidth=1.1, marker=marker,
                    markersize=2.5, markevery=8)[0]

                if ax is axes.flat[0]:
                    legend_handles.append(line)
                    legend_labels.append(label)

            ax.set_title(axis_label)
            ax.set_ylabel(axis_label)
            ax.grid(True, alpha=0.25)

        axes[1, 0].set_xlabel("Frame")
        axes[1, 1].set_xlabel("Frame")
        fig.suptitle("Static 64-frame control: quality over time; modes and refresh settings separated")
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=3,
            fontsize=6.5,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.84))
        figure_paths.extend(_write_extension_figure(fig, figures_dir / "long_control_cache_stability",
                                                         tables_dir / "long_control_quality_time_series.csv",
            {
                "status": "VALIDATED_REFERENCE", "dataset_id": long_entry_id(config),
                "unit": "single control trajectory; frames are dependent",
                "grouping": "quality mode, policy, and halo are separate curves"
            }))

    expected_short_units = (
        len(short_dataset_ids(config))
        * len(quality_names_from_config(config))
        * 5
        * int(config["oidn"]["process_repetitions"])
    )
    # Parent High arms contribute four policies for the six existing trajectories;
    # FeaturePredictor is rerun with six-scene LOSO models.
    valid_fresh = {(r["dataset_id"], r["quality_mode"], r["policy"], int(r["budget_regions"]), int(r["replicate"]))
                   for r in process_medians}
    status = state.get("stages", {}).get("streaming", {}).get("status", "NOT_RUN")
    coverage = state.get("stages", {}).get("dataset_coverage", {})
    missing_dataset_ids = list(coverage.get("missing_dataset_ids", []))
    data_complete = coverage.get("status") == "COMPLETE" and not missing_dataset_ids

    if status == "COMPLETE" and not invalid_units and data_complete:
        overall = "VALIDATED_REFERENCE_QUALITY_EXPLORATORY_TIMING"
    elif status == "COMPLETE" and not invalid_units:
        overall = "VALIDATED_REFERENCE_QUALITY_EXPLORATORY_TIMING_PARTIAL_DATASET"
    else:
        overall = "INCOMPLETE_OR_INVALID_UNITS_PRESENT"

    completion_report = generate_dataset_completion_validation(
        config, state, registry, quality_summary,
        timing_row_count=len(timing_rows), quality_row_count=len(quality_rows),
        valid_worker_process_count=unique_worker_process_count,
        invalid_unit_count=len(invalid_units))
    manifest = {
        "schema": "final_extension_experiment_manifest_v1",
        "experiment_id": config["experiment"]["id"], "design_fingerprint": design_fingerprint,
        "configuration_path": CONFIG_PATH.relative_to(ROOT).as_posix(),
        "configuration_sha256": sha256_file(CONFIG_PATH),
        "generated_utc": utc_now(), "streaming_stage_status": status,
        "data_registry_sha256": (
            sha256_file(out / "datasets" / "dataset_registry.json")
            if (out / "datasets" / "dataset_registry.json").is_file()
            else None
        ),
        "quality_row_count": len(quality_rows), "timing_row_count": len(timing_rows),
        "worker_process_summary_count": unique_worker_process_count,
        "process_configuration_median_count": len(process_medians), "paired_speedup_row_count": len(speed_rows),
        "invalid_units": invalid_units, "parent_reuse_count": len(state.get("parent_reused", {}).get("units", {})),
        "dataset_completion_metadata_path": completion_report["metadata_path"],
        "dataset_completion_metadata_sha256": sha256_file(Path(completion_report["metadata_path"])),
        "figures": figure_paths, "tables": [str(p.resolve()) for p in sorted(tables_dir.glob("*.csv"))],
        "timing_validity": "EXPLORATORY_WDDM_OTHER_GPU_CONTEXTS_OBSERVED",
        "quality_validity": "VALIDATED_REFERENCE_WHERE_FLAGGED"
    }
    manifest_path = reports_dir / "experiment_manifest.json"
    _atomic_json(manifest_path, manifest)
    metadata_path = Path(completion_report["metadata_path"])
    state["stages"]["reporting"] = {
        "status": "COMPLETE", "finished_utc": utc_now(),
        "manifest_path": str(manifest_path.resolve()),
        "quality_rows": len(quality_rows), "timing_rows": len(timing_rows), "figure_count": len(figure_paths)
    }
    state["stages"]["dataset_completion_validation"] = {
        "status": completion_report["status"], "metadata_path": str(metadata_path.resolve()),
        "finished_utc": utc_now()
    }
    _write_state(config, state)
    result = {
        "status": overall, "manifest": str(manifest_path.resolve()),
        "completion_metadata": completion_report["metadata_path"],
        "tables_dir": str(tables_dir.resolve()), "figures_dir": str(figures_dir.resolve()),
        "quality_rows": len(quality_rows), "timing_rows": len(timing_rows),
        "worker_process_summaries": unique_worker_process_count,
        "process_configuration_medians": len(process_medians), "paired_speedup_rows": len(speed_rows),
        "invalid_units": len(invalid_units), "figures": len(figure_paths)
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if status == "COMPLETE" else 2), result
