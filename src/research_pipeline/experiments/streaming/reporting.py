import csv
import json
import math
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    plt = None

from ...core.io import atomic_write_json, sha256_file
from ...denoising.native_runtime import read_pfm

from ...core.checkpoints import valid_attempt as _valid_attempt


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    tmp = path.with_name(f".{path.name}.tmp")

    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")

        if fields:
            writer.writeheader()
            writer.writerows(rows)

        stream.flush()

    tmp.replace(path)


def _num(value, default=None):
    try:
        if value in (None, "", "None", "null"):
            return default

        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _snapshot_fields(value) -> dict:
    try:
        snapshot = json.loads(value) if isinstance(value, str) else value

        if not isinstance(snapshot, dict):
            return {}

        fields = [part.strip() for part in str(snapshot.get("gpu_csv", "")).split(",")]

        if len(fields) < 10:
            return {}

        return {
            "gpu_model": fields[0], "driver_version": fields[1], "driver_model": fields[2],
            "pstate": fields[3], "utilization_gpu_percent": _num(fields[4]),
            "temperature_c": _num(fields[5]), "graphics_clock_mhz": _num(fields[6]),
            "throttle_reasons": fields[7], "power_w": _num(fields[8]), "memory_used_mb": _num(fields[9])
        }
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _warmup_total_ms(first_frame: dict) -> float | None:
    total = _num(first_frame.get("warmup_total_wall_ms"))

    if total is not None:
        return total

    groups = first_frame.get("warmup_groups", first_frame.get("warmup", []))

    if isinstance(groups, str):
        try:
            groups = json.loads(groups)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    if not isinstance(groups, list):
        return None

    values = [_num(group.get("warmup_wall_ms")) for group in groups if isinstance(group, dict)]
    values = [value for value in values if value is not None]
    return float(sum(values)) if values else None


def _record_attempts(exp_dir: Path, design_fingerprint: str) -> list[tuple[str, dict, dict]]:

    state_path = exp_dir / "checkpoints" / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    result = []

    for unit_key, unit in state.get("units", {}).items():
        if not unit_key.startswith("streaming_feasibility:"):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if not _valid_attempt(attempt, attempt.get("fingerprint", "")):
                continue

            record_path = Path(attempt["record_path"])
            record = json.loads(record_path.read_text(encoding="utf-8"))

            if record.get("status") != "COMPLETE" or record.get("design_fingerprint") != design_fingerprint:
                continue

            result.append((unit_key.split(":", 1)[1], record, attempt))
            break

    return result


def _sample_map(record: dict) -> dict[str, Path]:
    return {Path(path).name: Path(path) for path in record.get("sample_outputs", [])
            if Path(path).is_file()}


def _lifecycle_pairs(records: list[tuple[str, dict, dict]]) -> list[dict]:
    record_map = {unit_key: record for unit_key, record, _ in records}
    pairs = []

    for unit_key, record, _attempt in records:
        if record.get("replay_mode") != "actual_streaming" or record.get("lifecycle") != "existing":
            continue

        counterpart_key = unit_key.replace("actual_existing_", "actual_persistent_", 1)
        counterpart = record_map.get(counterpart_key)

        if counterpart is None:
            continue

        lhs_actions = _read_csv(Path(record["action_log"]))
        rhs_actions = _read_csv(Path(counterpart["action_log"]))
        lhs_action = {(int(row["frame"]), str(row["halo_each_side_pixels"])):
                          str(row["selected_region_ids"]) for row in lhs_actions}
        rhs_action = {(int(row["frame"]), str(row["halo_each_side_pixels"])):
                          str(row["selected_region_ids"]) for row in rhs_actions}
        actions_match = lhs_action == rhs_action
        lhs_samples, rhs_samples = _sample_map(record), _sample_map(counterpart)
        common = sorted(set(lhs_samples) & set(rhs_samples))
        mismatch = False
        max_abs = 0.0
        paired_sq = 0.0
        paired_count = 0
        sample_comparisons = []

        for name in common:
            left, right = read_pfm(lhs_samples[name]), read_pfm(rhs_samples[name])
            equal = left.shape == right.shape and bool(np.array_equal(left, right))

            if left.shape != right.shape:
                mismatch = True
                sample_comparisons.append(
                    {"sample": name, "bitwise_equal": False, "max_abs_difference": None, "paired_mse": None},
                )
                continue

            delta = left.astype(np.float64) - right.astype(np.float64)
            this_max = float(np.max(np.abs(delta))) if delta.size else 0.0
            this_sse = float(np.sum(delta * delta))
            max_abs = max(max_abs, this_max)
            paired_sq += this_sse
            paired_count += int(delta.size)
            mismatch = mismatch or not equal
            sample_comparisons.append({
                "sample": name, "bitwise_equal": equal,
                "max_abs_difference": this_max,
                "paired_mse": float(np.mean(delta * delta)) if delta.size else 0.0
            })

        pairs.append({
            "existing_unit": unit_key, "persistent_unit": counterpart_key,
            "dataset_id": record.get("dataset_id"), "scene_id": record.get("scene_id"),
            "sequence_id": record.get("sequence_id"), "policy": record.get("policy"),
            "budget_regions": record.get("budget_regions"),
            "replicate": record.get("replicate"), "actions_match": actions_match,
            "common_sample_count": len(common), "bitwise_equal": not mismatch and bool(common),
            "max_abs_difference": max_abs,
            "pooled_sample_mse": paired_sq / max(paired_count, 1),
            "sample_comparisons": json.dumps(sample_comparisons, separators=(",", ":"))
        })

    return pairs


def _flatten(
    records: list[tuple[str, dict, dict]],
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    timing, quality, actions, processes = [], [], [], []

    for unit_key, record, attempt in records:
        for row in _read_csv(Path(record.get("stage_log", ""))):
            timing.append({
                **row, "unit_key": unit_key,
                "attempt_id": attempt["attempt_id"],
                "process_id": record.get("pid"),
                "parity_status": record.get("parity_validation", {}).get("status")
            })

        for row in _read_csv(Path(record.get("quality_log", ""))):
            quality.append(
                {
                    **row,
                    "unit_key": unit_key,
                    "attempt_id": attempt["attempt_id"],
                    "reference_kind": record.get("reference_kind"),
                },
            )

        for row in _read_csv(Path(record.get("action_log", ""))):
            actions.append({**row, "unit_key": unit_key, "attempt_id": attempt["attempt_id"]})

        first = record.get("first_frame", {})
        processes.append({
            "unit_key": unit_key, "attempt_id": attempt["attempt_id"],
            "dataset_id": record.get("dataset_id"), "scene_id": record.get("scene_id"),
            "sequence_id": record.get("sequence_id"), "sequence_type": record.get("sequence_type"),
            "replay_mode": record.get("replay_mode"), "lifecycle": record.get("lifecycle"),
            "policy": record.get("policy"), "budget_regions": record.get("budget_regions"),
            "replicate": record.get("replicate"), "pid": record.get("pid"),
            "first_frame_pipeline_ms": first.get("first_frame_pipeline_ms"),
            "first_frame_total_with_device_setup_ms": first.get("first_frame_total_with_device_setup_ms"),
            "device_setup_wall_ms": first.get("device_setup_wall_ms"),
            "cuda_stream_setup_wall_ms": first.get("cuda_stream_setup_wall_ms"),
            "warmup": json.dumps(first.get("warmup_groups", first.get("warmup", [])), separators=(",", ":")),
            "warmup_total_wall_ms": _warmup_total_ms(first),
            "parity_status": record.get("parity_validation", {}).get("status"),
            "parity_sample_count": record.get("parity_validation", {}).get("sample_count"),
            "environment_classification": record.get("environment", {}).get("classification"),
            "gpu_before": json.dumps(record.get("gpu_snapshots", {}).get("before", {}), separators=(",", ":")),
            "gpu_midway": json.dumps(record.get("gpu_snapshots", {}).get("midway", {}), separators=(",", ":")),
            "gpu_after": json.dumps(record.get("gpu_snapshots", {}).get("after", {}), separators=(",", ":")),
            "reference_kind": record.get("reference_kind"),
            "design_fingerprint": record.get("design_fingerprint")
        })

    return timing, quality, actions, processes


def _paired_quality_latency(timing: list[dict], quality: list[dict]) -> list[dict]:
    timing_by = {(
                     str(row.get("replay_mode")), str(row.get("lifecycle")), str(row.get("dataset_id")),
                     str(row.get("scene_id")), str(row.get("sequence_id")),
                     str(row.get("policy")), str(row.get("budget_regions")), str(row.get("halo_each_side_pixels")),
                     str(row.get("replicate")), str(row.get("frame"))
                 ): row for row in timing}
    quality_by = {(
                      str(row.get("replay_mode")), str(row.get("lifecycle")), str(row.get("dataset_id")),
                      str(row.get("scene_id")), str(row.get("sequence_id")),
                      str(row.get("policy")), str(row.get("budget_regions")), str(row.get("halo_each_side_pixels")),
                      str(row.get("replicate")), str(row.get("frame"))
                  ): row for row in quality}
    rows = []

    for key, qrow in quality_by.items():
        replay, lifecycle, dataset_id, scene_id, sequence_id, policy, budget, halo, rep, frame = key

        if replay != "actual_streaming" or frame == "24":
            continue

        trow = timing_by.get(key)
        baseline_key = (
            replay, lifecycle, dataset_id, scene_id, sequence_id,
            "FullRUN", "1", "all", rep, frame
        )
        base_t = timing_by.get(baseline_key)
        base_q = quality_by.get(baseline_key)

        if trow is None or base_t is None or base_q is None:
            continue

        regional_latency = _num(trow.get("pipeline_latency_ms"))
        full_latency = _num(base_t.get("pipeline_latency_ms"))
        regional_rmse = _num(qrow.get("rmse"))
        full_rmse = _num(base_q.get("rmse"))

        if None in (regional_latency, full_latency, regional_rmse, full_rmse):
            continue

        rows.append({
            "replay_mode": replay, "dataset_id": dataset_id, "scene_id": qrow.get("scene_id"),
            "sequence_id": qrow.get("sequence_id"), "sequence_type": qrow.get("sequence_type"),
            "lifecycle": lifecycle, "policy": policy, "budget_regions": budget,
            "halo_each_side_pixels": halo, "replicate": rep, "frame": frame,
            "regional_pipeline_latency_ms": regional_latency,
            "fullrun_pipeline_latency_ms": full_latency,
            "paired_speedup_vs_fullrun": full_latency / max(regional_latency, 1e-12),
            "regional_gpu_resident_wall_ms": _num(trow.get("gpu_resident_wall_ms")),
            "fullrun_gpu_resident_wall_ms": _num(base_t.get("gpu_resident_wall_ms")),
            "paired_gpu_resident_speedup": (
                _num(base_t.get("gpu_resident_wall_ms")) /
                max(_num(trow.get("gpu_resident_wall_ms")), 1e-12)
                if _num(base_t.get("gpu_resident_wall_ms")) is not None and
                   _num(trow.get("gpu_resident_wall_ms")) is not None else None),
            "regional_cuda_event_elapsed_ms": _num(trow.get("cuda_event_elapsed_ms")),
            "fullrun_cuda_event_elapsed_ms": _num(base_t.get("cuda_event_elapsed_ms")),
            "regional_rmse": regional_rmse, "fullrun_rmse": full_rmse,
            "delta_rmse_vs_fullrun": regional_rmse - full_rmse,
            "reference_kind": qrow.get("reference_kind"),
            "strict_zero_delta_gate_pass": regional_rmse <= full_rmse
        })

    return rows


def _actual_process_config_summary(quality_latency_rows: list[dict]) -> list[dict]:
    """Summarize actual-streaming runs at process level before configuration aggregation.

    Frames are nested within one process and are used to describe its latency/quality
    distribution. Independent process repetitions are the rows of the second-stage
    summary; this function never treats frames as independent process replications.
    """
    per_process: dict[tuple, list[dict]] = {}

    for row in quality_latency_rows:
        if row.get("replay_mode") != "actual_streaming" or row.get("lifecycle") != "persistent":
            continue

        key = (
            str(row.get("scene_id")), str(row.get("sequence_id")),
            str(row.get("sequence_type")), str(row.get("policy")),
            str(row.get("budget_regions")), str(row.get("halo_each_side_pixels")),
            str(row.get("replicate"))
        )
        per_process.setdefault(key, []).append(row)

    def values(rows: list[dict], field: str) -> list[float]:
        return [value for value in (_num(row.get(field)) for row in rows) if value is not None]

    process_stats = []

    for key, rows in per_process.items():
        scene, sequence, sequence_type, policy, budget, halo, replicate = key
        pipeline = values(rows, "regional_pipeline_latency_ms")
        speedup = values(rows, "paired_speedup_vs_fullrun")
        gpu_wall = values(rows, "regional_gpu_resident_wall_ms")
        gpu_speedup = values(rows, "paired_gpu_resident_speedup")
        events = values(rows, "regional_cuda_event_elapsed_ms")
        rmse = values(rows, "regional_rmse")
        delta = values(rows, "delta_rmse_vs_fullrun")
        full_rmse = values(rows, "fullrun_rmse")
        process_stats.append({
            "scene_id": scene, "sequence_id": sequence, "sequence_type": sequence_type,
            "policy": policy, "budget_regions": budget, "halo_each_side_pixels": halo,
            "replicate": replicate, "frames": len(rows),
            "pipeline_frame_median_ms": float(np.median(pipeline)) if pipeline else None,
            "pipeline_frame_p95_ms": float(np.percentile(pipeline, 95)) if pipeline else None,
            "gpu_resident_frame_median_ms": float(np.median(gpu_wall)) if gpu_wall else None,
            "gpu_resident_frame_p95_ms": float(np.percentile(gpu_wall, 95)) if gpu_wall else None,
            "cuda_event_frame_median_ms": float(np.median(events)) if events else None,
            "paired_pipeline_speedup_median": float(np.median(speedup)) if speedup else None,
            "paired_gpu_resident_speedup_median": float(np.median(gpu_speedup)) if gpu_speedup else None,
            "reference_rmse_frame_median": float(np.median(rmse)) if rmse else None,
            "reference_rmse_frame_p95": float(np.percentile(rmse, 95)) if rmse else None,
            "delta_rmse_vs_fullrun_frame_median": float(np.median(delta)) if delta else None,
            "delta_rmse_vs_fullrun_worst": float(np.max(delta)) if delta else None,
            "fullrun_reference_rmse_frame_median": float(np.median(full_rmse)) if full_rmse else None,
            "frames_faster_than_fullrun_fraction": (
                float(np.mean(np.asarray(speedup) > 1.0)) if speedup else None),
            "strict_zero_rmse_gate_frame_fraction": (
                float(
                    np.mean(
                        [
                            row.get("strict_zero_delta_gate_pass") is True
                            or str(row.get("strict_zero_delta_gate_pass")).lower() == "true"
                            for row in rows
                        ],
                    ),
                )
                if rows
                else None
            ),
        })

    by_config: dict[tuple, list[dict]] = {}

    for row in process_stats:
        key = (
            row["scene_id"], row["sequence_id"], row["sequence_type"], row["policy"],
            row["budget_regions"], row["halo_each_side_pixels"]
        )
        by_config.setdefault(key, []).append(row)

    output = []
    metric_map = {
        "pipeline_latency": "pipeline_frame_median_ms",
        "pipeline_frame_p95": "pipeline_frame_p95_ms",
        "gpu_resident_latency": "gpu_resident_frame_median_ms",
        "gpu_resident_frame_p95": "gpu_resident_frame_p95_ms",
        "cuda_event_elapsed": "cuda_event_frame_median_ms",
        "pipeline_speedup": "paired_pipeline_speedup_median",
        "gpu_resident_speedup": "paired_gpu_resident_speedup_median",
        "reference_rmse": "reference_rmse_frame_median",
        "reference_rmse_frame_p95": "reference_rmse_frame_p95",
        "delta_rmse": "delta_rmse_vs_fullrun_frame_median",
        "worst_delta_rmse": "delta_rmse_vs_fullrun_worst",
        "fullrun_reference_rmse": "fullrun_reference_rmse_frame_median",
        "faster_frame_fraction": "frames_faster_than_fullrun_fraction",
        "strict_zero_gate_fraction": "strict_zero_rmse_gate_frame_fraction",
    }

    for key, rows in sorted(by_config.items()):
        out = {
            "scene_id": key[0], "sequence_id": key[1], "sequence_type": key[2],
            "policy": key[3], "budget_regions": key[4], "halo_each_side_pixels": key[5],
            "independent_process_repetitions": len(rows),
            "frames_per_process_min": min(row["frames"] for row in rows),
            "frames_per_process_max": max(row["frames"] for row in rows),
            "process_replicate_ids": ";".join(sorted(row["replicate"] for row in rows)),
            "validity": "VALIDATED_REFERENCE_AND_EXPLORATORY_TIMING"
        }

        for short, source in metric_map.items():
            vals = [row[source] for row in rows if row[source] is not None]
            out[f"{short}_median_across_processes"] = float(np.median(vals)) if vals else None
            out[f"{short}_p05_across_processes"] = float(np.percentile(vals, 5)) if vals else None
            out[f"{short}_p95_across_processes"] = float(np.percentile(vals, 95)) if vals else None

        output.append(out)

    return output


def _figure(
    out: Path,
    name: str,
    source_csv: Path,
    rows: list[dict],
    plot_fn,
    design_fingerprint: str,
    validity: str,
) -> dict | None:
    if not rows:
        return None

    if plt is None:
        return None

    fig, ax = plt.subplots(figsize=(7.1, 4.1), constrained_layout=True)
    plt.rcParams.update(
        {"font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7.5, "svg.fonttype": "none", "pdf.fonttype": 42},
    )
    plot_fn(ax, rows)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    out.mkdir(parents=True, exist_ok=True)
    paths = {}

    for ext in ("png", "pdf", "svg"):
        path = out / f"{name}.{ext}"

        fig.savefig(path, dpi=220 if ext == "png" else None)
        paths[ext] = str(path.resolve())

    plt.close(fig)
    metadata_path = out.parent / "metadata" / f"{name}.json"
    source_sha = sha256_file(source_csv) if source_csv.is_file() else None
    reporter_sha = sha256_file(Path(__file__).resolve())
    meta = {
        "schema": "research_streaming_figure_metadata_v1", "figure": name,
        "source_csv": str(source_csv.resolve()), "source_csv_sha256": source_sha,
        "reporting_source_sha256": reporter_sha,
        "design_fingerprint": design_fingerprint, "validity": validity,
        "row_count": len(rows), "paths": paths
    }

    atomic_write_json(metadata_path, meta)
    return {
        "name": name, "metadata": str(metadata_path.resolve()), "source_csv": str(source_csv.resolve()),
        "source_csv_sha256": source_sha, "paths": paths, "validity": validity
    }


def _build_figures(root: Path, tables: Path, timing: list[dict], quality: list[dict],
                   processes: list[dict], ql: list[dict],
                   design_fingerprint: str, timing_status: str) -> list[dict]:
    figures_dir = root / "figures"
    figures = []

    first_rows = []

    for row in processes:
        if row.get("first_frame_pipeline_ms") not in (None, ""):
            common = {
                "unit_key": row["unit_key"], "attempt_id": row["attempt_id"],
                "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
                "sequence_id": row["sequence_id"], "lifecycle": row["lifecycle"],
                "policy": row["policy"], "budget_regions": row["budget_regions"],
                "replay_mode": row["replay_mode"]
            }
            first_rows.extend([
                {**common, "measure": "device_setup", "latency_ms": _num(row["device_setup_wall_ms"])},
                {**common, "measure": "cuda_stream_setup", "latency_ms": _num(row["cuda_stream_setup_wall_ms"])},
                {**common, "measure": "first_frame_pipeline", "latency_ms": _num(row["first_frame_pipeline_ms"])},
                {
                    **common, "measure": "first_frame_with_device_setup",
                    "latency_ms": _num(row["first_frame_total_with_device_setup_ms"])
                },
                {**common, "measure": "warmup_total", "latency_ms": _num(row["warmup_total_wall_ms"])},
            ])

    streaming_by_process = {}

    for row in timing:
        if row.get("replay_mode") != "actual_streaming" or str(row.get("frame")) == "24":
            continue

        key = (
            row.get("unit_key"), row.get("attempt_id"), row.get("dataset_id"), row.get("scene_id"),
            row.get("sequence_id"), row.get("lifecycle"), row.get("policy"),
            row.get("budget_regions"), row.get("halo_each_side_pixels")
        )
        streaming_by_process.setdefault(key, []).append(_num(row.get("pipeline_latency_ms")))

    for key, values in streaming_by_process.items():
        values = sorted(value for value in values if value is not None)

        if not values:
            continue

        unit, attempt, dataset, scene, sequence, lifecycle, policy, budget, halo = key
        first_rows.append({
            "unit_key": unit, "attempt_id": attempt, "dataset_id": dataset,
            "scene_id": scene, "sequence_id": sequence, "lifecycle": lifecycle,
            "policy": policy, "budget_regions": budget, "halo_each_side_pixels": halo,
            "measure": "streaming_per_process_median", "latency_ms": float(np.median(values)),
            "frame_sample_count": len(values), "replay_mode": "actual_streaming"
        })

    warm_csv = tables / "streaming_warm_first_frame_source.csv"
    _write_csv(warm_csv, first_rows)

    def plot_warm(ax, rows):
        categories = [
            ("device_setup", "Device setup"),
            ("cuda_stream_setup", "CUDA stream + OIDN device"),
            ("first_frame_pipeline", "First frame pipeline"),
            ("first_frame_with_device_setup", "First frame + setup"),
            ("warmup_total", "Warm-up"),
            ("streaming_per_process_median", "Streaming median")
        ]
        keep = [(
            label, [_num(r.get("latency_ms")) for r in rows
                    if r.get("measure") == key and _num(r.get("latency_ms")) is not None]
        )
            for key, label in categories]
        keep = [(label, values) for label, values in keep if values]

        if keep:
            ax.boxplot([values for _, values in keep], labels=[label for label, _ in keep], showfliers=False)

        ax.set_ylabel("Host wall time (ms)")
        ax.set_title("Cold setup, first frame, warm-up and process-level streaming median")

    item = _figure(
        figures_dir,
        'warm_first_frame_streaming',
        warm_csv,
        first_rows,
        plot_warm,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    lifecycle_rows = [row for row in ql if row.get("replay_mode") == "actual_streaming"
                      and row.get("policy") in ("FullRUN", "AgeMotion", "FeaturePredictor")]
    lifecycle_csv = tables / "streaming_existing_vs_persistent_source.csv"
    _write_csv(lifecycle_csv, lifecycle_rows)

    def plot_lifecycle(ax, rows):
        cases = sorted({(r["policy"], str(r["budget_regions"]), str(r["halo_each_side_pixels"])) for r in rows})
        xlabels, evals, pvals = [], [], []

        for policy, budget, halo in cases:
            l = [_num(r["regional_pipeline_latency_ms"]) for r in rows if r["policy"] == policy
                 and str(r["budget_regions"]) == budget and str(r["halo_each_side_pixels"]) == halo
                 and r["lifecycle"] == "existing"]
            p = [_num(r["regional_pipeline_latency_ms"]) for r in rows if r["policy"] == policy
                 and str(r["budget_regions"]) == budget and str(r["halo_each_side_pixels"]) == halo
                 and r["lifecycle"] == "persistent"]

            if l and p:
                xlabels.append(f"{policy}\nK{budget} H{halo}")
                evals.append(float(np.median(l)))
                pvals.append(float(np.median(p)))

        x = np.arange(len(xlabels))
        ax.bar(x - 0.18, evals, 0.36, label="Existing")
        ax.bar(x + 0.18, pvals, 0.36, label="Persistent")
        ax.set_xticks(x, xlabels, rotation=50, ha="right")
        ax.set_ylabel("Pipeline latency (ms)")
        ax.legend(frameon=False)
        ax.set_title("Actual sequence replay, medians over frames and trajectories")

    item = _figure(
        figures_dir,
        'existing_vs_persistent_runner',
        lifecycle_csv,
        lifecycle_rows,
        plot_lifecycle,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    speed_rows = [row for row in ql if row.get("replay_mode") == "actual_streaming"
                  and row.get("policy") not in ("FullRUN", "AlwaysReuse")]
    speed_csv = tables / "streaming_speedup_by_budget_halo_source.csv"
    _write_csv(speed_csv, speed_rows)

    def plot_speed(ax, rows):
        groups = sorted({(str(r["budget_regions"]), str(r["halo_each_side_pixels"])) for r in rows})
        x = np.arange(len(groups))
        vals = []

        for k, halo in groups:
            vals.append([_num(r["paired_speedup_vs_fullrun"]) for r in rows
                         if str(r["budget_regions"]) == k and str(r["halo_each_side_pixels"]) == halo
                         and r["lifecycle"] == "persistent"])

        ax.boxplot(vals, labels=[f"K{k}\nH{h}" for k, h in groups], showfliers=False)
        ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_ylabel("Paired speedup vs FullRUN (×)")
        ax.set_title("Per-frame pipeline latency ratios; descriptive variability")

    item = _figure(
        figures_dir,
        'streaming_speedup_by_k_halo',
        speed_csv,
        speed_rows,
        plot_speed,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    stage_rows = []
    stage_keys = (
        "replay_mode", "dataset_id", "scene_id", "sequence_id", "lifecycle", "policy",
        "budget_regions", "halo_each_side_pixels", "frame", "unit_key", "attempt_id",
        "filter_create_api_ms", "filter_create_and_config_api_ms", "filter_config_api_ms",
        "filter_commit_api_ms", "buffer_allocation_api_ms", "buffer_write_api_ms",
        "reused_buffer_write_api_ms", "buffer_pack_python_ms", "reused_buffer_pack_python_ms",
        "host_array_pack_ms", "prepare_call_wall_ms", "pre_inference_sync_ms", "execute_api_ms",
        "sync_api_ms", "execute_and_post_sync_wall_ms", "readback_api_ms", "readback_wall_ms",
        "composition_wall_ms", "policy_and_crop_prepare_wall_ms", "pipeline_latency_ms",
        "gpu_resident_wall_ms", "cuda_event_elapsed_ms"
    )

    for row in timing:
        stage_rows.append({key: row.get(key) for key in stage_keys})

    stage_csv = tables / "streaming_pipeline_stages_source.csv"
    _write_csv(stage_csv, stage_rows)

    def plot_stages(ax, rows):
        order = [
            "filter_create_api_ms", "filter_create_and_config_api_ms", "filter_config_api_ms",
            "filter_commit_api_ms", "buffer_allocation_api_ms", "buffer_pack_python_ms",
            "host_array_pack_ms", "buffer_write_api_ms", "reused_buffer_write_api_ms",
            "execute_and_post_sync_wall_ms", "readback_wall_ms", "composition_wall_ms"
        ]
        labels, values = [], []

        for key in order:
            vals = [_num(r.get(key)) for r in rows if _num(r.get(key)) is not None]

            if vals and max(vals) > 0:
                labels.append(key.replace("_ms", "").replace("_", " "))
                values.append(float(np.median(vals)))

        if values:
            ax.barh(np.arange(len(values)), values)
            ax.set_yticks(np.arange(len(values)), labels)

        ax.set_xlabel("Median per-frame host/API component (ms)")
        ax.set_title("Stage timing components; overlapping intervals are not summed")

    item = _figure(
        figures_dir,
        'filter_buffer_inference_overhead',
        stage_csv,
        stage_rows,
        plot_stages,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    distribution_rows = [row for row in timing if row.get("replay_mode") == "actual_streaming"]
    distribution_csv = tables / "streaming_latency_distributions_source.csv"
    _write_csv(distribution_csv, distribution_rows)

    def plot_distribution(ax, rows):
        groups = [
            ("FullRUN", "1", "all"), ("AgeMotion", "1", "48"), ("AgeMotion", "1", "96"),
            ("AgeMotion", "4", "48"), ("AgeMotion", "4", "96"),
            ("FeaturePredictor", "4", "48"), ("FeaturePredictor", "4", "96")
        ]
        vals, labels = [], []

        for policy, budget, halo in groups:
            v = [_num(r.get("pipeline_latency_ms")) for r in rows if r.get("lifecycle") == "persistent"
                 and r.get("policy") == policy and str(r.get("budget_regions")) == budget
                 and str(r.get("halo_each_side_pixels")) == halo]

            if v:
                vals.append(v)
                labels.append(f"{policy}\nK{budget} H{halo}")

        if vals:
            ax.boxplot(vals, labels=labels, showfliers=False)
            ax.tick_params(axis="x", rotation=40)

        ax.set_ylabel("Pipeline latency (ms)")
        ax.set_title("Streaming latency distributions")

    item = _figure(
        figures_dir,
        'streaming_latency_distributions',
        distribution_csv,
        distribution_rows,
        plot_distribution,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    quality_rows = [row for row in quality if row.get("replay_mode") == "actual_streaming"]
    quality_csv = tables / "streaming_quality_over_time_source.csv"
    _write_csv(quality_csv, quality_rows)

    def plot_quality(ax, rows):
        scenes = sorted({str(row.get("scene_id")) for row in rows})
        plt = ax.figure.subplots(1, 1) if len(scenes) == 0 else None
        # Use each trajectory as a separate trace; show selected policies only for legibility.
        for seq in sorted({str(r.get("sequence_id")) for r in rows}):
            subset = [r for r in rows if str(r.get("sequence_id")) == seq
                      and r.get("lifecycle") == "persistent"
                      and str(r.get("policy")) in ("FullRUN", "AgeMotion", "FeaturePredictor")
                      and str(r.get("budget_regions")) in ("1", "4")]

            for halo in sorted({str(r.get("halo_each_side_pixels")) for r in subset}):
                pts = sorted(
                    [r for r in subset if str(r.get('halo_each_side_pixels')) == halo],
                    key=lambda x: int(x['frame']),
                )

                if len(pts) < 2:
                    continue

                label = f"{seq.split('_')[0]} {pts[0].get('policy')} K{pts[0].get('budget_regions')} H{halo}"
                ax.plot(
                    [int(r['frame']) for r in pts],
                    [_num(r.get('rmse')) for r in pts],
                    linewidth=0.9,
                    alpha=0.75,
                    label=label,
                )

        ax.set_xlabel("Frame index")
        ax.set_ylabel("HDR RGB RMSE vs PathTracer reference")
        ax.set_title("Actual cache quality over time; trajectories are not independent frames")
        ax.legend(frameon=False, ncol=2, fontsize=5.5)

    item = _figure(
        figures_dir,
        'sequence_quality_over_time',
        quality_csv,
        quality_rows,
        plot_quality,
        design_fingerprint,
        'VALIDATED_REFERENCE' if quality_rows else 'INCONCLUSIVE',
    )

    if item:
        figures.append(item)

    pareto_rows = ql
    pareto_csv = tables / "streaming_quality_latency_pareto_source.csv"
    _write_csv(pareto_csv, pareto_rows)

    def plot_pareto(ax, rows):
        styles = {
            "FullRUN": "o", "AgeMotion": "s", "FeaturePredictor": "^", "Random": "x",
            "Age": "D", "Motion": "v", "AlwaysReuse": "P"
        }

        for policy in sorted({str(r.get("policy")) for r in rows}):
            sub = [r for r in rows if r.get("lifecycle") == "persistent" and r.get("policy") == policy]

            if not sub:
                continue

            ax.scatter([_num(r["regional_pipeline_latency_ms"]) for r in sub],
                [_num(r["regional_rmse"]) for r in sub],
                s=12, marker=styles.get(policy, "."), alpha=0.55, label=policy)

        ax.set_xlabel("Pipeline latency (ms)")
        ax.set_ylabel("HDR RGB RMSE vs PathTracer")
        ax.set_title("Parametric quality–latency points; no acceptance tolerance selected")
        ax.legend(frameon=False, ncol=2)

    item = _figure(figures_dir, "quality_latency_pareto_frontier", pareto_csv, pareto_rows,
        plot_pareto, design_fingerprint,
        "EXPLORATORY" if pareto_rows and timing_status != "VALIDATED" else
        ("VALIDATED_REFERENCE" if pareto_rows else "INCONCLUSIVE"))

    if item:
        figures.append(item)

    halo_rows = [row for row in ql if row.get("policy") not in ("FullRUN", "AlwaysReuse")]
    halo_csv = tables / "streaming_halo_cost_quality_source.csv"
    _write_csv(halo_csv, halo_rows)

    def plot_halo(ax, rows):
        for halo in ("48", "96"):
            sub = [r for r in rows if r.get("lifecycle") == "persistent"
                   and str(r.get("halo_each_side_pixels")) == halo]
            sub = [r for r in sub if _num(r.get("regional_cuda_event_elapsed_ms")) is not None
                   and _num(r.get("regional_rmse")) is not None]

            if sub:
                ax.scatter(
                    [_num(r['regional_cuda_event_elapsed_ms']) for r in sub],
                    [_num(r['regional_rmse']) for r in sub],
                    s=12,
                    alpha=0.5,
                    label=f'Halo {halo}px',
                )

        ax.set_xlabel("CUDA event elapsed time for OIDN execute calls (ms)")
        ax.set_ylabel("HDR RGB RMSE vs PathTracer")
        ax.set_title("Halo cost and quality trade-off; stream elapsed, not exclusive GPU time")
        handles, _labels = ax.get_legend_handles_labels()

        if handles:
            ax.legend(frameon=False)

    item = _figure(figures_dir, "halo_cost_quality_tradeoff", halo_csv, halo_rows,
        plot_halo, design_fingerprint,
        "EXPLORATORY" if halo_rows and timing_status != "VALIDATED" else
        ("VALIDATED_REFERENCE" if halo_rows else "INCONCLUSIVE"))

    if item:
        figures.append(item)

    wddm_rows = []

    for row in processes:
        base = {
            "unit_key": row.get("unit_key"), "scene_id": row.get("scene_id"),
            "sequence_id": row.get("sequence_id"), "lifecycle": row.get("lifecycle"),
            "policy": row.get("policy"), "replicate": row.get("replicate"),
            "environment_classification": row.get("environment_classification"),
            "first_frame_pipeline_ms": row.get("first_frame_pipeline_ms"),
            "gpu_before": row.get("gpu_before"), "gpu_midway": row.get("gpu_midway"),
            "gpu_after": row.get("gpu_after")
        }

        for phase_name in ("before", "midway", "after"):
            fields = _snapshot_fields(row.get(f"gpu_{phase_name}"))

            for key, value in fields.items():
                base[f"{phase_name}_{key}"] = value

        wddm_rows.append(base)

    wddm_csv = tables / "streaming_wddm_diagnostics_source.csv"
    _write_csv(wddm_csv, wddm_rows)

    def plot_wddm(ax, rows):
        markers = {"before": "o", "midway": "s", "after": "^"}

        for phase_name, marker in markers.items():
            xs = [_num(row.get(f"{phase_name}_utilization_gpu_percent")) for row in rows]
            ys = [_num(row.get(f"{phase_name}_graphics_clock_mhz")) for row in rows]
            pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]

            if pts:
                ax.scatter(
                    [p[0] for p in pts],
                    [p[1] for p in pts],
                    s=14,
                    alpha=0.45,
                    marker=marker,
                    label=phase_name,
                )

        ax.set_xlabel("GPU utilization snapshot (%)")
        ax.set_ylabel("Graphics clock snapshot (MHz)")
        ax.set_title("WDDM telemetry samples; visible contexts do not prove active interference")
        handles, _labels = ax.get_legend_handles_labels()

        if handles:
            ax.legend(frameon=False)

    item = _figure(
        figures_dir,
        'wddm_interference_diagnostics',
        wddm_csv,
        wddm_rows,
        plot_wddm,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    gate_csv = tables / "streaming_measured_break_even_source.csv"
    _write_csv(gate_csv, pareto_rows)

    def plot_gate(ax, rows):
        for policy in sorted({str(r.get("policy")) for r in rows}):
            sub = [r for r in rows if r.get("lifecycle") == "persistent" and r.get("policy") == policy]

            if sub:
                ax.scatter(
                    [_num(r['paired_speedup_vs_fullrun']) for r in sub],
                    [_num(r['delta_rmse_vs_fullrun']) for r in sub],
                    s=10,
                    alpha=0.45,
                    label=policy,
                )

        ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        ax.set_xlabel("Paired speedup vs FullRUN (×)")
        ax.set_ylabel("RMSE difference vs FullRUN (diagnostic zero line)")
        ax.set_title("Speed and exact FullRUN parity gates; not perceptual acceptability")
        ax.legend(frameon=False, ncol=2)

    item = _figure(
        figures_dir,
        'measured_break_even_by_scene_sequence',
        gate_csv,
        pareto_rows,
        plot_gate,
        design_fingerprint,
        timing_status,
    )

    if item:
        figures.append(item)

    return figures


def build_streaming_feasibility_report(exp_dir: Path, phase_state: dict) -> dict:
    design_path = exp_dir / "checkpoints" / "streaming_feasibility_design.json"
    design = json.loads(design_path.read_text(encoding="utf-8")) if design_path.is_file() else {}
    fingerprint = str(design.get("design_fingerprint", ""))
    records = _record_attempts(exp_dir, fingerprint) if fingerprint else []
    timing, quality, actions, processes = _flatten(records)
    ql = _paired_quality_latency(timing, quality)
    lifecycle_pairs = _lifecycle_pairs(records)
    process_groups = {}

    for row in timing:
        if row.get("replay_mode") != "actual_streaming" or str(row.get("frame")) == "24":
            continue

        key = (
            row.get("unit_key"), row.get("attempt_id"), row.get("dataset_id"), row.get("scene_id"),
            row.get("sequence_id"), row.get("sequence_type"), row.get("lifecycle"), row.get("policy"),
            row.get("budget_regions"), row.get("halo_each_side_pixels"), row.get("replicate")
        )
        process_groups.setdefault(key, []).append(row)

    process_latency_rows = []

    for key, rows in process_groups.items():
        values = sorted(
            value
            for value in (
                _num(row.get("pipeline_latency_ms"))
                for row in rows
            )
            if value is not None
        )

        if not values:
            continue

        unit, attempt, dataset, scene, sequence, sequence_type, lifecycle, policy, budget, halo, replicate = key
        process_latency_rows.append({
            "unit_key": unit, "attempt_id": attempt, "dataset_id": dataset, "scene_id": scene,
            "sequence_id": sequence, "sequence_type": sequence_type, "lifecycle": lifecycle,
            "policy": policy, "budget_regions": budget, "halo_each_side_pixels": halo,
            "replicate": replicate, "independent_process_count": 1, "frame_count": len(values),
            "frame_latency_median_ms": float(np.median(values)),
            "frame_latency_p95_ms": float(np.percentile(values, 95)),
            "frame_latency_min_ms": float(np.min(values)),
            "frame_latency_max_ms": float(np.max(values)),
        })

    root = exp_dir / "reports" / "streaming_feasibility"
    tables = root / "tables"
    metadata_dir = root / "metadata"
    tables.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    for name, rows in (
            ("streaming_timing.csv", timing), ("streaming_quality.csv", quality),
            ("streaming_actions.csv", actions), ("streaming_processes.csv", processes),
            ("streaming_quality_latency.csv", ql),
            ("streaming_lifecycle_parity.csv", lifecycle_pairs),
            ("streaming_process_latency_summary.csv", process_latency_rows)
    ):
        path = tables / name
        _write_csv(path, rows)
        outputs.append(path)

    primary_repeat_counts = {}

    for row in process_latency_rows:
        if row.get("lifecycle") != "persistent":
            continue

        key = (
            str(row.get("scene_id")), str(row.get("sequence_id")),
            str(row.get("policy")), str(row.get("budget_regions"))
        )
        primary_repeat_counts.setdefault(key, set()).add(str(row.get("replicate")))

    actual_config_summary = _actual_process_config_summary(ql)
    actual_config_csv = tables / "streaming_actual_config_summary.csv"
    _write_csv(actual_config_csv, actual_config_summary)
    outputs.append(actual_config_csv)
    actual_config_metadata = metadata_dir / "streaming_actual_config_summary.json"

    atomic_write_json(actual_config_metadata, {
        "schema": "research_streaming_config_summary_metadata_v1",
        "source_csv": str(actual_config_csv.resolve()),
        "source_csv_sha256": sha256_file(actual_config_csv),
        "paired_frame_source_csv": str((tables / "streaming_quality_latency.csv").resolve()),
        "paired_frame_source_csv_sha256": sha256_file(tables / "streaming_quality_latency.csv"),
        "design_fingerprint": fingerprint,
        "validity": "VALIDATED_REFERENCE_AND_EXPLORATORY_TIMING",
        "independent_unit": "launched worker process; frames are nested descriptive samples",
        "replication_quantiles": "descriptive percentiles across process summaries, not inferential confidence intervals",
    })
    outputs.append(actual_config_metadata)
    sequence_keys = {
        (str(row.get("scene_id")), str(row.get("sequence_id")))
        for row in design.get("trajectory_design", [])
    }
    primary_keys = [
        (*sequence, policy, budget)
        for sequence in sorted(sequence_keys)
        for policy, budget in (
            ("FullRUN", "1"),
            ("AgeMotion", "4"),
            ("FeaturePredictor", "4"),
        )
    ]
    primary_repeat_target = int(design.get("process_repeat_plan", {}).get("primary_actual_repetitions_per_unit", 0))
    primary_repeat_groups_at_target = sum(
        len(primary_repeat_counts.get(key, set())) >= primary_repeat_target
        for key in primary_keys
    ) if primary_repeat_target > 0 else 0
    timing_status = str(phase_state.get("timing_status", "INCOMPLETE"))
    figures = _build_figures(
        root,
        tables,
        timing,
        quality,
        processes,
        ql,
        fingerprint,
        timing_status,
    )

    for fig in figures:
        for path in fig["paths"].values():
            outputs.append(Path(path))

        outputs.append(Path(fig["metadata"]))

    summary = {
        "schema": "research_streaming_feasibility_summary_v1",
        "status": phase_state.get("status", "NOT_RUN"),
        "timing_status": phase_state.get("timing_status", "NOT_RUN"),
        "quality_status": phase_state.get("quality_status", "NOT_RUN"),
        "design_fingerprint": fingerprint,
        "reporting_source_sha256": sha256_file(Path(__file__).resolve()),
        "valid_worker_units": len(records), "timing_rows": len(timing),
        "quality_rows": len(quality), "action_rows": len(actions),
        "paired_quality_latency_rows": len(ql),
        "actual_persistent_config_summary_rows": len(actual_config_summary),
        "lifecycle_pair_rows": len(lifecycle_pairs),
        "primary_repeat_target_per_group": primary_repeat_target,
        "primary_repeat_groups_at_target": primary_repeat_groups_at_target,
        "primary_repeat_groups_expected": len(primary_keys),
        "primary_process_repeat_counts": [
            {
                "scene_id": key[0],
                "sequence_id": key[1],
                "policy": key[2],
                "budget_regions": key[3],
                "independent_process_repetitions": len(
                    primary_repeat_counts.get(key, set()),
                ),
                "replicate_ids": sorted(values, key=lambda value: int(value)),
            }
            for key in sorted(primary_keys)
            for values in [primary_repeat_counts.get(key, set())]
        ],
        "lifecycle_action_mismatch_count": sum(not bool(row.get("actions_match")) for row in lifecycle_pairs),
        "lifecycle_bitwise_mismatch_count": sum(not bool(row.get("bitwise_equal")) for row in lifecycle_pairs),
        "persistent_output_parity_failures": phase_state.get("persistent_parity_failures", []),
        "wddm_worker_count": sum(
            "WDDM" in str(row.get("environment_classification", ""))
            or "WDDM" in str(row.get("gpu_before", ""))
            for row in processes
        ),
        "figures": figures,
        "source_tables": [
            str(path.resolve())
            for path in [*outputs, *tables.glob("*.csv")]
            if path.suffix == ".csv"
        ],
    }
    summary_path = root / "streaming_feasibility_summary.json"

    atomic_write_json(summary_path, summary)
    outputs.append(summary_path)

    summary_path = exp_dir / "reports" / "results_summary.json"

    if summary_path.is_file():
        main_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        main_summary["streaming_feasibility"] = summary

        atomic_write_json(summary_path, main_summary)
        outputs.append(summary_path)

    manifest_path = exp_dir / "reports" / "experiment_manifest.json"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        hashes = manifest.setdefault("output_sha256", {})
        figure_sources = [Path(fig["source_csv"]) for fig in figures if fig.get("source_csv")]

        for path in [*outputs, *figure_sources, summary_path]:
            if path.is_file():
                try:
                    name = str(path.resolve().relative_to(exp_dir.resolve()))
                except ValueError:
                    continue

                hashes[name] = sha256_file(path)

        atomic_write_json(manifest_path, manifest)
        outputs.append(manifest_path)

    return {
        "summary": str(summary_path.resolve()),
        "status": summary["status"], "timing_status": summary["timing_status"],
        "quality_status": summary["quality_status"], "valid_process_units": len(records),
        "figures": figures, "outputs": [str(path.resolve()) for path in outputs if path.is_file()]
    }
