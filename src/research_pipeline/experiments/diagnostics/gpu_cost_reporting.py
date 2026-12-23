import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ...core.checkpoints import valid_attempt as _valid_attempt
from ...core.io import atomic_write_json, sha256_file


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        rows = [{"status": "NO_VALID_ROWS"}]

    fields = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _q(values: list[float], p: float) -> float | None:
    return float(np.percentile(values, p)) if values else None


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _collect_processes(exp_dir: Path) -> tuple[list[dict], list[dict]]:
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not state_path.is_file():
        return [], []

    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
    units: dict[str, dict[str, Any]] = state.get("units", {})
    processes, failures = [], []

    for key, unit in sorted(units.items(), key=lambda item: str(item[0])):
        if not key.startswith("gpu_cost_validation:"):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if not _valid_attempt(attempt):
                continue

            record_path = Path(attempt["record_path"])
            record = json.loads(record_path.read_text(encoding="utf-8"))

            if record.get("status") != "COMPLETE":
                continue

            sample_path = Path(record.get("raw_samples_csv", ""))

            if (not sample_path.is_file()
                or sha256_file(sample_path) != record.get("raw_samples_sha256")):
                failures.append({"unit": key, "reason": "raw timing sample CSV missing or hash-invalid"})
                continue

            with sample_path.open("r", encoding="utf-8-sig", newline="") as stream:
                samples = list(csv.DictReader(stream))

            for row in samples:
                for name in (
                        "cuda_event_elapsed_ms", "host_execute_api_ms", "host_sync_wait_ms",
                        "execute_and_sync_wall_ms", "readback_ms", "composition_ms",
                        "end_to_end_latency_ms"
                ):
                    if row.get(name) not in (None, ""):
                        row[name] = float(row[name])

            process = {
                **{key_name: record.get(key_name) for key_name in (
                    "experiment_id", "scene_id", "dataset_id", "sequence_id", "frame", "state_schedule",
                    "state_sha256", "reference_variant", "resolution", "variant", "halo_each_side_pixels",
                    "budget_regions", "region_count", "selected_region_ids", "fixed_selection_source",
                    "updated_core_pixels", "input_context_pixels", "updated_core_pixel_fraction",
                    "context_input_pixel_ratio_to_full_frame", "setup_stages_ms", "cold_first_use_sample",
                    "cold_first_frame_e2e_wall_ms", "environment_classification", "environment_activity_summary",
                    "default_device_output_parity", "process_replicate", "process_id", "captured_utc",
                    "measured_wall_window_ended_utc", "cuda_runtime_version_integer", "input_sha256",
                    "oidn_implementation", "oidn_runtime_sha256", "cudart_sha256", "raw_samples_csv",
                    "raw_samples_sha256"
                )},
                "unit_key": key, "attempt_id": attempt.get("attempt_id"),
                "samples": samples, "record_sha256": attempt.get("record_sha256"),
                "attempt_integrity": attempt.get("integrity_status"),
            }

            if process["default_device_output_parity"].get("bitwise_equal") is not True:
                failures.append({"unit": key, "reason": "custom stream output parity failed"})
                continue

            processes.append(process)
            break
        else:
            recent = unit.get("attempts", [])[-1] if unit.get("attempts") else {}

            if recent:
                failures.append(
                    {"unit": key, "reason": recent.get("failure", {}).get("reason", "no valid attempt")},
                )

    return processes, failures


def _summarize_process(process: dict) -> dict:
    samples = process["samples"]
    record = {key: process.get(key) for key in (
        "unit_key", "attempt_id", "scene_id", "dataset_id", "sequence_id", "frame", "state_schedule",
        "state_sha256", "variant", "halo_each_side_pixels", "budget_regions", "region_count",
        "selected_region_ids", "fixed_selection_source", "updated_core_pixel_fraction",
        "context_input_pixel_ratio_to_full_frame", "process_replicate", "process_id",
        "environment_classification", "default_device_output_parity", "cold_first_frame_e2e_wall_ms",
        "record_sha256", "raw_samples_csv", "raw_samples_sha256"
    )}

    for mode, label in (("with_cuda_events", "event"), ("without_cuda_events", "noevent")):
        selected = [row for row in samples if row.get("timing_mode") == mode]

        for name in (
                "cuda_event_elapsed_ms", "host_execute_api_ms", "host_sync_wait_ms",
                "execute_and_sync_wall_ms", "readback_ms", "composition_ms",
                "end_to_end_latency_ms"
        ):
            vals = [float(row[name]) for row in selected if row.get(name) not in (None, "")]
            record[f"{label}_{name}_median"] = _median(vals)
            record[f"{label}_{name}_p95"] = _q(vals, 95)
            record[f"{label}_{name}_sd"] = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
            record[f"{label}_{name}_n"] = len(vals)

    telemetry = process.get("environment_activity_summary") or {}
    utils = telemetry.get("gpu_utilization_samples_percent", [])
    record["max_observed_gpu_utilization_percent"] = max(utils) if utils else None
    record["wddm_observed"] = telemetry.get("wddm_observed")
    record["visible_graphics_context_rows"] = telemetry.get("visible_graphics_process_rows_across_snapshots")
    record["setup_stages_ms"] = json.dumps(process.get("setup_stages_ms") or {}, sort_keys=True)
    record["cold_first_use_sample"] = json.dumps(process.get("cold_first_use_sample") or {}, sort_keys=True)
    return record


def _quality_record(process: dict, trajectory: dict) -> dict:
    variant = str(process["variant"])

    if variant == "FullRUN":
        q = next(iter(trajectory["quality_by_budget"].values()))["by_halo"]["48"]
        return {
            "E_FULLRUN_MSE": q["E_FULLRUN_MSE"], "E_REFERENCE_METRIC": q["E_FULLRUN_MSE"],
            "strict_zero_delta_vs_fullrun_pass": True, "D_REGIONAL_MSE": None,
            "E_FULLPATCH_MSE": None, "E_REGIONAL_MSE": None
        }

    budget, halo = str(process["budget_regions"]), str(process["halo_each_side_pixels"])
    q = trajectory["quality_by_budget"][budget]["by_halo"][halo]
    return {
        "E_REUSE_MSE": q["E_REUSE_MSE"], "E_FULLRUN_MSE": q["E_FULLRUN_MSE"],
        "E_FULLPATCH_MSE": q["E_FULLPATCH_MSE"], "E_REGIONAL_MSE": q["E_REGIONAL_MSE"],
        "D_REGIONAL_MSE": q["D_REGIONAL_MSE"],
        "regional_minus_fullrun_MSE": q["regional_minus_fullrun_MSE"],
        "updated_core_pixel_fraction": q["updated_core_pixel_fraction"],
        "input_context_pixels": q["input_context_pixels"],
        "context_input_pixel_ratio_to_full_frame": q["context_input_pixel_ratio_to_full_frame"],
        "strict_zero_delta_vs_fullrun_pass": q["E_REGIONAL_MSE"] <= q["E_FULLRUN_MSE"]
    }


def _cold_warm_summary_rows(paired_rows: list[dict]) -> list[dict]:
    """Summarize paired first-frame and resident-input warm timings by K/halo."""
    result = []
    keys = sorted({(int(row["budget_regions"]), int(row["halo_each_side_pixels"])) for row in paired_rows})

    for budget, halo in keys:
        rows = [row for row in paired_rows
                if int(row["budget_regions"]) == budget
                and int(row["halo_each_side_pixels"]) == halo]
        cold_speedups = [float(row["cold_first_frame_speedup_vs_fullrun"]) for row in rows]
        warm_speedups = [float(row["end_to_end_speedup_vs_fullrun"]) for row in rows]
        result.append({
            "budget_regions": budget,
            "halo_each_side_pixels": halo,
            "paired_process_count": len(rows),
            "median_fullrun_cold_first_frame_ms": _median([
                float(row["fullrun_cold_first_frame_ms"]) for row in rows
            ]),
            "median_regional_cold_first_frame_ms": _median([
                float(row["regional_cold_first_frame_ms"]) for row in rows
            ]),
            "median_cold_first_frame_speedup": _median(cold_speedups),
            "cold_speedup_p10": _q(cold_speedups, 10),
            "cold_speedup_p90": _q(cold_speedups, 90),
            "cold_first_frame_faster_pairs": sum(row["faster_cold_first_frame"] for row in rows),
            "median_fullrun_warm_fixed_input_e2e_ms": _median([
                float(row["fullrun_e2e_median_ms"]) for row in rows
            ]),
            "median_regional_warm_fixed_input_e2e_ms": _median([
                float(row["regional_e2e_median_ms"]) for row in rows
            ]),
            "median_warm_fixed_input_speedup": _median(warm_speedups),
            "warm_speedup_p10": _q(warm_speedups, 10),
            "warm_speedup_p90": _q(warm_speedups, 90),
            "warm_fixed_input_faster_pairs": sum(row["faster_end_to_end"] for row in rows),
        })

    return result


def _save_figure(
    output_root: Path,
    name: str,
    rows: list[dict],
    experiment_id: str,
    status: str,
) -> dict:
    tables = output_root / "tables"
    figures = output_root / "figures"
    metadata_dir = output_root / "metadata"
    source = tables / f"{name}_source.csv"
    _write_csv(source, rows)
    plt.tight_layout()
    paths = {}

    for suffix in ("png", "pdf", "svg"):
        path = figures / f"{name}.{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)

        plt.savefig(path, dpi=220 if suffix == "png" else None, bbox_inches="tight")
        paths[suffix] = str(path.resolve())

    plt.close()
    record = {
        "schema": "research_gpu_cost_figure_metadata_v1",
        "experiment_id": experiment_id,
        "figure": name,
        "status": status,
        "measurement_validity": status,
        "source_csv": str(source.resolve()),
        "source_csv_sha256": sha256_file(source),
        "source_record_count": len(rows),
        "experimental_unit_level": "independent OIDN worker process nested within trajectory",
        "outputs": paths,
        "output_sha256": {
            suffix: sha256_file(Path(path))
            for suffix, path in paths.items()
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path = metadata_dir / f"{name}.json"

    atomic_write_json(metadata_path, record)
    return {
        "name": name,
        "status": status,
        "source": str(source.resolve()),
        "metadata": str(metadata_path.resolve()),
        "outputs": paths,
        "source_csv_sha256": record["source_csv_sha256"],
        "output_sha256": record["output_sha256"],
    }


def build_gpu_cost_validation_report(exp_dir: Path, phase_status: dict) -> dict:
    reports = exp_dir / "reports"
    output_root = reports / "gpu_cost_validation"
    tables_dir = output_root / "tables"
    output_root.mkdir(parents=True, exist_ok=True)
    design_path = exp_dir / "checkpoints" / "gpu_cost_validation_design.json"
    design = (
        json.loads(design_path.read_text(encoding="utf-8"))
        if design_path.is_file()
        else {}
    )
    processes, collection_failures = _collect_processes(exp_dir)
    trajectories = design.get("trajectories", [])
    trajectory_map = {
        (str(row["dataset_id"]), str(row["sequence_id"])): row
        for row in trajectories
    }
    frozen_cfg = design.get("configuration", {})
    geometry_cfg = frozen_cfg.get("geometry", {})
    execution_cfg = frozen_cfg.get("execution", {})
    regional_configurations = (
        len(geometry_cfg.get("halo_each_side_pixels", [48, 96]))
        * len(geometry_cfg.get("budgets_regions", [1, 4, 8]))
    )
    repetitions_per_case = int(
        execution_cfg.get("process_repetitions_per_case", 10)
    )
    expected_processes = (
        len(trajectories) * (1 + regional_configurations) * repetitions_per_case
    )
    summary_rows = []
    quality_latency_rows = []

    for process in processes:
        key = (str(process["dataset_id"]), str(process["sequence_id"]))
        trajectory = trajectory_map.get(key)

        if not isinstance(trajectory, dict):
            collection_failures.append(
                {"unit": process["unit_key"], "reason": "trajectory absent from frozen design"},
            )
            continue

        summary = _summarize_process(process)
        summary_rows.append(summary)
        quality = _quality_record(process, trajectory)
        noevent = float(summary["noevent_end_to_end_latency_ms_median"])
        event = float(summary["event_cuda_event_elapsed_ms_median"])
        quality_latency_rows.append({
            **{key_name: process.get(key_name) for key_name in (
                "scene_id", "dataset_id", "sequence_id", "frame", "state_sha256", "variant",
                "halo_each_side_pixels", "budget_regions", "region_count", "process_replicate",
                "environment_classification", "attempt_id", "record_sha256", "raw_samples_sha256",
                "cold_first_frame_e2e_wall_ms"
            )},
            "end_to_end_latency_median_ms_no_events": noevent,
            "cuda_event_elapsed_median_ms_same_oidn_stream": event,
            "cold_first_frame_e2e_wall_ms": process.get("cold_first_frame_e2e_wall_ms"),
            "quality_reference": trajectory["reference_variant"],
            **quality,
            "timing_validity": process["environment_classification"],
            "measurement_status": (
                "EXPLORATORY"
                if process["environment_classification"].startswith("EXPLORATORY")
                else "MEASURED_NONEXCLUSIVE"
            ),
        })

    summary_path = tables_dir / "gpu_cost_process_summary.csv"
    quality_path = tables_dir / "gpu_cost_quality_latency.csv"
    _write_csv(summary_path, summary_rows)
    _write_csv(quality_path, quality_latency_rows)
    # Strictly pair each regional process to its FullRUN process in the same trajectory/repetition.
    by_key = {(str(p["dataset_id"]), str(p["sequence_id"]), int(p["process_replicate"]), str(p["variant"])): p
              for p in summary_rows}
    paired_rows = []

    for row in quality_latency_rows:
        if row["variant"] == "FullRUN":
            continue

        full = by_key.get(
            (str(row["dataset_id"]), str(row["sequence_id"]), int(row["process_replicate"]), "FullRUN"),
        )

        if not full:
            continue

        full_event = float(full["event_cuda_event_elapsed_ms_median"])
        full_e2e = float(full.get("noevent_end_to_end_latency_ms_median"))
        regional_event = float(row["cuda_event_elapsed_median_ms_same_oidn_stream"])
        regional_e2e = float(row["end_to_end_latency_median_ms_no_events"])
        full_cold = float(full["cold_first_frame_e2e_wall_ms"])
        regional_cold = float(row["cold_first_frame_e2e_wall_ms"])
        faster_event = regional_event < full_event
        faster_e2e = regional_e2e < full_e2e
        faster_cold = regional_cold < full_cold
        quality_pass = bool(row["strict_zero_delta_vs_fullrun_pass"])
        paired_rows.append({
            **{key: row.get(key) for key in (
                "scene_id", "dataset_id", "sequence_id", "process_replicate", "variant",
                "halo_each_side_pixels", "budget_regions", "state_sha256", "attempt_id"
            )},
            "fullrun_event_median_ms": full_event, "regional_event_median_ms": regional_event,
            "event_speedup_vs_fullrun": full_event / max(regional_event, 1e-12),
            "fullrun_e2e_median_ms": full_e2e, "regional_e2e_median_ms": regional_e2e,
            "end_to_end_speedup_vs_fullrun": full_e2e / max(regional_e2e, 1e-12),
            "fullrun_cold_first_frame_ms": full_cold,
            "regional_cold_first_frame_ms": regional_cold,
            "cold_first_frame_speedup_vs_fullrun": full_cold / max(regional_cold, 1e-12),
            "faster_cold_first_frame": faster_cold,
            "faster_by_event_time": faster_event, "faster_end_to_end": faster_e2e,
            "quality_pass_strict_zero_delta_vs_fullrun": quality_pass,
            "both_gates_pass_strict_zero_delta_diagnostic": faster_e2e and quality_pass,
            "E_REGIONAL_MSE": row.get("E_REGIONAL_MSE"), "E_FULLRUN_MSE": row.get("E_FULLRUN_MSE"),
            "D_REGIONAL_MSE": row.get("D_REGIONAL_MSE"),
            "timing_validity": row.get("timing_validity"),
        })

    paired_path = tables_dir / "gpu_cost_paired_speedups.csv"
    _write_csv(paired_path, paired_rows)
    cold_warm_rows = _cold_warm_summary_rows(paired_rows)
    cold_warm_path = tables_dir / "gpu_cost_cold_warm_summary.csv"
    _write_csv(cold_warm_path, cold_warm_rows)

    phase_name_status = str(phase_status.get("gpu_cost_validation", {}).get("status", "NOT_RUN"))
    complete = len(processes) == expected_processes and expected_processes > 0 and not collection_failures
    parity_ok = bool(processes) and all(p["default_device_output_parity"].get("bitwise_equal") is True for p in processes)

    if not processes or not parity_ok:
        report_status = "BLOCKED"
    elif not complete:
        report_status = "INCONCLUSIVE"
    else:
        report_status = "EXPLORATORY" if any("WDDM" in str(p["environment_classification"]) for p in processes) else phase_name_status

    figure_records = []

    if quality_latency_rows:
        # 1. FullRUN versus regional end-to-end latency, with trajectory-level medians.
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        plot_rows = []
        variants_plot = ["FullRUN", *[f"RegionalOIDN_h{h}_k{k}" for h in (48, 96) for k in (1, 4, 8)]]

        for seq in sorted({r["sequence_id"] for r in quality_latency_rows}):
            curr = [r for r in quality_latency_rows if r["sequence_id"] == seq]

            for item in curr:
                plot_rows.append({
                    "sequence_id": seq, "scene_id": item["scene_id"], "variant": item["variant"],
                    "process_replicate": item["process_replicate"],
                    "end_to_end_latency_ms": item["end_to_end_latency_median_ms_no_events"],
                    "measurement_validity": item["measurement_status"]
                })

            x_values, y_values = [], []

            for variant in variants_plot:
                values = [float(row["end_to_end_latency_median_ms_no_events"]) for row in curr
                          if row["variant"] == variant]

                if values:
                    x_values.append(variants_plot.index(variant))
                    y_values.append(_median(values))

            if x_values:
                ax.plot(x_values, y_values, marker="o", label=seq)

        ax.set_ylabel("Steady end-to-end latency (ms, no CUDA-event instrumentation)")
        ax.set_xlabel("Regional configuration within each trajectory")
        ax.set_xticks(list(range(len(variants_plot))), variants_plot, rotation=65, ha="right", fontsize=7)
        ax.set_title("FullRUN and regional end-to-end latency; one fixed frame per trajectory")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=6, ncol=2)
        figure_records.append(_save_figure(output_root, "fullrun_vs_regional_e2e_latency", plot_rows,
            exp_dir.name, report_status))

        # Cold startup-inclusive first frame versus warm repeated execution on resident inputs.
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(cold_warm_rows), dtype=float)
        width = 0.36
        cold_med = np.array([float(row["median_cold_first_frame_speedup"]) for row in cold_warm_rows])
        warm_med = np.array([float(row["median_warm_fixed_input_speedup"]) for row in cold_warm_rows])
        cold_err = np.array([
            [max(0.0, float(row["median_cold_first_frame_speedup"]) - float(row["cold_speedup_p10"]))
             for row in cold_warm_rows],
            [max(0.0, float(row["cold_speedup_p90"]) - float(row["median_cold_first_frame_speedup"]))
             for row in cold_warm_rows],
        ])
        warm_err = np.array([
            [max(0.0, float(row["median_warm_fixed_input_speedup"]) - float(row["warm_speedup_p10"]))
             for row in cold_warm_rows],
            [max(0.0, float(row["warm_speedup_p90"]) - float(row["median_warm_fixed_input_speedup"]))
             for row in cold_warm_rows],
        ])
        ax.bar(
            x - width / 2,
            cold_med,
            width,
            yerr=cold_err,
            capsize=3,
            label='Cold first frame incl. setup',
            color='#4b88b8',
        )
        ax.bar(
            x + width / 2,
            warm_med,
            width,
            yerr=warm_err,
            capsize=3,
            label='Warm fixed-input execution',
            color='#e28b38',
        )
        ax.axhline(1.0, color="#333333", linewidth=1, linestyle="--", label="FullRUN parity")
        ax.set_xticks(
            x,
            [f"K={row['budget_regions']}\nH={row['halo_each_side_pixels']}" for row in cold_warm_rows],
        )
        ax.set_ylabel("Paired speedup vs FullRUN (median; >1 is faster)")
        ax.set_title("Startup-inclusive frame cost versus resident-input execution")
        ax.grid(axis="y", alpha=.25)
        ax.legend(fontsize=8)
        figure_records.append(_save_figure(
            output_root, "cold_first_frame_vs_warm_resident_input", cold_warm_rows,
            exp_dir.name, report_status))

        # 2. Halo GPU-cost comparison.
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        halo_rows = []

        for scene in sorted({r["scene_id"] for r in quality_latency_rows}):
            for halo in (48, 96):
                for budget in (1, 4, 8):
                    vals = [float(r["cuda_event_elapsed_median_ms_same_oidn_stream"]) for r in quality_latency_rows
                            if r["scene_id"] == scene and r["variant"] == f"RegionalOIDN_h{halo}_k{budget}"]

                    if vals:
                        item = {
                            "scene_id": scene, "halo_each_side_pixels": halo, "budget_regions": budget,
                            "median_cuda_event_ms": _median(vals), "p10": _q(vals, 10), "p90": _q(vals, 90),
                            "process_count": len(vals), "measurement_validity": report_status
                        }
                        halo_rows.append(item)

        colors = {48: "#2864a5", 96: "#d07422"}

        for halo in (48, 96):
            vals = []

            for budget in (1, 4, 8):
                matching_events = [
                    float(row["cuda_event_elapsed_median_ms_same_oidn_stream"])
                    for row in quality_latency_rows
                    if row["variant"] == f"RegionalOIDN_h{halo}_k{budget}"
                ]
                vals.append(_median(matching_events))

            if any(value is not None for value in vals):
                ax.plot([1, 4, 8], vals, marker="o", color=colors[halo], label=f"halo {halo}px")

        ax.set_xlabel("Number of refreshed regions (K)")
        ax.set_ylabel("Same-stream CUDA event elapsed time (ms)")
        ax.set_title("Regional GPU-stream cost by halo")
        ax.grid(True, alpha=.25)
        ax.legend()
        figure_records.append(_save_figure(output_root, "halo48_vs_96_gpu_cost", halo_rows,
            exp_dir.name, report_status))

        # 3. Non-overlapping execution and output stages; cold setup is kept separate.
        fig, ax = plt.subplots(figsize=(9, 4.8))
        breakdown_rows = []

        for variant in sorted({str(r["variant"]) for r in summary_rows}):
            curr = [r for r in summary_rows if r["variant"] == variant]

            if not curr:
                continue

            execute = _median([float(r["noevent_host_execute_api_ms_median"]) for r in curr])
            sync = _median([float(r["noevent_host_sync_wait_ms_median"]) for r in curr])
            e2e_exec_sync = _median([float(r["noevent_execute_and_sync_wall_ms_median"]) for r in curr])
            unexplained = max(0.0, float(e2e_exec_sync or 0) - float(execute or 0) - float(sync or 0))
            readback = _median([float(r["noevent_readback_ms_median"]) for r in curr])
            comp = _median([float(r["noevent_composition_ms_median"]) for r in curr])
            setup_vals = [json.loads(r["setup_stages_ms"]) for r in curr]
            production_setup_components = {
                "input_file_read", "host_region_crop_views", "oidn_device_create_and_commit_wall",
                "buffer_allocation_api_ms", "host_array_pack_ms", "buffer_write_api_ms",
                "filter_create_and_config_api_ms", "filter_commit_api_ms",
                "oidn_device_sync_after_buffer_filter_setup",
            }
            setup = _median(
                [
                    sum(float(item.get(key, 0.0)) for key in production_setup_components)
                    for item in setup_vals
                ]
            )
            breakdown_rows.append({
                "variant": variant, "host_execute_api_ms": execute, "sync_wait_ms": sync,
                "unattributed_execute_sync_wall_ms": unexplained,
                "output_readback_ms": readback, "composition_ms": comp,
                "one_time_setup_component_sum_ms": setup,
                "process_count": len(curr), "measurement_validity": report_status
            })

        labels = [r["variant"] for r in breakdown_rows]
        bottoms = np.zeros(len(labels))

        for name, label in (
                ("host_execute_api_ms", "Host OIDN execute API"), ("sync_wait_ms", "Host sync wait"),
                ("unattributed_execute_sync_wall_ms", "Other call/sync wall"),
                ("output_readback_ms", "Output readback"), ("composition_ms", "Core paste/composition")
        ):
            vals = np.array([float(r.get(name) or 0) for r in breakdown_rows])
            ax.bar(labels, vals, bottom=bottoms, label=label)
            bottoms += vals

        ax.set_ylabel("Median steady pipeline stage time (ms)")
        ax.set_title("Disjoint steady stages; one-time setup is reported separately")
        ax.tick_params(axis="x", rotation=65, labelsize=7)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=.2)
        figure_records.append(_save_figure(output_root, "inference_and_pipeline_overhead", breakdown_rows,
            exp_dir.name, report_status))

        # 4. Modelled geometric costs versus measured event durations.
        fig, ax = plt.subplots(figsize=(6, 5))
        model_rows = []

        for row in quality_latency_rows:
            if row["variant"] == "FullRUN":
                continue

            full = by_key.get(
                (str(row["dataset_id"]), str(row["sequence_id"]), int(row["process_replicate"]), "FullRUN"),
            )

            if not full:
                continue

            full_event = float(full["event_cuda_event_elapsed_ms_median"])
            frac = float(row["updated_core_pixel_fraction"])
            context = float(row["context_input_pixel_ratio_to_full_frame"])
            model_rows.append({
                "scene_id": row["scene_id"], "sequence_id": row["sequence_id"],
                "variant": row["variant"], "process_replicate": row["process_replicate"],
                "measured_cuda_event_ms": row["cuda_event_elapsed_median_ms_same_oidn_stream"],
                "ideal_pixel_proportional_model_ms": full_event * frac,
                "context_area_model_ms": full_event * context,
                "updated_core_pixel_fraction": frac,
                "context_input_pixel_ratio_to_full_frame": context,
                "measurement_validity": row["measurement_status"]
            })

        if model_rows:
            ax.scatter(
                [r["ideal_pixel_proportional_model_ms"] for r in model_rows],
                [r["measured_cuda_event_ms"] for r in model_rows],
                alpha=.45,
                label="ideal pixel model",
            )
            ax.scatter(
                [r["context_area_model_ms"] for r in model_rows],
                [r["measured_cuda_event_ms"] for r in model_rows],
                alpha=.45,
                marker="x",
                label="context-area model",
            )
            maxv = max(float(r["measured_cuda_event_ms"]) for r in model_rows)
            ax.plot([0, maxv], [0, maxv], color="black", linewidth=.8, linestyle="--")

        ax.set_xlabel("Area model cost (ms, normalized by paired FullRUN)")
        ax.set_ylabel("Measured CUDA-event elapsed (ms)")
        ax.set_title("Geometric cost models versus same-stream measurement")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=7)
        figure_records.append(_save_figure(output_root, "measured_vs_geometric_cost_models", model_rows,
            exp_dir.name, report_status))

        # 5. Quality-latency frontier without selecting a perceptual tolerance.
        fig, ax = plt.subplots(figsize=(7.4, 5.2))

        for scene in sorted({r["scene_id"] for r in quality_latency_rows}):
            for variant in sorted({str(r["variant"]) for r in quality_latency_rows}):
                vals = [r for r in quality_latency_rows if r["scene_id"] == scene and r["variant"] == variant]

                if not vals:
                    continue

                x = [float(r["end_to_end_latency_median_ms_no_events"]) for r in vals]
                y = [float(r["E_REFERENCE_METRIC"] if variant == "FullRUN" else r["E_REGIONAL_MSE"]) for r in vals]
                ax.scatter(x, y, label=f"{scene}: {variant}", alpha=.7, s=23)

        ax.set_xlabel("Steady end-to-end latency (ms)")
        ax.set_ylabel("Global linear HDR RGB MSE versus independent PathTracer reference")
        ax.set_title("Measured quality–latency points; no perceptual threshold selected")
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=5, ncol=2)
        figure_records.append(_save_figure(output_root, "quality_latency_pareto", quality_latency_rows,
            exp_dir.name, report_status))

        # 6. Refresh count versus paired measured speedup.
        fig, ax = plt.subplots(figsize=(7.0, 4.6))
        speed_rows = []

        for halo in (48, 96):
            for budget in (1, 4, 8):
                vals = [float(r["event_speedup_vs_fullrun"]) for r in paired_rows
                        if r["halo_each_side_pixels"] == halo and int(r["budget_regions"]) == budget]

                if vals:
                    speed_rows.append({
                        "halo_each_side_pixels": halo, "budget_regions": budget,
                        "median_paired_event_speedup": _median(vals), "p10": _q(vals, 10), "p90": _q(vals, 90),
                        "paired_process_count": len(vals), "measurement_validity": report_status
                    })

            cur = [r for r in speed_rows if r["halo_each_side_pixels"] == halo]

            if cur:
                ax.plot(
                    [int(r["budget_regions"]) for r in cur],
                    [float(r["median_paired_event_speedup"]) for r in cur],
                    marker="o",
                    label=f"halo {halo}px",
                )

        ax.axhline(1.0, color="black", linewidth=.8, linestyle="--")
        ax.set_xlabel("Refreshed regions K")
        ax.set_ylabel("Paired FullRUN / Regional CUDA-event ratio (>1 faster)")
        ax.set_title("Refresh budget versus measured stream-time speedup")
        ax.grid(True, alpha=.25)
        ax.legend()
        figure_records.append(_save_figure(output_root, "region_count_vs_measured_speedup", speed_rows,
            exp_dir.name, report_status))

        # 7. Scene and trajectory timing variability: each dot is a process summary.
        fig, ax = plt.subplots(figsize=(9, 4.8))
        variability_rows = []
        trajectories_order = sorted({r["sequence_id"] for r in quality_latency_rows})
        variants_order = ["FullRUN", *[f"RegionalOIDN_h{h}_k{k}" for h in (48, 96) for k in (1, 4, 8)]]
        data, labels = [], []

        for sequence in trajectories_order:
            for variant in variants_order:
                vals = [float(r["end_to_end_latency_median_ms_no_events"]) for r in quality_latency_rows
                        if r["sequence_id"] == sequence and r["variant"] == variant]

                if vals:
                    data.append(vals)
                    labels.append(f"{sequence}\n{variant}")

                    for value in vals:
                        variability_rows.append({
                            "sequence_id": sequence, "variant": variant,
                            "process_end_to_end_median_ms": value,
                            "measurement_validity": report_status
                        })

        if data:
            ax.boxplot(data, tick_labels=labels, showfliers=True, whis=(10, 90))

        ax.set_ylabel("Process-median steady end-to-end latency (ms)")
        ax.set_title("Timing variability by trajectory/configuration (descriptive process replicates)")
        ax.tick_params(axis="x", rotation=90, labelsize=5)
        ax.grid(axis="y", alpha=.2)
        figure_records.append(_save_figure(output_root, "scene_wise_timing_variability", variability_rows,
            exp_dir.name, report_status))

        # 8. Timing distribution and sampled interference diagnostics.
        fig, ax = plt.subplots(figsize=(7.4, 5))
        interference_rows = []

        for row in summary_rows:
            interference_rows.append({
                "scene_id": row["scene_id"], "sequence_id": row["sequence_id"],
                "variant": row["variant"], "replicate": row["process_replicate"],
                "steady_e2e_median_ms": row["noevent_end_to_end_latency_ms_median"],
                "gpu_utilization_max_observed_percent": row["max_observed_gpu_utilization_percent"],
                "wddm_observed": row["wddm_observed"],
                "graphics_context_rows": row["visible_graphics_context_rows"],
                "environment_classification": row["environment_classification"],
                "measurement_validity": report_status
            })

        valid_scatter = [r for r in interference_rows if r["gpu_utilization_max_observed_percent"] is not None]

        if valid_scatter:
            ax.scatter(
                [r["gpu_utilization_max_observed_percent"] for r in valid_scatter],
                [r["steady_e2e_median_ms"] for r in valid_scatter],
                alpha=.55,
            )

        ax.set_xlabel("Maximum nvidia-smi GPU utilization sampled in process (%)")
        ax.set_ylabel("Steady end-to-end latency (ms)")
        ax.set_title("Timing versus coarse GPU activity snapshots; WDDM is non-exclusive")
        ax.grid(True, alpha=.25)
        figure_records.append(_save_figure(output_root, "timing_distribution_and_interference", interference_rows,
            exp_dir.name, report_status))

    process_count_by_case: dict[str, int] = {}

    for row in summary_rows:
        key = f"{row['scene_id']}|{row['sequence_id']}|{row['variant']}"
        process_count_by_case[key] = process_count_by_case.get(key, 0) + 1

    expected_per_case = int(
        design.get("configuration", {})
        .get("execution", {})
        .get("process_repetitions_per_case", 10)
    )
    process_summary = []

    for row in summary_rows:
        pair = next(
            (
                candidate
                for candidate in paired_rows
                if candidate["dataset_id"] == row.get("dataset_id")
                and candidate["sequence_id"] == row.get("sequence_id")
                and int(candidate["process_replicate"])
                == int(row["process_replicate"])
                and candidate["variant"] == row.get("variant")
            ),
            None,
        )
        quality_row = next(
            (
                candidate
                for candidate in quality_latency_rows
                if candidate.get("dataset_id") == row.get("dataset_id")
                and candidate.get("sequence_id") == row.get("sequence_id")
                and int(candidate.get("process_replicate"))
                == int(row.get("process_replicate"))
                and candidate.get("variant") == row.get("variant")
            ),
            None,
        )
        process_summary.append({
            **row,
            "quality_E_REFERENCE_MSE": (quality_row or {}).get("E_REFERENCE_METRIC"),
            "quality_E_REGIONAL_MSE": (quality_row or {}).get("E_REGIONAL_MSE"),
            "quality_E_FULLRUN_MSE": (quality_row or {}).get("E_FULLRUN_MSE"),
            "quality_D_REGIONAL_MSE": (quality_row or {}).get("D_REGIONAL_MSE"),
            "quality_zero_delta_vs_fullrun": (quality_row or {}).get("strict_zero_delta_vs_fullrun_pass"),
            "paired_event_speedup": (pair or {}).get("event_speedup_vs_fullrun"),
            "paired_e2e_speedup": (pair or {}).get("end_to_end_speedup_vs_fullrun"),
            "paired_both_gates_strict_diagnostic": (pair or {}).get("both_gates_pass_strict_zero_delta_diagnostic"),
            "process_count_in_case": process_count_by_case.get(
                f"{row['scene_id']}|{row['sequence_id']}|{row['variant']}", 0
            ),
            "expected_processes_per_case": expected_per_case,
        })

    process_summary_path = tables_dir / "gpu_cost_process_summary.csv"
    quality_path = tables_dir / "gpu_cost_quality_latency.csv"
    paired_path = tables_dir / "gpu_cost_paired_speedups.csv"
    # Re-write the main output tables as stable row projections.
    _write_csv(process_summary_path, process_summary)
    _write_csv(quality_path, quality_latency_rows)
    _write_csv(paired_path, paired_rows)

    paired_speedups = [float(row["end_to_end_speedup_vs_fullrun"]) for row in paired_rows]
    event_speedups = [float(row["event_speedup_vs_fullrun"]) for row in paired_rows]
    strict_both = sum(bool(row["both_gates_pass_strict_zero_delta_diagnostic"]) for row in paired_rows)
    faster_e2e_count = sum(bool(row["faster_end_to_end"]) for row in paired_rows)
    wddm_count = sum("WDDM" in str(p["environment_classification"]) for p in processes)
    summary_path = reports / "gpu_cost_validation_summary.json"
    failure_rows = collection_failures

    if processes:
        per_scene = []

        for scene in sorted({str(row["scene_id"]) for row in process_summary}):
            scene_reg = [row for row in process_summary if row["scene_id"] == scene and row["variant"] != "FullRUN"]
            scene_pairs = [row for row in paired_rows if row["scene_id"] == scene]
            per_scene.append({
                "scene_id": scene,
                "valid_processes": sum(row["scene_id"] == scene for row in process_summary),
                "trajectory_count": len({row["sequence_id"] for row in scene_reg}),
                "regional_median_event_speedup": _median([
                    float(row["event_speedup_vs_fullrun"]) for row in scene_pairs
                ]),
                "regional_median_e2e_speedup": _median([
                    float(row["end_to_end_speedup_vs_fullrun"])
                    for row in scene_pairs
                ]),
                "regional_faster_e2e_pairs": sum(row["faster_end_to_end"] for row in scene_pairs),
                "strict_zero_delta_both_gate_pairs": sum(
                    row["both_gates_pass_strict_zero_delta_diagnostic"]
                    for row in scene_pairs
                ),
                "measurement_validity": report_status,
            })

        _write_csv(tables_dir / "gpu_cost_scene_summary.csv", per_scene)
        case_summaries = []

        for key in sorted({(row["scene_id"], row["sequence_id"], row["variant"]) for row in process_summary}):
            rows = [row for row in process_summary if (row["scene_id"], row["sequence_id"], row["variant"]) == key]
            quality_row = rows[0]
            case_summaries.append({
                "scene_id": key[0], "sequence_id": key[1], "variant": key[2],
                "process_count": len(rows), "expected_process_count": expected_per_case,
                "median_event_ms": _median([
                    float(row["event_cuda_event_elapsed_ms_median"])
                    for row in rows
                ]),
                "p10_process_median_event_ms": _q([
                    float(row["event_cuda_event_elapsed_ms_median"])
                    for row in rows
                ], 10),
                "p90_process_median_event_ms": _q([
                    float(row["event_cuda_event_elapsed_ms_median"])
                    for row in rows
                ], 90),
                "median_e2e_ms": _median([
                    float(row["noevent_end_to_end_latency_ms_median"])
                    for row in rows
                ]),
                "median_quality_E_REGIONAL_MSE": quality_row.get("quality_E_REGIONAL_MSE"),
                "median_quality_E_REFERENCE_MSE": quality_row.get("quality_E_REFERENCE_MSE"),
                "quality_zero_delta_gate": quality_row.get("quality_zero_delta_vs_fullrun"),
                "measurement_validity": report_status,
            })

        _write_csv(tables_dir / "gpu_cost_case_summary.csv", case_summaries)

    output_files = [path for path in output_root.rglob("*") if path.is_file()]
    output_files.extend([summary_path, process_summary_path, quality_path, paired_path])

    atomic_write_json(summary_path, {
        "schema": "research_gpu_cost_validation_report_v1", "status": report_status,
        "phase_status": phase_name_status, "experiment_id": exp_dir.name,
        "design_fingerprint": design.get("design_fingerprint"),
        "planned_process_units": expected_processes, "valid_process_units": len(processes),
        "expected_process_repetitions_per_case": expected_per_case,
        "valid_scene_count": len({p["scene_id"] for p in processes}),
        "valid_trajectory_count": len({p["sequence_id"] for p in processes}),
        "bitwise_output_parity_count": sum(
            process["default_device_output_parity"].get("bitwise_equal") is True
            for process in processes
        ),
        "wddm_process_count": wddm_count, "paired_comparisons": len(paired_rows),
        "faster_e2e_pairs": faster_e2e_count, "strict_zero_delta_both_gate_pairs": strict_both,
        "median_event_speedup": _median(event_speedups), "median_end_to_end_speedup": _median(paired_speedups),
        "collection_failures": failure_rows, "figures": figure_records,
        "source_files": {str(p.resolve()): sha256_file(p) for p in
                         (design_path, process_summary_path, quality_path, paired_path, cold_warm_path) if p.is_file()},
        "outputs": [str(p.resolve()) for p in sorted(set(output_files)) if p.is_file()],
    })
    return {
        "summary": str(summary_path.resolve()),
        "status": report_status, "valid_process_units": len(processes),
        "planned_process_units": expected_processes,
        "figures": figure_records,
        "outputs": [str(p.resolve()) for p in sorted(set(output_files)) if p.is_file()]
    }
