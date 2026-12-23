import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...core.io import canonical_digest, sha256_file

from .stage_b import (
    EXTENSION_ROOT,
    PROTOCOL_JSON,
    ROOT,
    STAGE_B_ROOT,
    _atomic_json,
    _median,
    _now,
    _percentile,
    _read_csv,
    _write_csv,
)

from ...denoising.backends import build_optix_native_backend


def run_optix_latency_breakdown(source_root: Path) -> dict:
    if not PROTOCOL_JSON.is_file():
        raise FileNotFoundError("Lock Stage B protocol before the OptiX breakdown")

    lock = json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))

    if lock.get("status") != "LOCKED_BEFORE_TEST_EVALUATION":
        raise ValueError("Stage B protocol is not locked")

    build = build_optix_native_backend()
    # This focused follow-up reuses the three frozen source trajectories and uses
    # one separate process per trajectory, with FullRUN and K=1/4/8 paired in-process.
    source_root = source_root.expanduser().resolve(strict=True)

    if not source_root.is_dir():
        raise NotADirectoryError(source_root)

    selected = [
        "arcade_camera_cut_independent_128spp",
        "extension_hf_geometry_lateral_pan",
        "extension_glossy_materials_camera_cut"
    ]
    out_root = STAGE_B_ROOT / "optix_latency_breakdown"
    state_path = out_root / "checkpoints" / "optix_breakdown_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {
            "schema": "stage_b_optix_breakdown_state_v1",
            "design_fingerprint": lock["design_fingerprint"],
            "instrumented_source_sha256": build["source_sha256"],
            "instrumented_dll_sha256": build["shared_library_sha256"],
            "status": "RUNNING",
            "units": {},
        }
    )

    if state.get("design_fingerprint") != lock["design_fingerprint"]:
        raise ValueError("OptiX breakdown checkpoint belongs to another Stage B design")

    source_changed = state.get("instrumented_source_sha256") != build["source_sha256"]
    library_changed = state.get("instrumented_dll_sha256") != build["shared_library_sha256"]
    if source_changed or library_changed:
        raise ValueError(
            "Instrumented OptiX backend changed after this bounded measurement began; preserve and version the run",
        )

    out_root.mkdir(parents=True, exist_ok=True)
    native_library = Path(build["shared_library"]).resolve()
    units = []

    for dataset_id in selected:
        unit_key = f"{dataset_id}__stageb_rep1"
        old = state["units"].get(unit_key, {})
        source_dir = source_root / f"{dataset_id}__rep1"
        source_jobs = sorted(source_dir.glob("attempt_*/job.json"))

        if not source_jobs:
            raise FileNotFoundError(f"No hash-validated OptiX source job for {dataset_id}")

        source_job_path = source_jobs[-1]
        source_job = json.loads(source_job_path.read_text(encoding="utf-8"))
        source_summary_path = source_job_path.parent / "summary.json"
        source_summary = json.loads(source_summary_path.read_text(encoding="utf-8"))

        source_is_valid = (
            source_summary.get("status") == "COMPLETE"
            and source_job.get("unit_fingerprint")
            == source_summary.get("unit_fingerprint")
        )
        if not source_is_valid:
            raise ValueError(f"Source OptiX process is not complete for {dataset_id}")

        job = dict(source_job)
        job.update({
            "experiment_id": "stage_b_optix_latency_breakdown_20261111",
            "replicate": 2,
            "unit_key": unit_key,
            "shared_library": str(native_library),
            "out_dir": str((out_root / "measurements" / unit_key / "fingerprint_placeholder").resolve()),
            "measurement_order_seed": int(source_job["measurement_order_seed"]) + 87731,
            "stage_b_parent_job_sha256": sha256_file(source_job_path),
            "stage_b_instrumented_cpp_sha256": build["source_sha256"],
            "stage_b_instrumented_dll_sha256": build["shared_library_sha256"],
            "stage_b_validity": "EXPLORATORY_WDDM"
        })
        stable_job = {key: value for key, value in job.items() if key != "out_dir"}
        unit_fp = canonical_digest({
            "stage_b_design": lock["design_fingerprint"],
            "job": stable_job,
            "instrumented_cpp_sha256": build["source_sha256"],
            "instrumented_dll_sha256": build["shared_library_sha256"],
            "worker_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "workers" / "optix_cross.py"),
            "backend_sha256": sha256_file(ROOT / "src" / "research_pipeline" / "denoising" / "backends.py")
        })

        reusable = (
            old.get("status") == "COMPLETE"
            and old.get("unit_fingerprint") == unit_fp
            and _valid_optix_breakdown_summary(Path(old["summary_path"]), unit_fp)
        )
        if reusable:
            units.append({
                "unit_key": unit_key,
                "status": "REUSED",
                "summary_path": old["summary_path"],
            })
            continue

        attempt_name = datetime.now(timezone.utc).strftime("attempt_%Y%m%dT%H%M%S%fZ")
        attempt = out_root / "measurements" / unit_key / attempt_name
        attempt.mkdir(parents=True, exist_ok=False)
        job["out_dir"] = str(attempt.resolve())
        job["unit_fingerprint"] = unit_fp
        job_path = attempt / "job.json"
        _atomic_json(job_path, job)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        env["PYTHONIOENCODING"] = "utf-8"
        log_path = attempt / "worker.log"

        try:
            with log_path.open("w", encoding="utf-8") as log:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.research_pipeline.workers.optix_cross",
                        "--job",
                        str(job_path),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                    check=False,
                )

            summary_path = attempt / "summary.json"
            valid = proc.returncode == 0 and _valid_optix_breakdown_summary(summary_path, unit_fp)
            status = "COMPLETE" if valid else "INVALID"
            error = None if valid else f"worker_return_code={proc.returncode}; summary/hash validation failed"
            return_code = proc.returncode
        except Exception as exc:
            summary_path = attempt / "summary.json"
            status, error, return_code = "FAILED", f"{type(exc).__name__}: {exc}", None

        record = {
            "status": status,
            "dataset_id": dataset_id,
            "unit_key": unit_key,
            "unit_fingerprint": unit_fp,
            "source_job_path": str(source_job_path.resolve()),
            "source_job_sha256": sha256_file(source_job_path),
            "job_path": str(job_path.resolve()),
            "job_sha256": sha256_file(job_path),
            "summary_path": str(summary_path.resolve()),
            "log_path": str(log_path.resolve()),
            "return_code": return_code,
            "error": error,
            "completed_utc": _now(),
        }

        if old:
            state.setdefault("superseded_unit_records", []).append(old)

        state["units"][unit_key] = record
        state["updated_utc"] = _now()
        state["status"] = "RUNNING"
        _atomic_json(state_path, state)
        units.append(
            {"unit_key": unit_key, "status": status, "summary_path": str(summary_path.resolve()), "error": error},
        )

    all_units_complete = all(
        record.get("status") == "COMPLETE"
        for record in state["units"].values()
    )
    state["status"] = "COMPLETE" if all_units_complete else "PARTIAL"
    state["updated_utc"] = _now()
    _atomic_json(state_path, state)

    if state["status"] == "COMPLETE":
        aggregate_optix_breakdown()

    return {
        "status": state["status"],
        "units_this_call": units,
        "completed_units": sum(r.get("status") == "COMPLETE" for r in state["units"].values()),
        "expected_units": len(selected),
        "checkpoint": str(state_path.resolve()),
        "instrumented_dll_sha256": build["shared_library_sha256"]
    }


def _valid_optix_breakdown_summary(path: Path, fingerprint: str) -> bool:
    try:
        if not path.is_file():
            return False

        value = json.loads(path.read_text(encoding="utf-8"))

        if value.get("status") != "COMPLETE" or value.get("unit_fingerprint") != fingerprint:
            return False

        artifacts = value.get("artifacts", {})

        if not artifacts:
            return False

        artifact_rows = list(artifacts.values()) if isinstance(artifacts, dict) else artifacts

        if not isinstance(artifact_rows, list):
            return False

        for artifact in artifact_rows:
            apath = Path(artifact["path"])

            if not apath.is_file() or sha256_file(apath) != artifact["sha256"]:
                return False

        return int(value.get("timing_sample_count", 0)) == 60
    except (OSError, ValueError, TypeError, KeyError):
        return False


def aggregate_optix_breakdown() -> dict:
    state_path = STAGE_B_ROOT / "optix_latency_breakdown" / "checkpoints" / "optix_breakdown_state.json"
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))
    all_rows, units = [], []
    ratio_summary_rows = []
    unit_records = state.get("units", {})

    if not isinstance(unit_records, dict):
        raise ValueError(f"OptiX breakdown checkpoint has an invalid units map: {state_path}")

    for unit_key, record in sorted(unit_records.items(), key=lambda item: str(item[0])):
        summary_path = Path(record["summary_path"])
        if (
            record.get("status") != "COMPLETE"
            or not _valid_optix_breakdown_summary(
                summary_path,
                record["unit_fingerprint"],
            )
        ):
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        timing_path = next(
            Path(item["path"])
            for item in summary["artifacts"]
            if Path(item["path"]).name
            in {"streaming_timing_samples.csv", "streaming_timings.csv"}
        )
        rows = _read_csv(timing_path)

        for row in rows:
            row["stage_b_unit_key"] = unit_key
            row["stage_b_summary_path"] = str(summary_path.resolve())
            row["stage_b_summary_sha256"] = sha256_file(summary_path)
            row["timing_validity"] = "EXPLORATORY_WDDM"

        all_rows.extend(rows)
        units.append({
            "unit_key": unit_key,
            "dataset_id": record["dataset_id"],
            "summary_path": str(summary_path.resolve()),
            "summary_sha256": sha256_file(summary_path),
            "backend_metadata": summary.get("backend_metadata"),
            "gpu_environment": summary.get("gpu_environment"),
        })

    if len(units) != 3 or len(all_rows) != 180:
        raise ValueError(
            f"Expected 3 complete representative units / 180 timing rows, got {len(units)} / {len(all_rows)}",
        )

    root = STAGE_B_ROOT / "optix_latency_breakdown"
    table_dir = root / "tables"
    _write_csv(table_dir / "optix_timing_breakdown_samples.csv", all_rows)
    source_csv = EXTENSION_ROOT / "tables" / "optix_streaming_timing_samples.csv"
    historical_rows = _read_csv(source_csv) if source_csv.is_file() else []
    _write_csv(table_dir / "optix_historical_timing_samples.csv", historical_rows)
    methods = [("FullRUN", "all"), ("AgeMotion", "1"), ("AgeMotion", "4"), ("AgeMotion", "8")]
    summary_rows = []
    ratio_rows = []

    for ds in sorted({row["dataset_id"] for row in all_rows}):
        for policy, budget in methods:
            group = [
                row
                for row in all_rows
                if row["dataset_id"] == ds
                and row["policy"] == policy
                and str(row["budget_regions"]) == budget
            ]

            if not group:
                raise ValueError(f"Missing OptiX timing condition {ds}/{policy}/K{budget}")

            numeric = [
                "pipeline_latency_ms", "backend_pipeline_wall_ms", "native_host_wall_ms", "cuda_event_denoiser_ms",
                "component_input_upload_host_api_ms", "component_input_upload_cuda_event_ms",
                "component_cache_upload_host_api_ms", "component_cache_upload_cuda_event_ms",
                "component_cache_compose_host_api_ms", "component_cache_compose_cuda_event_ms",
                "component_hdr_intensity_host_api_ms", "component_hdr_intensity_cuda_event_ms",
                "component_denoiser_invoke_host_api_ms", "component_denoiser_invoke_cuda_event_ms",
                "component_synchronization_wait_wall_ms", "component_readback_host_wall_ms",
                "component_output_validation_host_ms", "component_region_validation_host_ms",
                "component_native_other_host_wall_ms", "component_python_input_validation_wall_ms",
                "component_python_output_allocation_wall_ms", "component_python_region_marshalling_wall_ms",
                "component_python_cache_preservation_check_wall_ms", "policy_and_selection_wall_ms"
            ]
            row = {
                "dataset_id": ds,
                "scene_id": group[0]["scene_id"],
                "sequence_id": group[0]["sequence_id"],
                "sequence_type": group[0]["sequence_type"],
                "policy": policy,
                "budget_regions": budget,
                "frame_count": len(group),
                "process_repetitions": 1,
                "timing_validity": "EXPLORATORY_WDDM",
            }

            for col in numeric:
                vals = [float(r[col]) for r in group if r.get(col) not in (None, "")]
                row[f"median_{col}"] = _median(vals)
                row[f"p10_{col}"] = _percentile(vals, 10)
                row[f"p90_{col}"] = _percentile(vals, 90)

            for key in (
                    "setup_worker_initialization_wall_ms", "setup_cuda_context_initialization_wall_ms",
                    "setup_optix_context_stream_setup_wall_ms", "setup_image_buffer_allocation_wall_ms",
                    "setup_full_denoiser_create_host_ms", "setup_full_memory_query_host_ms",
                    "setup_full_state_scratch_allocation_host_ms", "setup_full_denoiser_setup_host_ms",
                    "setup_regional_denoiser_create_host_ms", "setup_regional_memory_query_host_ms",
                    "setup_regional_state_scratch_allocation_host_ms", "setup_regional_denoiser_setup_host_ms",
                    "setup_initialization_sync_wall_ms"
            ):
                vals = [float(r[key]) for r in group if r.get(key) not in (None, "")]
                row[key] = vals[0] if vals else None

            summary_rows.append(row)

        full_by_frame = {
            int(row["frame"]): float(row["pipeline_latency_ms"])
            for row in all_rows
            if row["dataset_id"] == ds and row["policy"] == "FullRUN"
        }

        for policy, budget in methods[1:]:
            region_rows = [
                row
                for row in all_rows
                if row["dataset_id"] == ds
                and row["policy"] == policy
                and str(row["budget_regions"]) == budget
            ]
            ratios = [
                float(row["pipeline_latency_ms"])
                / full_by_frame[int(row["frame"])]
                for row in region_rows
            ]

            for rr in region_rows:
                fullrun_latency = full_by_frame[int(rr["frame"])]
                regional_latency = float(rr["pipeline_latency_ms"])
                ratio_rows.append({
                    "dataset_id": ds,
                    "scene_id": rr["scene_id"],
                    "sequence_id": rr["sequence_id"],
                    "frame": int(rr["frame"]),
                    "method": f"{policy}_K{budget}",
                    "regional_over_fullrun_latency_ratio": (
                        regional_latency / fullrun_latency
                    ),
                    "regional_minus_fullrun_latency_ms": (
                        regional_latency - fullrun_latency
                    ),
                })

            trajectory_row = {
                "dataset_id": ds,
                "scene_id": region_rows[0]["scene_id"],
                "sequence_id": region_rows[0]["sequence_id"],
                "method": f"{policy}_K{budget}",
                "paired_frame_count": len(ratios),
                "median_paired_regional_over_fullrun_ratio": _median(ratios),
                "p10_paired_ratio": _percentile(ratios, 10), "p90_paired_ratio": _percentile(ratios, 90),
                "median_paired_latency_delta_ms": _median([
                    float(row["pipeline_latency_ms"])
                    - full_by_frame[int(row["frame"])]
                    for row in region_rows
                ]),
                "timing_validity": "EXPLORATORY_WDDM",
            }
            ratio_summary_rows.append(trajectory_row)

    _write_csv(table_dir / "optix_latency_ratio_by_trajectory.csv", ratio_rows)
    _write_csv(table_dir / "optix_component_summary.csv", summary_rows)
    _write_csv(table_dir / "optix_paired_latency_summary.csv", ratio_summary_rows)
    _write_csv(table_dir / "optix_instrumented_units.csv", units)
    return {
        "status": "COMPLETE", "timing_rows": len(all_rows),
        "component_summary_rows": len(summary_rows), "paired_comparisons": len(ratio_summary_rows),
        "valid_units": len(units)
    }
