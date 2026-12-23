import argparse
import copy
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...core.io import sha256_file


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    ),
).resolve()
PLAN = OUT / "manifests/latency_job_manifest.json"
# Keep the initial Python 3.14 import-only failure record intact; the actual
# measurement campaign is checkpointed separately under the validated project venv.
STATE = OUT / "manifests/timing_run_state_python311.json"
REPORT_FRAMES = [33, 34, 37, 39]
SEQUENCE_FRAMES = list(range(24, 40))



def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, path)


def expected_ids(core_count: int, frame: int) -> list[int]:
    index = frame - 25
    start = (4 * index) % core_count
    return [(start + offset) % core_count for offset in range(4)]


def finite_positive(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False

    return math.isfinite(number) and number > 0.0


def validate_job(record: dict, job: dict, out_dir: Path) -> dict:
    expected_outputs = {
        "summary": out_dir / "summary.json",
        "timings": out_dir / "streaming_timings.csv",
        "actions": out_dir / "streaming_actions.csv",
        "quality": out_dir / "streaming_quality.csv",
    }

    for label, path in expected_outputs.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label} output: {path}")

    summary = json.loads(expected_outputs["summary"].read_text(encoding="utf-8-sig"))

    for key, expected in {
        "status": "COMPLETE",
        "policy": "RoundRobinK4",
        "backend": "oidn_cuda",
        "quality_name": "HIGH",
        "budget_regions": 4,
        "frames": SEQUENCE_FRAMES,
        "reported_frames": REPORT_FRAMES,
        "quality_samples": 0,
        "timing_samples": len(REPORT_FRAMES),
        "sequence_id": record["trajectory_id"],
        "scene_id": record["scene_id"],
        "sequence_type": job["sequence_type"],
    }.items():
        if summary.get(key) != expected:
            raise ValueError(f"Worker summary {key}={summary.get(key)!r}; expected {expected!r}")

    if summary.get("quality_metrics_enabled") is not False or summary.get("compute_hdr_flip") is not False:
        raise ValueError("Quality/reference metric computation was unexpectedly enabled")

    if job.get("compute_quality_metrics") is not False or job.get("compute_hdr_flip") is not False:
        raise ValueError("Timing job attempted quality/reference metric computation")

    if job.get("policy") != "RoundRobinK4" or job.get("quality_name") != "HIGH":
        raise ValueError("Timing job differs from locked Round-Robin OIDN HIGH configuration")

    if job.get("active_halos") != [48] or job.get("budget_regions") != 4:
        raise ValueError("Timing job differs from OIDN H48/K4 contract")

    if job.get("replay_mode") != "actual_streaming" or job.get("lifecycle") != "persistent_slots":
        raise ValueError("Timing job is not sequential persistent-cache streaming")

    if list(map(int, job.get("frames", []))) != SEQUENCE_FRAMES:
        raise ValueError("Timing job does not replay the complete frames 24-39 cache sequence")

    if list(map(int, job.get("report_frames", []))) != REPORT_FRAMES:
        raise ValueError("Timing job has unexpected reporting frames")

    if Path(job["out_dir"]).resolve() != out_dir.resolve():
        raise ValueError("Output directory differs from the prepared timing plan")

    if not out_dir.resolve().is_relative_to((OUT / "timing/runs").resolve()):
        raise ValueError("Worker outputs escaped isolated Round-Robin timing namespace")

    with expected_outputs["timings"].open("r", newline="", encoding="utf-8-sig") as f:
        timing_rows = list(csv.DictReader(f))

    with expected_outputs["actions"].open("r", newline="", encoding="utf-8-sig") as f:
        action_rows = list(csv.DictReader(f))

    with expected_outputs["quality"].open("r", newline="", encoding="utf-8-sig") as f:
        quality_rows = list(csv.DictReader(f))

    if [int(row["frame"]) for row in timing_rows] != REPORT_FRAMES:
        raise ValueError("Timing rows do not contain the four fixed reporting frames")

    if [int(row["frame"]) for row in action_rows] != REPORT_FRAMES:
        raise ValueError("Reported action rows do not contain the four fixed reporting frames")

    if quality_rows:
        raise ValueError("Timing run unexpectedly emitted quality rows")

    core_count = len(job["regions_by_halo"]["48"])

    for row in timing_rows:
        for key, expected in {
            "policy": "RoundRobinK4", "scene_id": record["scene_id"],
            "sequence_id": record["trajectory_id"], "sequence_type": job["sequence_type"],
            "halo_each_side_pixels": "48", "budget_regions": "4",
            "lifecycle": "persistent_slots",
        }.items():
            if row.get(key) != expected:
                raise ValueError(f"Timing row {key}={row.get(key)!r}, expected {expected!r}")

        if not finite_positive(row.get("pipeline_latency_ms")):
            raise ValueError(f"Invalid host-wall pipeline latency at frame {row.get('frame')}")

    for row in action_rows:
        frame = int(row["frame"])
        ids = [int(v) for v in row["selected_region_ids"].split(";") if v]

        if ids != expected_ids(core_count, frame):
            raise ValueError(f"Unexpected Round-Robin action at frame {frame}: {ids}")

        if row.get("reference_used_for_policy") != "False" or row.get("future_frames_used_for_policy") != "False":
            raise ValueError(f"Invalid policy provenance at frame {frame}")

    for artifact, expected_hash in summary.get("artifact_sha256", {}).items():
        path = Path(artifact)

        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"Worker output hash mismatch: {path}")

    return {
        "summary_sha256": sha256_file(expected_outputs["summary"]),
        "timings_sha256": sha256_file(expected_outputs["timings"]),
        "actions_sha256": sha256_file(expected_outputs["actions"]),
        "quality_sha256": sha256_file(expected_outputs["quality"]),
        "timing_frames": REPORT_FRAMES,
        "reported_action_frames": REPORT_FRAMES,
        "reported_frame_latency_ms": {
            row["frame"]: float(row["pipeline_latency_ms"]) for row in timing_rows
        },
        "environment_classification": summary.get("environment", {}).get("classification"),
        "gpu_runtime": summary.get("gpu_runtime"),
        "worker_duration_s": summary.get("worker_duration_s"),
    }


def preflight(plan: dict) -> None:
    if plan.get("schema") != "round_robin_k4_latency_plan_v1":
        raise ValueError("Unexpected prepared timing manifest schema")

    if plan.get("job_count") != 240 or len(plan.get("jobs", [])) != 240:
        raise ValueError("Timing plan must contain exactly 240 jobs")

    if (
        plan.get("trajectory_count") != 24
        or plan.get("process_repetitions_per_trajectory") != 10
    ):
        raise ValueError("Timing plan does not match 24 trajectories x 10 process repetitions")

    if plan.get("report_frames") != REPORT_FRAMES:
        raise ValueError("Unexpected timing report frames")

    if sha256_file(OUT / "manifests/quality_run_state.json") != plan["quality_run_state_sha256"]:
        raise ValueError("Validated quality-run state changed since timing plan creation")

    seen = set()

    for record in plan["jobs"]:
        job_path = Path(record["job_path"])
        if not job_path.is_file() or sha256_file(job_path) != record["job_sha256"]:
            raise ValueError(f"Prepared Round-Robin timing job changed: {job_path}")

        source_path = Path(record["source_timing_job"])
        if not source_path.is_file() or sha256_file(source_path) != record["source_timing_job_sha256"]:
            raise ValueError(f"Validated source timing template changed: {source_path}")

        if record["source_timing_unit_status"] != "VALIDATED":
            raise ValueError(f"Source timing template is not validated: {record['trajectory_id']}")

        output = Path(record["planned_output_dir"]).resolve()
        if not output.is_relative_to((OUT / "timing/runs").resolve()):
            raise ValueError(f"Planned output escaped isolated namespace: {output}")

        if str(output).casefold() in seen:
            raise ValueError(f"Duplicate output path: {output}")

        seen.add(str(output).casefold())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--timeout-seconds", type=int, default=1200)
    args = parser.parse_args()

    if not PLAN.is_file():
        raise FileNotFoundError(PLAN)

    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    preflight(plan)

    if not args.execute:
        print(json.dumps({
            "status": "DRY_RUN",
            "jobs": 240,
            "next_command": "python research.py round-robin --stage timing --execute-gpu --confirm ROUND_ROBIN_K4_TIMING",
        }, indent=2))
        return 0

    if args.confirm != "ROUND_ROBIN_K4_TIMING":
        raise ValueError("Explicit confirmation flag is required for the authorized GPU timing campaign")

    prior_jobs: dict[tuple[str, int], dict] = {}
    prior_state = None

    if STATE.exists():
        prior_state = json.loads(STATE.read_text(encoding="utf-8-sig"))

        if prior_state.get("status") == "COMPLETE":
            raise FileExistsError("A complete timing campaign already exists; refusing overwrite")

        prior_jobs = {
            (j["trajectory_id"], int(j["replicate"])): j
            for j in prior_state.get("jobs", [])
        }

        if any(j.get("status") == "RUNNING" for j in prior_jobs.values()):
            raise RuntimeError("A timing unit is recorded RUNNING; inspect its process/log before resuming")

    logs = OUT / "timing/logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    state: dict[str, Any] = prior_state or {
        "schema": "round_robin_k4_timing_run_state_v1",
        "status": "RUNNING",
        "started_utc": started,
        "jobs_total": 240,
        "jobs_validated": 0,
        "jobs_failed": 0,
        "jobs": [],
    }
    state.update({"status": "RUNNING", "resumed_utc": started})
    atomic_json(STATE, state)

    for index, record in enumerate(plan["jobs"], start=1):
        key = (record["trajectory_id"], int(record["replicate"]))
        previous = prior_jobs.get(key)

        if previous and previous.get("status") == "VALIDATED":
            state["jobs_validated"] = sum(j.get("status") == "VALIDATED" for j in state["jobs"])
            state["jobs_failed"] = sum(j.get("status") == "FAILED" for j in state["jobs"])

            print(
                f"[{index}/240] {record['trajectory_id']} rep{int(record['replicate']):03d}: already VALIDATED; reusing checkpoint",
                flush=True,
            )
            continue

        if previous and previous.get("status") == "FAILED":
            job_path = Path(record["job_path"])
            prior_job = json.loads(job_path.read_text(encoding="utf-8-sig"))
            prior_out = Path(record["planned_output_dir"]).resolve()
            summary = prior_out / "summary.json"

            if summary.is_file():
                try:
                    validation = validate_job(record, prior_job, prior_out)
                    previous.update({
                        "status": "VALIDATED",
                        "validation": validation,
                        "recovered_from": "completed_worker_output_revalidated_after_orchestrator_field_fix",
                        "revalidated_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    state["jobs_validated"] = sum(j.get("status") == "VALIDATED" for j in state["jobs"])
                    state["jobs_failed"] = sum(j.get("status") == "FAILED" for j in state["jobs"])
                    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
                    atomic_json(STATE, state)

                    print(
                        f"[{index}/240] {record['trajectory_id']} rep{int(record['replicate']):03d}: VALIDATED from completed output; no rerun",
                        flush=True,
                    )
                    continue
                except Exception as exc:
                    previous.update({"validation_retry_error": f"{type(exc).__name__}: {exc}"})

            print(
                f"[{index}/240] {record['trajectory_id']} rep{int(record['replicate']):03d}: prior failure retained; no rerun",
                flush=True,
            )
            continue

        prepared_job_path = Path(record["job_path"])
        job = json.loads(prepared_job_path.read_text(encoding="utf-8-sig"))

        if sha256_file(prepared_job_path) != record["job_sha256"]:
            raise ValueError(f"Prepared job changed before launch: {prepared_job_path}")

        job_path = prepared_job_path
        out_dir = Path(record["planned_output_dir"]).resolve()
        retry_number = 1

        if out_dir.exists() and any(out_dir.iterdir()):
            # Preserve any incomplete prior attempt; run this repetition in a
            # separately numbered directory with a hashed derived job.
            retry_number = 2

            while True:
                retry_out = (
                    OUT
                    / "timing/runs"
                    / record["trajectory_id"]
                    / f"rep{int(record['replicate']):03d}"
                    / f"attempt_{retry_number:03d}"
                ).resolve()

                if not retry_out.exists():
                    break

                retry_number += 1

            job = copy.deepcopy(job)
            job["out_dir"] = str(retry_out)
            retry_jobs = OUT / "timing/retry_jobs"
            retry_jobs.mkdir(parents=True, exist_ok=True)
            job_path = retry_jobs / (
                f"{record['trajectory_id']}__rep{int(record['replicate']):03d}"
                f"__attempt_{retry_number:03d}.json"
            )

            if job_path.exists():
                raise FileExistsError(f"Refusing to overwrite retry job: {job_path}")

            job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
            out_dir = retry_out

        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = (
            logs
            / f"{record['trajectory_id']}__rep{int(record['replicate']):03d}"
            f"__python311_attempt_{retry_number:03d}.log"
        )
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        sys_path = [str(ROOT.resolve()), str((ROOT / "src").resolve())]
        env["PYTHONPATH"] = os.pathsep.join(sys_path + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        command = [
            sys.executable,
            "-m",
            "src.research_pipeline.scheduling.round_robin.round_robin_worker_entry",
            "--job",
            str(job_path.resolve()),
        ]
        tick = time.perf_counter()
        unit: dict[str, Any] = {
            "trajectory_id": record["trajectory_id"],
            "scene_id": record["scene_id"],
            "sequence_type": job["sequence_type"],
            "replicate": int(record["replicate"]),
            "job_path": str(job_path.resolve()),
            "job_sha256": record["job_sha256"],
            "executed_job_sha256": sha256_file(job_path),
            "attempt": retry_number,
            "source_timing_job_sha256": record["source_timing_job_sha256"],
            "output_dir": str(out_dir),
            "log_path": str(log_path.resolve()),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "RUNNING",
        }

        try:
            with log_path.open("w", encoding="utf-8", newline="\n") as log:
                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_seconds,
                    check=False,
                )

            if proc.returncode != 0:
                raise RuntimeError(f"worker exit code {proc.returncode}; inspect {log_path}")

            validation = validate_job(record, job, out_dir)
            unit.update({
                "status": "VALIDATED",
                "return_code": proc.returncode,
                "duration_seconds": time.perf_counter() - tick,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "validation": validation,
            })
        except Exception as exc:
            unit.update({
                "status": "FAILED",
                "duration_seconds": time.perf_counter() - tick,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        state["jobs"].append(unit)
        state["jobs_validated"] = sum(j["status"] == "VALIDATED" for j in state["jobs"])
        state["jobs_failed"] = sum(j["status"] == "FAILED" for j in state["jobs"])
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(STATE, state)

        print(
            f"[{index}/240] {unit['trajectory_id']} rep{unit['replicate']:03d}: {unit['status']} " f"({unit['duration_seconds']:.1f}s)",
            flush=True,
        )

    state["status"] = (
        "COMPLETE"
        if state["jobs_validated"] == 240 and state["jobs_failed"] == 0
        else "PARTIAL"
    )
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(STATE, state)
    return 0 if state["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
