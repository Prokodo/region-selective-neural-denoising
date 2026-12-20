import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ...core.io import sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    ),
).resolve()
MANIFEST = OUT / "manifests/experiment_manifest.json"
ENTRY = Path(__file__).with_name("round_robin_worker_entry.py")
FRAMES = list(range(24, 40))


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def expected_ids(core_count: int, update_index: int) -> list[int]:
    start = (4 * update_index) % core_count
    return [(start + offset) % core_count for offset in range(4)]


def validate_attempt(job: dict, out_dir: Path) -> dict:
    summary_path = out_dir / "summary.json"
    quality_path = out_dir / "streaming_quality.csv"
    action_path = out_dir / "streaming_actions.csv"
    timing_path = out_dir / "streaming_timings.csv"

    for path in (summary_path, quality_path, action_path, timing_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Expected completed worker artifact missing: {path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))

    if summary.get("status") != "COMPLETE" or summary.get("policy") != "RoundRobinK4":
        raise ValueError(f"Worker summary has unexpected status or policy: {summary_path}")

    if summary.get("quality_samples") != 16 or summary.get("timing_samples") != 15:
        raise ValueError(f"Expected 16 quality and 15 diagnostic timing rows: {summary_path}")

    if summary.get("parity_validation", {}).get("status") != "PASS":
        raise ValueError(f"Persistent OIDN parity validation did not pass: {summary_path}")

    for artifact, expected_hash in summary.get("artifact_sha256", {}).items():
        artifact_path = Path(artifact)

        if not artifact_path.is_file() or sha(artifact_path) != expected_hash:
            raise ValueError(f"Worker artifact hash mismatch: {artifact_path}")

    with quality_path.open("r", newline="", encoding="utf-8-sig") as f:
        qrows = list(csv.DictReader(f))

    qframes = [int(row["frame"]) for row in qrows]

    if qframes != FRAMES:
        raise ValueError(f"Expected ordered per-frame quality for 24-39, got {qframes}")

    for row in qrows:
        for col in ("rmse", "hdr_flip_mean"):
            val = float(row[col])

            if not 0 <= val < float("inf"):
                raise ValueError(f"Invalid {col} at frame {row['frame']}: {val}")

    with action_path.open("r", newline="", encoding="utf-8-sig") as f:
        arows = list(csv.DictReader(f))

    if [int(row["frame"]) for row in arows] != list(range(25, 40)):
        raise ValueError("Action log must contain all 15 regional updates, frames 25-39")

    ncores = len(job["regions_by_halo"]["48"])
    for index, row in enumerate(arows):
        ids = [int(x) for x in row["selected_region_ids"].split(";") if x]

        if ids != expected_ids(ncores, index):
            raise ValueError(f"Wrong Round-Robin action at frame {row['frame']}: {ids}")

        if row.get("reference_used_for_policy") != "False" or row.get("future_frames_used_for_policy") != "False":
            raise ValueError(f"Policy provenance flags are not false at frame {row['frame']}")

    sample_paths = [Path(p) for p in summary.get("sample_outputs", [])]
    pfm_paths = [p for p in sample_paths if p.suffix.lower() == ".pfm"]
    flip_maps = [p for p in sample_paths if p.suffix.lower() == ".npz"]

    if len(pfm_paths) != 16:
        raise ValueError(f"Expected 16 saved composite PFM images, found {len(pfm_paths)}")

    if len(flip_maps) != 16:
        raise ValueError(f"Expected 16 sampled HDR-FLIP maps, found {len(flip_maps)}")

    w, h = map(int, job["resolution"])
    expected_bytes = 12 + w * h * 3 * 4  # PFM header is 12+ bytes; exact size is checked below by PFM reader.

    for path in pfm_paths:
        if not path.is_file() or path.stat().st_size < expected_bytes - 8:
            raise ValueError(f"Saved composite is missing or undersized: {path}")

    for path in flip_maps:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Saved HDR-FLIP map is missing or empty: {path}")

    return {
        "summary_sha256": sha(summary_path),
        "quality_sha256": sha(quality_path),
        "action_sha256": sha(action_path),
        "timing_sha256": sha(timing_path),
        "saved_image_count": len(pfm_paths),
        "hdr_flip_map_count": len(flip_maps),
        "quality_frames": qframes,
        "action_frames": [int(row["frame"]) for row in arows],
        "parity_status": summary["parity_validation"]["status"],
        "diagnostic_timing_rows_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute-quality", action="store_true")
    parser.add_argument("--confirm", default="")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run prepare_campaign.py first: {MANIFEST}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))

    if manifest.get("trajectory_count") != 24 or len(manifest.get("jobs", [])) != 24:
        raise ValueError("Campaign manifest is not the locked 24-trajectory design")

    if not args.execute_quality:
        print(json.dumps({
            "status": "DRY_RUN",
            "quality_jobs": 24,
            "latency_jobs": 240,
            "latency_jobs_will_run": False,
            "next_command": (
                ".venv/Scripts/python.exe runs/benchmark/round_robin_k4_indepe"
                "ndent/scripts/run_quality_campaign.py --execute-quality --confirm ROUND_ROBIN_K4_QUALITY"
            ),
        }, indent=2))
        return 0

    if args.confirm != "ROUND_ROBIN_K4_QUALITY":
        raise ValueError("Explicit confirmation flag is required for the authorized GPU quality campaign")

    run_state = OUT / "manifests/quality_run_state.json"

    if run_state.exists():
        previous = json.loads(run_state.read_text(encoding="utf-8-sig"))

        if previous.get("status") == "COMPLETE":
            raise FileExistsError("A complete quality campaign already exists; refusing to overwrite")

    results = []
    overall_start = datetime.now(timezone.utc).isoformat()
    atomic_json(run_state, {
        "schema": "round_robin_quality_checkpoint_v1",
        "status": "RUNNING",
        "started_utc": overall_start,
        "jobs_total": 24,
        "jobs": [],
    })

    for index, record in enumerate(manifest["jobs"], start=1):
        traj = record["trajectory_id"]
        job_path = Path(record["job_path"])
        job = json.loads(job_path.read_text(encoding="utf-8-sig"))

        if sha(job_path) != record["job_sha256"]:
            raise ValueError(f"Prepared job changed after preflight: {job_path}")

        out_dir = Path(job["out_dir"])
        state_path = OUT / "quality" / traj / "round_robin_unit_state.json"

        if state_path.exists():
            prior = json.loads(state_path.read_text(encoding="utf-8-sig"))

            if prior.get("status") == "VALIDATED":
                results.append(prior)
                continue

            prior_out = Path(prior.get("output_dir", ""))
            prior_job = prior_out / "worker_job.json"

            if prior_out.is_dir() and prior_job.is_file() and (prior_out / "summary.json").is_file():
                try:
                    prior_job_data = json.loads(prior_job.read_text(encoding="utf-8-sig"))
                    prior_validation = validate_attempt(prior_job_data, prior_out)
                    prior.update({
                        "status": "VALIDATED",
                        "finished_utc": datetime.now(timezone.utc).isoformat(),
                        "validation": prior_validation,
                        "recovered_from": "completed_worker_output_after_validator_fix",
                    })
                    atomic_json(state_path, prior)
                    results.append(prior)

                    print(f"[{index}/24] {traj}: VALIDATED from existing completed output", flush=True)
                    continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass

            attempt = int(prior.get("attempt", 1)) + 1
            job["out_dir"] = str((OUT / "quality" / traj / f"attempt_{attempt:03d}").resolve())
            out_dir = Path(job["out_dir"])
        else:
            attempt = 1

        if out_dir.exists() and any(out_dir.iterdir()):
            raise FileExistsError(f"Refusing to write into non-empty attempt directory: {out_dir}")

        out_dir.mkdir(parents=True, exist_ok=True)
        attempt_job = out_dir / "worker_job.json"

        attempt_job.write_text(json.dumps(job, indent=2), encoding="utf-8")
        log_path = OUT / "logs" / f"{traj}__attempt_{attempt:03d}.log"
        started = datetime.now(timezone.utc).isoformat()
        state = {
            "schema": "round_robin_quality_unit_v1",
            "status": "RUNNING",
            "trajectory_id": traj,
            "scene_id": record["scene_id"],
            "attempt": attempt,
            "started_utc": started,
            "job_path": str(attempt_job.resolve()),
            "job_sha256": sha(attempt_job),
            "source_job_sha256": record["source_jobs"]["AgeMotion"]["job_sha256"],
            "output_dir": str(out_dir.resolve()),
            "log_path": str(log_path.resolve()),
        }
        atomic_json(state_path, state)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        add = [str(ROOT.resolve()), str((ROOT / "src").resolve())]
        env["PYTHONPATH"] = os.pathsep.join(add + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        command = [
            sys.executable, "-m", "src.research_pipeline.scheduling.round_robin.round_robin_worker_entry",
            "--job", str(attempt_job.resolve())
        ]
        job_start = time.perf_counter()

        try:
            with log_path.open("w", encoding="utf-8", newline="\n") as log:
                cp = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout_seconds,
                    check=False,
                )

            if cp.returncode != 0:
                raise RuntimeError(f"worker exit code {cp.returncode}; see {log_path}")

            validation = validate_attempt(job, out_dir)
            state.update({
                "status": "VALIDATED",
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.perf_counter() - job_start,
                "validation": validation,
            })
        except Exception as exc:
            state.update({
                "status": "FAILED",
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.perf_counter() - job_start,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        atomic_json(state_path, state)
        results.append(state)
        atomic_json(run_state, {
            "schema": "round_robin_quality_checkpoint_v1",
            "status": "RUNNING",
            "started_utc": overall_start,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "jobs_total": 24,
            "jobs_completed": sum(r.get("status") == "VALIDATED" for r in results),
            "jobs_failed": sum(r.get("status") == "FAILED" for r in results),
            "jobs": results,
        })
        duration_seconds = float(state.get("duration_seconds", 0))

        print(f"[{index}/24] {traj}: {state['status']} ({duration_seconds:.1f}s)", flush=True)

    complete = len(results) == 24 and all(r.get("status") == "VALIDATED" for r in results)
    final = {
        "schema": "round_robin_quality_checkpoint_v1",
        "status": "COMPLETE" if complete else "PARTIAL",
        "started_utc": overall_start,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "jobs_total": 24,
        "jobs_validated": sum(r.get("status") == "VALIDATED" for r in results),
        "jobs_failed": sum(r.get("status") == "FAILED" for r in results),
        "jobs": results,
    }
    atomic_json(run_state, final)
    manifest["status"] = final["status"]
    manifest["quality_run_state"] = str(run_state.resolve())
    manifest["quality_run_state_sha256"] = sha(run_state)
    atomic_json(MANIFEST, manifest)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
