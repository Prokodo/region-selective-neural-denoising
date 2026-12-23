import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpoints import _valid_attempt, _write_state
from .io import atomic_write_json, sha256_file
from .provenance import _fingerprint, utc_now
from .runtime import ROOT


def _launch_unit(
    exp_dir: Path,
    state: dict,
    phase: str,
    unit_key: str,
    worker: Path,
    job: dict,
    fingerprint_payload: dict,
    force: bool,
) -> tuple[dict | None, dict]:
    """Reuse a verified unit or run and record a new isolated attempt.

    Reuse requires both the design fingerprint and every recorded artifact hash to
    match. A zero process exit is still insufficient: the worker record must report
    ``COMPLETE`` before the attempt can be treated as valid.
    """
    state_key = f"{phase}:{unit_key}"
    units = state.setdefault("units", {})
    fingerprint = _fingerprint(fingerprint_payload)
    unit_state = units.setdefault(state_key, {"attempts": []})

    # Reuse the most recent attempt that matches the fingerprint and passes integrity checks.
    if not force:
        for attempt in reversed(unit_state.get("attempts", [])):
            if _valid_attempt(attempt, fingerprint):
                return json.loads(Path(attempt["record_path"]).read_text(encoding="utf-8")), {
                    "reused": True,
                    "attempt": attempt,
                }

    attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    attempt_dir = exp_dir / "measurements" / phase / unit_key / f"attempt_{attempt_id}"
    attempt_dir.mkdir(parents=True, exist_ok=False)

    job_path = attempt_dir / "job.json"
    worker_record = attempt_dir / ("profile.json" if phase == "gpu_profiling" else "summary.json")
    job = {
        **job,
        "out_path": str(worker_record.resolve()),
        "out_dir": str(attempt_dir.resolve()),
    }

    atomic_write_json(job_path, job)
    command = [sys.executable, "-B", str(worker), "--job", str(job_path.resolve())]
    started: dict[str, Any] = {
        "schema": "research_native_launch_v1",
        "attempt_id": attempt_id,
        "unit_key": state_key,
        "command": command,
        "cwd": str(ROOT),
        "started_utc": utc_now(),
        "job_sha256": sha256_file(job_path),
    }

    atomic_write_json(attempt_dir / "started.json", started)

    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    stdout_path, stderr_path = attempt_dir / "stdout.log", attempt_dir / "stderr.log"

    timed_out = False
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)

        started["pid"] = process.pid

        atomic_write_json(attempt_dir / "started.json", started)

        try:
            timeout_seconds = job.get("timeout_seconds")
            returncode = process.wait(timeout=float(timeout_seconds) if timeout_seconds else None)
        except subprocess.TimeoutExpired:
            timed_out = True
            process.terminate()

            try:
                returncode = process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait()

    finished = {
        "attempt_id": attempt_id,
        "finished_utc": utc_now(),
        "pid": started["pid"],
        "returncode": returncode,
        "timed_out": timed_out,
        "timeout_seconds": job.get("timeout_seconds"),
        "stdout": str(stdout_path.resolve()),
        "stderr": str(stderr_path.resolve()),
    }

    atomic_write_json(attempt_dir / "finished.json", finished)
    expected_files = [worker_record]

    if worker_record.exists():
        rec = json.loads(worker_record.read_text(encoding="utf-8"))

        for key in ("saved_outputs", "action_log", "quality_log", "error_age_log", "sample_outputs", "raw_samples_csv",):
            value = rec.get(key)
            if value:
                values = value if isinstance(value, list) else [value]

                for path_value in values:
                    p = Path(path_value)
                    if p.is_file():
                        expected_files.append(p)

    artifact_hashes = {str(p.resolve()): sha256_file(p) for p in expected_files if p.is_file()}
    integrity = "COMPLETE" if returncode == 0 and not timed_out and worker_record.is_file() else "FAILED"

    rec = {}
    if worker_record.exists():
        try:
            rec = json.loads(worker_record.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            rec = {}

    # A successful process exit does not guarantee a completed experiment.
    if integrity == "COMPLETE":
        if rec.get("status") != "COMPLETE":
            integrity = "INVALID"

    for p in (job_path, attempt_dir / "started.json", attempt_dir / "finished.json", stdout_path, stderr_path):
        if p.is_file():
            artifact_hashes[str(p.resolve())] = sha256_file(p)

    attempt = {
        "attempt_id": attempt_id,
        "fingerprint": fingerprint,
        "integrity_status": integrity,
        "record_path": str(worker_record.resolve()) if worker_record.exists() else None,
        "record_sha256": sha256_file(worker_record) if worker_record.exists() else None,
        "artifact_sha256": artifact_hashes,
        "process_id": started.get("pid"),
        "returncode": returncode,
        "attempt_dir": str(attempt_dir.resolve()),
        "finished_utc": finished["finished_utc"],
        "failure": None if integrity == "COMPLETE" else {
            "reason": (
                f"worker timed out after {job.get('timeout_seconds')}s"
                if timed_out
                else f"worker exit={returncode}, record_status={rec.get('status') if worker_record.exists() else 'missing'}"
            ),
            "stdout": str(stdout_path.resolve()),
            "stderr": str(stderr_path.resolve()),
        },
    }

    unit_state.setdefault("attempts", []).append(attempt)
    unit_state["latest_attempt_id"] = attempt_id

    _write_state(exp_dir / "checkpoints" / "run_state.json", state)
    if integrity != "COMPLETE":
        return None, {"reused": False, "attempt": attempt}

    return json.loads(worker_record.read_text(encoding="utf-8")), {"reused": False, "attempt": attempt}


def _process_class(record: dict) -> str:
    return record.get("environment", {}).get("classification", "UNKNOWN")


launch_unit = _launch_unit
process_class = _process_class
