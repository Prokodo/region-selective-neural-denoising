import hashlib
import json
import os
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
CHECKPOINT_ROOT = Path(
    os.environ.get(
        "RESEARCH_SCENE_EXPANSION_CHECKPOINT_ROOT",
        str(ROOT / "runs/benchmark/runner/checkpoints"),
    ),
).resolve()
TUNITS = CHECKPOINT_ROOT / "timing_geometry_v2" / "units"
QUALITY_MANIFEST = OUT / "manifests/experiment_manifest.json"
REPORT_FRAMES = [33, 34, 37, 39]


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    main_manifest = load_json(QUALITY_MANIFEST)

    if main_manifest.get("status") != "COMPLETE" or len(main_manifest.get("jobs", [])) != 24:
        raise ValueError("Quality campaign must be complete before timing plan preparation")

    jobs_root = OUT / "timing/jobs"

    if jobs_root.exists() and any(jobs_root.rglob("*.json")):
        raise FileExistsError("Timing plan files already exist; refusing overwrite")

    jobs_root.mkdir(parents=True, exist_ok=True)
    planned = []

    for record in main_manifest["jobs"]:
        traj = record["trajectory_id"]
        source_dirs = [d for d in TUNITS.iterdir() if d.is_dir() and d.name.endswith("__timing")]
        hits = []

        for d in source_dirs:
            state_path = d / "unit_state.json"

            if not state_path.is_file():
                continue

            state = load_json(state_path)

            if (
                state.get("trajectory_id") == traj
                and state.get("configuration_id") == "AgeMotion_K4_H48_HIGH"
                and int(state.get("repetition", -1)) == 1
                and state.get("status") == "VALIDATED"
            ):
                attempts = state.get("attempts", [])

                if attempts:
                    job_path = Path(attempts[-1]["directory"]) / "worker_job.json"
                    hits.append((d, state, job_path))

        if len(hits) != 1:
            raise ValueError(f"Expected one validated timing template for {traj}, found {len(hits)}")

        _, source_state, source_path = hits[0]

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        base = load_json(source_path)

        if (
            base.get("policy") != "AgeMotion" or base.get("quality_name") != "HIGH"
            or base.get("active_halos") != [48] or base.get("budget_regions") != 4
            or base.get("report_frames") != REPORT_FRAMES
            or base.get("compute_quality_metrics") is not False or base.get("compute_hdr_flip") is not False
        ):
            raise ValueError(f"Timing source template violates locked protocol: {source_path}")

        if base.get("sequence_id") != traj or base.get("scene_id") != record["scene_id"]:
            raise ValueError(f"Timing source template identity mismatch: {source_path}")

        source_geometry = base["regions_by_halo"]["48"]

        if source_geometry != record["regions"]:
            raise ValueError(f"Timing source geometry mismatch for {traj}")

        for rep in range(1, 11):
            job = dict(base)
            job.update({
                "policy": "RoundRobinK4", "budget_regions": 4, "budgets_regions": [4],
                "predictor_model": None, "predictor_model_sha256": None,
                "replicate": rep, "report_frames": REPORT_FRAMES, "sample_frames": [],
                "compute_quality_metrics": False, "compute_hdr_flip": False,
                "analysis_only_quality": False,
                "out_dir": str((OUT / "timing/runs" / traj / f"rep{rep:03d}" / "attempt_001").resolve()),
            })
            fingerprint_payload = {
                "trajectory": traj, "replicate": rep,
                "source_timing_job_sha256": sha(source_path),
                "policy": "RoundRobinK4", "K": 4, "report_frames": REPORT_FRAMES,
                "timing_protocol": "source validated AgeMotion matched host-wall protocol",
            }
            fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
            job["unit_fingerprint"] = fingerprint
            job["design_fingerprint"] = hashlib.sha256(json.dumps(
                {k: fingerprint_payload[k] for k in ("policy", "K", "report_frames", "timing_protocol")},
                sort_keys=True,
            ).encode()).hexdigest()
            path = jobs_root / traj / f"rep{rep:03d}.json"

            if path.exists():
                raise FileExistsError(path)

            path.parent.mkdir(parents=True, exist_ok=True)

            path.write_text(json.dumps(job, indent=2), encoding="utf-8")
            out = Path(job["out_dir"])

            if not out.is_relative_to(OUT.resolve()) or out.exists():
                raise ValueError(f"Timing output must be isolated and not yet created: {out}")

            planned.append({
                "trajectory_id": traj, "scene_id": record["scene_id"], "replicate": rep,
                "job_path": str(path.resolve()), "job_sha256": sha(path),
                "source_timing_job": str(source_path.resolve()),
                "source_timing_job_sha256": sha(source_path),
                "source_timing_unit_status": source_state["status"],
                "planned_output_dir": str(out), "report_frames": REPORT_FRAMES,
            })

    if (
        len(planned) != 240
        or len({p["planned_output_dir"] for p in planned}) != 240
    ):
        raise ValueError(f"Expected 240 unique jobs/output directories, got {len(planned)}")

    manifest = {
        "schema": "round_robin_k4_latency_plan_v1",
        "status": "PREPARED_NOT_EXECUTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "quality_run_state_sha256": sha(OUT / "manifests/quality_run_state.json"),
        "job_count": len(planned), "trajectory_count": 24,
        "process_repetitions_per_trajectory": 10, "report_frames": REPORT_FRAMES,
        "jobs": planned,
    }
    path = OUT / "manifests/latency_job_manifest.json"

    if path.exists():
        raise FileExistsError(path)

    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": manifest["status"], "jobs": len(planned), "trajectories": 24,
        "processes_per_trajectory": 10,
        "manifest_sha256": sha(path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
