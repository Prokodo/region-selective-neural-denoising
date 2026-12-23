import json
from datetime import datetime, timezone
from pathlib import Path

from . import cross_reference as cross
from ..reference import impact_revalidation as impact
from ..core.io import canonical_digest, read_json, sha256_file, write_json


def main() -> int:
    out = cross.OUT
    plan_path = out / "plan.json"
    payload = read_json(plan_path)
    fingerprint = payload.get("design_fingerprint")

    canonical = dict(payload)
    canonical.pop("design_fingerprint", None)
    canonical.pop("created_utc", None)
    # The planner computed this fingerprint while design_fingerprint still held
    # the parent (locked) reference-design fingerprint.
    canonical["design_fingerprint"] = impact.locked_design()["design_fingerprint"]
    if fingerprint != canonical_digest(canonical):
        raise SystemExit("Locked cross-reference plan fingerprint verification failed")

    state_path = cross.STATE
    state = read_json(state_path) if state_path.is_file() else {"schema": "cross_reference_oracle_run_state_v1", "units": {}}

    jobs = payload["jobs"]
    for index, item in enumerate(jobs, 1):
        if item["job"]["reference_revalidation_design_fingerprint"] != impact.locked_design()["design_fingerprint"]:
            raise SystemExit("Job does not match locked reference design")

        src = Path(item["source_csv_path"])
        if not src.is_file() or sha256_file(src) != item["source_csv_sha256"]:
            raise SystemExit(f"Historical label source hash mismatch: {src}")

        for rec in item["reference_records"]:
            p = Path(rec["path"])

            if not p.is_file() or sha256_file(p) != rec["sha256"]:
                raise SystemExit(f"Reference input hash mismatch: {p}")

        key = f"{item['dataset_id']}__{item['batch']}"
        prior = state["units"].get(key, {})
        if prior.get("status") == "COMPLETE":
            summary = Path(prior.get("summary_path", ""))

            if summary.is_file() and sha256_file(summary) == prior.get("summary_sha256"):
                continue

        job = dict(item["job"])
        attempt = out / "workers" / item["dataset_id"] / item["batch"] / ("attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))

        job_path = attempt / "job.json"
        result = impact.run_child_worker(
            "src.research_pipeline.workers.shared_state_oracle",
            job,
            job_path,
            attempt,
        )

        if result.get("status") != "COMPLETE":
            state["units"][key] = {"status": "FAILED", "result": result, "job_sha256": sha256_file(job_path)}
            write_json(state_path, state)

            print(json.dumps({"status": "FAILED", "unit": key, "result": result}, indent=2))
            return 1

        summary_path = Path(result["summary_path"])
        state["units"][key] = {
            "status": "COMPLETE", "summary_path": str(summary_path.resolve()),
            "summary_sha256": sha256_file(summary_path), "job_path": str(job_path.resolve()),
            "job_sha256": sha256_file(job_path), "output_dir": str(attempt.resolve()),
            "source_job_sha256": item["source_job_sha256"],
            "reference_batch": item["batch"], "timing_used": False
        }
        state["progress"] = {"completed": index, "total": len(jobs), "last_unit": key, "updated_utc": datetime.now(timezone.utc).isoformat()}
        write_json(state_path, state)

        print(json.dumps(state["progress"]), flush=True)

    state["status"] = "COMPLETE" if len(state["units"]) == len(jobs) else "INCOMPLETE"
    state["plan_fingerprint"] = fingerprint
    write_json(state_path, state)

    print(json.dumps({"status": state["status"], "jobs": len(jobs), "timing_used": False}, indent=2))
    return 0 if state["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
