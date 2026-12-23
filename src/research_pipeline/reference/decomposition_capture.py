import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import impact_revalidation as impact
from ..core.io import read_json, sha256_file, write_json

from ..experiments.six_scene.confirmatory import base_runtime, build_worker_job


ROOT = impact.ROOT
OUT = impact.OUT / "matched_decomposition_fullrun_pixels"
STATE = OUT / "capture_state.json"


def _fingerprint(job: dict) -> str:
    payload = {k: v for k, v in job.items() if k != "out_dir"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run() -> dict:
    lock = impact.locked_design()
    views = impact.ensure_views()
    config = impact.load_extension_config()

    runtime = base_runtime()
    selected = [d for d in impact.dataset_descriptors() if d["scene_id"] in {"Arcade", "Bunny", "CornellBox"}]
    if len(selected) != 6:
        raise ValueError(
            f"Expected six source trajectories from the original three-scene cohort; found {len(selected)}",
        )

    OUT.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = (
        read_json(STATE)
        if STATE.is_file()
        else {"schema": "fixed_action_fullrun_pixel_capture_v1", "units": {}}
    )

    done, failed = [], []
    for descriptor in selected:
        view = views[descriptor["dataset_id"]]
        sample_frames = list(map(int, descriptor["frames"]))[1:]
        entry = {**view, "split": "test"}
        job = build_worker_job(
            config, entry, runtime, "FullRUN", 1, "HIGH", 1,
            OUT / descriptor["dataset_id"] / "attempt_pending", sample_frames,
            compute_hdr_flip=True, analysis_only_quality=True
        )

        job["reference_revalidation_design_fingerprint"] = lock["design_fingerprint"]
        job["purpose"] = "analysis-only pixel capture for reference-dependent fixed-action decomposition; all timing records excluded"

        fp = _fingerprint(job)
        key = descriptor["dataset_id"]
        previous = state["units"].get(key, {})
        if previous.get("fingerprint") == fp and previous.get("status") == "COMPLETE":
            summary_path = Path(previous["summary_path"])
            if summary_path.is_file() and sha256_file(summary_path) == previous["summary_sha256"]:
                done.append({"dataset_id": key, "resumed": True, "summary_path": str(summary_path)})
                continue

        attempt = "attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out_dir = OUT / key / attempt
        job["out_dir"] = str(out_dir.resolve())
        job_path = out_dir / "job.json"

        result = impact.run_child_worker("src.research_pipeline.workers.streaming", job, job_path, out_dir)
        if result.get("status") == "COMPLETE":
            summary = read_json(Path(result["summary_path"]))
            quality = impact.read_csv(Path(summary["quality_log"]))
            samples: list[Path] = sorted((out_dir / "samples").glob("FullRUN_hfull_frame*.pfm"))
            observed_frames = sorted(int(p.stem.split("frame")[-1]) for p in samples)
            if observed_frames != sample_frames:
                result = {
                    "status": "INVALID", "reason": "sample-frame inventory mismatch",
                    "expected_frames": sample_frames, "observed_frames": observed_frames
                }
            elif not quality or any(str(row.get("analysis_only_quality", "")).lower() != "true" for row in quality):
                result = {"status": "INVALID", "reason": "quality replay was not marked analysis-only"}
            else:
                for path in samples:
                    if not path.is_file() or not sha256_file(path):
                        raise ValueError(f"Missing/unreadable FullRUN sample {path}")

                result["sample_paths"] = {str(p.resolve()): sha256_file(p) for p in samples}

        result["fingerprint"] = fp
        result["timing_evidence_used"] = False
        state["units"][key] = {
            "status": result.get("status"), "fingerprint": fp,
            "result": result, "frames": sample_frames, "design_fingerprint": lock["design_fingerprint"]
        }
        state["progress"] = {
            "completed": len(done) + len(failed) + 1,
            "total": len(selected), "last_unit": key, "updated_utc": datetime.now(timezone.utc).isoformat()
        }

        write_json(STATE, state)
        if result.get("status") != "COMPLETE":
            failed.append({"dataset_id": key, **result})
            break

        done.append({"dataset_id": key, "resumed": False, **result})

    state["stages"] = {**state.get("stages", {}), "complete": not failed and len(done) == len(selected)}
    write_json(STATE, state)
    return {
        "status": "COMPLETE" if not failed and len(done) == len(selected) else "INCOMPLETE",
        "datasets": len(selected), "target_frames": sum(len(d["frames"]) - 1 for d in selected),
        "captured_sample_frames": sum(len(u.get("frames", [])) for u in state["units"].values()),
        "timing_evidence_used": False, "done": done, "failures": failed,
        "state_path": str(STATE.resolve())
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
