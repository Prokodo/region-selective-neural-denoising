import json
import os
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from ..reference import impact_revalidation as impact


ROOT = impact.ROOT
OUT = impact.OUT / "oracle_cross_reference"
STATE = OUT / "run_state.json"


def _path_identity(path: str | Path) -> str:
    """Store repository paths relative and explicit external inputs absolute."""
    resolved = Path(path).expanduser().resolve()

    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_path(identity: str) -> Path:
    candidate = Path(identity).expanduser()

    if candidate.is_absolute():
        return candidate.resolve()

    if "\\" in identity:
        raise ValueError(f"Noncanonical path identity: {identity}")

    relative = PurePosixPath(identity)

    if (not identity or relative.is_absolute() or ".." in relative.parts
        or relative.as_posix() != identity):
        raise ValueError(f"Unsafe repository path identity: {identity}")

    resolved = (ROOT / Path(*relative.parts)).resolve()

    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Repository path identity escapes the checkout: {identity}")

    return resolved


def _worker_root(state: dict) -> Path:
    identity = str(state.get("worker_root", ""))

    if "\\" in identity:
        raise ValueError(f"Noncanonical worker root: {identity}")

    relative = PurePosixPath(identity)

    if (not identity or relative.is_absolute() or ".." in relative.parts
        or relative.as_posix() != identity):
        raise ValueError(f"Unsafe worker root: {identity}")

    root = (OUT / Path(*relative.parts)).resolve()

    if not root.is_relative_to(OUT.resolve()):
        raise ValueError(f"Worker root escapes run directory: {identity}")

    return root


def _attempt_dir(state: dict, key: str, record: dict) -> Path:
    dataset, batch = key.rsplit("__", 1)
    attempt_id = str(record.get("attempt_id", ""))

    if (not dataset or PureWindowsPath(dataset).name != dataset or "/" in dataset
        or "\\" in dataset or dataset in {".", ".."}
        or batch not in {"A", "B"} or not attempt_id.startswith("attempt_")
        or PureWindowsPath(attempt_id).name != attempt_id or "/" in attempt_id
        or "\\" in attempt_id):
        raise ValueError(f"Invalid compact oracle attempt identity for {key}")

    return _worker_root(state) / dataset / batch / attempt_id


def _link(source: Path, target: Path) -> str:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = impact._sha(source)

    if target.exists():
        if impact._sha(target) != digest:
            raise ValueError(f"Staged reference view has stale content: {target}")
    else:
        os.link(source, target)

    if impact._sha(target) != digest:
        raise ValueError(f"Hard-link verification failed: {target}")

    return digest


def _selected_sources() -> list[dict]:
    state = impact._state()
    chosen: dict[str, dict] = {}

    for key, unit in state["units"].items():
        if not key.startswith("oracle_labels:") or unit.get("status") != "COMPLETE":
            continue

        src = unit["source"]

        if str(src.get("scene_id")) not in {"Arcade", "Bunny", "CornellBox"}:
            continue

        source_hash = impact._sha(Path(src["source_csv"]))
        dataset = str(src["dataset_id"])

        if dataset in chosen:
            prior = chosen[dataset]

            if prior["source_hash"] != source_hash:
                raise ValueError(f"Ambiguous duplicate source for {dataset}; refusing to pick one")

            continue

        src = dict(src)
        src["source_hash"] = source_hash
        src["job"] = impact._read_json(Path(src["job_path"]))
        chosen[dataset] = src

    if len(chosen) != 6:
        raise ValueError(f"Expected exactly six original trajectories, found {len(chosen)}")

    return [chosen[k] for k in sorted(chosen)]


def plan() -> dict:
    lock = impact._locked()
    _, frame_map = impact._check_reference_gate()
    views = impact._ensure_views()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []

    for source in _selected_sources():
        dataset = source["dataset_id"]
        old_job = source["job"]
        view_root = OUT / "views" / dataset
        view_root.mkdir(parents=True, exist_ok=True)
        input_view = views[dataset]["input_dir"]
        frames = list(map(int, old_job["frames"]))
        batch_paths: dict[str, list[dict]] = {}

        for batch in ("A", "B"):
            ref_dir = view_root / f"reference_{batch}"
            records = []

            for frame in frames:
                mapping = frame_map["datasets"][dataset][str(frame)]
                ref_key = f"reference_{batch}_256spp.pfm"
                ref_source = impact.REF_ROOT / "references" / mapping["state_id"] / ref_key
                ref_target = ref_dir / f"frame{frame:04d}_reference.pfm"
                digest = _link(ref_source, ref_target)
                records.append({
                    "frame": frame, "state_id": mapping["state_id"],
                    "path": _path_identity(ref_target), "sha256": digest,
                    "spp": 256, "reference_batch": batch
                })

            batch_paths[batch] = records
            job = dict(old_job)
            job["input_dir"] = _path_identity(input_view)
            job["input_patterns"] = dict(job["input_patterns"])
            # Absolute reference pattern keeps input AOVs shared while selecting A/B
            # solely for the offline evaluator; Path(input_dir) / absolute_path is absolute.
            job["input_patterns"]["reference"] = _path_identity(ref_dir / "frame{frame:04d}_reference.pfm")
            job["reference_kind"] = f"pathtracer_256spp_batch_{batch}"
            job["out_dir"] = _path_identity(OUT / "workers" / dataset / batch / "attempt_pending")
            job["cross_reference_batch"] = batch
            job["reference_revalidation_design_fingerprint"] = lock["design_fingerprint"]
            jobs.append({
                "dataset_id": dataset, "scene_id": source["scene_id"],
                "sequence_id": source["sequence_id"], "batch": batch,
                "source_csv_path": _path_identity(source["source_csv"]),
                "source_csv_sha256": source["source_hash"],
                "source_job_sha256": impact._sha(Path(source["job_path"])),
                "reference_records": batch_paths[batch],
                "job": job
            })

    payload = {
        "schema": "cross_reference_oracle_plan_v1", "experiment_id": lock["plan"]["experiment_id"],
        "design_fingerprint": lock["design_fingerprint"],
        "cohort": "original three scenes, six trajectories, frames 24-39, shared cache schedules hold/round_robin_1/round_robin_4",
        'reference_use': (
            'Select clairvoyant K-region action on A and score on B, and vice versa; AgeMotion '
            'selection is evaluated on the opposite reference as a policy comparator.'
        ),
        "reference_spp_per_batch": 256, "jobs": jobs
    }
    fingerprint = impact._canonical_hash(payload)
    payload["design_fingerprint"] = fingerprint
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    impact._write_json(OUT / "plan.json", payload)
    return {
        "status": "PLANNED", "jobs": len(jobs), "datasets": 6,
        "unique_shared_states_per_batch": 270, "fingerprint": fingerprint,
        "plan_path": str((OUT / "plan.json").resolve())
    }


def run() -> dict:
    lock = impact._locked()
    plan_path = OUT / "plan.json"

    if not plan_path.is_file():
        plan()

    payload = impact._read_json(plan_path)
    canonical_payload = dict(payload)
    fingerprint = canonical_payload.pop("design_fingerprint", None)
    canonical_payload.pop("created_utc", None)

    if fingerprint != impact._canonical_hash(canonical_payload):
        raise ValueError("Cross-reference oracle plan fingerprint mismatch")

    for item in payload["jobs"]:
        if item["job"]["reference_revalidation_design_fingerprint"] != lock["design_fingerprint"]:
            raise ValueError("Cross-reference jobs do not match the locked reference design")

        source_csv = _resolve_path(item["source_csv_path"])

        if not source_csv.is_file() or impact._sha(source_csv) != item["source_csv_sha256"]:
            raise ValueError(f"Historical label source changed: {source_csv}")

        for record in item["reference_records"]:
            ref_path = _resolve_path(record["path"])

            if not ref_path.is_file() or impact._sha(ref_path) != record["sha256"]:
                raise ValueError(f"Cross-reference input hash mismatch: {ref_path}")

    state = impact._read_json(STATE) if STATE.is_file() else {"schema": "cross_reference_oracle_run_state_v2", "worker_root": "workers", "units": {}}

    if state.get("schema") != "cross_reference_oracle_run_state_v2":
        raise ValueError("Unsupported oracle run-state schema; refusing to resume path-based legacy state")

    if state.get("worker_root") != "workers":
        raise ValueError("Active oracle runs must write under their isolated runs worker directory")

    _worker_root(state)

    for index, item in enumerate(payload["jobs"], start=1):
        key = f"{item['dataset_id']}__{item['batch']}"
        existing = state["units"].get(key, {})

        if existing.get("status") == "COMPLETE":
            attempt = _attempt_dir(state, key, existing)
            summary_path = attempt / "summary.json"
            job_path = attempt / "job.json"

            if (summary_path.is_file() and impact._sha(summary_path) == existing["summary_sha256"]
                and job_path.is_file() and impact._sha(job_path) == existing["job_sha256"]):
                continue

        job = dict(item["job"])
        attempt_dir = OUT / "workers" / item["dataset_id"] / item["batch"] / ("attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        job["input_dir"] = str(_resolve_path(job["input_dir"]))
        job["input_patterns"]["reference"] = str(_resolve_path(job["input_patterns"]["reference"]))
        job["out_dir"] = str(attempt_dir.resolve())
        job_path = attempt_dir / "job.json"
        result = impact._run_child_worker(
            "src.research_pipeline.workers.shared_state_oracle",
            job,
            job_path,
            attempt_dir,
        )

        if result.get("status") != "COMPLETE":
            state["units"][key] = {
                "status": "FAILED", "attempt_id": attempt_dir.name,
                "worker_status": result.get("status"),
                "job_sha256": impact._sha(job_path)
            }
            impact._write_json(STATE, state)
            return {"status": "FAILED", "failed_unit": key, "result": result, "completed_before_failure": index - 1}

        summary_path = Path(result["summary_path"])
        state["units"][key] = {
            "status": "COMPLETE", "attempt_id": attempt_dir.name,
            "summary_sha256": impact._sha(summary_path),
            "job_sha256": impact._sha(job_path),
            "source_job_sha256": item["source_job_sha256"],
            "reference_batch": item["batch"], "timing_used": False
        }
        state["progress"] = {
            "completed": index, "total": len(payload["jobs"]), "last_unit": key,
            "updated_utc": datetime.now(timezone.utc).isoformat()
        }
        impact._write_json(STATE, state)

    state["status"] = "COMPLETE" if len(state["units"]) == len(payload["jobs"]) else "INCOMPLETE"
    impact._write_json(STATE, state)
    return {"status": state["status"], "jobs": len(payload["jobs"]), "state_path": str(STATE.resolve())}


def summarize() -> dict:
    state = impact._read_json(STATE)

    if state.get("status") != "COMPLETE":
        raise RuntimeError("Cross-reference oracle workers are not complete")

    if state.get("worker_root") != "workers":
        raise ValueError("Active oracle summaries must resolve under their isolated runs worker directory")

    payload = impact._read_json(OUT / "plan.json")
    worker = {}

    for key, unit in state["units"].items():
        attempt = _attempt_dir(state, key, unit)
        summary_path, job_path = attempt / "summary.json", attempt / "job.json"

        if (not summary_path.is_file() or impact._sha(summary_path) != unit.get("summary_sha256")
            or not job_path.is_file() or impact._sha(job_path) != unit.get("job_sha256")):
            raise ValueError(f"Archived cross-reference worker hashes do not validate for {key}")

        summary = impact._read_json(summary_path)
        dataset = str(summary["dataset_id"])
        batch = key.rsplit("__", 1)[1]
        base = summary_path.parent
        worker[(dataset, batch)] = {
            "regions": impact._read_csv(base / "oracle_state_regions.csv"),
            "metrics": impact._read_csv(base / "oracle_state_metrics.csv"),
            "summary": summary,
        }

    rows = []

    for dataset in sorted({k[0] for k in worker}):
        a, b = worker[(dataset, "A")], worker[(dataset, "B")]
        regions_a = {(r["state_schedule"], int(r["frame"]), int(r["region_id"])): r for r in a["regions"]}
        regions_b = {(r["state_schedule"], int(r["frame"]), int(r["region_id"])): r for r in b["regions"]}

        if set(regions_a) != set(regions_b):
            raise ValueError(f"A/B candidate states do not match for {dataset}")

        for region_key in regions_a:
            ra, rb = regions_a[region_key], regions_b[region_key]

            for field in ("state_sha256", "cache_age", "motion_magnitude_mean", "input_change_mean"):
                if ra[field] != rb[field]:
                    raise ValueError(f"A/B pre-decision state mismatch for {dataset}/{region_key}/{field}")

        metrics_a = {(r["state_schedule"], int(r["frame"]), int(r["budget_regions"]), r["policy"]): r for r in a["metrics"] if int(r["replicate"]) == 1}
        metrics_b = {(r["state_schedule"], int(r["frame"]), int(r["budget_regions"]), r["policy"]): r for r in b["metrics"] if int(r["replicate"]) == 1}

        for schedule, frame, budget, policy in sorted(metrics_a):
            if policy not in {"AgeMotion", "ClairvoyantOracle"}:
                continue

            ma = metrics_a[(schedule, frame, budget, policy)]

            if (schedule, frame, budget, policy) not in metrics_b:
                raise KeyError(f"Missing B row {dataset}/{schedule}/f{frame}/K{budget}/{policy}")

            mb = metrics_b[(schedule, frame, budget, policy)]

            if policy == "AgeMotion" and ma["selected_region_ids"] != mb["selected_region_ids"]:
                raise ValueError(
                    f"Reference-independent AgeMotion actions changed across A/B for {dataset}/{schedule}/f{frame}/K{budget}",
                )

            ids_a = sorted(map(int, ma["selected_region_ids"].replace(";", ",").split(",")))
            ids_b = sorted(map(int, mb["selected_region_ids"].replace(";", ",").split(",")))
            rmap_a = {rid: row for (sch, fr, rid), row in regions_a.items() if sch == schedule and fr == frame}
            rmap_b = {rid: row for (sch, fr, rid), row in regions_b.items() if sch == schedule and fr == frame}
            reuse_a = float(ma["reuse_rmse"]) ** 2
            reuse_b = float(mb["reuse_rmse"]) ** 2
            # All candidate cores are equal area, and action IDs are fixed before scoring.
            gain_a = {rid: float(row["gain_mse"]) for rid, row in rmap_a.items()}
            gain_b = {rid: float(row["gain_mse"]) for rid, row in rmap_b.items()}
            # Each core has the same area; worker region MSE gains are pixel-weighted
            # per core, so scale by core area / whole-image area.
            ref_job = next(x["job"] for x in payload["jobs"] if x["dataset_id"] == dataset and x["batch"] == "A")
            image_pixels = int(ref_job["resolution"][0]) * int(ref_job["resolution"][1])
            core_pixels = int(ref_job["regions"][0]["core_rect"][2]) * int(ref_job["regions"][0]["core_rect"][3])
            a_on_b_mse = reuse_b - sum(gain_b[r] for r in ids_a) * core_pixels / image_pixels
            b_on_a_mse = reuse_a - sum(gain_a[r] for r in ids_b) * core_pixels / image_pixels
            action_a_b_mse = reuse_b - sum(gain_b[r] for r in ids_a) * core_pixels / image_pixels
            action_b_a_mse = reuse_a - sum(gain_a[r] for r in ids_b) * core_pixels / image_pixels
            selected_train_mse_a = float(ma["quality_mse"])
            selected_train_mse_b = float(mb["quality_mse"])
            # Check only the action selected against each reference against that
            # reference's own worker score; the opposite reference is an independent score.
            if abs(
                (reuse_a - sum(gain_a[r] for r in ids_a) * core_pixels / image_pixels)
                - selected_train_mse_a
            ) > 1e-7:
                raise ValueError(f"A action reconstruction mismatch for {dataset}/{schedule}/f{frame}/K{budget}/{policy}")

            if abs(
                (reuse_b - sum(gain_b[r] for r in ids_b) * core_pixels / image_pixels)
                - selected_train_mse_b
            ) > 1e-7:
                raise ValueError(f"B action reconstruction mismatch for {dataset}/{schedule}/f{frame}/K{budget}/{policy}")

            rows.append({
                "dataset_id": dataset, "scene_id": ma["scene_id"], "sequence_id": ma["sequence_id"],
                "state_schedule": schedule, "frame": frame, "budget_regions": budget,
                "policy": policy, "reference_A_spp": 256, "reference_B_spp": 256,
                "action_ids_A": ";".join(map(str, ids_a)), "action_ids_B": ";".join(map(str, ids_b)),
                "A_action_rmse_on_A": float(np.sqrt(max(0.0, selected_train_mse_a))),
                "A_action_rmse_on_B": float(np.sqrt(max(0.0, action_a_b_mse))),
                "B_action_rmse_on_B": float(np.sqrt(max(0.0, selected_train_mse_b))),
                "B_action_rmse_on_A": float(np.sqrt(max(0.0, action_b_a_mse))),
                "A_to_B_excess_mse_vs_B_selected": action_a_b_mse - selected_train_mse_b,
                "B_to_A_excess_mse_vs_A_selected": action_b_a_mse - selected_train_mse_a,
                "A_B_action_overlap": len(set(ids_a) & set(ids_b)),
                "action_ids_stable": ids_a == ids_b,
            })

    out = OUT / "cross_reference_oracle_actions.csv"
    impact._write_csv(out, rows)
    result = {
        "status": "COMPLETE", "rows": len(rows), "datasets": 6,
        "csv_path": str(out.resolve()), "csv_sha256": impact._sha(out),
        "timing_used": False, "reference_batches": "two non-overlapping 256-SPP PathTracer batches",
        "design_fingerprint": payload["design_fingerprint"]
    }
    impact._write_json(OUT / "summary.json", result)
    return result


if __name__ == "__main__":
    import argparse


    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "run", "summarize"))
    action = parser.parse_args().action

    print(json.dumps({"plan": plan, "run": run, "summarize": summarize}[action](), indent=2))
