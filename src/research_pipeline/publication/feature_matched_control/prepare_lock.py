import csv
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.research_pipeline.scheduling.region_selection import (
    RegionObservation,
    RidgeFeaturePredictor,
    select_regions,
)
from src.research_pipeline.experiments.scene_expansion_12.runner import load_configuration, runtime as _runtime
from ...core.io import read_json, sha256_file


RESULTS = ROOT / "results"
RUN_ROOT = ROOT / "runs/benchmark/feature_matched_control"
RUNNER_CONFIG = ROOT / "configs/streaming/as_run_runner.yaml"
LOCK_OUTPUT = RUN_ROOT / "protocol_lock.json"
AUDIT_ROOT = RUN_ROOT / "runner/dataset_audits"
PLAN_DIR = RUN_ROOT / "runner/plans"
COHORT_PATH = ROOT / "datasets/protocols/streaming_cohort.yaml"
ANALYSIS_MANIFEST = RESULTS / "streaming/manifests/analysis_manifest.json"
ROUND_ROBIN_MANIFEST = RESULTS / "round_robin/manifests/independent_session/experiment_manifest.json"



def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def archived_unit(
    root: Path,
    experiment_id: str,
    trajectory_id: str,
    configuration_id: str,
) -> tuple[dict, dict, dict, Path]:
    unit_key = f"{trajectory_id}__{configuration_id}__rep001"
    unit_dir = root / "runner/checkpoints" / experiment_id / "units" / unit_key

    state = read_json(unit_dir / "unit_state.json", encoding="utf-8-sig")
    if state.get("status") != "VALIDATED" or state.get("unit_key") != unit_key:
        raise ValueError(f"Archived control unit is not validated: {unit_key}")

    summary_path = Path(state["summary_path"])
    if not summary_path.is_file() or sha256_file(summary_path) != state.get("summary_sha256"):
        raise ValueError(f"Archived control summary failed its hash check: {unit_key}")

    summary = read_json(summary_path, encoding="utf-8-sig")
    attempt_dir = summary_path.parent
    job_path = attempt_dir / "worker_job.json"
    if not job_path.is_file():
        job_path = attempt_dir / ".." / "worker_job.json"

    job = read_json(job_path.resolve(), encoding="utf-8-sig")
    quality_matches = [(Path(path), digest) for path, digest in summary.get("artifact_sha256", {}).items()
                       if str(path).lower().endswith("streaming_quality.csv")]

    if len(quality_matches) != 1 or not quality_matches[0][0].is_file() \
        or sha256_file(quality_matches[0][0]) != quality_matches[0][1]:
        raise ValueError(f"Archived quality output failed its hash check: {unit_key}")

    return state, summary, job, quality_matches[0][0]


def verify_controls(reference_root: Path, trajectory_rows: dict[str, dict], audit_records: dict[str, dict],
                    native_hashes: dict[str, str]) -> dict:

    as_run = yaml.safe_load((ROOT / "configs/streaming/four_method_runner.yaml")
    .read_text(encoding="utf-8"))
    high_table = rows(RESULTS / "streaming/tables/high_quality_frame_rows.csv")
    loso_table = rows(RESULTS / "streaming/tables/loso_quality_frame_rows.csv")
    public_model_root = RESULTS / "models/feature_predictor/loso"
    archive_model_root = reference_root / "training/models/loso"


    unit_count = 0
    replayed_selections = 0
    runtime_consistent = True
    model_folds: dict[str, dict] = {}
    max_metric_delta = {"rmse": 0.0, "hdr_flip_mean": 0.0}
    for trajectory_id, trajectory in trajectory_rows.items():
        audit = audit_records[trajectory_id]
        expected_manifest = audit["input_manifest_sha256"]

        for method, configuration_id, experiment_key, source_rows in (
            ("FullRUN", "FullRUN_HIGH", "quality", high_table),
            ("AgeMotion", "AgeMotion_K4_H48_HIGH", "quality", high_table),
            ("FeaturePredictor", "FeaturePredictor_K4_H48_HIGH", "twelve_scene_loso", loso_table),
        ):
            state, summary, job, quality_path = archived_unit(
                reference_root, str(as_run["experiments"][experiment_key]), trajectory_id, configuration_id)

            unit_count += 1

            if (
                summary.get("input_source_manifest_sha256") != expected_manifest
                or summary.get("reference_source_manifest_sha256") != expected_manifest
                or job.get("input_source_manifest_sha256") != expected_manifest
                or job.get("reference_source_manifest_sha256") != expected_manifest
            ):
                raise ValueError(f"Archived control input/reference identity differs for {trajectory_id}/{method}")

            if (
                summary.get("reported_frames") != list(range(24, 40))
                or summary.get("quality_samples") != 16
                or summary.get("quality_metrics_enabled") is not True
                or job.get("frames") != list(range(24, 40))
                or job.get("report_frames") != list(range(24, 40))
                or job.get("backend") != "oidn_cuda"
                or job.get("quality_name") != "HIGH"
                or job.get("quality") != 6
                or job.get("active_halos") != [48]
                or job.get("lifecycle") != "persistent_slots"
                or job.get("implementation_variant") != "persistent_shape_slot_reuse_v1"
                or job.get("compute_hdr_flip") is not True
                or float(job.get("hdr_flip_ppd", -1)) != 67.0
            ):
                raise ValueError(
                    f"Archived control protocol differs from AMC's frozen settings: {trajectory_id}/{method}",
                )

            if method == "AgeMotion":
                if job.get("budget_regions") != 4:
                    raise ValueError(f"Archived Age/Motion control is not K=4: {trajectory_id}")
            elif method == "FeaturePredictor":
                model_path = archive_model_root / f"test_{trajectory['scene_id']}.json"
                model = read_json(model_path, encoding="utf-8-sig")
                public_model = read_json(
                    public_model_root / f"model_heldout_{trajectory['scene_id']}.json",
                    encoding="utf-8-sig",
                )
                predictor_hash = sha256_text(json.dumps(job.get("predictor_model"), sort_keys=True, separators=(",", ":"), ensure_ascii=False))

                if (
                    job.get("budget_regions") != 4 or job.get("policy") != "FeaturePredictor"
                    or state.get("model_sha256") != sha256_file(model_path)
                    or job.get("predictor_model_sha256") != predictor_hash
                    or job.get("predictor_model") != model.get("model")
                    or model.get("test_scene") != trajectory["scene_id"]
                    or trajectory["scene_id"] in model.get("training_scenes", [])
                    or len(model.get("training_scenes", [])) != 11
                    or model.get("feature_names") != ["age", "motion", "input_change"]
                    or float(model.get("ridge_alpha", -1)) != 1.0
                    or model.get("fold_fingerprint") != public_model.get("fold_fingerprint")
                    or model.get("model") != public_model.get("model")
                ):
                    raise ValueError(
                        f"Archived FeaturePredictor checkpoint is not the packaged final LOSO fold: {model_path.name}",
                    )

                model_record = {
                    "scene_id": trajectory["scene_id"], "fold_fingerprint": model["fold_fingerprint"],
                    "checkpoint_sha256": sha256_file(model_path),
                    "packaged_checkpoint_sha256": sha256_file(public_model_root / f"model_heldout_{trajectory['scene_id']}.json"),
                    "training_rows": int(model["training_rows"])
                }

                existing_fold = model_folds.setdefault(trajectory["scene_id"], model_record)
                if existing_fold != model_record:
                    raise ValueError(f"LOSO fold provenance differs across trajectories in {trajectory['scene_id']}")

            if job.get("policy") != method:
                raise ValueError(f"Archived worker policy label differs for {trajectory_id}/{method}")

            runtime = state.get("runtime_hashes", {})
            if not all(digest in runtime.values() for digest in native_hashes.values()):
                runtime_consistent = False
                raise ValueError(
                    f"Archived control OIDN/CUDA binaries differ from the selected runtime: {trajectory_id}/{method}",
                )

            raw_rows = rows(quality_path)
            public_rows = [row for row in source_rows if row.get("trajectory_id") == trajectory_id and row.get("configuration_id") == configuration_id]

            raw_by_frame = {int(row["frame"]): row for row in raw_rows}
            public_by_frame = {int(row["frame"]): row for row in public_rows}
            if set(raw_by_frame) != set(range(24, 40)) or set(public_by_frame) != set(range(24, 40)):
                raise ValueError(
                    f"Archived and published controls do not contain all 16 frames: {trajectory_id}/{method}",
                )

            for frame in range(24, 40):
                raw, published = raw_by_frame[frame], public_by_frame[frame]
                for metric in ("rmse", "hdr_flip_mean"):
                    delta = abs(float(raw[metric]) - float(published[metric]))
                    max_metric_delta[metric] = max(max_metric_delta[metric], delta)

                    if not math.isclose(float(raw[metric]), float(published[metric]), rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(
                            f"Archived raw and published metric differ beyond 1e-12: {trajectory_id}/{method}/f{frame}/{metric}",
                        )

        scene_slug = "".join(character.lower() for character in str(trajectory["scene_id"]) if character.isalnum())

        for policy, configuration_id in (
            ("AgeMotion", "AgeMotion_K4_H48_HIGH"),
            ("FeaturePredictor", "FeaturePredictor_K4_H48_HIGH")
        ):
            action_path = RESULTS / "diagnostics/tables/action_logs" /  f"{scene_slug}__{trajectory_id}__{configuration_id}.csv"
            action_rows = rows(action_path)
            if len(action_rows) != 15:
                raise ValueError(f"Expected 15 archived scheduler decisions for {trajectory_id}/{policy}")

            predictor = None
            if policy == "FeaturePredictor":
                payload = read_json(
                    public_model_root / f"model_heldout_{trajectory['scene_id']}.json",
                    encoding="utf-8-sig",
                )
                predictor = RidgeFeaturePredictor.from_dict(payload["model"])

            for action in action_rows:
                def parse_pairs(value: str) -> dict[int, float]:
                    result = {}

                    for pair in value.split(";"):
                        if pair:
                            key, number = pair.split(":", 1)
                            result[int(key)] = float(number)

                    return result

                ages = parse_pairs(action["candidate_ages"])
                motions = parse_pairs(action["candidate_motion"])
                changes = parse_pairs(action["candidate_input_change"])

                if not (ages.keys() == motions.keys() == changes.keys()):
                    raise ValueError(f"Archived feature arrays do not align for {trajectory_id}/{policy}")

                observations = [RegionObservation(region_id, ages[region_id], motions[region_id], changes[region_id]) for region_id in ages]
                replay = select_regions(policy, observations, 4, np.random.default_rng(20261115), predictor)
                saved = [int(value) for value in action["selected_region_ids"].split(";") if value]
                if replay != saved:
                    raise ValueError(f"Existing scheduler behavior changed for {trajectory_id}/{policy}/f{action['frame']}")

                if action.get("reference_used_for_policy") != "False" or action.get("future_frames_used_for_policy") != "False":
                    raise ValueError(f"Archived policy record used evaluation-only information: {trajectory_id}/{policy}")

                replayed_selections += 1

    rr = read_json(ROUND_ROBIN_MANIFEST, encoding="utf-8-sig")
    rr_jobs = {str(item["trajectory_id"]): item for item in rr.get("jobs", [])}

    if set(rr_jobs) != set(trajectory_rows):
        raise ValueError("Round-Robin archived control manifest does not cover the frozen 24 trajectories")

    for trajectory_id, audit in audit_records.items():
        job = rr_jobs[trajectory_id]
        if (job.get("input_manifest_sha256") != audit["input_manifest_sha256"]
            or job.get("reference_manifest_sha256") != audit["input_manifest_sha256"]
            or job.get("sequence_frame_count") not in (None, 16)):
            raise ValueError(f"Round-Robin input/reference identity differs for {trajectory_id}")

    return {
        "status": "PASS", "archived_final_quality_units_validated": unit_count,
        "existing_scheduler_decisions_replayed_exactly": replayed_selections,
        "final_loso_folds_matched": len(model_folds),
        "loso_folds": [model_folds[scene] for scene in sorted(model_folds)],
        "max_raw_to_published_metric_absolute_difference": max_metric_delta,
        "metric_comparison_tolerance": 1e-12,
        "oidn_cuda_runtime_hashes_match_final_controls": runtime_consistent,
        "round_robin_status": rr.get("status"),
        "round_robin_quality_units_validated": rr.get("final_validation", {}).get("quality_units_validated"),
        "round_robin_input_identities_matched": len(rr_jobs)
    }


def main() -> int:
    config = yaml.safe_load(RUNNER_CONFIG.read_text(encoding="utf-8"))
    expected_ids = list(config["run_definition"]["cohort"]["trajectory_ids"])
    cohort = yaml.safe_load(COHORT_PATH.read_text(encoding="utf-8"))
    declared = cohort["primary_trajectories"] + cohort["optional_not_in_primary_cohort"]
    declared_by_id = {row["dataset_id"]: row for row in declared}
    if set(expected_ids) != set(declared_by_id) or len(expected_ids) != 24:
        raise ValueError(
            "Frozen AMC cohort does not match the 23 primary trajectories plus the declared backfill",
        )

    if len(set(expected_ids)) != 24:
        raise ValueError("Frozen AMC cohort contains duplicate trajectory identifiers")

    trajectories = []
    audit_records = {}

    for trajectory_id in expected_ids:
        audit_path = AUDIT_ROOT / f"{trajectory_id}.json"
        audit = read_json(audit_path, encoding="utf-8-sig")
        audit_records[trajectory_id] = audit
        if audit.get("status") != "VALIDATED" or audit.get("trajectory_id") != trajectory_id:
            raise ValueError(f"Input audit is not validated for {trajectory_id}")

        files = audit.get("files", [])
        if len(files) != 80:
            raise ValueError(f"Expected 80 hashed inputs/references per trajectory: {trajectory_id}")

        by_frame = {}
        file_rows = []
        for item in files:
            role = str(item["role"])
            frame = int(item["frame"])
            if frame not in range(24, 40) or role not in {"color", "albedo", "normal", "reference", "motion"}:
                raise ValueError(f"Unexpected source item in {trajectory_id}: frame={frame}, role={role}")

            if len(str(item.get("sha256", ""))) != 64:
                raise ValueError(f"Missing file digest in {trajectory_id}/frame {frame}/{role}")

            by_frame.setdefault(frame, set()).add(role)
            file_rows.append({
                "frame": frame,
                "role": role,
                "sha256": str(item["sha256"]),
                "size_bytes": int(item["size_bytes"]),
                "state_id": str(item["state_id"]),
                "state_fingerprint": item.get("state_fingerprint"),
                "identity_provenance": str(item["identity_provenance"]),
            })

        if set(by_frame) != set(range(24, 40)) or any(
            roles != {"color", "albedo", "normal", "reference", "motion"}
            for roles in by_frame.values()):
            raise ValueError(f"Incomplete per-frame data inventory for {trajectory_id}")

        if set(map(int, audit.get("reference_spp_by_frame", {}).values())) != {512}:
            raise ValueError(f"Non-512-Spp reference in frozen input inventory for {trajectory_id}")

        file_rows.sort(key=lambda item: (item["frame"], item["role"]))
        trajectory = declared_by_id[trajectory_id]
        trajectories.append({
            "trajectory_id": trajectory_id,
            "scene_id": str(trajectory["scene_id"]),
            "sequence_type": str(trajectory["sequence_type"]),
            "resolution": list(map(int, trajectory["resolution"])),
            "source_kind": str(trajectory["source_kind"]),
            "input_manifest_sha256": audit["input_manifest_sha256"],
            "generation_complete_sha256": audit.get("generation_complete_sha256"),
            "input_view_catalog_sha256": audit.get("input_view_catalog_sha256"),
            "dataset_audit_sha256": sha256_file(audit_path),
            "audit_fingerprint": audit["audit_fingerprint"],
            "reference_spp_by_frame": audit["reference_spp_by_frame"],
            "files": file_rows,
        })

    analysis = read_json(ANALYSIS_MANIFEST, encoding="utf-8-sig")
    analysis_sources = {
        "quality_high": RESULTS / "streaming/tables/high_quality_frame_rows.csv",
        "quality_loso": RESULTS / "streaming/tables/loso_quality_frame_rows.csv",
    }
    control_sources = {}

    for key, path in analysis_sources.items():
        digest = sha256_file(path)

        if digest != analysis.get("input_aggregate_sha256", {}).get(key):
            raise ValueError(f"Published control source is not hash-locked: {key}")

        control_sources[key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest, "row_count": len(rows(path))}

    rr_manifest = read_json(ROUND_ROBIN_MANIFEST, encoding="utf-8-sig")

    if (rr_manifest.get("status") not in {"COMPLETE", "QUALITY_COMPLETE_LATENCY_NOT_RUN"}
        or rr_manifest.get("final_validation", {}).get("status") != "PASS"):
        raise ValueError("Round-Robin quality control manifest is not validated")

    rr_outputs = rr_manifest["final_validation"]["derived_output_hashes"]
    rr_source_rows = {
        "round_robin_per_frame": RESULTS / "round_robin/tables/independent_session/round_robin_per_frame.csv",
        "round_robin_coverage": RESULTS / "round_robin/tables/independent_session/round_robin_coverage.csv",
        "round_robin_recovery": RESULTS / "round_robin/tables/independent_session/round_robin_recovery.csv",
    }
    rr_suffixes = {
        "round_robin_per_frame": "quality/round_robin_per_frame.csv",
        "round_robin_coverage": "quality/round_robin_coverage.csv",
        "round_robin_recovery": "quality/round_robin_recovery.csv",
    }

    for key, path in rr_source_rows.items():
        expected = next((value for name, value in rr_outputs.items() if name.endswith(rr_suffixes[key])), None)
        digest = sha256_file(path)

        if expected != digest:
            raise ValueError(f"Published Round-Robin source is not hash-locked: {key}")

        control_sources[key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest, "row_count": len(rows(path))}

    view_manifest = Path(os.environ["RESEARCH_EXISTING_VIEW_MANIFEST"]).expanduser().resolve()
    if not view_manifest.is_file():
        raise FileNotFoundError(
            "RESEARCH_EXISTING_VIEW_MANIFEST is required to freeze the external input catalog",
        )

    runtime_variables = [
        "RESEARCH_DATA_ROOT", "RESEARCH_EXISTING_VIEW_ROOT", "RESEARCH_EXISTING_VIEW_MANIFEST",
        "RESEARCH_OIDN_BIN", "RESEARCH_CUDART_DLL",
        "RESEARCH_REFERENCE_FINAL_RUN"
    ]

    missing_environment = [name for name in runtime_variables if not os.environ.get(name)]
    if missing_environment:
        raise ValueError(f"Missing experiment environment settings: {missing_environment}")

    plan_path = None
    plan = None

    for candidate in sorted(PLAN_DIR.glob("execution_plan_with_optional_backfill_*.json"),
        key=lambda path: path.stat().st_mtime_ns, reverse=True):
        candidate_plan = read_json(candidate, encoding="utf-8-sig")

        if candidate_plan.get("design", {}).get("runner_config") == config:
            plan_path, plan = candidate, candidate_plan
            break

    if plan_path is None or plan is None:
        raise FileNotFoundError("No generated execution plan matches the frozen AMC configuration")

    runtime_paths = {
        "oidn_core": Path(os.environ["RESEARCH_OIDN_BIN"]) / "OpenImageDenoise.dll",
        "oidn_cuda": Path(os.environ["RESEARCH_OIDN_BIN"]) / "OpenImageDenoise_device_cuda.dll",
        "cuda_runtime": Path(os.environ["RESEARCH_CUDART_DLL"]),
    }

    runtime_hashes = {key: sha256_file(path.resolve()) for key, path in runtime_paths.items() if path.is_file()}
    if set(runtime_hashes) != set(runtime_paths):
        raise FileNotFoundError("An OIDN/CUDA runtime file is missing from the configured environment")

    loaded_config, _ = load_configuration(RUNNER_CONFIG)
    resolved_runtime = _runtime(loaded_config, "oidn_cuda")

    if set(resolved_runtime["runtime_hashes"].values()) != set(runtime_hashes.values()):
        raise ValueError("Runner OIDN/CUDA runtime resolution differs from the frozen binary hashes")

    reference_final_run = Path(os.environ["RESEARCH_REFERENCE_FINAL_RUN"]).expanduser().resolve()
    if not reference_final_run.is_dir():
        raise FileNotFoundError("RESEARCH_REFERENCE_FINAL_RUN must point to the validated final campaign root")

    control_verification = verify_controls(
        reference_final_run,
        declared_by_id,
        audit_records,
        runtime_hashes,
    )

    result = {
        "schema": "feature_matched_control_protocol_lock_v1",
        "status": "FROZEN_BEFORE_AMC_QUALITY_OUTCOMES",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "Age/Motion/Change fixed rank control",
        "design": config["run_definition"],
        "configuration": {
            "path": RUNNER_CONFIG.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(RUNNER_CONFIG),
            "design_fingerprint": plan["design_fingerprint"],
            "plan_path": plan_path.relative_to(ROOT).as_posix(),
            "plan_sha256": sha256_file(plan_path),
        },
        "software": {
            "python": sys.version.split()[0],
            "packages": {name: importlib.metadata.version(name)
                         for name in ("numpy", "opencv-python", "PyYAML", "pytest")},
            "platform": sys.platform,
            "git_head": git_value("rev-parse", "HEAD"),
            "worktree_status_sha256": sha256_text(git_value("status", "--porcelain") or ""),
            "source_sha256": {
                "scheduler": sha256_file(ROOT / "src/research_pipeline/scheduling/region_selection.py"),
                "worker": sha256_file(ROOT / "src/research_pipeline/workers/streaming.py"),
                "oidn_adapter": sha256_file(ROOT / "src/research_pipeline/denoising/oidn_capi.py"),
                "runner": sha256_file(ROOT / "src/research_pipeline/experiments/scene_expansion_12/runner.py"),
                "runtime_config": sha256_file(ROOT / str(config["existing_runtime_config"])),
            },
            "native_runtime_sha256": runtime_hashes,
            "runner_runtime_preflight": "PASS",
            "environment_variables_required": runtime_variables,
        },
        "manifests": {
            "streaming_cohort": {"path": COHORT_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(COHORT_PATH)},
            "analysis": {"path": ANALYSIS_MANIFEST.relative_to(ROOT).as_posix(), "sha256": sha256_file(ANALYSIS_MANIFEST)},
            "external_existing_view_catalog_sha256": sha256_file(view_manifest),
        },
        "control_sources": control_sources,
        "control_verification": control_verification,
        "trajectory_count": len(trajectories),
        "frame_state_count": sum(len(item["files"]) // 5 for item in trajectories),
        "input_file_count": sum(len(item["files"]) for item in trajectories),
        "trajectories": trajectories,
        "commands": [
            "python research.py validate --scope data --config configs/streaming/as_run_runner.yaml --all --include-optional",
            (
                "python research.py run --config configs/streaming/as_run_runner.yaml --stage quality "
                "--configuration AgeMotionChange_K4_H48_HIGH --trajectory arcade_camera_cut_independent_128spp "
                "--trajectory bunny_camera_cut_independent_128spp --execute-gpu"
            ),
            (
                "python research.py run --config configs/streaming/as_run_runner.yaml --stage quality "
                "--configuration AgeMotionChange_K4_H48_HIGH --all --include-optional --execute-gpu"
            ),
            (
                "python research.py validate --scope unit --config configs/streaming/as_run_runner.yaml "
                "--unit-key <trajectory>__AgeMotionChange_K4_H48_HIGH__rep001 --experiment-id "
                "quality_feature_matched_control_amc_20261215"
            ),
            "python src/research_pipeline/publication/feature_matched_control/analyze.py",
        ],
        "private_input_paths_written": False,
    }
    LOCK_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output = LOCK_OUTPUT

    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(json.dumps({
        "status": "FROZEN", "trajectory_count": len(trajectories),
        "frame_state_count": result["frame_state_count"], "input_file_count": result["input_file_count"],
        "configuration_sha256": result["configuration"]["sha256"],
        "design_fingerprint": result["configuration"]["design_fingerprint"],
        "protocol_lock": output.relative_to(ROOT).as_posix()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
