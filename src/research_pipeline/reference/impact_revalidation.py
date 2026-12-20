import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from ..publication.paths import resolve_packet_path

import yaml
from .revalidation import DATASET_PATHS
from ..workers.dispatch import worker_entrypoint
from ..scheduling.region_selection import RidgeFeaturePredictor, assert_scene_disjoint
from ..core.io import (
    sha256_file as _shared_sha,
    read_json as _shared_read_json,
    read_csv_dicts as _shared_read_csv,
    utc_now as _shared_utc,
)


ROOT = Path(__file__).resolve().parents[3]
REF_ROOT = ROOT / "results/reference_512spp"
SOURCE_REF_ROOT = Path(os.environ.get("RESEARCH_DATA_ROOT", ROOT)).expanduser().resolve() / "results/reference_512spp"
OUT = ROOT / "runs/reference_512spp/dependent_revalidation_512spp"
REF_MAP_PATH = REF_ROOT / "manifests/reference_frame_map.json"
REF_COMPLETE_PATH = REF_ROOT / "manifests/reference_revalidation_complete.json"
PACKET_ROOT = ROOT / "results"
OLD_LABELS = PACKET_ROOT / "feature_predictor/models/six_scene_transfer/training_labels_all_scenes.csv"
OLD_LABELS_MANIFEST = PACKET_ROOT / "feature_predictor/manifests/six_scene_transfer_models.json"
ARCHIVE_MANIFEST = PACKET_ROOT / "manifest.json"
LOCK_PATH = OUT / "dependent_revalidation_lock.json"
STATE_PATH = OUT / "checkpoints/dependent_revalidation_state.json"
VIEW_ROOT = OUT / "input_views"


def _utc() -> str:
    return _shared_utc()


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _canonical_hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    return _shared_read_json(path)


def _read_csv(path: Path) -> list[dict]:
    return _shared_read_csv(path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def _state() -> dict:
    if STATE_PATH.is_file():
        return _read_json(STATE_PATH)

    return {"schema": "reference_dependent_revalidation_state_v1", "units": {}, "stages": {}}


def _save_state(state: dict) -> None:
    _write_json(STATE_PATH, state)


def _check_reference_gate() -> tuple[dict, dict]:
    complete = _read_json(REF_COMPLETE_PATH)
    frame_map = _read_json(REF_MAP_PATH)

    if complete.get("status") != "COMPLETE" or frame_map.get("status") != "COMPLETE":
        raise RuntimeError("512-SPP reference validation has not passed; dependent computations are blocked")

    if int(complete.get("state_count", -1)) != 93 or int(frame_map.get("mapped_frame_count", -1)) != 240:
        raise RuntimeError("Reference completion inventory differs from the locked 93-state/240-frame design")

    validated = complete.get("reference_validation_hashes", {})
    seen = set()

    for dataset in frame_map.get("datasets", {}).values():
        for row in dataset.values():
            state_id = str(row["state_id"])

            if state_id in seen:
                continue

            seen.add(state_id)
            validation_path = resolve_packet_path(
                f"reference_512spp/manifests/validation/{state_id}.json",
                packet_root=PACKET_ROOT,
            )

            if _sha(validation_path) != validated.get(state_id):
                raise ValueError(f"Validated reference sidecar hash missing or mismatched for {state_id}")

            sidecar = _read_json(validation_path)
            combined = sidecar.get("reference_paths", {}).get("combined", {})

            if combined.get("sha256") != row.get("reference_sha256"):
                raise ValueError(f"Combined reference provenance differs for {state_id}")

    if len(seen) != 93:
        raise ValueError(f"Expected 93 distinct validated reference states, found {len(seen)}")

    return complete, frame_map


def _training_label_provenance() -> dict:
    """Verify historical label identity separately from the normalized release CSV."""

    if not OLD_LABELS.is_file():
        raise FileNotFoundError(OLD_LABELS)

    if not OLD_LABELS_MANIFEST.is_file():
        raise FileNotFoundError(OLD_LABELS_MANIFEST)

    if not ARCHIVE_MANIFEST.is_file():
        raise FileNotFoundError(ARCHIVE_MANIFEST)

    labels_manifest = _read_json(OLD_LABELS_MANIFEST)
    historical_sha256 = labels_manifest.get("labels_csv_sha256")

    if (not isinstance(historical_sha256, str) or len(historical_sha256) != 64
        or any(char not in "0123456789abcdef" for char in historical_sha256)):
        raise ValueError("Historical FeaturePredictor labels manifest has an invalid source SHA-256")

    if labels_manifest.get("labels_csv") != f"source-sha256:{historical_sha256}":
        raise ValueError("Historical FeaturePredictor manifest has a different label source identity")

    expected_labels_path = OLD_LABELS.relative_to(PACKET_ROOT).as_posix()
    archive_manifest = _read_json(ARCHIVE_MANIFEST)
    matches = [row for row in archive_manifest.get("files", [])
               if row.get("path") == expected_labels_path]

    if len(matches) != 1:
        raise ValueError(f"Expected one archive provenance record for {expected_labels_path}")

    record = matches[0]
    distributed_sha256 = _sha(OLD_LABELS)

    if record.get("sha256") != distributed_sha256:
        raise ValueError("Distributed FeaturePredictor labels CSV differs from its confirmatory package hash")

    manifest_path = OLD_LABELS_MANIFEST.relative_to(PACKET_ROOT).as_posix()
    manifest_matches = [row for row in archive_manifest.get("files", [])
                        if row.get("path") == manifest_path]

    if len(manifest_matches) != 1:
        raise ValueError(f"Expected one confirmatory provenance record for {manifest_path}")

    manifest_record = manifest_matches[0]
    manifest_package_sha256 = _sha(OLD_LABELS_MANIFEST)

    if manifest_record.get("sha256") != manifest_package_sha256:
        raise ValueError("Distributed FeaturePredictor checkpoint manifest differs from its confirmatory hash")

    manifest_source_sha256 = manifest_record.get("source_sha256")

    if (not isinstance(manifest_source_sha256, str) or len(manifest_source_sha256) != 64
        or any(char not in "0123456789abcdef" for char in manifest_source_sha256)):
        raise ValueError("FeaturePredictor checkpoint manifest has no valid historical source SHA-256")

    return {
        "historical_source_sha256": historical_sha256,
        "distributed_package_sha256": distributed_sha256,
        "checkpoint_manifest_sha256": manifest_package_sha256,
        "checkpoint_manifest_source_sha256": manifest_source_sha256,
        "archive_manifest_sha256": _sha(ARCHIVE_MANIFEST),
    }


def _training_sources(label_provenance: dict | None = None) -> list[dict]:
    label_provenance = label_provenance or _training_label_provenance()

    if label_provenance.get("distributed_package_sha256") != _sha(OLD_LABELS):
        raise ValueError("Distributed FeaturePredictor labels CSV changed during provenance validation")

    rows = _read_csv(OLD_LABELS)
    source_identities = sorted({str(row["source_csv"]) for row in rows})

    if any(identity.startswith(("@", "source-sha256:")) for identity in source_identities):
        raise FileNotFoundError(
            "Historical source oracle CSVs are provenance-only and are not distributed. "
            "The saved labels and models are available for CPU reproduction; rebuilding the old-reference labels requires the original input data."
        )

    sources = sorted(
        {str(Path(identity).expanduser().resolve(strict=True)) for identity in source_identities}
    )
    result = []

    for source_text in sources:
        source = Path(source_text).resolve(strict=True)
        source_rows = [r for r in rows
                       if str(Path(r["source_csv"]).expanduser().resolve(strict=True)) == str(source)]
        declared = {str(r["source_csv_sha256"]) for r in source_rows}

        if declared != {_sha(source)}:
            raise ValueError(f"Historical predictor label source hash mismatch: {source}")

        job_path = source.parent / "job.json"
        job = _read_json(job_path)
        result.append({
            "source_csv": str(source), "source_csv_sha256": _sha(source),
            "job_path": str(job_path), "job_sha256": _sha(job_path),
            "dataset_id": str(job["dataset_id"]), "scene_id": str(job["scene_id"]),
            "sequence_id": str(job["sequence_id"]), "frames": list(map(int, job["frames"])),
            "historical_row_count": len(source_rows), "job": job
        })

    return result


def _code_inventory() -> dict:
    paths = [
        ROOT / "research.py", Path(__file__).resolve(), ROOT / "src/research_pipeline/cli.py",
        *(ROOT / "src/research_pipeline/core" / name for name in (
            "checkpoints.py",
            "dataset_generation.py",
            "dataset_validation.py",
            "environment.py",
            "provenance.py",
            "regions.py",
            "reporting.py",
            "runtime.py",
            "worker_execution.py",
        )),
        ROOT / "src/research_pipeline/reference/revalidation.py",
        ROOT / "src/research_pipeline/workers/shared_state_oracle.py",
        ROOT / "src/research_pipeline/workers/streaming.py",
        ROOT / "src/research_pipeline/scheduling/region_selection.py",
        ROOT / "src/research_pipeline/analysis/metrics.py",
        ROOT / "src/research_pipeline/denoising/hdr_flip.py",
        ROOT / "configs/experiments/six_scene_extension.yaml",
    ]
    return {str(p.resolve()): _sha(p) for p in paths}


def plan() -> dict:
    complete, frame_map = _check_reference_gate()
    label_provenance = _training_label_provenance()
    sources = _training_sources(label_provenance)
    config = _load_extension_config()
    datasets = _dataset_descriptors(frame_map)
    plan_payload = {
        "schema": "reference_dependent_revalidation_plan_v1",
        "experiment_id": "denoising_reference_revalidation_20261113",
        "reference_design_fingerprint": complete.get("design_fingerprint"),
        "reference_manifest_sha256": _sha(SOURCE_REF_ROOT / "SHA256SUMS.txt"),
        "completion_sha256": _sha(REF_COMPLETE_PATH), "frame_map_sha256": _sha(REF_MAP_PATH),
        "historical_feature_predictor_label_csv_sha256": label_provenance["historical_source_sha256"],
        "distributed_feature_predictor_label_csv_sha256": label_provenance["distributed_package_sha256"],
        "feature_predictor_label_manifest_sha256": label_provenance["checkpoint_manifest_sha256"],
        "feature_predictor_label_manifest_source_sha256": label_provenance["checkpoint_manifest_source_sha256"],
        "source_training_jobs": [{k: v for k, v in s.items() if k != "job"} for s in sources],
        "source_dataset_count": len(datasets), "source_frame_count": sum(len(d["frames"]) for d in datasets),
        "source_state_count": 93, "training_label_job_count": len(sources),
        "training_label_rows_expected": sum(s["historical_row_count"] for s in sources),
        "loso_scene_count": 6, "loso_features": ["age", "motion", "input_change"],
        "ridge_alpha": 1.0, "quality_replay_modes": list(map(str, config["oidn"]["quality_modes"])),
        "quality_replay_configurations": ["FullRUN", "AgeMotion K=1", "AgeMotion K=4", "AgeMotion K=8", "FeaturePredictor K=4"],
        "quality_replay_process_units": len(datasets) * len(config["oidn"]["quality_modes"]) * 5,
        "quality_repetitions": 1,
        "dataset_ids": [{k: d[k] for k in ("dataset_id", "scene_id", "sequence_id", "frames", "resolution", "manifest_sha256")} for d in datasets],
        "code_sha256": _code_inventory(),
        "dependency_policy": {
            'fullrun_oidn_optix': (
                'reference-independent outputs reused where available; OIDN quality reconstructed by '
                'quality-only run because complete output pixels were not retained'
            ),
            'age_motion': (
                'reference-independent decisions; deterministic decisions verified identical across ten '
                'historical process repetitions; quality-only replay against 512-SPP reference'
            ),
            'feature_predictor': (
                'training labels depend on old reference; exactly the historical source label jobs are '
                'recomputed, six LOSO folds refit at unchanged alpha/features, and sequential FP quality '
                'replayed'
            ),
            "timing": "original timing CSV reused; no timing result is recomputed from quality replay",
            "optix": "only retained validated output images can be re-scored; no OptiX inference or timing is repeated",
        },
    }
    fingerprint = _canonical_hash(plan_payload)
    lock = {
        "status": "LOCKED_BEFORE_REFERENCE_DEPENDENT_GPU_RERUN", "locked_utc": _utc(),
        "design_fingerprint": fingerprint, "plan": plan_payload
    }
    OUT.mkdir(parents=True, exist_ok=True)
    existing = _read_json(LOCK_PATH) if LOCK_PATH.is_file() else None

    if existing and existing.get("design_fingerprint") != fingerprint:
        raise RuntimeError(
            "Dependent revalidation lock already exists with a different fingerprint; preserve it and use an amendment",
        )

    _write_json(LOCK_PATH, lock)
    result = {
        "status": "LOCKED", "design_fingerprint": fingerprint,
        "training_label_jobs": len(sources), "quality_replay_units": plan_payload["quality_replay_process_units"],
        "datasets": len(datasets), "frames": plan_payload["source_frame_count"],
        "lock_path": str(LOCK_PATH)
    }
    _write_json(
        OUT / "dependent_revalidation_plan.json",
        {**plan_payload, "design_fingerprint": fingerprint},
    )
    return result


def _load_extension_config() -> dict:
    path = ROOT / "configs/experiments/six_scene_extension.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _dataset_descriptors(frame_map: dict | None = None) -> list[dict]:
    if frame_map is None:
        _, frame_map = _check_reference_gate()

    result = []

    for dataset_id, directory in DATASET_PATHS.items():
        manifest_path = directory / "input_manifest.json"
        manifest = _read_json(manifest_path)

        if dataset_id not in frame_map["datasets"]:
            raise KeyError(f"No new reference map for {dataset_id}")

        frames = sorted(map(int, manifest["frames"].keys()))

        if not all(str(frame) in frame_map["datasets"][dataset_id] for frame in frames):
            raise ValueError(f"Incomplete reference map for {dataset_id}")

        result.append({
            "dataset_id": dataset_id, "directory": directory,
            "manifest_path": manifest_path, "manifest": manifest,
            "manifest_sha256": _sha(manifest_path), "frames": frames,
            "scene_id": str(manifest["scene_id"]), "sequence_id": str(manifest["sequence_id"]),
            "resolution": list(map(int, manifest["resolution"]))
        })

    return result


def _hardlink_verified(source: Path, target: Path, expected_sha: str | None = None) -> None:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = expected_sha or _sha(source)

    if _sha(source) != digest:
        raise ValueError(f"Source hash mismatch before input-view link: {source}")

    if target.exists():
        if _sha(target) != digest:
            raise ValueError(f"Staged input view has stale content: {target}")

        return

    try:
        os.link(source, target)
    except FileExistsError:
        pass

    if _sha(target) != digest:
        raise ValueError(f"Hard-linked staged input does not match its source: {target}")


def _ensure_views() -> dict[str, dict]:
    _, frame_map = _check_reference_gate()
    descriptors = _dataset_descriptors(frame_map)
    views = {}

    for d in descriptors:
        view_dir = VIEW_ROOT / d["dataset_id"]
        view_dir.mkdir(parents=True, exist_ok=True)
        rows = []

        for frame in d["frames"]:
            rec = d["manifest"]["frames"][str(frame)]
            new_ref = frame_map["datasets"][d["dataset_id"]][str(frame)]
            link_paths = {}

            for kind in ("color", "albedo", "normal"):
                original = Path(rec["outputs"][kind]["path"]).expanduser()

                if not original.is_absolute():
                    original = (ROOT / original).resolve()

                if not original.resolve().is_relative_to(ROOT.resolve()):
                    raise FileNotFoundError(f"Capture input is not part of the public checkout: {original}")

                digest = rec["outputs"][kind]["sha256"]
                target = view_dir / f"frame{frame:04d}_{kind}.pfm"
                _hardlink_verified(original, target, digest)
                link_paths[kind] = {"path": str(target.resolve()), "source": str(original), "sha256": digest}

            ref_source = SOURCE_REF_ROOT / "references" / new_ref["state_id"] / "reference_combined_512spp.pfm"

            if _sha(ref_source) != new_ref["reference_sha256"]:
                raise ValueError(f"New 512-SPP reference hash mismatch: {ref_source}")

            ref_target = view_dir / f"frame{frame:04d}_reference.pfm"
            _hardlink_verified(ref_source, ref_target, new_ref["reference_sha256"])
            rows.append({
                "frame": frame, "state_id": new_ref["state_id"], "combined_spp": new_ref["combined_spp"],
                "inputs": link_paths,
                "reference": {"path": str(ref_target.resolve()), "source": str(ref_source), "sha256": new_ref["reference_sha256"]}
            })

        source_motion = Path(d["manifest"]["frames"][str(d["frames"][0])]["source_file_paths"]["motion"]).expanduser()

        if not source_motion.is_absolute():
            source_motion = (ROOT / source_motion).resolve()

        if not source_motion.resolve().is_relative_to(ROOT.resolve()):
            raise FileNotFoundError(f"Motion capture is not part of the public checkout: {source_motion}")

        match = re.search(r"(\d+)(\.exr)$", source_motion.name, flags=re.IGNORECASE)

        if not match:
            raise ValueError(f"Cannot identify motion-frame suffix: {source_motion}")

        motion_name = source_motion.name[:match.start(1)] + "{frame}" + source_motion.name[match.end(1):]
        motion_pattern = str(source_motion.with_name(motion_name))
        # Verify frame expansion against every manifest path and hash.
        for frame in d["frames"]:
            expected = Path(d["manifest"]["frames"][str(frame)]["source_file_paths"]["motion"]).resolve(strict=True)
            actual = Path(motion_pattern.format(frame=frame)).resolve(strict=True)

            if expected != actual:
                raise ValueError(f"Motion path frame expansion mismatch: {expected} vs {actual}")

        view_manifest = {
            "schema": "reference_revalidation_input_view_v1", "dataset_id": d["dataset_id"],
            "source_manifest_sha256": d["manifest_sha256"], "frames": rows,
            "motion_vector_pattern": motion_pattern,
            "source_motion_hashes": {str(Path(d["manifest"]["frames"][str(f)]["source_file_paths"]["motion"]).resolve()):
                                         d["manifest"]["frames"][str(f)]["source_files_sha256"]["motion"]
                                     for f in d["frames"]}
        }
        _write_json(view_dir / "view_manifest.json", view_manifest)
        views[d["dataset_id"]] = {
            "dataset_id": d["dataset_id"], "scene_id": d["scene_id"],
            "sequence_id": d["sequence_id"], "frames": d["frames"], "resolution": d["resolution"],
            "input_dir": str(view_dir.resolve()),
            "inputs": {k: f"frame{{frame:04d}}_{k}.pfm" for k in ("color", "albedo", "normal")},
            "reference_pattern": "frame{frame:04d}_reference.pfm", "reference_kind": "pathtracer_512spp_mean",
            "independent_reference_available": True, "motion_vector_pattern": motion_pattern,
            "motion_vector_channels": [0, 1], "input_manifest_sha256": d["manifest_sha256"],
            "view_manifest": str((view_dir / "view_manifest.json").resolve()),
            "view_manifest_sha256": _sha(view_dir / "view_manifest.json")
        }

    _write_json(OUT / "input_view_manifest.json", {
        "schema": "reference_revalidation_all_input_views_v1",
        "experiment_id": "denoising_reference_revalidation_20261113", "dataset_count": len(views),
        "view_manifest_sha256": {k: v["view_manifest_sha256"] for k, v in views.items()}
    })
    return views


def _locked() -> dict:
    lock = _read_json(LOCK_PATH)

    if lock.get("status") != "LOCKED_BEFORE_REFERENCE_DEPENDENT_GPU_RERUN":
        raise RuntimeError("Reference-dependent rerun lock missing")

    if lock["design_fingerprint"] != _canonical_hash(lock["plan"]):
        raise RuntimeError("Reference-dependent rerun lock is corrupt")

    return lock


def _run_child_worker(
    worker_module: str,
    job: dict,
    job_path: Path,
    out_dir: Path,
    timeout: int = 7200,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job["out_dir"] = str(out_dir.resolve())
    _write_json(job_path, job)
    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["REGION_RESEARCH_PROJECT_ROOT"] = str(ROOT)
    source_root = str((ROOT / "src").resolve())
    env["PYTHONPATH"] = os.pathsep.join([source_root, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    if worker_module == "src.research_pipeline.workers.streaming":
        _load_extension_config()
        from ..experiments.six_scene.confirmatory import _base_runtime
        runtime = _base_runtime()
        env["PATH"] = runtime["binary_dir"] + os.pathsep + env.get("PATH", "")

    stdout_path, stderr_path = out_dir / "worker.stdout.log", out_dir / "worker.stderr.log"
    command = [sys.executable, "-m", worker_entrypoint(worker_module), "--job", str(job_path.resolve())]

    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
            check=False,
            creationflags=creationflags,
        )

    summary_path = out_dir / "summary.json"

    if proc.returncode != 0 or not summary_path.is_file():
        return {
            "status": "FAILED", "returncode": proc.returncode,
            "job_path": str(job_path.resolve()), "stdout": str(stdout_path.resolve()),
            "stderr": str(stderr_path.resolve()), "summary_path": str(summary_path.resolve())
        }

    summary = _read_json(summary_path)

    if summary.get("status") != "COMPLETE":
        return {
            "status": "INVALID", "returncode": proc.returncode,
            "summary_path": str(summary_path.resolve()), "record_status": summary.get("status")
        }

    for path_text, digest in summary.get("artifact_sha256", {}).items():
        p = Path(path_text)

        if not p.is_file() or _sha(p) != digest:
            return {"status": "INVALID", "summary_path": str(summary_path.resolve()), "bad_artifact": path_text}

    return {
        "status": "COMPLETE", "returncode": proc.returncode,
        "job_path": str(job_path.resolve()), "job_sha256": _sha(job_path),
        "summary_path": str(summary_path.resolve()), "summary_sha256": _sha(summary_path),
        "artifact_sha256": summary.get("artifact_sha256", {}),
        "quality_log": summary.get("quality_log"), "stage_log": summary.get("stage_log"),
        "action_log": summary.get("action_log")
    }


def revalidate_predictor_labels() -> dict:
    lock = _locked()
    views = _ensure_views()
    sources = _training_sources()
    state = _state()
    worker_module = "src.research_pipeline.workers.shared_state_oracle"
    done, failures = [], []

    for index, src in enumerate(sources, 1):
        dataset_id = src["dataset_id"]

        if dataset_id not in views:
            raise KeyError(f"Training label source references unplanned dataset: {dataset_id}")

        old_job = dict(src["job"])
        view = views[dataset_id]
        old_job["input_dir"] = view["input_dir"]
        old_job["input_patterns"] = {
            **old_job.get("input_patterns", {}),
            "color": view["inputs"]["color"], "albedo": view["inputs"]["albedo"],
            "normal": view["inputs"]["normal"], "reference": view["reference_pattern"]
        }
        old_job["motion_vector_pattern"] = view["motion_vector_pattern"]
        old_job["motion_vector_channels"] = [0, 1]
        old_job["input_source_manifest_sha256"] = view["input_manifest_sha256"]
        old_job["reference_revalidation_design_fingerprint"] = lock["design_fingerprint"]
        safe_source = Path(src["source_csv"]).stem + "_" + hashlib.sha256(src["source_csv"].encode()).hexdigest()[:8]
        out_dir = OUT / "oracle_labels" / safe_source
        job_path = OUT / "jobs" / f"oracle_{safe_source}.json"
        unit_fp = _canonical_hash({
            "source_job_sha256": src["job_sha256"],
            "source_label_csv_sha256": src["source_csv_sha256"],
            "new_reference_manifest": view["view_manifest_sha256"],
            "worker_sha256": lock["plan"]["code_sha256"][str((ROOT / "src/research_pipeline/workers/shared_state_oracle.py").resolve())],
            "design_fingerprint": lock["design_fingerprint"]
        })
        key = f"oracle_labels:{safe_source}"
        previous = state["units"].get(key, {})

        if previous.get("fingerprint") == unit_fp and previous.get("status") == "COMPLETE":
            rec = previous["result"]
            p = Path(rec["summary_path"])

            if p.is_file() and _sha(p) == rec["summary_sha256"]:
                done.append({"unit": key, "resumed": True, **rec})
                continue

        result = _run_child_worker(worker_module, old_job, job_path, out_dir)
        result["fingerprint"] = unit_fp
        state["units"][key] = {
            "status": result["status"], "fingerprint": unit_fp,
            "source": {k: v for k, v in src.items() if k != "job"}, "result": result
        }
        state["progress"] = {"phase": "oracle_labels", "completed": index, "total": len(sources), "last_unit": key, "updated_utc": _utc()}
        _save_state(state)

        if result["status"] != "COMPLETE":
            failures.append({"unit": key, **result})
            break

        done.append({"unit": key, "resumed": False, **result})

        print(json.dumps(state["progress"], ensure_ascii=False), flush=True)

    stage = {
        "status": "COMPLETE" if not failures and len(done) == len(sources) else "INCOMPLETE",
        "expected_label_jobs": len(sources), "completed_label_jobs": len(done),
        "historical_label_rows": sum(s["historical_row_count"] for s in sources),
        "done": done, "failures": failures, "finished_utc": _utc()
    }
    state["stages"]["oracle_labels"] = stage
    _save_state(state)
    return stage


def fit_loso_models() -> dict:
    lock = _locked()
    state = _state()

    if state.get("stages", {}).get("oracle_labels", {}).get("status") != "COMPLETE":
        raise RuntimeError(
            "Recomputed reference-dependent oracle labels must complete before fitting LOSO models",
        )

    sources = _training_sources()
    rows = []
    label_sources = []

    for src in sources:
        safe_source = Path(src["source_csv"]).stem + "_" + hashlib.sha256(src["source_csv"].encode()).hexdigest()[:8]
        unit = state["units"][f"oracle_labels:{safe_source}"]["result"]
        regions_path = Path(unit["summary_path"]).parent / "oracle_state_regions.csv"

        if not regions_path.is_file():
            raise FileNotFoundError(regions_path)

        label_sources.append({
            "path": str(regions_path.resolve()), "sha256": _sha(regions_path),
            "source_label_csv": src["source_csv"], "historical_rows": src["historical_row_count"]
        })

        for r in _read_csv(regions_path):
            if r.get("quality_target") != "independent_pathtracer_monte_carlo_mean":
                continue

            rows.append({
                "dataset_id": r["dataset_id"], "scene_id": r["scene_id"],
                "sequence_id": r["sequence_id"], "state_schedule": r["state_schedule"],
                "state_sha256": r["state_sha256"], "frame": int(r["frame"]),
                "region_id": int(r["region_id"]), "age": float(r["cache_age"]),
                "motion": float(r["motion_magnitude_mean"]),
                "input_change": float(r["input_change_mean"]), "gain_mse": float(r["gain_mse"]),
                "new_label_source_csv": str(regions_path.resolve()), "new_label_source_sha256": _sha(regions_path)
            })

    old_rows = _read_csv(OLD_LABELS)

    if len(rows) != len(old_rows):
        raise ValueError(f"LOSO row count changed: rebuilt {len(rows)} vs original {len(old_rows)}")

    required_scenes = sorted({str(r["scene_id"]) for r in rows})
    expected_scenes = ["Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"]

    if required_scenes != expected_scenes:
        raise ValueError(f"LOSO scene set mismatch: {required_scenes}")

    model_dir = OUT / "checkpoints/feature_predictor_loso"
    model_dir.mkdir(parents=True, exist_ok=True)
    models, folds = {}, []

    for test_scene in required_scenes:
        train_scenes = [s for s in required_scenes if s != test_scene]
        assert_scene_disjoint(train_scenes, [test_scene])
        train = [r for r in rows if r["scene_id"] in train_scenes]
        X = np.asarray([[r["age"], r["motion"], r["input_change"]] for r in train], dtype=float)
        y = np.asarray([r["gain_mse"] for r in train], dtype=float)
        predictor = RidgeFeaturePredictor.fit(X, y, alpha=1.0, feature_names=("age", "motion", "input_change"))
        label_hashes = sorted({r["new_label_source_sha256"] for r in train})
        fp = _canonical_hash({
            "design_fingerprint": lock["design_fingerprint"],
            "test_scene": test_scene, "training_scenes": train_scenes,
            "training_rows": len(train), "features": ["age", "motion", "input_change"],
            "ridge_alpha": 1.0, "label_source_hashes": label_hashes
        })
        payload = {
            "schema": "reference_revalidated_feature_predictor_loso_v1",
            "design_fingerprint": lock["design_fingerprint"], "fold_fingerprint": fp,
            "test_scene": test_scene, "training_scenes": train_scenes,
            "training_rows": len(train), "feature_names": ["age", "motion", "input_change"],
            "ridge_alpha": 1.0, "model": predictor.to_dict(), "training_label_hashes": label_hashes,
            "reference_experiment": "denoising_reference_revalidation_20261113",
            "heldout_scene_labels_excluded": True
        }
        p = model_dir / f"test_{test_scene}.json"
        _write_json(p, payload)
        models[test_scene] = predictor.to_dict()
        folds.append({
            "test_scene": test_scene, "training_scenes": train_scenes,
            "training_rows": len(train), "fold_fingerprint": fp,
            "model_path": str(p.resolve()), "model_sha256": _sha(p)
        })

    labels_path = model_dir / "training_labels_512spp.csv"
    _write_csv(labels_path, rows)
    manifest = {
        "schema": "reference_revalidated_loso_manifest_v1",
        "design_fingerprint": lock["design_fingerprint"], "scene_count": 6,
        "source_label_job_count": len(label_sources), "training_row_count": len(rows),
        "original_row_count": len(old_rows), "folds": folds, "label_sources": label_sources,
        "training_labels_csv": str(labels_path.resolve()), "training_labels_sha256": _sha(labels_path),
        "configuration_preserved": {"features": ["age", "motion", "input_change"], "ridge_alpha": 1.0, "scene_split": "six leave-one-scene-out folds"}
    }
    _write_json(model_dir / "manifest.json", manifest)
    state["stages"]["feature_predictor_loso"] = {
        "status": "COMPLETE", "fold_count": len(folds),
        "training_rows": len(rows), "manifest_path": str((model_dir / "manifest.json").resolve()),
        "manifest_sha256": _sha(model_dir / "manifest.json"), "finished_utc": _utc()
    }
    _save_state(state)
    return state["stages"]["feature_predictor_loso"]


def run_quality_replays() -> dict:
    from ..experiments.six_scene.confirmatory import _base_runtime, _worker_job

    lock = _locked()
    views = _ensure_views()
    config = _load_extension_config()
    runtime = _base_runtime()
    model_manifest_path = OUT / "checkpoints/feature_predictor_loso/manifest.json"

    if not model_manifest_path.is_file():
        raise RuntimeError("New six-fold FeaturePredictor models are missing")

    model_manifest = _read_json(model_manifest_path)

    if model_manifest.get("design_fingerprint") != lock["design_fingerprint"]:
        raise RuntimeError("FeaturePredictor models were fit under a different reference-revalidation lock")

    models = {str(f["test_scene"]): _read_json(Path(f["model_path"]))["model"]
              for f in model_manifest["folds"]}
    state = _state()
    dataset_descriptors = {d["dataset_id"]: d for d in _dataset_descriptors()}
    dataset_ids = list(views)
    quality_modes = list(map(str, config["oidn"]["quality_modes"]))
    methods = [
        ("FullRUN", 1), ("AgeMotion", 1), ("AgeMotion", 4),
        ("AgeMotion", 8), ("FeaturePredictor", 4)
    ]
    done, failures = [], []
    total = len(dataset_ids) * len(quality_modes) * len(methods)
    index = 0

    for dataset_id in dataset_ids:
        descriptor = dataset_descriptors[dataset_id]
        view = views[dataset_id]
        entry = {**view, "split": "test"}

        for quality in quality_modes:
            for policy, budget in methods:
                index += 1
                predictor = models[view["scene_id"]] if policy == "FeaturePredictor" else None
                unit = f"{dataset_id}__{quality}__{policy}_k{budget}__rep1"
                out_dir = OUT / "quality_replays" / unit
                job_path = OUT / "jobs" / f"stream_{unit}.json"
                old_job = _worker_job(
                    config,
                    entry,
                    runtime,
                    policy,
                    budget,
                    quality,
                    1,
                    out_dir,
                    [],
                    predictor_model=predictor,
                    compute_hdr_flip=True,
                    analysis_only_quality=True,
                )
                old_job["reference_revalidation_design_fingerprint"] = lock["design_fingerprint"]
                old_job["input_source_manifest_sha256"] = view["view_manifest_sha256"]
                old_job["reference_source_manifest_sha256"] = view["view_manifest_sha256"]
                fp = _canonical_hash({
                    "job": {k: v for k, v in old_job.items() if k != "out_dir"},
                    "reference_lock": lock["design_fingerprint"],
                    "loso_model_sha256": next(
                        (f["model_sha256"] for f in model_manifest["folds"] if f["test_scene"] == view["scene_id"]),
                        None,
                    ),
                    "worker_sha256": _sha(ROOT / "src/research_pipeline/workers/streaming.py"),
                    "runner_hashes": runtime["runtime_hashes"]
                })
                key = f"stream:{unit}"
                previous = state["units"].get(key, {})

                if previous.get("fingerprint") == fp and previous.get("status") == "COMPLETE":
                    rec = previous["result"]
                    p = Path(rec["summary_path"])

                    if p.is_file() and _sha(p) == rec["summary_sha256"]:
                        done.append({"unit": unit, "resumed": True, **rec})
                        continue

                result = _run_child_worker("src.research_pipeline.workers.streaming", old_job, job_path, out_dir)
                result["fingerprint"] = fp
                state["units"][key] = {
                    "status": result["status"], "fingerprint": fp,
                    "dataset_id": dataset_id, "quality_mode": quality,
                    "policy": policy, "budget_regions": budget,
                    "result": result
                }
                state["progress"] = {"phase": "quality_replays", "completed": index, "total": total, "last_unit": unit, "updated_utc": _utc()}
                _save_state(state)

                if result["status"] != "COMPLETE":
                    failures.append({"unit": unit, **result})

                    print(json.dumps(state["progress"], ensure_ascii=False), flush=True)
                    break

                done.append({"unit": unit, "resumed": False, **result})

                if index == 1 or index % 5 == 0 or index == total:
                    print(json.dumps(state["progress"], ensure_ascii=False), flush=True)

            if failures:
                break

        if failures:
            break

    stage = {
        "status": "COMPLETE" if not failures and len(done) == total else "INCOMPLETE",
        "expected_quality_units": total, "completed_quality_units": len(done),
        "quality_modes": quality_modes, "methods": [f"{p} K={k}" for p, k in methods],
        "timing_used": False, "failures": failures, "finished_utc": _utc()
    }
    state["stages"]["quality_replays"] = stage
    _save_state(state)
    return stage


def aggregate() -> dict:
    lock = _locked()
    state = _state()

    if state.get("stages", {}).get("quality_replays", {}).get("status") != "COMPLETE":
        raise RuntimeError("All quality replay units must validate before aggregation")

    frame_rows, action_rows, timing_rows = [], [], []

    for key, unit in state["units"].items():
        if not key.startswith("stream:") or unit.get("status") != "COMPLETE":
            continue

        result = unit["result"]
        summary = _read_json(Path(result["summary_path"]))
        quality_path = Path(summary["quality_log"])
        action_path = Path(summary["action_log"])

        if not quality_path.is_file() or not action_path.is_file():
            raise FileNotFoundError(f"Missing quality/action logs for {key}")

        for row in _read_csv(quality_path):
            frame_rows.append({
                **row, "reference_design_fingerprint": lock["design_fingerprint"],
                "reference_spp": 512, "quality_replay_only": True, "timing_validity": "EXCLUDED_FROM_TIMING"
            })

        for row in _read_csv(action_path):
            action_rows.append({**row, "reference_design_fingerprint": lock["design_fingerprint"]})

        timing_path = Path(summary["stage_log"])

        if timing_path.is_file():
            for row in _read_csv(timing_path):
                timing_rows.append({
                    **row, "reference_design_fingerprint": lock["design_fingerprint"],
                    "timing_validity": "DIAGNOSTIC_ONLY_QUALITY_REPLAY_NOT_COUNTED"
                })

    tables = OUT / "tables"
    _write_csv(tables / "quality_frames_512spp.csv", frame_rows)
    _write_csv(tables / "actions_512spp.csv", action_rows)
    _write_csv(tables / "quality_replay_timing_diagnostic_excluded.csv", timing_rows)
    trajectory_rows = []
    groups = {}

    for row in frame_rows:
        k = (
            row["dataset_id"], row["scene_id"], row["sequence_id"], row["quality_mode"],
            row["policy"], row["budget_regions"], row["halo_each_side_pixels"]
        )
        groups.setdefault(k, []).append(row)

    for k, rows in sorted(groups.items()):
        rmse = [float(r["rmse"]) for r in rows if r.get("rmse") not in (None, "")]
        flip = [float(r["hdr_flip_mean"]) for r in rows if r.get("hdr_flip_mean") not in (None, "")]
        trajectory_rows.append({
            "dataset_id": k[0], "scene_id": k[1], "sequence_id": k[2],
            "quality_mode": k[3], "policy": k[4], "budget_regions": k[5],
            "halo_each_side_pixels": k[6], "frame_count": len(rows),
            "mean_frame_rmse": float(np.mean(rmse)) if rmse else None,
            "mean_frame_hdr_flip": float(np.mean(flip)) if flip else None,
            "reference_spp": 512, "reference_design_fingerprint": lock["design_fingerprint"]
        })

    _write_csv(tables / "quality_trajectory_summary_512spp.csv", trajectory_rows)
    stage = {
        "status": "COMPLETE", "quality_frame_rows": len(frame_rows),
        "action_rows": len(action_rows), "trajectory_config_rows": len(trajectory_rows),
        "tables": {p.name: {"path": str(p.resolve()), "sha256": _sha(p)} for p in tables.glob("*.csv")},
        "finished_utc": _utc()
    }
    state["stages"]["aggregate"] = stage
    _save_state(state)
    return stage


def status() -> dict:
    lock = _read_json(LOCK_PATH) if LOCK_PATH.is_file() else None
    state = _state()
    return {
        "status": "LOCKED" if lock else "NOT_PLANNED", "design_fingerprint": lock.get("design_fingerprint") if lock else None,
        "stages": state.get("stages", {}), "completed_units": sum(v.get("status") == "COMPLETE" for v in state.get("units", {}).values()),
        "total_units": len(state.get("units", {}))
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reference-dependent experiment revalidation under an isolated child experiment",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    for name in ("plan", "labels", "fit-models", "quality-replay", "aggregate", "status"):
        sub.add_parser(name)

    args = parser.parse_args(argv)
    actions = {
        "plan": plan, "labels": revalidate_predictor_labels, "fit-models": fit_loso_models,
        "quality-replay": run_quality_replays, "aggregate": aggregate, "status": status
    }
    result = actions[args.action]()

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if result.get("status") in {"LOCKED", "COMPLETE", "IN_PROGRESS", "NOT_PLANNED"}:
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
