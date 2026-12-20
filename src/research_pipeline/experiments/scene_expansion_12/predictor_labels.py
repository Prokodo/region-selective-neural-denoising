import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

import io


from ...core.io import sha256_file as _shared_sha, canonical_digest as _shared_digest

ROOT = Path(__file__).resolve().parents[4]
OLD_SCENES = {"Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"}
NEW_SCENES = {
    "IrregularAtrium", "ReflectiveTransitHall", "FiligreeWorkshop",
    "LayeredMesaVista", "ChiaroscuroStudio", "MovingOcclusionGallery"
}
LABEL_FIELDS = (
    "dataset_id", "scene_id", "sequence_id", "state_schedule", "state_sha256",
    "frame", "region_id", "age", "motion", "input_change", "gain_mse",
    "new_label_source_csv", "new_label_source_sha256"
)
SOURCE_LABELS_SHA256 = "a97d75f7442ecc38c4e881da3f12af70027ff4e1fd2bc1b5079cd3784ec8532c"
SOURCE_LABEL_MANIFEST_SHA256 = "db5f06fcae5e843ce184c493969677afd12e404b19c018f911ed41b6d54d4e34"


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _digest(value: Any) -> str:
    return _shared_digest(value)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(
                f"Immutable label artifact differs; preserve it and use a new label experiment: {path}",
            )

        return

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _write_state(path: Path, value: dict) -> None:
    """Atomically replace mutable progress metadata; scientific artifacts stay immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=LABEL_FIELDS, extrasaction="ignore", lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    encoded = buffer.getvalue().encode("utf-8")

    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"Immutable training labels differ; preserve them and use a new experiment: {path}")

        return

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _load_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")

    return value


def _config(config_path: Path) -> tuple[dict, dict, Path, Path]:
    from .runner import ROOT as PROJECT_ROOT, _rooted, load_configuration

    config, _ = load_configuration(config_path)
    protocol_path = _rooted(config["predictor_label_protocol"])
    protocol = _load_yaml(protocol_path)

    if protocol.get("schema") != "scene_expansion_12_predictor_label_protocol_v1":
        raise ValueError(f"Unsupported predictor label protocol: {protocol_path}")

    output_root = _rooted(protocol["outputs"]["jobs"])
    label_root = (_rooted(config["output_root"]) / "runner" / "predictor_labels").resolve()
    namespace = str(protocol.get("artifact_namespace", ""))
    expected_jobs = label_root / (f"jobs_{namespace}" if namespace else "jobs")
    expected_units = label_root / (f"units_{namespace}" if namespace else "units")

    if output_root.resolve() != expected_jobs or _rooted(protocol["outputs"]["units"]).resolve() != expected_units:
        raise ValueError("Predictor label jobs and units must remain in their declared isolated namespace")

    return config, protocol, protocol_path, PROJECT_ROOT


def prepare_jobs(config_path: Path) -> dict:
    """Write immutable label-worker jobs from audited captures."""
    from .runner import (
        _all_manifest_rows, _load_documents, _regions, _rooted, _runtime,
        _experiment_root, resolve_trajectory,
    )

    config, protocol, protocol_path, _ = _config(config_path)
    documents = _load_documents(config)
    all_trajectories = _all_manifest_rows(documents["combined_trajectory_manifest"])
    declared_ids = protocol.get("trajectory_ids")

    if declared_ids is None:
        trajectories = [row for row in all_trajectories if row.get("scene_id") in NEW_SCENES]
        expected_ids = {str(row["dataset_id"]) for row in trajectories}

        if len(trajectories) != 12:
            raise ValueError("The default label plan requires the twelve declared new-scene trajectories")
    else:
        expected_ids = set(map(str, declared_ids))

        if len(expected_ids) != len(declared_ids):
            raise ValueError("Predictor label protocol contains duplicate trajectory IDs")

        by_id = {str(row["dataset_id"]): row for row in all_trajectories}
        missing = expected_ids - set(by_id)

        if missing:
            raise ValueError(f"Predictor label protocol references unknown trajectories: {sorted(missing)}")

        trajectories = [by_id[item] for item in sorted(expected_ids)]
        required_new = {str(row["dataset_id"]) for row in all_trajectories
                        if row.get("scene_id") in NEW_SCENES}

        if not required_new.issubset(expected_ids):
            raise ValueError("A corrected label protocol must retain all twelve new-scene trajectories")

    if {str(row["dataset_id"]) for row in trajectories} != expected_ids:
        raise ValueError("The selected label trajectories do not match the immutable protocol IDs")

    runtime = _runtime(config)
    job_root = _rooted(protocol["outputs"]["jobs"])
    units_root = _rooted(protocol["outputs"]["units"])
    expected_unit_root = _rooted(protocol["outputs"]["units"])

    if units_root.resolve() != expected_unit_root.resolve():
        raise ValueError("Predictor label unit outputs must remain in the isolated experiment directory")

    schedules = list(protocol["state_schedules"])
    job_rows = []

    for row in sorted(trajectories, key=lambda item: str(item["dataset_id"])):
        entry = resolve_trajectory(config, row, require_files=True)

        if not entry.get("independent_reference_available"):
            raise ValueError(f"Independent reference is unavailable for label unit {row['dataset_id']}")

        if list(map(int, entry["frames"])) != list(map(int, protocol["frames"])):
            raise ValueError(f"Label-unit frames do not match the locked protocol: {row['dataset_id']}")

        width, height = map(int, entry["resolution"])

        if [width, height] != list(map(int, protocol["resolution"])):
            raise ValueError(f"New-scene label resolution does not match 960x540: {row['dataset_id']}")

        regions = _regions(width, height, int(protocol["candidate_halo_px"]), int(protocol["core_px"][0]))

        if len(regions) != 24:
            raise ValueError(f"The declared label grid must contain 24 output cores: {row['dataset_id']}")

        output_dir = units_root / str(row["dataset_id"]) / "attempt_001" / "worker_output"
        # The shared-state oracle worker consumes its reference through the
        # same per-frame pattern map as color/AOV inputs. The streaming runner
        # stores this pattern as a separate field, so adapt it explicitly when
        # constructing the immutable label job.
        input_patterns = dict(entry["inputs"])
        input_patterns["reference"] = str(entry["reference_pattern"])
        job = {
            "schema": "scene_expansion_12_predictor_label_job_v1",
            "label_protocol_id": str(protocol["protocol_id"]),
            "dataset_id": str(row["dataset_id"]), "scene_id": str(row["scene_id"]),
            "sequence_id": str(row["dataset_id"]), "independent_reference_available": True,
            "reference_kind": entry.get("reference_kind"),
            "input_manifest": entry["input_manifest"],
            "input_manifest_sha256": entry["input_manifest_sha256"],
            "dataset_audit": entry.get("data_audit"),
            "resolution": [width, height], "frames": list(map(int, protocol["frames"])),
            "transition_frame": int(protocol["transition_frame_file_id"]),
            "regions": regions, "budgets": list(map(int, protocol["budgets"])),
            "state_schedules": schedules, "random_replicates": int(protocol["random_replicates"]),
            "random_seed": int(protocol["random_seed"]),
            "input_dir": entry["input_dir"], "input_patterns": input_patterns,
            "reference_pattern": entry["reference_pattern"],
            "motion_vector_pattern": entry["motion_vector_pattern"],
            "motion_vector_channels": list(map(int, entry["motion_vector_channels"])),
            "oidn_implementation": runtime["oidn_implementation"],
            "binary_dir": runtime["binary_dir"],
            "oracle_config_path": str(protocol_path.resolve()),
            "oracle_config_sha256": _sha(protocol_path),
            "out_dir": str(output_dir.resolve()),
            "source_state_fingerprints": {
                str(frame): entry["frame_manifest"][str(frame)].get("state_fingerprint")
                for frame in protocol["frames"]
            },
            "source_reference_spp": {
                str(frame): entry["frame_manifest"][str(frame)].get("reference", {}).get("samples_per_pixel")
                for frame in protocol["frames"]
            },
        }
        job_path = job_root / f"{row['dataset_id']}.json"
        _write_json(job_path, job)
        job_rows.append({
            "trajectory_id": str(row["dataset_id"]), "scene_id": str(row["scene_id"]),
            "job_path": str(job_path.resolve()), "job_sha256": _sha(job_path),
            "label_output": str((output_dir / "oracle_state_regions.csv").resolve()),
            "expected_rows": ((len(protocol["frames"]) - 1) * len(schedules) * len(regions))
        })

    document = {
        "schema": "scene_expansion_12_predictor_label_plan_v1", "status": "PREPARED_UNTESTED",
        "protocol_id": protocol["protocol_id"], "protocol_sha256": _sha(protocol_path),
        "original_training_labels_csv": config["feature_predictor"]["existing_training_labels_csv"],
        "original_training_labels_sha256": config["feature_predictor"].get(
            "existing_training_labels_source_sha256",
            config["feature_predictor"]["existing_training_labels_sha256"],
        ),
        "original_training_manifest": config["feature_predictor"]["existing_training_manifest"],
        "original_training_manifest_sha256": config["feature_predictor"].get(
            "existing_training_manifest_source_sha256",
            config["feature_predictor"]["existing_training_manifest_sha256"],
        ),
        "trajectory_count": len(job_rows), "jobs": job_rows,
        "trajectory_ids": sorted(expected_ids),
        "replacement_scene_ids": sorted(map(str, protocol.get("replacement_scene_ids", [])))
    }
    plan_name = f"label_plan_{protocol['artifact_namespace']}.json" if protocol.get("artifact_namespace") else "label_plan.json"
    plan_path = _experiment_root(config) / "runner" / "predictor_labels" / plan_name
    document["plan_sha256"] = _digest(document)
    _write_json(plan_path, document)
    return {
        "status": "LABEL_JOBS_PREPARED_UNTESTED", "plan_path": str(plan_path.resolve()),
        "plan_sha256": document["plan_sha256"], "trajectory_count": len(job_rows),
        "planned_new_label_rows": sum(row["expected_rows"] for row in job_rows)
    }


def run_unit(config_path: Path, trajectory_id: str, retry_failed: bool = False) -> dict:
    """Run one registered shared-state oracle worker for a label job."""
    from .runner import ROOT as PROJECT_ROOT, _experiment_root, _rooted

    config, protocol, _, _ = _config(config_path)
    root = _experiment_root(config) / "runner" / "predictor_labels"
    plan_name = f"label_plan_{protocol['artifact_namespace']}.json" if protocol.get("artifact_namespace") else "label_plan.json"
    plan_path = root / plan_name
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    if plan.get("status") != "PREPARED_UNTESTED" or plan.get("plan_sha256") != _digest({key: value for key, value in plan.items() if key != "plan_sha256"}):
        raise ValueError("Predictor label plan is absent or fingerprint-invalid")

    row = next((item for item in plan["jobs"] if item["trajectory_id"] == trajectory_id), None)

    if row is None:
        raise ValueError(f"Unknown new-scene label trajectory: {trajectory_id}")

    job_path = Path(row["job_path"])

    if not job_path.is_file() or _sha(job_path) != row["job_sha256"]:
        raise ValueError("Prepared label job is missing or changed")

    unit_root = _rooted(protocol["outputs"]["units"]) / trajectory_id
    state_path = unit_root / "unit_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else None

    if state and state.get("status") == "VALIDATED":
        csv_path = Path(state["regions_csv"])
        summary_path = Path(state["summary_path"])

        if (not csv_path.is_file() or not summary_path.is_file()
            or _sha(csv_path) != state.get("regions_csv_sha256")
            or _sha(summary_path) != state.get("summary_sha256")):
            raise ValueError("Validated predictor label unit is missing or hash-invalid")

        return {"status": "REUSED_VALIDATED", "trajectory_id": trajectory_id}

    if state and state.get("status") == "RUNNING":
        raise RuntimeError("Predictor label unit is RUNNING; inspect the worker process before recovery")

    if state and state.get("status") == "FAILED" and not retry_failed:
        raise RuntimeError("Failed label attempt is preserved; pass --retry-failed to create a new attempt")

    attempts = list(state.get("attempts", [])) if state else []
    number = len(attempts) + 1
    attempt_root = unit_root / f"attempt_{number:03d}"
    output_dir = attempt_root / "worker_output"
    attempt_root.mkdir(parents=True, exist_ok=False)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    job["out_dir"] = str(output_dir.resolve())
    attempt_job = attempt_root / "worker_job.json"
    _write_json(attempt_job, job)
    record = {
        "attempt": number, "status": "RUNNING", "job_sha256": _sha(attempt_job),
        "started_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    }
    attempts.append(record)
    _write_state(state_path, {
        "schema": "scene_expansion_12_predictor_label_unit_v1", "status": "RUNNING",
        "unit_key": f"predictor_labels__{trajectory_id}",
        "experiment_id": str(config["experiments"]["predictor_labels"]),
        "trajectory_id": trajectory_id, "scene_id": row["scene_id"], "attempts": attempts
    })
    timeout = int(protocol["outputs"]["timeout_seconds_per_trajectory"])
    command = [sys.executable, "-m", "src.research_pipeline.workers.shared_state_oracle", "--job", str(attempt_job)]

    try:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        stdout_path, stderr_path = attempt_root / "stdout.txt", attempt_root / "stderr.txt"

        stdout_path.write_text(process.stdout or "", encoding="utf-8")

        stderr_path.write_text(process.stderr or "", encoding="utf-8")

        if process.returncode != 0:
            raise RuntimeError(f"Shared-state label worker exited with code {process.returncode}")

        summary_path = output_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        regions_path = Path(summary["regions_csv"])
        expected_hash = summary.get("artifact_sha256", {}).get(str(regions_path.resolve()))

        if (summary.get("status") != "COMPLETE" or summary.get("dataset_id") != trajectory_id
            or summary.get("scene_id") != row["scene_id"] or not regions_path.is_file()
            or not expected_hash or _sha(regions_path) != expected_hash):
            raise ValueError("Shared-state label worker summary or region artifact failed validation")

        record.update({
            "status": "VALIDATED", "return_code": process.returncode,
            "stdout": str(stdout_path.resolve()), "stderr": str(stderr_path.resolve()),
            "regions_csv": str(regions_path.resolve()), "regions_csv_sha256": _sha(regions_path),
            "summary_path": str(summary_path.resolve()), "summary_sha256": _sha(summary_path)
        })
        attempts[-1] = record
        _write_state(state_path, {
            "schema": "scene_expansion_12_predictor_label_unit_v1", "status": "VALIDATED",
            "unit_key": f"predictor_labels__{trajectory_id}",
            "experiment_id": str(config["experiments"]["predictor_labels"]),
            "trajectory_id": trajectory_id, "scene_id": row["scene_id"], "attempts": attempts,
            "regions_csv": str(regions_path.resolve()), "regions_csv_sha256": _sha(regions_path),
            "summary_path": str(summary_path.resolve()), "summary_sha256": _sha(summary_path)
        })
        return {
            "status": "VALIDATED_STAGE_TWO", "trajectory_id": trajectory_id,
            "regions_csv": str(regions_path.resolve()), "regions_csv_sha256": _sha(regions_path)
        }
    except Exception as exc:
        record.update({"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc)})
        attempts[-1] = record
        _write_state(state_path, {
            "schema": "scene_expansion_12_predictor_label_unit_v1", "status": "FAILED",
            "unit_key": f"predictor_labels__{trajectory_id}",
            "experiment_id": str(config["experiments"]["predictor_labels"]),
            "trajectory_id": trajectory_id, "scene_id": row["scene_id"], "attempts": attempts
        })
        raise


def assemble_labels(config_path: Path) -> dict:
    """Merge pinned labels with complete new-scene and declared replacement units."""
    from .runner import _all_manifest_rows, _load_documents, _rooted

    config, protocol, _, _ = _config(config_path)
    fp = config["feature_predictor"]
    old_csv, old_manifest = _rooted(fp["existing_training_labels_csv"]), _rooted(fp["existing_training_manifest"])

    if not old_csv.is_file() or _sha(old_csv) != fp["existing_training_labels_sha256"]:
        raise ValueError("Pinned original six-scene 512-SPP training labels are missing or changed")

    if not old_manifest.is_file() or _sha(old_manifest) != fp["existing_training_manifest_sha256"]:
        raise ValueError("Pinned original LOSO label manifest is missing or changed")

    original_manifest = json.loads(old_manifest.read_text(encoding="utf-8"))

    if (original_manifest.get("schema") != "reference_revalidated_loso_manifest_v1"
        or original_manifest.get("scene_count") != 6
        or original_manifest.get("training_labels_sha256") != fp.get(
            "existing_training_labels_source_sha256",
            fp["existing_training_labels_sha256"],
        )
        or original_manifest.get("source_manifest_sha256") != fp.get(
            "existing_training_manifest_source_sha256",
            original_manifest.get("source_manifest_sha256"),
        )
        or original_manifest.get("training_row_count") != 5400):
        raise ValueError("Original six-scene labels manifest does not match the locked 512-SPP source")

    replacement_scenes = set(map(str, protocol.get("replacement_scene_ids", [])))

    if not replacement_scenes.issubset(OLD_SCENES):
        raise ValueError("Only declared original scenes may replace pinned historical labels")

    if replacement_scenes and replacement_scenes != {"DynamicOcclusion", "GlossyMaterials", "HFGeometry"}:
        raise ValueError("The geomv2 replacement set must cover all and only corrected original scenes")

    rows: list[dict] = []
    replaced_old_rows = 0
    replaced_scene_counts: dict[str, int] = {}

    with old_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if str(row.get("scene_id")) not in OLD_SCENES:
                raise ValueError("Pinned original predictor labels include a scene outside the original six")

            if str(row.get("scene_id")) in replacement_scenes:
                replaced_old_rows += 1
                scene_key = str(row["scene_id"])
                replaced_scene_counts[scene_key] = replaced_scene_counts.get(scene_key, 0) + 1
                continue

            rows.append({field: row.get(field, "") for field in LABEL_FIELDS})

    expected_original_scenes = OLD_SCENES - replacement_scenes

    if {row["scene_id"] for row in rows} != expected_original_scenes:
        raise ValueError("Original label row count or scene set differs from the verified six-scene source")

    unit_root = _rooted(protocol["outputs"]["units"])
    new_rows = []
    source_records = []
    expected_schedules = {str(row["id"]) for row in protocol["state_schedules"]}
    expected_frames = set(map(int, protocol["label"]["label_frames"]))
    expected_trajectory_ids = set(map(str, protocol.get("trajectory_ids", [])))

    if not expected_trajectory_ids:
        expected_trajectory_ids = {
            str(row['dataset_id'])
            for row in _all_manifest_rows(_load_documents(config)['combined_trajectory_manifest'])
            if row.get('scene_id') in NEW_SCENES
        }

    for unit_state_path in sorted(unit_root.glob("*/unit_state.json")):
        state = json.loads(unit_state_path.read_text(encoding="utf-8"))

        if state.get("status") != "VALIDATED":
            raise ValueError(f"A new-scene label unit is not validated: {unit_state_path}")

        csv_path, summary_path = Path(state["regions_csv"]), Path(state["summary_path"])

        if (_sha(csv_path) != state.get("regions_csv_sha256")
            or _sha(summary_path) != state.get("summary_sha256")):
            raise ValueError(f"A validated label artifact changed: {unit_state_path}")

        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            source_rows = list(csv.DictReader(stream))

        source_records.append({
            "trajectory_id": state["trajectory_id"], "scene_id": state["scene_id"],
            "regions_csv": str(csv_path.resolve()), "regions_csv_sha256": _sha(csv_path),
            "summary_path": str(summary_path.resolve()), "summary_sha256": _sha(summary_path),
            "row_count": len(source_rows)
        })
        unit_keys = set()

        for row in source_rows:
            if row.get("quality_target") != "independent_pathtracer_monte_carlo_mean":
                continue

            if row.get("dataset_id") != state["trajectory_id"] or row.get("scene_id") != state["scene_id"]:
                raise ValueError("A label row does not match its validated trajectory checkpoint")

            frame, region, schedule = int(row["frame"]), int(row["region_id"]), str(row["state_schedule"])

            if frame not in expected_frames or region not in range(24) or schedule not in expected_schedules:
                raise ValueError("A label row falls outside the locked frame/core/schedule protocol")

            key = (schedule, str(row["state_sha256"]), frame, region)

            if key in unit_keys:
                raise ValueError(f"Duplicate predictor label within trajectory {state['trajectory_id']}: {key}")

            unit_keys.add(key)
            new_rows.append({
                "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
                "sequence_id": row["sequence_id"], "state_schedule": schedule,
                "state_sha256": row["state_sha256"], "frame": frame, "region_id": region,
                "age": float(row["cache_age"]), "motion": float(row["motion_magnitude_mean"]),
                "input_change": float(row["input_change_mean"]), "gain_mse": float(row["gain_mse"]),
                "new_label_source_csv": str(csv_path.resolve()), "new_label_source_sha256": _sha(csv_path)
            })

        expected_rows = len(expected_frames) * len(expected_schedules) * 24

        if len(unit_keys) != expected_rows:
            raise ValueError(
                f"Label trajectory does not have the complete predeclared table: {state['trajectory_id']} " f"({len(unit_keys)} vs {expected_rows})",
            )

    observed_sources = {str(row["trajectory_id"]) for row in source_records}
    observed_scenes = {str(row["scene_id"]) for row in source_records}
    expected_scenes = NEW_SCENES | replacement_scenes

    if observed_sources != expected_trajectory_ids or observed_scenes != expected_scenes:
        raise ValueError("All declared label trajectories and required scenes are needed for assembly")

    if replacement_scenes and replaced_old_rows == 0:
        raise ValueError("Replacement labels were requested but no pinned rows were removed")

    if replacement_scenes and set(replaced_scene_counts) != replacement_scenes:
        raise ValueError("Pinned labels for every declared replacement scene must be removed before replacement")

    rows.extend(new_rows)
    rows.sort(
        key=lambda row: (row["scene_id"], row["dataset_id"], row["state_schedule"], int(row["frame"]), int(row["region_id"]), row["state_sha256"]),
    )
    expected_scenes = OLD_SCENES | NEW_SCENES

    if {str(row["scene_id"]) for row in rows} != expected_scenes:
        raise ValueError("Combined predictor label table must include exactly the declared twelve scenes")

    labels_path = _rooted(protocol["outputs"]["combined_labels"])
    manifest_path = _rooted(protocol["outputs"]["combined_manifest"])
    _write_csv(labels_path, rows)
    manifest = {
        "schema": "scene_expansion_12_training_labels_v1", "status": "COMPLETE_VALIDATED",
        "protocol_id": protocol["protocol_id"], "protocol_sha256": _sha(_rooted(config["predictor_label_protocol"])),
        "labels_csv": str(labels_path.resolve()), "labels_csv_sha256": _sha(labels_path),
        "row_count": len(rows), "scene_count": 12, "scenes": sorted(expected_scenes),
        "original_rows": len(rows) - len(new_rows), "pinned_original_rows_retained": len(rows) - len(new_rows),
        "pinned_rows_replaced": replaced_old_rows, "replacement_scene_ids": sorted(replacement_scenes),
        "new_scene_rows": len(new_rows), "new_trajectory_count": len(source_records),
        "original_labels_csv": str(old_csv.resolve()), "original_labels_csv_sha256": _sha(old_csv),
        "original_labels_manifest": str(old_manifest.resolve()), "original_labels_manifest_sha256": _sha(old_manifest),
        "new_label_sources": source_records,
        "selection_protocol": "existing shared-state oracle worker; all three predeclared common-state schedules; no new scheduler",
        "features": ["age", "motion", "input_change"], "target": "gain_mse",
        "scene_split": "LOSO removes all rows for the held-out scene before fitting model and preprocessing",
        "fit_gate": "six-to-six transfer evaluation must be frozen before any LOSO fold is fitted"
    }
    _write_json(manifest_path, manifest)
    return {
        "status": "TRAINING_LABELS_COMPLETE_VALIDATED", "labels_csv": str(labels_path.resolve()),
        "labels_csv_sha256": _sha(labels_path), "manifest": str(manifest_path.resolve()),
        "row_count": len(rows), "pinned_original_rows_retained": len(rows) - len(new_rows),
        "pinned_rows_replaced": replaced_old_rows, "new_scene_rows": len(new_rows),
        "new_trajectory_count": len(source_records)
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run-unit", "assemble"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trajectory-id")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--authorize-stage-two", action="store_true")
    args = parser.parse_args(argv)

    if not args.authorize_stage_two:
        raise PermissionError(
            "Predictor label preparation/execution is reserved for the separately authorized second stage",
        )

    if args.action == "prepare":
        result = prepare_jobs(args.config)
    elif args.action == "run-unit":
        if not args.trajectory_id:
            parser.error("run-unit requires --trajectory-id")

        result = run_unit(args.config, args.trajectory_id, args.retry_failed)
    else:
        result = assemble_labels(args.config)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
