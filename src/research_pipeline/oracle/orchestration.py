import json
from pathlib import Path

from ..core.checkpoints import phase as _phase, write_state as _write_state
from ..core.io import sha256_file
from ..core.regions import candidate_regions as _candidate_regions, region_dict as _region_dict
from ..core.reporting import report_only
from ..core.runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT
from ..core.worker_execution import launch_unit as _launch_unit
from ..data.catalog import dataset_frame_paths, load_yaml, resolve_path, validate_dataset
from ..denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir


def _launch_shared_state_oracle_dataset(
    exp_dir: Path,
    state: dict,
    config: dict,
    dataset_id: str,
    dataset: dict,
    force: bool = False,
    predictor_model: dict | None = None,
):
    sweep_path = CONFIG_DIR / "oracle" / "sweep.yaml"

    sweep = load_yaml(sweep_path)
    frames = list(map(int, sweep["frames"]))
    if not set(frames).issubset(set(map(int, config["sequence"]["frames"]))):
        raise ValueError("Oracle sweep frames must be included in the source experiment sequence")

    dataset_validation = validate_dataset(ROOT, dataset, frames)
    if not dataset_validation.get("independent_reference_available"):
        return None, {"blocked": "Common-state oracle sweep requires an independent reference."}, dataset_validation

    regions = _candidate_regions(config, dataset)
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    worker = ROOT / "src" / "research_pipeline" / "workers/shared_state_oracle.py"
    dll_dir = binary_dir

    frame_hashes = {}
    for frame in frames:
        for role, path in dataset_frame_paths(ROOT, dataset, frame).items():
            if role in {"color", "albedo", "normal", "reference", "motion"}:
                frame_hashes[f"{frame}:{role}"] = sha256_file(path)

    job = {
        "schema": "research_shared_state_oracle_job_v1",
        "oidn_implementation": implementation, "binary_dir": str(binary_dir),
        "input_dir": str(resolve_path(ROOT, dataset["input_dir"])),
        "input_patterns": {**dataset["inputs"], "reference": dataset.get("reference_pattern", dataset.get("proxy_reference"))},
        "motion_vector_pattern": str(resolve_path(ROOT, dataset["motion_vector_pattern"].format(frame="{frame}"))),
        "motion_vector_channels": dataset.get("motion_vector_channels", [0, 1]),
        "dataset_id": dataset_id, "scene_id": dataset["scene_id"],
        "sequence_id": dataset["sequence_id"], "reference_kind": dataset["reference_kind"],
        "independent_reference_available": dataset_validation["independent_reference_available"],
        "resolution": dataset["resolution"], "frames": frames,
        "regions": [_region_dict(region) for region in regions],
        "transition_frame": int(sweep["transition_frame"]),
        "budgets": list(map(int, sweep["budgets"])),
        "random_replicates": int(sweep.get("random_replicates", 5)),
        "random_seed": int(sweep["random_seed"]),
        "state_schedules": sweep["state_schedules"],
        "oracle_config_path": str(sweep_path.resolve()),
        "oracle_config_sha256": sha256_file(sweep_path),
    }

    model_path = exp_dir / "checkpoints" / "feature_predictor_model.json"
    if predictor_model:
        job["feature_predictor_model"] = predictor_model["model"]
        job["feature_predictor_model_sha256"] = sha256_file(model_path)

    payload = {
        "job": job, "input_manifest_sha256": dataset_validation.get("input_manifest_sha256"),
        "frame_input_hashes": frame_hashes, "worker_sha256": sha256_file(worker),
        "oidn_implementation_sha256": implementation["sha256"],
        "oidn_binary_hashes": {name: sha256_file(dll_dir / name) for name in ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")}
    }

    record, info = _launch_unit(
        exp_dir,
        state,
        "shared_state_oracle",
        f"{dataset_id}_{dataset['sequence_id']}_common_cache_states",
        worker,
        job,
        payload,
        force,
    )

    return record, info, dataset_validation


def run_shared_state_oracle(
    experiment_id: str,
    force: bool = False,
    dataset_id_override: str | None = None,
) -> tuple[int, dict]:
    """Compare feasible one-step policies on deterministic shared cache snapshots."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"
    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")
    dataset = metadata.get("dataset", {}).get("manifest_entry")
    if not isinstance(dataset, dict):
        raise ValueError("Experiment metadata does not contain its dataset manifest entry")

    dataset_id = dataset_id_override or config["dataset_id"]
    if dataset_id_override:
        manifest = load_yaml(DATASET_MANIFEST_PATH)
        if dataset_id not in manifest.get("datasets", {}):
            raise ValueError(f"Unknown dataset ID: {dataset_id}")

        dataset = manifest["datasets"][dataset_id]

    sweep_path = CONFIG_DIR / "oracle" / "sweep.yaml"
    sweep = load_yaml(sweep_path)

    if not dataset_id_override and sweep.get("dataset_id") != config.get("dataset_id"):
        raise ValueError("oracle/sweep.yaml dataset_id must match the experiment dataset")

    frames = list(map(int, sweep["frames"]))
    if not set(frames).issubset(set(map(int, config["sequence"]["frames"]))):
        raise ValueError("Oracle sweep frames must be included in the source experiment sequence")

    dataset_validation = validate_dataset(ROOT, dataset, frames)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not dataset_validation.get("independent_reference_available"):
        _phase(
            state,
            "shared_state_oracle",
            "BLOCKED",
            "Common-state oracle sweep requires an independent reference; Full-OIDN proxy targets are rejected.",
        )
        _write_state(state_path, state)
        report_only(experiment_id)
        result = {"experiment_id": experiment_id, "status": "BLOCKED", "detail": state["phases"]["shared_state_oracle"]["detail"]}

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2, result

    regions = _candidate_regions(config, dataset)
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    worker = ROOT / "src" / "research_pipeline" / "workers/shared_state_oracle.py"
    dll_dir = binary_dir
    frame_hashes = {}

    for frame in frames:
        for role, path in dataset_frame_paths(ROOT, dataset, frame).items():
            if role in {"color", "albedo", "normal", "reference", "motion"}:
                frame_hashes[f"{frame}:{role}"] = sha256_file(path)

    job = {
        "schema": "research_shared_state_oracle_job_v1",
        "oidn_implementation": implementation, "binary_dir": str(binary_dir),
        "input_dir": str(resolve_path(ROOT, dataset["input_dir"])),
        "input_patterns": {**dataset["inputs"], "reference": dataset.get("reference_pattern", dataset.get("proxy_reference"))},
        "motion_vector_pattern": str(resolve_path(ROOT, dataset["motion_vector_pattern"].format(frame="{frame}"))),
        "motion_vector_channels": dataset.get("motion_vector_channels", [0, 1]),
        "dataset_id": dataset_id, "scene_id": dataset["scene_id"],
        "sequence_id": dataset["sequence_id"], "reference_kind": dataset["reference_kind"],
        "independent_reference_available": dataset_validation["independent_reference_available"],
        "resolution": dataset["resolution"], "frames": frames,
        "regions": [_region_dict(region) for region in regions],
        "transition_frame": int(sweep["transition_frame"]),
        "budgets": list(map(int, sweep["budgets"])),
        "random_replicates": int(sweep.get("random_replicates", 5)),
        "random_seed": int(sweep["random_seed"]),
        "state_schedules": sweep["state_schedules"],
        "oracle_config_path": str(sweep_path.resolve()),
        "oracle_config_sha256": sha256_file(sweep_path),
    }
    payload = {
        "job": job, "input_manifest_sha256": dataset_validation.get("input_manifest_sha256"),
        "frame_input_hashes": frame_hashes, "worker_sha256": sha256_file(worker),
        "oidn_implementation_sha256": implementation["sha256"],
        "oidn_binary_hashes": {name: sha256_file(dll_dir / name) for name in
                               ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")}
    }
    record, info = _launch_unit(
        exp_dir,
        state,
        "shared_state_oracle",
        f"{dataset_id}_{dataset['sequence_id']}_common_cache_states",
        worker,
        job,
        payload,
        force,
    )

    if record is None:
        _phase(
            state,
            "shared_state_oracle",
            "FAILED",
            "Shared-state oracle worker failed or produced invalid outputs.",
            attempt=info.get("attempt"),
        )
        _write_state(state_path, state)
        report_only(experiment_id)
        result = {"experiment_id": experiment_id, "status": "FAILED", "attempt": info.get("attempt")}

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 2, result

    _phase(
        state, "shared_state_oracle", "VALIDATED_REFERENCE",
        (f"Compared five one-step methods on {record['common_state_count']} "
         "common cache snapshots against the independent PathTracer reference; "
         "this is not a sequential or global oracle."),
        common_state_count=record["common_state_count"], frames=record["frames"],
        budgets=record["budgets"], output=record["metrics_csv"]
    )

    _write_state(state_path, state)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id,
        "status": "VALIDATED_REFERENCE" if report_code == 0 else "REPORT_FAILED",
        "common_state_count": record["common_state_count"],
        "metrics_csv": record["metrics_csv"], "regions_csv": record["regions_csv"],
        "report": report.get("report")
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if report_code == 0 else report_code), result
