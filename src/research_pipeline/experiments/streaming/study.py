import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any

from ...data.catalog import dataset_frame_paths, load_yaml, resolve_path, validate_dataset
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ..diagnostics.gpu_cost_study import _latest_valid_source
from ...core.io import atomic_write_json, sha256_file, stable_json
from ...core.checkpoints import phase as _phase, valid_attempt as _valid_attempt, write_state as _write_state
from ...core.worker_execution import launch_unit as _launch_unit
from ...core.provenance import fingerprint as _fingerprint, utc_now


ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = ROOT / "configs"
MANIFEST_PATH = ROOT / "datasets" / "manifest.yaml"
STUDY_CONFIG_PATH = CONFIG_DIR / "streaming" / "feasibility.yaml"


def _region_payload(region: dict) -> dict:
    return {
        "region_id": int(region["region_id"]),
        "input_rect": list(map(int, region["input_rect"])),
        "core_rect": list(map(int, region["core_rect"]))
    }


def _sha_mapping(mapping: dict) -> str:
    return hashlib.sha256(stable_json(mapping)).hexdigest()


def _load_loso_model(exp_dir: Path, scene_id: str) -> tuple[dict, dict[str, str]]:
    path = exp_dir / "checkpoints" / "loso_models" / f"{scene_id.lower()}_model.json"

    if not path.is_file():
        raise FileNotFoundError(f"Missing held-out FeaturePredictor model: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))

    if (payload.get("heldout_scene") != scene_id
        or scene_id not in set(map(str, payload.get("test_scenes", [])))
        or scene_id in set(map(str, payload.get("training_scenes", [])))
        or payload.get("normalization_fit_scope") != "training_scenes_only"):
        raise ValueError(f"FeaturePredictor checkpoint is not scene-disjoint for {scene_id}")

    training_label = Path(payload["training_labels_csv"])

    if not training_label.is_file() or sha256_file(training_label) != payload.get("training_labels_sha256"):
        raise ValueError(f"Training-label artifact hash failed for {scene_id}")

    return payload, {
        str(path.resolve()): sha256_file(path),
        str(training_label.resolve()): sha256_file(training_label),
    }


def _trajectory_sources(
    exp_dir: Path,
    state: dict,
    manifest: dict,
    study_config: dict,
    dataset_id: str,
) -> dict[str, Any]:

    entry = dict(manifest[dataset_id])
    # Study-local repair for a completed, hash-verified attempt directory. Keep
    # datasets/manifest.yaml intact so previous experiment fingerprints/history
    # remain reproducible.
    entry.update(study_config.get("data", {}).get("source_overrides", {}).get(dataset_id, {}))
    frames = list(map(int, entry["frames"]))
    validation = validate_dataset(ROOT, entry, frames)

    if validation.get("independent_reference_available") is not True:
        raise ValueError(f"{dataset_id} does not have a validated independent reference")

    q_record, q_job, q_attempt, q_dir = _latest_valid_source(
        state,
        "quality_limit_validation",
        dataset_id,
        str(entry["sequence_id"]),
        _valid_attempt,
    )

    if q_record.get("reference_integrity_status") != "VALIDATED_MEAN_EQUALS_SEED_AVERAGE":
        raise ValueError(f"Quality-limit input reference failed integrity for {dataset_id}")

    d_record, d_job, d_attempt, d_dir = _latest_valid_source(
        state,
        "denoiser_error_decomposition",
        dataset_id,
        str(entry["sequence_id"]),
        _valid_attempt,
    )

    if d_record.get("anchor_validation", {}).get("status") != "MATCHED":
        raise ValueError(f"Denoiser decomposition checkpoint is not anchored for {dataset_id}")
    # The frozen candidate cores and halo input rectangles come directly from the
    # last hash-valid quality study, so this phase cannot silently change geometry.
    regions_by_halo = {}

    for halo in (48, 96):
        values = q_job["candidate_sets_by_halo"][str(halo)]["full_grid"]
        regions_by_halo[str(halo)] = [_region_payload(item) for item in values]

    cores = {halo: [(r["region_id"], r["core_rect"]) for r in rows]
             for halo, rows in regions_by_halo.items()}

    if cores["48"] != cores["96"]:
        raise ValueError(f"Quality checkpoint has unmatched halo core geometry for {dataset_id}")

    max_budget = max(map(int, load_yaml(STUDY_CONFIG_PATH)["geometry"]["budgets_regions"]))

    if any(len(rows) < max_budget for rows in regions_by_halo.values()):
        raise ValueError(f"Candidate grid is smaller than K={max_budget} for {dataset_id}")

    model_payload, model_sources = _load_loso_model(exp_dir, str(entry["scene_id"]))
    predictor_model = model_payload["model"]

    if predictor_model != q_job.get("predictor_model"):
        raise ValueError(f"Streaming predictor does not match the model frozen by quality study for {dataset_id}")

    frame_hashes: dict[str, str] = {}
    data_paths: dict[str, str] = {}

    for frame in frames:
        paths = dataset_frame_paths(ROOT, entry, frame)

        for role, path in paths.items():
            key = f"{frame}:{role}"
            frame_hashes[key] = sha256_file(path)
            data_paths[key] = str(path.resolve())

    input_manifest = resolve_path(ROOT, entry["input_manifest"])
    q_job_path = Path(q_attempt["attempt_dir"]) / "job.json"
    q_summary_path = Path(q_attempt["record_path"])
    d_job_path = Path(d_attempt["attempt_dir"]) / "job.json"
    d_summary_path = Path(d_attempt["record_path"])
    sources = {
        str(input_manifest.resolve()): sha256_file(input_manifest),
        str(q_job_path.resolve()): sha256_file(q_job_path),
        str(q_summary_path.resolve()): sha256_file(q_summary_path),
        str(d_job_path.resolve()): sha256_file(d_job_path),
        str(d_summary_path.resolve()): sha256_file(d_summary_path), **model_sources
    }

    for path in (
            Path(entry["input_dir"]) if Path(entry["input_dir"]).is_absolute()
            else resolve_path(ROOT, entry["input_dir"]),
    ):
        if not path.is_dir():
            raise FileNotFoundError(path)

    return {
        "dataset_id": dataset_id,
        "scene_id": entry["scene_id"],
        "sequence_id": entry["sequence_id"],
        "sequence_type": "camera_cut" if "cut" in str(entry["sequence_id"]).lower() else "lateral_pan",
        "frames": frames,
        "resolution": list(map(int, entry["resolution"])),
        "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
        "input_patterns": {
            **entry["inputs"],
            "reference": entry.get("reference_pattern", entry.get("proxy_reference")),
        },
        "reference_pattern": entry.get("reference_pattern", entry.get("proxy_reference")),
        "reference_kind": entry.get("reference_kind"),
        "independent_reference_available": True,
        "motion_vector_pattern": str(
            resolve_path(
                ROOT,
                entry["motion_vector_pattern"].format(frame="{frame}"),
            ),
        ),
        "motion_vector_channels": list(
            map(int, entry.get("motion_vector_channels", [0, 1])),
        ),
        "regions_by_halo": regions_by_halo,
        "predictor_model": predictor_model,
        "predictor_model_sha256": model_sources[
            next(key for key in model_sources if key.endswith("_model.json"))
        ],
        "predictor_metadata": {
            key: model_payload.get(key)
            for key in (
                "heldout_scene",
                "training_scenes",
                "test_scenes",
                "alpha",
                "feature_names",
                "normalization_fit_scope",
                "hyperparameter_selection",
            )
        },
        "dataset_validation": validation, "quality_source_attempt": q_attempt["attempt_id"],
        "quality_source_sha256": q_attempt["record_sha256"],
        "decomposition_source_attempt": d_attempt["attempt_id"],
        "decomposition_source_sha256": d_attempt["record_sha256"],
        "input_frame_hashes": frame_hashes, "input_paths": data_paths,
        "input_source_manifest_sha256": _sha_mapping(frame_hashes),
        "source_hashes": sources,
        "candidate_region_count": len(regions_by_halo["48"]),
        "candidate_core_geometry_sha256": _sha_mapping(cores)
    }


def _launch(
    exp_dir: Path,
    state: dict,
    worker: Path,
    unit_key: str,
    job: dict,
    fingerprint_payload: dict,
    force: bool,
) -> tuple[dict | None, dict]:
    return _launch_unit(
        exp_dir,
        state,
        "streaming_feasibility",
        unit_key,
        worker,
        job,
        fingerprint_payload,
        force,
    )


def _job_base(
    trajectory: dict,
    runtime: dict,
    study_config: dict,
    design_fingerprint: str,
    out_dir: Path,
    replicate: int,
) -> dict:
    execution = study_config["execution"]
    return {
        "schema": "research_streaming_worker_job_v1",
        **{key: trajectory[key] for key in (
            "dataset_id", "scene_id", "sequence_id", "sequence_type", "frames", "resolution",
            "input_dir", "input_patterns", "reference_pattern", "reference_kind",
            "independent_reference_available", "motion_vector_pattern", "motion_vector_channels",
            "regions_by_halo", "predictor_model", "predictor_model_sha256",
            "input_source_manifest_sha256"
        )},
        "oidn_implementation": runtime["oidn_implementation"], "binary_dir": runtime["binary_dir"],
        "cudart_path": runtime["cudart_path"], "quality": runtime["quality"],
        "input_scale": runtime["input_scale"], "cuda_device_id": 0,
        "cuda_stream_flags": 1, "warmup_groups": int(execution["warmup_groups"]),
        "budgets_regions": list(map(int, study_config["geometry"]["budgets_regions"])),
        "replicate": int(replicate), "seed": int(study_config["execution"]["random_seed"]) + int(replicate) - 1,
        "measurement_order_seed": int(study_config["execution"]["random_seed"]) + 971 * int(replicate),
        "sample_frames": [24, 33, 34, 39], "verify_frame": 34,
        "design_fingerprint": design_fingerprint,
        "reference_source_manifest_sha256": trajectory["dataset_validation"].get("input_manifest_sha256"),
        "timeout_seconds": int(execution["timeout_seconds"]), "out_dir": str(out_dir.resolve())
    }


def run_streaming_feasibility(
    experiment_id: str,
    force: bool = False,
    smoke_only: bool = False,
) -> tuple[int, dict]:
    from ..diagnostics.gpu_cost_study import _cuda_runtime_path
    from ...core.reporting import report_only

    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))

    for phase in ("quality_limit_validation", "denoiser_error_decomposition"):
        if state.get("phases", {}).get(phase, {}).get("status") != "VALIDATED_REFERENCE":
            raise ValueError(f"Streaming validation requires {phase}=VALIDATED_REFERENCE")

    config_path = STUDY_CONFIG_PATH
    study_config = load_yaml(config_path)
    base_config = load_yaml(exp_dir / "config.yaml")
    manifest = load_yaml(MANIFEST_PATH)["datasets"]
    quality_design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"

    if not quality_design_path.is_file():
        raise FileNotFoundError(f"Missing frozen quality design: {quality_design_path}")

    quality_design = json.loads(quality_design_path.read_text(encoding="utf-8"))

    data_ids = list(map(str, study_config["data"]["dataset_ids"]))
    primary_specs = [(str(item["policy"]), int(item["budget_regions"]))
                     for item in study_config["execution"].get("primary_actual_repeated_specs", [])]
    primary_reps = int(study_config["execution"].get("primary_actual_process_repetitions", 1))
    actual_reps = int(study_config["execution"]["actual_process_repetitions"])
    repeated_primary_units = len(data_ids) * len(primary_specs) * max(primary_reps - actual_reps, 0)
    expected_full = 6 + 24 + 144 + repeated_primary_units
    trajectories = {
        dataset_id: _trajectory_sources(
            exp_dir, state, manifest, study_config, dataset_id
        )
        for dataset_id in data_ids
    }
    scenes = {value["scene_id"] for value in trajectories.values()}

    if len(trajectories) != 6 or len(scenes) != 3 or any(len(t["frames"]) != 16 for t in trajectories.values()):
        raise ValueError(
            "The streaming confirmation requires the six registered 16-frame trajectories over three scenes",
        )

    oidn_implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(base_config["oidn"].get("binary_dir"), ROOT)
    cudart_path = _cuda_runtime_path()
    runtime_files = [
        binary_dir / "OpenImageDenoise.dll",
        binary_dir / "OpenImageDenoise_device_cuda.dll", cudart_path
    ]

    if any(not path.is_file() for path in runtime_files):
        raise FileNotFoundError("The configured OIDN runtime and CUDA library set is incomplete")

    runtime = {
        "oidn_implementation": oidn_implementation, "binary_dir": str(binary_dir.resolve()),
        "cudart_path": str(cudart_path.resolve()),
        "quality": int(base_config["oidn"].get("quality_enum", 6)),
        "input_scale": float(base_config["oidn"].get("input_scale", 1.0)),
        "runtime_hashes": {str(path.resolve()): sha256_file(path) for path in runtime_files}
    }
    source_files = [
        config_path, ROOT / "research.py", ROOT / "src" / "research_pipeline" / "workers/streaming.py",
        Path(__file__).resolve(), ROOT / "src" / "research_pipeline" / "workers/gpu_cost.py",
                     ROOT / "configs" / "validation" / "quality_limits.yaml", MANIFEST_PATH
    ]
    source_files = [path for path in source_files if path.is_file()]
    source_hashes: dict[str, str] = {str(path.resolve()): sha256_file(path) for path in source_files}
    runtime_hashes = runtime.get("runtime_hashes", {})

    if isinstance(runtime_hashes, dict):
        source_hashes.update({str(path): str(digest) for path, digest in runtime_hashes.items()})
    source_hashes[oidn_implementation["path"]] = oidn_implementation["sha256"]
    config_hash = sha256_file(config_path)
    input_hashes = {dataset_id: trajectory["input_frame_hashes"]
                    for dataset_id, trajectory in trajectories.items()}
    nsight = {
        "nsys": shutil.which("nsys"), "ncu": shutil.which("ncu")
    }
    design = {
        "schema": "research_streaming_feasibility_design_v1",
        "status": "FROZEN_BEFORE_STREAMING_MEASUREMENT",
        "frozen_utc": utc_now(),
        "experiment_id": experiment_id,
        "base_experiment_fingerprint": metadata.get("fingerprint"),
        "study_config_path": str(config_path.resolve()),
        "study_config_sha256": config_hash,
        "quality_limit_design_sha256": sha256_file(quality_design_path),
        "source_overrides_applied": study_config.get("data", {}).get("source_overrides", {}),
        "planned_process_units": expected_full,
        "process_repeat_plan": {
            "standard_actual_repetitions_per_unit": actual_reps,
            "primary_actual_repetitions_per_unit": primary_reps,
            "primary_specs": [
                {"lifecycle": "persistent", "policy": policy, "budget_regions": budget, "halo_branches": [48, 96]}
                for policy, budget in primary_specs
            ],
            "scope": "Replicates are independent worker processes nested within each fixed trajectory; not extra scenes.",
        },
        "source_hashes_by_trajectory": {
            dataset_id: trajectory["source_hashes"] for dataset_id, trajectory in trajectories.items()
        },
        "denoiser_decomposition_checkpoints_by_trajectory": {
            key: {
                "attempt": trajectory["decomposition_source_attempt"],
                "record_sha256": trajectory["decomposition_source_sha256"],
            }
            for key, trajectory in trajectories.items()
        },
        "source_hashes": source_hashes,
        "input_hashes_by_trajectory": input_hashes,
        "trajectory_design": [
            {
                key: value
                for key, value in trajectory.items()
                if key not in ("input_paths", "input_frame_hashes", "dataset_validation", "source_hashes", "predictor_model")
            }
            for trajectory in trajectories.values()
        ],
        "runtime": runtime,
        "gpu_tools": nsight,
        "measurement_protocol": {
            "persistent_lifecycle": (
                "One OIDN CUDA device bound to a caller-created nonblocking CUDA stream; stable per-region "
                "filters/buffers reused by shape+region key; all color, albedo, and normal bytes rewritten "
                "before each execute."
            ),
            "frozen_state_cost_replay": (
                "Every AOV frame is replayed against one shared, hash-checked FullRUN frame-24 cache; "
                "fixed spatially spread region IDs are held identical between halo 48 and 96; no online "
                "policy or cache evolution."
            ),
            "actual_streaming_replay": (
                "Frames are processed in manifest order with each policy's own cache and fresh AOVs; halo "
                "branches share identical core coordinates and actions; only pre-decision age, motion, "
                "input-change features are used."
            ),
            "pipeline_latency": (
                "Ready host AOVs through policy decision, region crop, filter/buffer setup or writes, "
                "required synchronization, OIDN inference, readback, and host cache composition; "
                "input/reference file I/O excluded and logged separately."
            ),
            "gpu_resident_latency": (
                "From a synchronized input-buffer state through OIDN inference, synchronization, output "
                "readback, and host composition; host-wall latency, distinct from CUDA event elapsed time."
            ),
            "cuda_events": (
                "Only for persistent lifecycle; events are recorded on the exact CUDA stream passed to "
                "oidnNewCUDADevice. They enclose OIDN execute calls and are not kernel-only isolated time."
            ),
            "quality": (
                "Pixel-weighted global linear-RGB HDR MSE/RMSE against the registered independent mean of "
                "two PathTracer 64-SPP references; no perceptual threshold is selected."
            ),
            "repetition_unit": (
                "Independent worker processes; frames within one sequence are "
                "paired repeated measures and are not independent scenes."
            ),
        },
    }
    design["design_fingerprint"] = _fingerprint({key: value for key, value in design.items() if key != "frozen_utc"})
    design_path = exp_dir / "checkpoints" / "streaming_feasibility_design.json"

    if design_path.is_file():
        existing = json.loads(design_path.read_text(encoding="utf-8"))

        if existing.get("design_fingerprint") != design["design_fingerprint"]:
            archive = exp_dir / "checkpoints" / f"streaming_feasibility_design_{existing.get('design_fingerprint', 'unknown')[:12]}.json"

            if not archive.exists():
                atomic_write_json(archive, existing)

            atomic_write_json(design_path, design)
    else:
        atomic_write_json(design_path, design)

    worker = ROOT / "src" / "research_pipeline" / "workers/streaming.py"
    output_root = exp_dir / "reports" / "streaming_feasibility"
    state.setdefault("phases", {})

    if smoke_only:
        target_trajectory_ids = [
            next(
                key
                for key, value in trajectories.items()
                if value["scene_id"] == "Arcade" and value["sequence_type"] == "camera_cut"
            )
        ]
    else:
        target_trajectory_ids = data_ids

    failures = []
    records = []
    reused_units = 0
    frozen_caches: dict[str, dict] = {}
    _phase(state, "streaming_feasibility", "RUNNING",
        f"Preparing shared frozen cache states for {len(target_trajectory_ids)} trajectories before paired replay.",
        design_fingerprint=design["design_fingerprint"], expected_full_process_units=expected_full,
        smoke_only=smoke_only)
    _write_state(state_path, state)

    # One frozen cache per trajectory is produced once using the audited existing runner,
    # then both lifecycles and all repetitions consume this exact hash-checked image.
    for dataset_id in target_trajectory_ids:
        trajectory = trajectories[dataset_id]
        job: dict[str, Any] = _job_base(
            trajectory,
            runtime,
            study_config,
            str(design["design_fingerprint"]),
            exp_dir / "measurements" / "streaming_feasibility" / f"frozen_cache_{dataset_id}",
            1,
        )
        job.update(
            {
                "replay_mode": "frozen_cache_init",
                "lifecycle": "existing",
                "policy": "FullRUN",
                "budget_regions": 1,
                "sample_frames": [],
            },
        )
        unit_key = f"frozen_cache_init_{dataset_id}"
        payload = {
            "job": job,
            "design_fingerprint": design["design_fingerprint"],
            "input_hashes": trajectory["input_frame_hashes"],
            "source_hashes": source_hashes,
            "worker_sha256": sha256_file(worker),
        }
        record, info = _launch(exp_dir, state, worker, unit_key, job, payload, force)
        reused_units += int(bool(info.get("reused")))

        if record is None:
            failures.append(
                {
                    "unit": unit_key,
                    "failure": info.get("attempt", {}).get("failure"),
                },
            )
            break

        cache_info = record.get("first_frame", {})
        cache_path = Path(cache_info.get("frozen_cache_path", ""))

        cache_hash_matches = (
            cache_path.is_file()
            and sha256_file(cache_path) == cache_info.get("frozen_cache_sha256")
        )
        if not cache_hash_matches or record.get("reference_kind") is None:
            failures.append(
                {"unit": unit_key, "failure": "frozen FullRUN initialization cache failed integrity"},
            )
            break

        frozen_caches[dataset_id] = {
            "path": str(cache_path.resolve()),
            "sha256": cache_info["frozen_cache_sha256"],
            "record": record,
        }
        records.append((unit_key, record))

    if failures:
        _phase(state, "streaming_feasibility", "BLOCKED",
            "Could not prepare a hash-verified common frozen cache; no paired streaming runs were launched.",
            design_fingerprint=design["design_fingerprint"], failures=failures)
        _write_state(state_path, state)
        report_code, report = report_only(experiment_id)
        return 2, {"status": "BLOCKED", "failures": failures, "report": report.get("report")}

    scheduled: list[tuple[str, dict, dict]] = []

    def add_job(
        unit_key: str,
        trajectory: dict,
        lifecycle: str,
        replay_mode: str,
        policy: str,
        budget: int | None,
        replicate: int,
        sample_frames: list[int],
    ) -> None:
        out_dir = exp_dir / "measurements" / "streaming_feasibility" / unit_key
        job: dict[str, Any] = _job_base(
            trajectory,
            runtime,
            study_config,
            str(design["design_fingerprint"]),
            out_dir,
            replicate,
        )
        job.update({
            "lifecycle": lifecycle, "replay_mode": replay_mode, "policy": policy,
            "budget_regions": budget, "sample_frames": sample_frames,
            "seed": int(study_config["execution"]["random_seed"]) + replicate - 1
        })

        if replay_mode == "frozen_state_cost_replay":
            cache = frozen_caches[trajectory["dataset_id"]]
            job.update({"frozen_cache_path": cache["path"], "frozen_cache_sha256": cache["sha256"]})

        fingerprint_payload = {
            "job": job, "design_fingerprint": design["design_fingerprint"],
            "source_hashes": source_hashes,
            "input_hashes": trajectory["input_frame_hashes"],
            "frozen_cache_sha256": (frozen_caches[trajectory["dataset_id"]]["sha256"]
                                    if replay_mode == "frozen_state_cost_replay" else None),
            "worker_sha256": sha256_file(worker)
        }
        scheduled.append((unit_key, job, fingerprint_payload))

    for dataset_id in target_trajectory_ids:
        trajectory = trajectories[dataset_id]

        for lifecycle in ("existing", "persistent"):
            for replicate in range(1, int(study_config["execution"]["frozen_process_repetitions"]) + 1):
                unit_key = f"frozen_{lifecycle}_{dataset_id}_rep{replicate}"
                add_job(
                    unit_key,
                    trajectory,
                    lifecycle,
                    "frozen_state_cost_replay",
                    "FixedSpatialSpread",
                    None,
                    replicate,
                    [],
                )

        actual_reps = int(study_config["execution"]["actual_process_repetitions"])
        # The actual stream covers all causal policies with the persistent runner. Existing
        # lifecycle pairs cover FullRUN and the two stronger pre-decision methods.
        actual_specs = []

        for lifecycle in ("persistent",):
            actual_specs.append((lifecycle, "FullRUN", 1))
            actual_specs.append((lifecycle, "AlwaysReuse", 1))

            for policy in map(str, study_config["execution"]["online_policies"]):
                for budget in map(int, study_config["geometry"]["budgets_regions"]):
                    actual_specs.append((lifecycle, policy, budget))

        for lifecycle in ("existing",):
            actual_specs.append((lifecycle, "FullRUN", 1))

            for policy in map(str, study_config["execution"]["lifecycle_comparison_policies"]):
                if policy == "FullRUN":
                    continue

                for budget in map(int, study_config["geometry"]["budgets_regions"]):
                    actual_specs.append((lifecycle, policy, budget))

        for lifecycle, policy, budget in actual_specs:
            for replicate in range(1, actual_reps + 1):
                unit_key = f"actual_{lifecycle}_{dataset_id}_{policy}_k{budget}_rep{replicate}"
                keep_samples = [24, 33, 34, 39] if (
                    lifecycle == "existing" or policy in ("FullRUN", "AgeMotion", "FeaturePredictor")) else []
                add_job(
                    unit_key,
                    trajectory,
                    lifecycle,
                    "actual_streaming",
                    policy,
                    budget,
                    replicate,
                    keep_samples,
                )

        if not smoke_only:
            for policy, budget in primary_specs:
                for replicate in range(actual_reps + 1, primary_reps + 1):
                    unit_key = (f"actual_persistent_{dataset_id}_{policy}_k{budget}_rep{replicate}")
                    add_job(unit_key, trajectory, "persistent", "actual_streaming", policy, budget, replicate, [])

    if smoke_only:
        keep = []

        for item in scheduled:
            unit_key, job, _payload = item

            if unit_key.startswith("frozen_"):
                if "_rep1" in unit_key:
                    keep.append(item)
            elif (job["replay_mode"] == "actual_streaming"
                  and (job["policy"] == "FullRUN"
                       or (job["policy"] == "AgeMotion" and job["budget_regions"] == 1)
                       or (job["policy"] == "FeaturePredictor" and job["budget_regions"] == 1))):
                keep.append(item)

        scheduled = keep

    random.Random(int(study_config["execution"]["random_seed"])).shuffle(scheduled)
    completed = list(records)

    for index, (unit_key, job, fingerprint_payload) in enumerate(scheduled):
        record, info = _launch(exp_dir, state, worker, unit_key, job, fingerprint_payload, force)
        reused_units += int(bool(info.get("reused")))

        if record is None:
            attempt = info.get("attempt", {})
            failures.append(
                {
                    "unit": unit_key,
                    "failure": attempt.get("failure"),
                    "returncode": attempt.get("returncode"),
                },
            )
            _phase(state, "streaming_feasibility", "INCOMPLETE" if completed else "BLOCKED",
                f"Stopped at worker failure {unit_key}; the attempt and logs are checkpointed.",
                design_fingerprint=design["design_fingerprint"],
                completed_process_units=len(completed), planned_process_units=len(scheduled) + 6,
                failures=failures, stopped_at=unit_key, smoke_only=smoke_only)
            _write_state(state_path, state)
            break

        completed.append((unit_key, record))

        if index % 4 == 0 or index + 1 == len(scheduled):
            _phase(state, "streaming_feasibility", "RUNNING",
                f"Completed {index + 1}/{len(scheduled)} scheduled replay workers; all raw per-frame samples are preserved.",
                design_fingerprint=design["design_fingerprint"],
                completed_process_units=len(completed), planned_process_units=len(scheduled) + len(records),
                latest_unit=unit_key, smoke_only=smoke_only)
            _write_state(state_path, state)

    parity_failures = []
    persistent_runs = [
        (key, record)
        for key, record in completed
        if record.get("lifecycle") == "persistent"
        and record.get("replay_mode") != "frozen_cache_init"
    ]

    for key, record in persistent_runs:
        parity = record.get("parity_validation", {})

        if record.get("replay_mode") == "actual_streaming" and record.get("policy") != "AlwaysReuse":
            if parity.get("status") != "PASS":
                parity_failures.append({
                    "unit": key, "status": parity.get("status"),
                    "bitwise_equal_count": parity.get("bitwise_equal_count"),
                    "sample_count": parity.get("sample_count")
                })
        elif record.get("replay_mode") == "frozen_state_cost_replay":
            if parity.get("status") != "PASS":
                parity_failures.append({"unit": key, "status": parity.get("status")})

    if smoke_only:
        phase_status = "INCOMPLETE" if not failures else "BLOCKED"
        detail = "" if not failures else f"Smoke pilot failed: {failures}"
    elif failures:
        phase_status = "INCOMPLETE"
        detail = f"Streaming study is incomplete after {len(completed)} valid workers; failures are preserved."
    elif parity_failures:
        phase_status = "INCONCLUSIVE"
        detail = f"All workers completed but {len(parity_failures)} persistent-output parity checks failed."
    else:
        phase_status = "EXPLORATORY"
        detail = ""

    _phase(
        state,
        "streaming_feasibility",
        phase_status,
        detail,
        design_fingerprint=design["design_fingerprint"],
        completed_process_units=len(completed),
        planned_process_units=(len(scheduled) + len(records) if smoke_only else expected_full),
        quality_status=("VALIDATED_REFERENCE" if not failures and not parity_failures else "INCOMPLETE"),
        timing_status=("EXPLORATORY" if not failures else "INCOMPLETE"),
        persistent_parity_failures=parity_failures,
        wddm_expected=True, nsight_systems_available=bool(nsight["nsys"]),
        smoke_only=smoke_only,
        failures=failures,
    )
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["streaming_feasibility"] = {
        "status": phase_status,
        "design_fingerprint": design["design_fingerprint"],
        "completed_process_units": len(completed),
        "planned_process_units": (len(scheduled) + len(records)
                                  if smoke_only else expected_full),
        "failures": failures
    }

    atomic_write_json(metadata_path, metadata)
    # Rebuild summary data and figure metadata without launching additional worker units.
    main_summary_path = exp_dir / "reports" / "results_summary.json"

    if main_summary_path.is_file():
        from .reporting import build_streaming_feasibility_report
        report = build_streaming_feasibility_report(exp_dir, state["phases"]["streaming_feasibility"])
        report_code = 0
        run_summary_path = exp_dir / "checkpoints" / "run_summary.json"

        if run_summary_path.is_file():
            run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
            run_summary["phases"] = state.get("phases", {})
            run_summary.setdefault("report", {})["streaming_feasibility"] = report

            atomic_write_json(run_summary_path, run_summary)
    else:
        report_code, report = report_only(experiment_id)

    result = {
        "experiment_id": experiment_id, "status": phase_status,
        "completed_process_units": len(completed),
        "planned_process_units": (len(scheduled) + len(records) if smoke_only else expected_full),
        "reused_process_units": reused_units,
        "persistent_parity_failures": parity_failures, "failures": failures,
        "streaming_summary": str((exp_dir / "reports" / "results_summary.json").resolve()),
        "report": report.get("report", str(main_summary_path.resolve())), "smoke_only": smoke_only
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if not failures and (smoke_only or phase_status == "EXPLORATORY") and report_code == 0 else 2), result
