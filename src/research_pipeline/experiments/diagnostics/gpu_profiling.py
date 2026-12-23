import json
from pathlib import Path
from typing import Any

import numpy as np

from ...core.config import read_yaml_mapping as load_yaml
from ...core.checkpoints import phase as _phase, write_state as _write_state
from ...core.io import atomic_write_json, sha256_file, utc_now
from ...core.provenance import fingerprint as _fingerprint
from ...core.regions import region_dict as _region_dict
from ...core.reporting import report_only
from ...core.runtime import DATASET_MANIFEST_PATH, ROOT
from ...core.worker_execution import launch_unit as _launch_unit, process_class as _process_class
from ...data.catalog import profile_input_files, resolve_path, validate_dataset
from ...data.geometry import spatial_candidate_regions
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...publication.reporting_common import collect_units as _collect_units


def extend_gpu_profiling(experiment_id: str, additional_replicates: int = 2) -> tuple[int, dict]:
    """Add deterministic, order-randomized GPU profile replicates to a saved run."""

    if additional_replicates < 1:
        raise ValueError("additional_replicates must be positive")

    exp_dir = ROOT / "results" / experiment_id

    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment not found: {experiment_id}")

    metadata = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))

    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config_path = exp_dir / "config.yaml"
    config = load_yaml(config_path)

    if sha256_file(config_path) != metadata.get("config_sha256"):
        raise ValueError("Saved experiment configuration hash does not match its metadata")

    dataset = metadata.get("dataset", {}).get("manifest_entry")
    current_manifest = load_yaml(DATASET_MANIFEST_PATH)
    current_dataset = current_manifest["datasets"][config["dataset_id"]]

    if not isinstance(dataset, dict):
        dataset = current_dataset

    semantic_fields = (
        "scene_id",
        "sequence_id",
        "split",
        "frames",
        "resolution",
        "inputs",
        "reference_pattern", "reference_kind", "motion_vector_pattern",
        "motion_vector_channels", "color_space", "independent_reference_available"
    )
    changed_dataset_fields = [
        field
        for field in semantic_fields
        if dataset.get(field) != current_dataset.get(field)
    ]

    for field in ("input_dir", "input_manifest"):
        if resolve_path(ROOT, dataset[field]) != resolve_path(ROOT, current_dataset[field]):
            changed_dataset_fields.append(field)

    if changed_dataset_fields:
        raise ValueError(
            "The configured dataset entry changed since this experiment: "
            f"{changed_dataset_fields}"
        )

    current_dataset_manifest_sha256 = sha256_file(DATASET_MANIFEST_PATH)

    frame = int(config["gpu_profile"]["frame"])
    dataset_validation = validate_dataset(ROOT, dataset, [frame])

    if dataset_validation.get("status") != "VALID":
        raise ValueError(f"Profile frame did not validate: {dataset_validation.get('errors')}")

    # Confirm the exact frame used by the additional measurements is unchanged
    # from the original experiment. Only those frame inputs are rehashed here;
    # the full sequence remains covered by the initial experiment manifest.
    profile_paths = profile_input_files(ROOT, dataset, frame)
    profile_input_hashes = {
        str(path.resolve()): sha256_file(path)
        for path in profile_paths
    }
    original_input_hashes = metadata.get("input_hashes", {})
    changed_inputs = [
        path
        for path, digest in profile_input_hashes.items()
        if original_input_hashes.get(path) != digest
    ]

    if changed_inputs:
        raise ValueError(f"Profile-frame inputs differ from the original experiment: {changed_inputs}")

    worker = ROOT / "src" / "research_pipeline" / "workers/profile.py"
    implementation = oidn_implementation_record()
    oidn_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    dependency_paths = [
        ROOT / "src" / "research_pipeline" / name
        for name in ("data/geometry.py", "core/io.py", "analysis/metrics.py")
    ]
    runtime_paths = [
        *(
            oidn_dir / name
            for name in (
                "OpenImageDenoise.dll",
                "OpenImageDenoise_device_cuda.dll",
            )
        ),
        *dependency_paths
    ]
    # native.py contributes input parsing and nvidia-smi snapshots outside the
    # execute interval; record its new hash but do not mistake telemetry changes
    # for a change to the OIDN execution implementation.
    native_path = ROOT / "src" / "research_pipeline" / "denoising/native_runtime.py"
    implementation_path = Path(implementation["path"])
    required_paths = [
        worker, *runtime_paths, implementation_path, native_path,
        ROOT / "src" / "research_pipeline" / "cli.py",
        *(
            ROOT / "src" / "research_pipeline" / "core" / name
            for name in (
                "checkpoints.py",
                "provenance.py",
                "regions.py",
                "reporting.py",
                "runtime.py",
                "worker_execution.py",
            )
        ),
    ]
    current_required_hashes = {
        str(path.resolve()): sha256_file(path)
        for path in required_paths
    }
    original_source_hashes = metadata.get("source_hashes", {})
    changed_sources = [
        str(path.resolve())
        for path in [*runtime_paths, implementation_path]
        for digest in [sha256_file(path)]
        if original_source_hashes.get(str(path.resolve())) != digest
    ]

    if changed_sources:
        raise ValueError(
            f"OIDN runtime, implementation, or profile-worker dependencies changed since the original experiment: {changed_sources}",
        )

    state_path = exp_dir / "checkpoints" / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    _existing_profiles, _policies, _oracles, _halos, _invalid = _collect_units(exp_dir)
    configured_replicates = int(config["gpu_profile"]["replicates_per_case"])
    first_new_replicate = configured_replicates + 1
    final_new_replicate = configured_replicates + additional_replicates

    width, height = map(int, dataset["resolution"])
    alignment = int(config["oidn"]["expected_tile_alignment"])
    halo = int(config["regions"]["halo_each_side"])
    region_counts = list(map(int, config["gpu_profile"]["region_counts"]))
    profile_sizes = list(map(
        int,
        config["gpu_profile"].get(
            "profile_crop_sizes",
            [config["regions"]["crop_width"]],
        ),
    ))
    profile_regions = {}

    for size in profile_sizes:
        core_size = size - 2 * halo
        max_x = max(0, (width - size) // alignment * alignment)
        max_y = max(0, (height - size) // alignment * alignment)
        columns = min(int(config["regions"]["grid_columns"]), max_x // core_size + 1)
        rows = min(int(config["regions"]["grid_rows"]), max_y // core_size + 1)
        profile_regions[size] = spatial_candidate_regions(width, height, size, size, halo, alignment, columns, rows)

    batch_seed = int(config["seed"]) + 1_900_001
    batch_id = _fingerprint({
        "experiment_id": experiment_id,
        "replicates": [first_new_replicate, final_new_replicate],
        "seed": batch_seed,
    })[:12]
    profile_specs = []

    for replicate in range(first_new_replicate, final_new_replicate + 1):
        profile_specs.append(("full_frame", replicate, [], None, None))

        for size in profile_sizes:
            candidates = profile_regions[size]

            for count in region_counts:
                if count < 1 or count > len(candidates):
                    continue

                subset_seed = int(config["seed"]) + replicate * 100_003 + size * 101 + count

                if count == len(candidates):
                    selected = list(candidates)
                elif config["gpu_profile"].get("randomized_subsets", True):
                    sampler = np.random.default_rng(subset_seed)
                    chosen = set(map(int, sampler.choice(
                        [region.region_id for region in candidates],
                        size=count,
                        replace=False,
                    )))
                    selected = [region for region in candidates if region.region_id in chosen]
                else:
                    selected = candidates[:count]

                case_id = f"roi{count}" if len(profile_sizes) == 1 else f"roi{count}_s{size}"
                profile_specs.append((case_id, replicate, selected, size, subset_seed))

    order_rng = np.random.default_rng(batch_seed)
    order_rng.shuffle(profile_specs)
    extension_log_path = exp_dir / "checkpoints" / "gpu_profile_extensions.json"
    extension_log: dict[str, Any] = (
        json.loads(extension_log_path.read_text(encoding="utf-8"))
        if extension_log_path.is_file()
        else {"schema": "research_gpu_profile_extensions_v1", "batches": []}
    )
    stored_batches = extension_log.get("batches")
    batches: list[dict[str, Any]] = []

    if isinstance(stored_batches, list):
        batches.extend(item for item in stored_batches if isinstance(item, dict))

    extension_log["batches"] = batches

    batch_log: dict[str, Any] | None = next(
        (item for item in batches if isinstance(item, dict) and item.get("batch_id") == batch_id),
        None,
    )

    if batch_log is None:
        new_batch: dict[str, Any] = {"batch_id": batch_id}
        batches.append(new_batch)
        batch_log = new_batch

    batch_log.update({
        "status": "RUNNING", "seed": batch_seed,
        "additional_replicates": additional_replicates,
        "randomized_process_order": True,
        "warmup_groups": int(config["gpu_profile"]["warmup_groups"]),
        "measured_groups": int(config["gpu_profile"]["measured_groups"]),
        "worker_source_sha256": current_required_hashes[str(worker.resolve())],
        "source_sha256": current_required_hashes,
        "native_source_changed_since_base": (
            original_source_hashes.get(str(native_path.resolve()))
            != current_required_hashes[str(native_path.resolve())]
        ),
        "original_dataset_manifest_sha256": metadata.get("dataset_manifest_sha256"),
        "current_dataset_manifest_sha256": current_dataset_manifest_sha256,
        "profile_input_sha256": profile_input_hashes,
        "job_order": [], "started_utc": batch_log.get("started_utc", utc_now()),
        "resumed_utc": utc_now() if batch_log.get("status") != "RUNNING" else None
    })

    atomic_write_json(extension_log_path, extension_log)

    successful = 0
    failed_units = []

    for order_index, (case_id, replicate, regions, size, subset_seed) in enumerate(profile_specs):
        unit_key = f"{case_id}_rep{replicate}"
        job = {
            "schema": "research_profile_job_v1", "oidn_implementation": implementation,
            "binary_dir": str(oidn_dir), "input_dir": str(resolve_path(ROOT, dataset["input_dir"])),
            "input_patterns": dataset["inputs"],
            "reference_pattern": dataset.get("reference_pattern", dataset.get("proxy_reference")),
            "reference_kind": dataset["reference_kind"],
            "independent_reference_available": dataset_validation["independent_reference_available"],
            "frame": frame, "resolution": dataset["resolution"], "case_id": case_id,
            "replicate": replicate, "regions": [_region_dict(region) for region in regions],
            "profile_crop_size": size,
            "tile_alignment": alignment, "tile_overlap": int(config["oidn"]["expected_tile_overlap"]),
            "halo_each_side": halo,
            "warmup_groups": int(config["gpu_profile"]["warmup_groups"]),
            "measured_groups": int(config["gpu_profile"]["measured_groups"]),
            "save_outputs": False, "profile_extension_batch_id": batch_id,
            "profile_execution_order_index": order_index, "profile_subset_seed": subset_seed,
        }
        payload = {
            "experiment_fingerprint": metadata["fingerprint"],
            "base_config_sha256": metadata["config_sha256"],
            "profile_input_sha256": profile_input_hashes,
            "required_source_sha256": current_required_hashes,
            "batch_id": batch_id, "order_index": order_index,
            "subset_seed": subset_seed
        }
        job_order = batch_log.get("job_order")

        if not isinstance(job_order, list):
            job_order = []
            batch_log["job_order"] = job_order

        job_order.append({
            "order_index": order_index, "unit_key": unit_key,
            "case_id": case_id, "replicate": replicate,
            "profile_crop_size": size, "subset_seed": subset_seed,
            "region_ids": [region.region_id for region in regions]
        })
        record, info = _launch_unit(exp_dir, state, "gpu_profiling", unit_key, worker, job, payload, force=False)

        if record is None:
            failed_units.append({
                "unit_key": unit_key,
                "attempt_id": info.get("attempt", {}).get("attempt_id"),
                "failure": info.get("attempt", {}).get("failure")
            })
        else:
            successful += 1

        batch_log["completed_units"] = successful
        batch_log["failed_units"] = failed_units

        atomic_write_json(extension_log_path, extension_log)

    all_profile_records, _p, _o, _h, invalid_attempts = _collect_units(exp_dir)
    environments = sorted({_process_class(record) for record in all_profile_records})
    expected_cases = 1 + sum(
        1
        for size in profile_sizes
        for count in region_counts
        if 1 <= count <= len(profile_regions[size])
    )
    expected_total = expected_cases * final_new_replicate
    complete_total = len(all_profile_records)
    integrity = not failed_units and complete_total == expected_total
    timing_exploratory = any(value != "NO_EXTERNAL_COMPUTE_PIDS_OBSERVED_NOT_EXCLUSIVITY_PROOF" for value in environments)
    phase_status = "EXPLORATORY" if integrity and timing_exploratory else "PASS" if integrity else "INCOMPLETE"
    _phase(state, "gpu_profiling", phase_status, "",
        process_replicates_per_case=final_new_replicate, environments=environments,
        randomized_extension_batch=batch_id, invalid_attempts=invalid_attempts)
    batch_log.update({
        "status": "COMPLETE" if not failed_units else "PARTIAL",
        "finished_utc": utc_now(), "completed_units": successful,
        "failed_units": failed_units, "expected_units": len(profile_specs),
        "aggregate_profile_records": complete_total,
        "phase_status": phase_status
    })

    atomic_write_json(extension_log_path, extension_log)
    _write_state(state_path, state)

    code, report_result = report_only(experiment_id)
    summary = {
        "experiment_id": experiment_id, "status": phase_status,
        "batch_id": batch_id, "additional_units_completed": successful,
        "additional_units_expected": len(profile_specs),
        "profile_processes_total": complete_total,
        "profile_processes_expected": expected_total,
        "phase_status": phase_status, "environments": environments,
        "failed_units": failed_units, "report": report_result
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return (0 if integrity and code == 0 else 2), summary
