import csv
import json
import os
import random
import shutil
from pathlib import Path

from ...data.catalog import load_yaml
from ...core.io import atomic_write_json, sha256_file
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir

from ...core.checkpoints import phase as _phase, valid_attempt as _valid_attempt, write_state as _write_state
from ...core.provenance import fingerprint as _fingerprint, utc_now
from ...core.worker_execution import launch_unit as _launch_unit


ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = ROOT / "configs"
MANIFEST_PATH = ROOT / "datasets" / "manifest.yaml"


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _latest_valid_source(
    state: dict,
    phase: str,
    dataset_id: str,
    sequence_id: str,
    valid_attempt,
) -> tuple[dict, dict, dict, Path]:
    prefix = f"{phase}:{dataset_id}_{sequence_id}_"
    matches = []

    for key, unit in state.get("units", {}).items():
        if not key.startswith(prefix):
            continue

        for attempt in reversed(unit.get("attempts", [])):
            if not valid_attempt(attempt, attempt.get("fingerprint", "")):
                continue

            record_path = Path(attempt["record_path"])
            record = json.loads(record_path.read_text(encoding="utf-8"))

            if record.get("status") != "COMPLETE":
                continue

            job_path = Path(attempt["attempt_dir"]) / "job.json"

            if not job_path.is_file():
                continue

            job = json.loads(job_path.read_text(encoding="utf-8"))
            matches.append((record, job, attempt, record_path.parent))
            break

    if not matches:
        raise ValueError(f"No hash-valid {phase} checkpoint for {dataset_id}/{sequence_id}")

    matches.sort(key=lambda item: str(item[0].get("captured_utc", "")))
    return matches[-1]


def _parse_ids(value: str) -> list[int]:
    return [int(token) for token in str(value or "").split(";") if token.strip()]


def _cuda_runtime_path() -> Path:
    configured = os.environ.get("RESEARCH_CUDART_DLL")

    if configured:
        candidate = Path(configured).expanduser().resolve()

        if not candidate.is_file():
            raise FileNotFoundError(f"RESEARCH_CUDART_DLL does not exist: {candidate}")

        return candidate

    nvcc = shutil.which("nvcc")
    candidates = []

    if nvcc:
        cuda_root = Path(nvcc).resolve().parent.parent
        candidates.extend((cuda_root / "bin" / "x64").glob("cudart64_*.dll"))

    candidates = sorted(candidates, key=lambda p: p.name, reverse=True)

    if not candidates:
        raise FileNotFoundError("CUDA runtime cudart64_*.dll not found next to the configured nvcc")

    return candidates[0]


def _load_source_design(
    exp_dir: Path,
    state: dict,
    quality_design: dict,
    study_config: dict,
    valid_attempt,
) -> tuple[list[dict], dict]:
    source_entries = quality_design.get("scene_trajectory_geometry_and_shared_states", [])
    source_by_pair = {
        (str(item.get("dataset_id")), str(item.get("sequence_id"))): item
        for item in source_entries
    }
    manifest = load_yaml(MANIFEST_PATH).get("datasets", {})
    all_trajectories = []
    source_paths: list[Path] = [
        exp_dir / "checkpoints" / "quality_limit_validation_design.json",
        exp_dir / "checkpoints" / "denoiser_error_decomposition_design.json",
        MANIFEST_PATH,
    ]
    source_paths = [path for path in source_paths if path.is_file()]

    for (dataset_id, sequence_id), q_design in sorted(source_by_pair.items()):
        registered = manifest.get(dataset_id)

        if not registered or str(registered.get("sequence_id")) != sequence_id:
            raise ValueError(
                f"The quality checkpoint is not registered in the dataset manifest: {dataset_id}/{sequence_id}",
            )

        q_record, q_job, q_attempt, q_dir = _latest_valid_source(
            state,
            "quality_limit_validation",
            dataset_id,
            sequence_id,
            valid_attempt,
        )

        if (
            q_record.get("cache_state_hashes_valid") is not True
            or q_record.get("reference_integrity_status")
            != "VALIDATED_MEAN_EQUALS_SEED_AVERAGE"
        ):
            raise ValueError(f"Quality source failed reference/cache validation for {dataset_id}/{sequence_id}")

        d_record, d_job, d_attempt, d_dir = _latest_valid_source(
            state,
            "denoiser_error_decomposition",
            dataset_id,
            sequence_id,
            valid_attempt,
        )

        if (
            d_record.get("anchor_validation", {}).get("status") != "MATCHED"
            or d_record.get("quality_design_fingerprint")
            != q_record.get("design_fingerprint")
        ):
            raise ValueError(
                "Denoiser decomposition source is not anchored to the quality checkpoint "
                f"for {dataset_id}/{sequence_id}",
            )

        q_state_path = q_dir / "quality_limit_state_metrics.csv"
        q_region_path = q_dir / "quality_limit_region_metrics.csv"
        decomposition_outputs = d_record.get("saved_outputs", [])

        if isinstance(decomposition_outputs, str):
            decomposition_outputs = [decomposition_outputs]

        fullpatch_path = next(
            (
                Path(path)
                for path in decomposition_outputs
                if Path(path).name == "denoiser_fullpatch_region_metrics.csv"
            ),
            None,
        )

        if fullpatch_path is None:
            raise FileNotFoundError(f"Missing FullRUN core-metric output for {dataset_id}/{sequence_id}")

        if not all(path.is_file() for path in (q_state_path, q_region_path, fullpatch_path)):
            raise FileNotFoundError(f"Missing hash-valid quality source artifacts for {dataset_id}/{sequence_id}")

        for path, attempt in ((q_state_path, q_attempt), (q_region_path, q_attempt), (fullpatch_path, d_attempt)):
            if attempt.get("artifact_sha256", {}).get(str(path.resolve())) != sha256_file(path):
                raise ValueError(f"Source artifact hash mismatch: {path}")

        q_state = _read_rows(q_state_path)
        q_regions = _read_rows(q_region_path)
        fullpatch_rows = _read_rows(fullpatch_path)
        frame = int(study_config["sampling"]["frame"])
        schedule = str(study_config["sampling"]["state_schedule"])
        reference_variant = str(study_config["sampling"]["reference_variant"])
        coverage_set = str(study_config["sampling"]["coverage_set"])
        select_halo = int(study_config["sampling"]["selection_halo_each_side_pixels"])
        budgets = list(map(int, study_config["geometry"]["budgets_regions"]))
        selection_rows = {}

        for budget in budgets:
            found = [row for row in q_state if row.get("frame") == str(frame)
                     and row.get("state_schedule") == schedule
                     and row.get("reference_variant") == reference_variant
                     and row.get("halo_each_side_pixels") == str(select_halo)
                     and row.get("coverage_set") == coverage_set
                     and row.get("budget_regions") == str(budget)
                     and row.get("policy") == study_config["sampling"]["selection_policy"]]

            if len(found) != 1:
                raise ValueError(
                    "Expected one validated oracle selection for "
                    f"{dataset_id}/{sequence_id}/K={budget}; found {len(found)}",
                )

            selection_rows[budget] = found[0]

        state_hashes = {str(row["state_sha256"]) for row in selection_rows.values()}

        if len(state_hashes) != 1:
            raise ValueError(f"Budget selections do not share one cache state for {dataset_id}/{sequence_id}")

        state_hash = next(iter(state_hashes))
        reuse_rows = [row for row in q_state if row.get("frame") == str(frame)
                      and row.get("state_schedule") == schedule and row.get("state_sha256") == state_hash
                      and row.get("reference_variant") == reference_variant
                      and row.get("halo_each_side_pixels") == str(select_halo)
                      and row.get("coverage_set") == coverage_set
                      and row.get("budget_regions") == "1" and row.get("policy") == "AlwaysReuse"]

        if len(reuse_rows) != 1:
            raise ValueError(
                f"Expected one REUSE quality baseline for {dataset_id}/{sequence_id}; found {len(reuse_rows)}",
            )

        reuse_row = reuse_rows[0]
        width, height = map(int, registered["resolution"])
        input_paths = {key: (ROOT / registered["input_dir"] / registered["inputs"][key].format(frame=frame)).resolve()
                       for key in ("color", "albedo", "normal")}
        # Dataset paths may be rooted outside the repo's relative path namespace only when registered absolute.
        input_dir = Path(q_job["input_dir"])
        input_paths = {key: (input_dir / q_job["input_patterns"][key].format(frame=frame)).resolve()
                       for key in ("color", "albedo", "normal")}
        frame_roles = (q_job.get("input_sha256_by_frame") or {}).get(str(frame), {})
        input_hashes = {}

        for role, path in input_paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing input for GPU cost validation: {path}")

            digest = sha256_file(path)
            expected = frame_roles.get(role)

            if expected and expected != digest:
                raise ValueError(f"Hash-invalid input {role}: {path}")

            input_hashes[role] = digest

        reference_entry = next(item for item in q_job["reference_variants"] if item.get("id") == reference_variant)
        reference_info = reference_entry["frames"][str(frame)]
        reference_path = Path(reference_info["path"])

        if not reference_path.is_file() or sha256_file(reference_path) != reference_info["sha256"]:
            raise ValueError(f"Independent PathTracer reference is missing or hash-invalid: {reference_path}")

        geometry_rows = _read_rows(q_dir / "quality_limit_geometry.csv")
        geometry_by_halo: dict[int, dict[int, dict]] = {}

        for halo in map(int, study_config["geometry"]["halo_each_side_pixels"]):
            selected_geometry = [row for row in geometry_rows if row.get("frame") in (None, "")
                                 and row.get("halo_each_side_pixels") == str(halo)
                                 and row.get("coverage_set") == coverage_set]
            # The geometry table is trajectory-specific but contains rows for multiple coverage sets.
            if not selected_geometry:
                selected_geometry = [row for row in geometry_rows
                                     if row.get("halo_each_side_pixels") == str(halo)
                                     and row.get("coverage_set") == coverage_set]

            geometry_by_halo[halo] = {int(row["region_id"]): {
                "region_id": int(row["region_id"]),
                "input_rect": [int(row[k]) for k in ("input_x", "input_y", "input_width", "input_height")],
                "core_rect": [int(row[k]) for k in ("core_x", "core_y", "core_width", "core_height")],
                "input_context_pixels": int(row["input_width"]) * int(row["input_height"]),
                "core_pixels": int(row["core_width"]) * int(row["core_height"]),
            } for row in selected_geometry}

            if not geometry_by_halo[halo]:
                raise ValueError(f"No frozen {halo}px geometry found for {dataset_id}/{sequence_id}")

        quality_by_budget = {}

        for budget, selection in selection_rows.items():
            ids = _parse_ids(selection["selected_region_ids"])

            if len(ids) != budget or len(ids) != len(set(ids)):
                raise ValueError(f"Oracle selected region count violates K={budget}: {dataset_id}/{sequence_id}")

            if any(region_id not in geometry_by_halo[select_halo] for region_id in ids):
                raise ValueError(f"Oracle selected a region outside the frozen full-grid geometry")

            state_row_hash = str(selection["state_sha256"])
            reuse_mse = float(reuse_row["E_REUSE_MSE"])
            total_pixels = width * height
            q_entries: dict[int, dict] = {}
            fullpatch_lookup = {}

            for row in fullpatch_rows:
                if row.get("frame") == str(frame) and row.get("reference_variant") == reference_variant:
                    fullpatch_lookup[int(row["region_id"])] = row

            for halo in map(int, study_config["geometry"]["halo_each_side_pixels"]):
                regional_delta = 0.0
                fullpatch_delta = 0.0
                input_context = 0

                for region_id in ids:
                    region_rows = [
                        row
                        for row in q_regions
                        if row.get("frame") == str(frame)
                        and row.get("state_schedule") == schedule
                        and row.get("state_sha256") == state_row_hash
                        and row.get("reference_variant") == reference_variant
                        and row.get("halo_each_side_pixels") == str(halo)
                        and row.get("coverage_set") == coverage_set
                        and row.get("region_id") == str(region_id)
                    ]

                    if len(region_rows) != 1:
                        raise ValueError(f"Missing paired regional quality metric for h={halo}, region={region_id}")

                    region_row = region_rows[0]
                    core_pixels = int(region_row["core_width"]) * int(region_row["core_height"])
                    reuse_region = float(region_row["reuse_region_MSE"])
                    # Weight each core's change by its area before combining it
                    # with the full-frame reuse baseline.
                    regional_delta += (
                        core_pixels
                        * (float(region_row["run_region_MSE"]) - reuse_region)
                        / total_pixels
                    )
                    fullpatch_row = fullpatch_lookup.get(region_id)

                    if not fullpatch_row:
                        raise ValueError(f"Missing validated FullRUN core metric for region {region_id}")

                    fullpatch_delta += (
                        core_pixels
                        * (float(fullpatch_row["fullpatch_core_MSE"]) - reuse_region)
                        / total_pixels
                    )
                    input_context += int(region_row["input_width"]) * int(region_row["input_height"])

                e_regional = reuse_mse + regional_delta
                e_fullpatch = reuse_mse + fullpatch_delta
                q_entries[halo] = {
                    "E_REUSE_MSE": reuse_mse,
                    "E_FULLRUN_MSE": float(reuse_row["E_FULLRUN_MSE"]),
                    "E_FULLPATCH_MSE": e_fullpatch,
                    "E_REGIONAL_MSE": e_regional,
                    "D_REGIONAL_MSE": e_regional - e_fullpatch,
                    "regional_minus_fullrun_MSE": e_regional - float(reuse_row["E_FULLRUN_MSE"]),
                    "updated_core_pixel_fraction": (
                        sum(
                            geometry_by_halo[halo][region_id]["core_pixels"]
                            for region_id in ids
                        )
                        / total_pixels
                    ),
                    "input_context_pixels": input_context,
                    "context_input_pixel_ratio_to_full_frame": input_context / total_pixels,
                    "quality_source": "hash-validated independent PathTracer reference; paired existing quality and FullRUN core metrics",
                }

            quality_by_budget[str(budget)] = {
                "selected_region_ids": ids,
                "selection_state_sha256": state_row_hash,
                "selection_source": "one-step ClairvoyantOracleAtMostK on Regional OIDN halo 48; offline diagnostic only",
                "by_halo": {str(k): v for k, v in q_entries.items()}
            }

        geometry_source_path = q_dir / "quality_limit_geometry.csv"
        source_paths.extend([
            q_state_path, q_region_path, fullpatch_path, geometry_source_path,
            Path(q_record["saved_outputs"][0]) if isinstance(q_record.get("saved_outputs"), list)
            else q_state_path, reference_path, *input_paths.values()
        ])
        all_trajectories.append({
            "dataset_id": dataset_id, "scene_id": str(registered["scene_id"]),
            "sequence_id": sequence_id, "split": str(registered.get("split", "unknown")),
            "resolution": [width, height], "frame": frame, "state_schedule": schedule,
            "state_sha256": state_hash, "reference_variant": reference_variant,
            "reference_path": str(reference_path.resolve()), "reference_sha256": sha256_file(reference_path),
            "input_paths": {key: str(path.resolve()) for key, path in input_paths.items()},
            "input_sha256": input_hashes, "quality_by_budget": quality_by_budget,
            "geometry_by_halo": {str(halo): list(regions_by_id.values())
                                 for halo, regions_by_id in geometry_by_halo.items()},
            "quality_source_artifacts": {
                "state_metrics_csv": str(q_state_path.resolve()),
                "region_metrics_csv": str(q_region_path.resolve()),
                "fullpatch_core_metrics_csv": str(fullpatch_path.resolve()),
                "geometry_csv": str(geometry_source_path.resolve())
            },
            "quality_source_sha256": {str(path.resolve()): sha256_file(path)
                                      for path in (q_state_path, q_region_path, fullpatch_path, geometry_source_path)},
            "quality_checkpoint_attempt_id": q_attempt["attempt_id"],
            "decomposition_checkpoint_attempt_id": d_attempt["attempt_id"],
            "independent_reference_quality_validation": "VALIDATED_REFERENCE",
        })

    selected_scenes = set(map(str, study_config["sampling"]["scene_ids"]))

    if {item["scene_id"] for item in all_trajectories} != selected_scenes or len(all_trajectories) != 6:
        raise ValueError(
            "GPU cost validation requires all six validated trajectories across Arcade, Bunny, and CornellBox",
        )

    return all_trajectories, {str(path.resolve()): sha256_file(path) for path in source_paths if path.is_file()}


def run_gpu_cost_validation(
    experiment_id: str,
    force: bool = False,
    smoke_only: bool = False,
) -> tuple[int, dict]:
    """Run/resume the paired, process-replicated OIDN cost study through research.py."""
    from ...core.reporting import report_only

    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    state = json.loads(state_path.read_text(encoding="utf-8"))
    required_phases = ("quality_limit_validation", "denoiser_error_decomposition")

    for phase_name in required_phases:
        if state.get("phases", {}).get(phase_name, {}).get("status") != "VALIDATED_REFERENCE":
            raise ValueError(f"GPU cost validation requires {phase_name}=VALIDATED_REFERENCE")

    quality_design_path = exp_dir / "checkpoints" / "quality_limit_validation_design.json"

    if not quality_design_path.is_file():
        raise FileNotFoundError(f"Missing frozen quality design: {quality_design_path}")

    quality_design = json.loads(quality_design_path.read_text(encoding="utf-8"))
    study_config_path = CONFIG_DIR / "validation" / "gpu_cost.yaml"
    study_config = load_yaml(study_config_path)
    base_config = load_yaml(exp_dir / "config.yaml")
    trajectories, quality_source_hashes = _load_source_design(
        exp_dir,
        state,
        quality_design,
        study_config,
        _valid_attempt,
    )
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(base_config["oidn"].get("binary_dir"), ROOT)
    cudart_path = _cuda_runtime_path()
    required_files = [
        binary_dir / "OpenImageDenoise.dll",
        binary_dir / "OpenImageDenoise_device_cuda.dll", cudart_path
    ]

    if any(not path.is_file() for path in required_files):
        raise FileNotFoundError("The frozen OIDN/CUDA runtime files are not all available")

    runtime_hashes = {path.name: sha256_file(path) for path in required_files}
    worker = ROOT / "src" / "research_pipeline" / "workers/gpu_cost.py"
    reporting_source = ROOT / "src" / "research_pipeline" / "experiments/diagnostics/gpu_cost_reporting.py"
    design = {
        "schema": "research_gpu_cost_validation_design_v1",
        "status": "FROZEN_BEFORE_GPU_MEASUREMENT",
        "frozen_utc": utc_now(), "experiment_id": experiment_id,
        "base_experiment_fingerprint": metadata.get("fingerprint"),
        "quality_design_fingerprint": quality_design.get("design_fingerprint"),
        "study_config_path": str(study_config_path.resolve()),
        "study_config_sha256": sha256_file(study_config_path), "configuration": study_config,
        "source_artifact_sha256": quality_source_hashes,
        "runtime_source_sha256": {
            **{str(path.resolve()): sha256_file(path) for path in required_files},
            implementation["path"]: implementation["sha256"]
        },
        "gpu_cost_worker_sha256": sha256_file(worker),
        "gpu_cost_study_sha256": sha256_file(Path(__file__).resolve()),
        "report_builder_sha256": sha256_file(reporting_source) if reporting_source.is_file() else None,
        "cuda_stream_event_method": {
            "api": "OIDN oidnNewCUDADevice(deviceIDs, streams, 1)",
            "stream": "CUDA runtime stream created with cudaStreamNonBlocking; CUDA events are recorded on that exact stream",
            "execution": "Existing OIDN 2.5.1 RT CUDA path; sequential filter execution and one OIDN device sync per group",
            "numerical_parity_required": True,
        },
        'timing_scope': (
            'six validated trajectories, frame 33, fixed full-grid 160x160 cores; halo-48 offline '
            'oracle selections are held identical for h48/h96; FullRUN is a shared per-trajectory '
            'timing reference'
        ),
        "trajectories": trajectories,
        "gpu_tools": {
            "nsys": shutil.which("nsys"), "ncu": shutil.which("ncu"), "nvcc": shutil.which("nvcc")
        },
    }
    fingerprint_payload = {
        key: value
        for key, value in design.items()
        if key not in {"frozen_utc", "source_artifact_sha256"}
    }
    design["design_fingerprint"] = _fingerprint(fingerprint_payload)
    design_path = exp_dir / "checkpoints" / "gpu_cost_validation_design.json"
    persist_design = True

    if design_path.is_file():
        existing = json.loads(design_path.read_text(encoding="utf-8"))

        if existing.get("design_fingerprint") != design["design_fingerprint"]:
            has_valid = any(
                key.startswith("gpu_cost_validation:")
                and any(
                    _valid_attempt(attempt, attempt.get("fingerprint", ""))
                    for attempt in unit.get("attempts", [])
                )
                for key, unit in state.get("units", {}).items()
            )

            if has_valid:
                measurement_contract_keys = (
                    "quality_design_fingerprint", "study_config_sha256", "configuration",
                    "source_artifact_sha256", "runtime_source_sha256", "gpu_cost_worker_sha256",
                    "cuda_stream_event_method", "timing_scope", "trajectories", "gpu_tools"
                )

                if not all(
                    existing.get(key) == design.get(key)
                    for key in measurement_contract_keys
                ):
                    raise ValueError("Frozen GPU measurement contract changed after a valid worker; use a new experiment ID")
                # Reporting/orchestration source edits do not change the already frozen inputs,
                # geometry, selections, or measurement worker. Keep the original design byte-for-byte.
                design = existing
                persist_design = False
            else:
                old_fingerprint = existing.get("design_fingerprint", "unknown")
                archive = (
                    exp_dir
                    / "checkpoints"
                    / f"gpu_cost_validation_design_{old_fingerprint[:12]}.json"
                )

                if not archive.exists():
                    atomic_write_json(archive, existing)

    if persist_design:
        atomic_write_json(design_path, design)

    base_job = {
        "experiment_id": experiment_id,
        "oidn_implementation": implementation,
        "binary_dir": str(binary_dir.resolve()),
        "cudart_path": str(cudart_path.resolve()),
        "cudart_sha256": runtime_hashes[cudart_path.name],
        "oidn_runtime_sha256": {
            name: runtime_hashes[name]
            for name in (
                "OpenImageDenoise.dll",
                "OpenImageDenoise_device_cuda.dll",
            )
        },
        "quality": int(base_config["oidn"].get("quality_enum", 6)),
        "input_scale": float(base_config["oidn"].get("input_scale", 1.0)),
        "cuda_device_id": 0,
        "cuda_stream_flags": 1,
        "warmup_groups_after_cold": int(study_config["execution"]["warmup_groups_after_cold"]),
        "measured_groups_per_timing_mode": int(study_config["execution"]["measured_groups_per_timing_mode"]),
        "require_default_stream_output_match": bool(study_config["execution"]["require_default_stream_output_match"]),
        "exploratory_utilization_threshold_percent": int(
            study_config["environment"]["gpu_utilization_exploratory_threshold_percent"]
        ),
        "reference_variant": study_config["sampling"]["reference_variant"],
        "state_schedule": study_config["sampling"]["state_schedule"],
        "quality_by_budget": {},
        "timeout_seconds": int(study_config["execution"]["timeout_seconds"]),
    }
    all_blocks = []

    for trajectory in trajectories:
        for replicate in range(1, int(study_config["execution"]["process_repetitions_per_case"]) + 1):
            choices = [{
                "variant": "FullRUN",
                "halo": None,
                "budget": 0,
                "regions": [],
            }]

            for budget in map(int, study_config["geometry"]["budgets_regions"]):
                selected_ids = trajectory["quality_by_budget"][str(budget)]["selected_region_ids"]

                for halo in map(int, study_config["geometry"]["halo_each_side_pixels"]):
                    geo = {
                        int(region["region_id"]): region
                        for region in trajectory["geometry_by_halo"][str(halo)]
                    }
                    choices.append({
                        "variant": f"RegionalOIDN_h{halo}_k{budget}",
                        "halo": halo,
                        "budget": budget,
                        "regions": [geo[region_id] for region_id in selected_ids],
                        "fixed_selection_source": trajectory["quality_by_budget"][str(budget)]["selection_source"]
                    })
            # One FullRUN and each regional alternative form a paired process block.
            random.Random(
                int(study_config["execution"]["random_order_seed"])
                + replicate
                + sum(map(ord, trajectory["sequence_id"])),
            ).shuffle(
                choices,
            )
            all_blocks.append((trajectory, replicate, choices))

    random.Random(int(study_config["execution"]["random_order_seed"])).shuffle(all_blocks)
    scheduled = []
    order_index = 0

    for trajectory, replicate, choices in all_blocks:
        for choice in choices:
            job = {
                **base_job,
                "dataset_id": trajectory["dataset_id"],
                "scene_id": trajectory["scene_id"],
                "sequence_id": trajectory["sequence_id"],
                "frame": int(trajectory["frame"]),
                "resolution": trajectory["resolution"],
                "state_sha256": trajectory["state_sha256"],
                "input_paths": trajectory["input_paths"],
                "input_sha256": trajectory["input_sha256"],
                "reference_path": trajectory["reference_path"],
                "reference_sha256": trajectory["reference_sha256"],
                "variant": choice["variant"],
                "halo_each_side_pixels": choice["halo"],
                "budget_regions": choice["budget"],
                "regions": choice["regions"],
                "fixed_selection_source": choice.get("fixed_selection_source"),
                "quality_by_budget": trajectory["quality_by_budget"],
                "replicate": replicate, "execution_order_index": order_index,
                "measurement_order_seed": (
                    int(study_config["execution"]["random_order_seed"])
                    + replicate
                    + order_index
                ),
                "design_fingerprint": design["design_fingerprint"],
            }
            fingerprint_payload = {
                "job": job,
                "design_fingerprint": design["design_fingerprint"],
                "source_sha256": {**quality_source_hashes, **runtime_hashes},
                "worker_sha256": sha256_file(worker),
            }
            unit_key = f"{trajectory['dataset_id']}_{trajectory['sequence_id']}_f{trajectory['frame']}_{choice['variant']}_rep{replicate:02d}"
            scheduled.append((unit_key, job, fingerprint_payload, trajectory, choice, replicate))
            order_index += 1

    if smoke_only:
        smoke_scenes = set(map(str, study_config["sampling"]["scene_ids"]))
        smoke_sequences = {str(trajectory["sequence_id"]) for trajectory in trajectories
                           if "cut" in str(trajectory["sequence_id"]).lower()}
        scheduled = [
            item
            for item in scheduled
            if item[3]["sequence_id"] in smoke_sequences
            and item[5] == 1
            and (
                item[4]["variant"] == "FullRUN"
                or (item[4]["budget"] == 1 and item[4]["halo"] in (48, 96))
            )
        ]

        if len({item[3]["scene_id"] for item in scheduled}) != len(smoke_scenes):
            raise ValueError("Smoke run requires a camera-cut trajectory in every configured scene")

    phase_status = "RUNNING"
    _phase(state, "gpu_cost_validation", phase_status,
        (
            'Starting '
            f"{('smoke' if smoke_only else 'full')}"
            ' CUDA-event paired benchmark: '
            f'{len(scheduled)}'
            ' process units; Nsight Systems availability='
            f"{shutil.which('nsys')}"
            '; WDDM/activity telemetry will determine timing validity.'
        ),
        design_fingerprint=design["design_fingerprint"], expected_process_units=len(scheduled),
        smoke_only=smoke_only, cost_measurement_status="PENDING")
    _write_state(state_path, state)
    completed, failures, reused = [], [], 0

    for index, (unit_key, job, fingerprint_payload, trajectory, choice, replicate) in enumerate(scheduled):
        record, info = _launch_unit(
            exp_dir,
            state,
            "gpu_cost_validation",
            unit_key,
            worker,
            job,
            fingerprint_payload,
            force,
        )

        if info.get("reused"):
            reused += 1

        if record is None:
            failures.append(
                {"unit": unit_key, "failure": info.get("attempt", {}).get("failure"), "returncode": info.get("attempt", {}).get("returncode")},
            )
            _phase(
                state,
                "gpu_cost_validation",
                "INCOMPLETE" if completed else "BLOCKED",
                f"Stopped after worker failure {len(failures)} at "
                f"{index + 1}/{len(scheduled)}; failure is preserved in the attempt log.",
                design_fingerprint=design["design_fingerprint"],
                completed_process_units=len(completed),
                expected_process_units=len(scheduled),
                failures=failures,
                stopped_at=unit_key,
            )
            _write_state(state_path, state)
            break

        if record.get("default_device_output_parity", {}).get("bitwise_equal") is not True:
            failures.append(
                {"unit": unit_key, "failure": "instrumented CUDA stream output differs from default OIDN runner"},
            )
            _phase(state, "gpu_cost_validation", "INCONCLUSIVE",
                f"Output parity gate failed at {unit_key}; later timed units were not launched.",
                design_fingerprint=design["design_fingerprint"], completed_process_units=len(completed) + 1,
                expected_process_units=len(scheduled), failures=failures)
            _write_state(state_path, state)
            break

        completed.append(record)

        if index % 8 == 0 or index + 1 == len(scheduled):
            _phase(
                state,
                "gpu_cost_validation",
                "RUNNING",
                "",
                design_fingerprint=design["design_fingerprint"],
                completed_process_units=index + 1,
                expected_process_units=len(scheduled),
                reused_process_units=reused,
                latest_unit=unit_key,
                failures=failures,
            )
            _write_state(state_path, state)

    if not failures and len(completed) == len(scheduled):
        classifications = sorted(
            str(row.get("environment_classification", "UNKNOWN"))
            for row in completed
        )
        wddm = any("WDDM" in value for value in classifications)
        has_observed_external_activity = (
            classifications != ["NO_EXTERNAL_ACTIVITY_OBSERVED_NOT_EXCLUSIVITY_PROOF"]
        )
        phase_status = (
            "EXPLORATORY"
            if wddm or has_observed_external_activity
            else "MEASURED_NONEXCLUSIVE"
        )
        detail = ""
    else:
        phase_status = state.get("phases", {}).get("gpu_cost_validation", {}).get("status", "INCOMPLETE")
        detail = state.get("phases", {}).get("gpu_cost_validation", {}).get("detail", "GPU benchmark is incomplete")

    _phase(state, "gpu_cost_validation", phase_status, detail,
        design_fingerprint=design["design_fingerprint"], completed_process_units=len(completed),
        expected_process_units=len(scheduled), reused_process_units=reused,
        failures=failures, cost_measurement_status=phase_status)
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["gpu_cost_validation"] = {
        "status": phase_status, "design_fingerprint": design["design_fingerprint"],
        "completed_process_units": len(completed),
        "expected_process_units": len(scheduled), "failures": failures
    }

    atomic_write_json(metadata_path, metadata)

    if smoke_only:
        report_code, report = 0, {"report": str((exp_dir / "reports" / "results_summary.json").resolve())}
    else:
        report_code, report = report_only(experiment_id)

    result = {
        "experiment_id": experiment_id, "status": phase_status,
        "completed_process_units": len(completed), "expected_process_units": len(scheduled),
        "reused_process_units": reused, "failures": failures,
        "gpu_cost_summary": str((exp_dir / "reports" / "gpu_cost_validation_summary.json").resolve()),
        "report": report.get("report"), "smoke_only": smoke_only
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if len(completed) == len(scheduled) and not failures and report_code == 0 else 2), result


cuda_runtime_path = _cuda_runtime_path
