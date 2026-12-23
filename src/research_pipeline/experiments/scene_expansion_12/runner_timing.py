import csv
import json
import random
from pathlib import Path
from typing import Any
from ...core.io import canonical_digest, sha256_file, utc_now
from ...core.hardware import gpu_execution_fingerprint
from .runner import (
    EXPECTED_FRAMES,
    NEW_SCENE_IDS,
    _all_manifest_rows,
    _atomic_json,
    _build_plan,
    _configuration_index,
    _csv_sha256,
    _experiment_root,
    _load_documents,
    _read_unit_state,
    _rooted,
    _write_csv,
    load_configuration,
)
from .runner_execution import (
    run_worker_unit,
)


def prepare_timing_order(config_path: Path, trajectory_ids: list[str] | None = None,
                         configuration_ids: list[str] | None = None,
                         repetitions: int | None = None, model_mode: str | None = None,
                         report_frames: list[int] | None = None,
                         include_optional_backfill: bool = False,
                         include_optix: bool = False) -> dict:
    """Create an immutable timing plan with randomized order inside process blocks.

    Configuration order is shuffled independently for each trajectory and process
    repetition to reduce run-order drift. Frames remain repeated observations within
    a process; they do not increase the number of independent timing repetitions.
    The seed and content fingerprint make the prepared order reproducible.
    """
    config, _ = load_configuration(config_path)
    plan_doc = _build_plan(config, include_optional_backfill, include_optix)
    selected_trajectories = set(
        trajectory_ids
        or [
            str(row["dataset_id"])
            for row in _all_manifest_rows(
                _load_documents(config)["combined_trajectory_manifest"],
                include_optional=include_optional_backfill,
            )
        ]
    )
    base_configurations = _configuration_index(config)

    if include_optix:
        base_configurations.update(
            {
                key: value
                for key, value in _configuration_index(config, True).items()
                if value.get("backend") == "optix_spatial_aov"
            }
        )

    selected_configs = set(configuration_ids or base_configurations)
    selected_reps = int(repetitions or config["execution"]["timing_process_repetitions"])
    rows = [row for row in plan_doc["units"] if row["experiment_kind"] == "timing"
            and row["trajectory_id"] in selected_trajectories
            and row["configuration_id"] in selected_configs
            and int(row["repetition"]) <= selected_reps
            and (model_mode in (None, "all") or row.get("model_mode") in {None, model_mode})]
    full_index = _configuration_index(config, include_secondary=True)
    primary_ids = set(_configuration_index(config))
    # _build_plan already includes OptiX when include_optix=True. Only synthesize
    # secondary jobs (currently OIDN BALANCED and model modes) absent from that
    # plan; otherwise OptiX timing units would be duplicated.
    planned_configuration_ids = {str(row["configuration_id"]) for row in plan_doc["units"]}
    secondary_selected = selected_configs - primary_ids - planned_configuration_ids

    if secondary_selected:
        for trajectory in _all_manifest_rows(
            _load_documents(config)["combined_trajectory_manifest"],
            include_optional=include_optional_backfill,
        ):
            trajectory_id = str(trajectory["dataset_id"])

            if trajectory_id not in selected_trajectories:
                continue

            for configuration_id in sorted(secondary_selected):
                setting = full_index[configuration_id]
                modes = (["transfer"] if trajectory["scene_id"] in NEW_SCENE_IDS else []) + ["loso"] \
                    if setting["method"] == "FeaturePredictor" else [None]

                for mode in modes:
                    if model_mode not in (None, "all") and mode not in {None, model_mode}:
                        continue

                    if mode == "transfer":
                        exp_id = str(config["experiments"]["six_to_six_transfer"])
                    elif mode == "loso":
                        exp_id = str(config["experiments"]["twelve_scene_loso"])
                    else:
                        exp_key = "optix_timing" if setting.get("backend") == "optix_spatial_aov" else "oidn_balanced_timing"
                        exp_id = str(config["experiments"][exp_key])

                    for repetition in range(1, selected_reps + 1):
                        rows.append({
                            "experiment_kind": "timing", "experiment_id": exp_id,
                            "dataset_id": trajectory_id, "scene_id": trajectory["scene_id"],
                            "trajectory_id": trajectory_id, "configuration_id": configuration_id,
                            "model_mode": mode, "heldout_scene": trajectory["scene_id"] if mode == "loso" else None,
                            "repetition": repetition, "state": "PENDING",
                            "optional_backfill": trajectory.get("source_kind") == "prepared_original_backfill"
                        })

    if len(rows) != len(selected_trajectories) * len(selected_configs) * selected_reps and model_mode is None:
        # FeaturePredictor has distinct transfer/LOSO units by design. In an
        # unrestricted plan the count can exceed the simple Cartesian product.
        available = {(row["trajectory_id"], row["configuration_id"], row["repetition"]): row for row in rows}

        if len(available) == 0:
            raise ValueError("Timing selection did not identify any prepared units")

    if not rows:
        raise ValueError("Timing selection did not identify any prepared units")

    docs = _load_documents(config)
    source_rows = {
        str(row["dataset_id"]): row
        for row in _all_manifest_rows(
            docs["combined_trajectory_manifest"],
            include_optional=include_optional_backfill,
        )
    }

    if selected_trajectories - set(source_rows):
        raise ValueError(f"Unknown selected trajectories: {sorted(selected_trajectories - set(source_rows))}")

    if selected_configs - set(_configuration_index(config, include_secondary=True)):
        raise ValueError(
            f"Unknown selected configurations: {sorted(selected_configs - set(_configuration_index(config, include_secondary=True)))}",
        )

    chosen_frames = list(
        map(
            int,
            report_frames if report_frames is not None else config["execution"].get("sample_frames", []),
        ),
    )

    if not set(chosen_frames).issubset(set(EXPECTED_FRAMES)) or len(set(chosen_frames)) != len(chosen_frames):
        raise ValueError("Timing report-frame selection must be unique members of frames 24..39")

    if not set(chosen_frames) - {EXPECTED_FRAMES[0]}:
        raise ValueError("Timing report frames must include at least one post-initial frame")
    # Randomize configuration order within each trajectory/process block. This
    # balances time-of-run drift without treating frames as independent runs.
    by_block: dict[tuple[str, int], list[dict]] = {}

    for row in rows:
        by_block.setdefault((row["trajectory_id"], int(row["repetition"])), []).append(dict(row))

    rng = random.Random(int(config["execution"]["randomized_timing_order_seed"]))
    ordered = []

    for block in sorted(by_block):
        group = by_block[block]
        rng.shuffle(group)
        ordered.extend(group)

    for index, row in enumerate(ordered, start=1):
        row["order"] = index
        row["report_frames"] = chosen_frames

    document = {
        "schema": "scene_expansion_12_randomized_timing_order_v1",
        "status": "PREPARED_UNTESTED", "seed": int(config["execution"]["randomized_timing_order_seed"]),
        "created_utc": utc_now(), "report_frames": chosen_frames,
        "repetitions_per_selected_pair": selected_reps,
        "selection": {
            "trajectories": sorted(selected_trajectories), "configurations": sorted(selected_configs),
            "model_mode_filter": model_mode
        },
        "units": ordered
    }
    digest = canonical_digest({key: value for key, value in document.items() if key != "created_utc"})
    document["order_fingerprint"] = digest
    path = _experiment_root(config) / "runner" / "plans" / f"timing_order_{digest[:16]}.json"

    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        existing_digest = canonical_digest(
            {key: value for key, value in existing.items() if key not in {"created_utc", "order_fingerprint"}},
        )

        if existing.get("order_fingerprint") != digest or existing_digest != digest:
            raise FileExistsError(f"Timing plan path collision: {path}")
    else:
        _atomic_json(path, document)

    return {
        "status": "TIMING_ORDER_PREPARED_UNTESTED", "plan_path": str(path.resolve()),
        "order_fingerprint": digest, "process_units": len(ordered),
        "report_frames": chosen_frames
    }


def run_timing_batch(
    config_path: Path,
    timing_plan_path: Path,
    limit: int | None = None,
    retry_failed: bool = False,
) -> dict:
    config, _ = load_configuration(config_path)
    path = _rooted(timing_plan_path)
    timing_plan = json.loads(path.read_text(encoding="utf-8"))

    if timing_plan.get("schema") != "scene_expansion_12_randomized_timing_order_v1":
        raise ValueError("Unsupported timing plan schema")

    rows = timing_plan["units"][:int(limit)] if limit is not None else timing_plan["units"]
    completed = []

    for row in rows:
        completed.append(run_worker_unit(config_path, row["trajectory_id"], row["configuration_id"],
            "timing", int(row["repetition"]), row.get("model_mode"), row.get("heldout_scene"),
            retry_failed, list(map(int, row["report_frames"])),
            bool(row.get("optional_backfill", False))))

    return {
        "status": "BATCH_DISPATCH_COMPLETE", "plan_path": str(path.resolve()),
        "planned_units": len(timing_plan["units"]), "dispatched_units": len(rows),
        "results": completed
    }


def aggregate(config_path: Path, experiment_kind: str, experiment_id: str | None = None) -> dict:
    """Aggregate validated process units from one consistent GPU identity.

    Frame rows remain nested within process units. Aggregation rejects missing device
    selection metadata or mixed GPU fingerprints, then writes a content-addressed
    snapshot so later reports can verify the exact frame table they consumed.
    """
    config, _ = load_configuration(config_path)

    if experiment_kind not in {"quality", "timing"}:
        raise ValueError("Aggregation supports quality or timing experiment IDs")

    experiment_id = str(experiment_id or config["experiments"][experiment_kind])
    allowed_experiments = set(map(str, config["experiments"].values()))

    if experiment_id not in allowed_experiments:
        raise ValueError(f"Experiment ID is not declared in the isolated runner config: {experiment_id}")

    units_root = _experiment_root(config) / "runner" / "checkpoints" / experiment_id / "units"

    if not units_root.is_dir():
        raise FileNotFoundError(f"No checkpointed {experiment_kind} units: {units_root}")

    rows = []
    unit_statuses = []
    hardware_by_fingerprint: dict[str, dict[str, Any]] = {}

    for state_path in sorted(units_root.glob("*/unit_state.json")):
        state = _read_unit_state(state_path)
        if not isinstance(state, dict):
            unit_statuses.append({"unit_key": state_path.parent.name, "status": "INVALID_STATE"})
            continue
        # LOSO model-fit checkpoints share the 12-scene experiment namespace
        # with quality and timing units, but are not frame-summary workers.
        if (str(state.get("experiment_id")) != experiment_id or
            str(state.get("experiment_kind")) != experiment_kind):
            continue

        if state.get("status") != "VALIDATED":
            unit_statuses.append({"unit_key": state.get("unit_key"), "status": state.get("status")})
            continue

        hardware_fingerprint = state.get("hardware_fingerprint")

        if not isinstance(hardware_fingerprint, str) or not hardware_fingerprint:
            raise ValueError(
                "Validated unit has no recorded GPU inventory; it cannot enter a hardware-aware aggregate. "
                "Preserve the historical unit and run into a fresh runs/benchmark output root."
            )

        identity = state.get("hardware_identity")

        if (
            not isinstance(identity, dict)
            or "selected_device_ordinal" not in identity
            or "cuda_visible_devices" not in identity
        ):
            raise ValueError(
                "Validated unit omits the selected CUDA device; it cannot enter a hardware-aware aggregate. "
                "Preserve the historical unit and run into a fresh output root."
            )

        if (identity.get("fingerprint") != hardware_fingerprint
            or not identity.get("devices")
            or gpu_execution_fingerprint(
                identity["devices"],
                cuda_visible_devices=identity["cuda_visible_devices"],
                selected_device_ordinal=int(identity["selected_device_ordinal"])) != hardware_fingerprint):
            raise ValueError("Validated unit GPU selection does not match its stored hardware fingerprint")

        hardware_by_fingerprint[hardware_fingerprint] = identity
        summary_path = Path(state["summary_path"])
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        log_key = "quality_log" if experiment_kind == "quality" else "stage_log"

        with Path(summary[log_key]).open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                rows.append({
                    "experiment_kind": experiment_kind, "experiment_id": experiment_id,
                    "scene_id": state["scene_id"], "trajectory_id": state["trajectory_id"],
                    "configuration_id": state["configuration_id"], "process_repetition": state["repetition"],
                    **row
                })

    if len(hardware_by_fingerprint) > 1:
        raise ValueError(
            "Validated units from different GPU inventories cannot be aggregated together; "
            "use separate runs/benchmark output roots."
        )

    output_dir = _experiment_root(config) / "runner" / "aggregates" / experiment_id
    candidate_csv_sha = _csv_sha256(rows)
    result = {
        "schema": "scene_expansion_12_aggregate_v1", "status": "COMPLETE" if rows and not unit_statuses else "PARTIAL",
        "experiment_kind": experiment_kind, "experiment_id": experiment_id,
        "validated_unit_count": len({
            (
                row["trajectory_id"],
                row["configuration_id"],
                row["process_repetition"],
            )
            for row in rows
        }),
        "hardware_fingerprint": next(iter(hardware_by_fingerprint), None),
        "hardware_identity": next(iter(hardware_by_fingerprint.values()), []),
        "frame_row_count": len(rows), "unvalidated_units": unit_statuses, "created_utc": utc_now(),
        "frame_rows_sha256": candidate_csv_sha,
    }
    snapshot_fingerprint = canonical_digest({
        "experiment_kind": experiment_kind, "experiment_id": experiment_id,
        "frame_rows_sha256": candidate_csv_sha, "status": result["status"],
        "validated_unit_count": result["validated_unit_count"], "unvalidated_units": unit_statuses
    })
    output_dir = output_dir / "snapshots" / experiment_kind / snapshot_fingerprint[:16]
    output_csv = output_dir / f"{experiment_kind}_frame_rows.csv"

    if output_csv.exists():
        if sha256_file(output_csv) != candidate_csv_sha:
            raise FileExistsError(
                "Content-addressed aggregate snapshot differs; preserve it and inspect the hash collision",
            )
    else:
        _write_csv(output_csv, rows)

    if sha256_file(output_csv) != candidate_csv_sha:
        raise ValueError("Aggregate CSV failed deterministic content verification")

    result["frame_rows_csv"] = str(output_csv.resolve())
    result["frame_rows_sha256"] = sha256_file(output_csv)
    result["snapshot_fingerprint"] = snapshot_fingerprint
    manifest_path = output_dir / "aggregate_manifest.json"

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        stable_existing = {key: value for key, value in existing.items() if key != "created_utc"}
        stable_result = {key: value for key, value in result.items() if key != "created_utc"}

        if stable_existing != stable_result:
            raise FileExistsError("Aggregate manifest is immutable and differs from current validated units")

        result = existing
    else:
        _atomic_json(manifest_path, result)

    return result
