import json
from pathlib import Path

from ...core.checkpoints import phase as _phase, write_state as _write_state
from ...core.dataset_generation import _prepare_generated_dataset
from ...core.io import atomic_write_json, sha256_file
from ...core.runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT
from ...core.worker_execution import launch_unit as _launch_unit
from ...data.catalog import dataset_frame_paths, load_yaml, resolve_path, validate_dataset
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...publication.reporting import generate_reports


def _run_halo_diagnostic(
    exp_dir: Path,
    state: dict,
    config: dict,
    dataset: dict,
    dataset_validation: dict,
    force: bool = False,
    core_rect: list[int] | None = None,
    unit_suffix: str | None = None,
    dataset_id: str | None = None,
    region_label: str | None = None,
) -> dict | None:
    """Run the OIDN crop-context sweep as a checkpointed native unit."""

    if not dataset_validation.get("independent_reference_available"):
        _phase(
            state,
            "halo_validation",
            "PROXY_ONLY",
            "Halo quality sweep requires an independently rendered reference; none is registered.",
        )
        return None

    options = dict(config.get("halo_validation") or {})

    if not options:
        _phase(state, "halo_validation", "BLOCKED", "No halo_validation section is configured.")
        return None

    frame = int(options["frame"])
    paths = dataset_frame_paths(ROOT, dataset, frame)
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    inputs = {
        **dataset["inputs"],
        "reference": dataset.get("reference_pattern", dataset.get("proxy_reference")),
    }
    job = {
        "schema": "research_oidn_halo_validation_job_v1",
        "oidn_implementation": implementation,
        "binary_dir": str(binary_dir),
        "input_dir": str(resolve_path(ROOT, dataset["input_dir"])),
        "input_patterns": inputs,
        "frame": frame,
        "resolution": dataset["resolution"],
        "dataset_id": dataset_id or config.get("dataset_id"),
        "region_label": region_label,
        "scene_id": dataset["scene_id"],
        "sequence_id": dataset["sequence_id"],
        "reference_kind": dataset["reference_kind"],
        "core_rect": list(map(int, core_rect if core_rect is not None else options["core_rect"])),
        "halos_each_side": list(map(int, options["halos_each_side"])),
        "tile_alignment": int(config["oidn"]["expected_tile_alignment"]),
        "tile_overlap": int(config["oidn"]["expected_tile_overlap"]),
        "warmup_groups": int(options.get("warmup_groups", 2)),
        "measured_groups": int(options.get("measured_groups", 15)),
    }
    input_hashes = {
        role: sha256_file(path)
        for role, path in paths.items()
        if role in ("color", "albedo", "normal", "reference", "motion")
    }
    payload = {
        "job": job,
        "halo_validation": options,
        "input_manifest_sha256": dataset_validation.get("input_manifest_sha256"),
        "frame_input_hashes": input_hashes
    }
    worker = ROOT / "src" / "research_pipeline" / "workers/halo_validation.py"
    unit_key = f"frame{frame}_core_halo_sweep"

    if unit_suffix:
        unit_key += f"_{unit_suffix}"

    record, info = _launch_unit(exp_dir, state, "halo_validation", unit_key, worker, job, payload, force)

    if record is None:
        _phase(
            state,
            "halo_validation",
            "FAILED",
            "Halo worker failed or produced invalid outputs.",
            attempt=info.get("attempt"),
        )
        return None

    _phase(
        state,
        "halo_validation",
        "EXPLORATORY",
        "",
        frame=frame,
        reference_kind=record.get("reference_kind"),
        dataset_id=dataset_id or config.get("dataset_id"),
        core_rect=job["core_rect"],
        environment=record.get("environment", {}).get("classification"),
        diagnostic_arrays=record.get("diagnostic_arrays"),
        diagnostic_figure=record.get("diagnostic_figure"),
    )
    return record


def diagnose_halo(
    experiment_id: str,
    force: bool = False,
    all_independent_datasets: bool = False,
) -> tuple[int, dict]:
    """Add/resume the halo sweep for an existing independently referenced experiment."""
    exp_dir = ROOT / "results" / experiment_id

    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment not found: {experiment_id}")

    metadata = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))

    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")

    if "halo_validation" not in config:
        profile_config = CONFIG_DIR / f"{metadata.get('profile')}.yaml"

        if profile_config.is_file():
            config["halo_validation"] = load_yaml(profile_config).get("halo_validation")

    manifest = load_yaml(DATASET_MANIFEST_PATH)
    dataset = metadata.get("dataset", {}).get("manifest_entry")

    if not isinstance(dataset, dict):
        dataset = manifest["datasets"][config["dataset_id"]]

    options = config.get("halo_validation")
    frame = (
        int(options.get("frame", config["gpu_profile"]["frame"]))
        if options
        else int(config["gpu_profile"]["frame"])
    )
    state_path = exp_dir / "checkpoints" / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    records = []
    failures = []

    if all_independent_datasets:
        independent_entries = [
            (key, value)
            for key, value in sorted(manifest.get("datasets", {}).items())
            if value.get("independent_reference_available")
            and frame in set(map(int, value.get("frames", [])))
        ]
        alignment = int(config["oidn"]["expected_tile_alignment"])
        core_w, core_h = int(config["regions"]["crop_width"]), int(config["regions"]["crop_height"])
        configured_core = list(map(int, options["core_rect"])) if options else None
        primary_id = config.get("dataset_id")

        for dataset_id, entry in independent_entries:
            try:
                resolved, _generation = _prepare_generated_dataset({"dataset_id": dataset_id}, entry)
                validation = validate_dataset(ROOT, resolved, [frame])

                if not validation.get("independent_reference_available"):
                    raise ValueError("Independent reference validation did not pass")

                width, height = map(int, resolved["resolution"])
                cx = max(0, ((width - core_w) // 2) // alignment * alignment)
                cy = max(0, ((height - core_h) // 2) // alignment * alignment)
                center = (
                    configured_core
                    if dataset_id == primary_id and configured_core
                    else [cx, cy, core_w, core_h]
                )
                # A 128 px halo must fit on all sides. This near-edge core is
                # 128 px from the image corner, allowing a full symmetric halo
                # whose crop begins exactly at the frame boundary.
                near_edge = [
                    max(0, alignment * 8),
                    max(0, alignment * 8),
                    core_w,
                    core_h,
                ]
                regions_to_run = [("center", center), ("near_edge", near_edge)]

                for label, rect in regions_to_run:
                    # Preserve/reuse the original Arcade center measurement under its original checkpoint key.
                    legacy_key = (
                        dataset_id == primary_id and rect == configured_core
                    )
                    suffix = None if legacy_key else f"{dataset_id}_{label}"
                    record = _run_halo_diagnostic(
                        exp_dir,
                        state,
                        config,
                        resolved,
                        validation,
                        force,
                        core_rect=rect,
                        unit_suffix=suffix,
                        dataset_id=dataset_id,
                        region_label=label,
                    )

                    if record is None:
                        failures.append({
                            "dataset_id": dataset_id,
                            "region": label,
                            "status": "FAILED",
                        })
                    else:
                        record["dataset_id"] = dataset_id
                        record["region_label"] = label
                        records.append(record)
            except Exception as exc:
                failures.append(
                    {"dataset_id": dataset_id, "status": "FAILED", "detail": f"{type(exc).__name__}: {exc}"},
                )
    else:
        validation_frames = sorted({
            int(config["gpu_profile"]["frame"]),
            *map(int, config["sequence"]["frames"]),
            frame,
        })
        dataset, _generation = _prepare_generated_dataset({"dataset_id": config["dataset_id"]}, dataset)
        dataset_validation = validate_dataset(ROOT, dataset, validation_frames)
        record = _run_halo_diagnostic(
            exp_dir,
            state,
            config,
            dataset,
            dataset_validation,
            force,
            dataset_id=config.get("dataset_id"),
        )
        records = [record] if record else []

        if not record:
            failures.append({"dataset_id": config.get("dataset_id"), "status": "FAILED"})

    if records:
        _phase(
            state,
            "halo_validation",
            "EXPLORATORY",
            "",
            completed_units=len(records),
            failed_units=len(failures),
            failures=failures,
            dataset_ids=sorted({record.get("dataset_id") for record in records}),
        )
    else:
        _phase(
            state,
            "halo_validation",
            "FAILED",
            "No halo sweep completed successfully.",
            failures=failures,
        )

    _write_state(state_path, state)
    report_dataset = dataset
    report_frames = sorted({
        int(config["gpu_profile"]["frame"]),
        *map(int, config["sequence"]["frames"]),
        frame,
    })
    dataset_validation = validate_dataset(ROOT, report_dataset, report_frames)
    report = generate_reports(exp_dir, config, metadata, dataset_validation, state.get("phases", {}))
    _phase(
        state,
        "report",
        "PASS",
        f"Regenerated report artifacts ({len(report['figures'])} figures).",
        outputs=report,
    )
    _write_state(state_path, state)
    report = generate_reports(exp_dir, config, metadata, dataset_validation, state.get("phases", {}))
    run_summary_path = exp_dir / "checkpoints" / "run_summary.json"

    if run_summary_path.is_file():
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        run_summary.update({
            "phases": state.get("phases", {}),
            "report": report,
            "halo_validation": records,
            "warnings": report.get("warnings", []),
        })

        atomic_write_json(run_summary_path, run_summary)

    print(json.dumps({
        "experiment_id": exp_dir.name,
        "halo_status": state.get("phases", {}).get("halo_validation", {}).get("status"),
        "records": records,
        "failures": failures,
        "report": report,
    }, indent=2, ensure_ascii=False))
    return (0 if records and not failures else 2), {"records": records, "failures": failures, "report": report}
