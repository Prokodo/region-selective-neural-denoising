import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ...data.catalog import resolve_path
from ...core.io import read_csv_dicts as _read_csv, sha256_file


ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = ROOT / "configs" / "experiments" / "cross_denoiser.yaml"



def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(value)

        if not value.endswith("\n"):
            stream.write("\n")

        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))



def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = sorted({key for row in rows for key in row})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def _write_sha256sums(path: Path, files: list[Path]) -> str:
    rows = []

    for item in sorted({candidate.resolve() for candidate in files if candidate.is_file()}, key=str):
        try:
            label = item.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            label = str(item)

        rows.append(f"{sha256_file(item)}  {label}")

    _atomic_text(path, "\n".join(rows))
    return sha256_file(path)


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _first_line_number(text: str, needle: str) -> int | None:
    for index, line in enumerate(text.splitlines(), start=1):
        if needle in line:
            return index

    return None


def _source_location(files: dict[str, str], needle: str) -> str | None:
    for name, text in files.items():
        line = _first_line_number(text, needle)

        if line is not None:
            return f"src/optix_denoiser/{name}:{line}"

    return None


def _optix_regional_adapter_gaps(cpp: str, header: str) -> list[str]:
    """Return blockers that prevent the existing pass from matching the locked OIDN geometry/policy."""
    gaps = []

    if "mSpatialGrid == 4 && mSpatialActiveTiles == 4" in cpp:
        gaps.append("fixed_4x4_four_active_tiles")

    has_fixed_id_selection = (
        "std::array<uint32_t, 4> spatialTileIdsFromMask" in cpp
        and "std::array<uint32_t, 4> mSpatialBenchmarkTileIds" in header
    )

    if has_fixed_id_selection:
        gaps.append("fixed_four_id_selection_mask")

    if 'mReuseMode == "reproject" && mDenoiser.modelKind' in cpp:
        gaps.append("no_direct_stale_cache_regional_mode")

    has_external_schedule = any(
        token in cpp or token in header
        for token in ("spatialSelectionSchedule", "spatialRegionSchedule")
    )

    if not has_external_schedule:
        gaps.append("no_external_per_frame_region_schedule")

    has_core_geometry = any(
        token in cpp or token in header
        for token in ("spatialCoreWidth", "spatialCoreSize")
    )

    if not has_core_geometry:
        gaps.append("no_160x160_core_geometry_property")

    return gaps


def generate_optix_integration_audit() -> dict:
    """Record the installed OptiX backend and compare its regional path with the locked study."""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cross_root = _project_path(config["experiment"]["output_root"])
    ext_cfg = yaml.safe_load(
        (ROOT / "configs" / "experiments" / "six_scene_extension.yaml").read_text(encoding="utf-8"),
    )
    from ..six_scene.confirmatory import output_root
    ext_root = output_root(ext_cfg)
    report_dir = cross_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    environment_path = ext_root / "reports" / "optix_environment.json"
    environment = (
        json.loads(environment_path.read_text(encoding="utf-8"))
        if environment_path.is_file()
        else {}
    )

    source_dir = ROOT / "src" / "optix_denoiser"
    cpp_paths = sorted(source_dir.rglob("*.cpp"))
    header_paths = sorted(source_dir.rglob("*.h"))
    cpp_path = source_dir / "OptixDenoiser.cpp"
    header_path = ROOT / "src" / "optix_denoiser" / "OptixDenoiser.h"
    cpp_files = {
        path.relative_to(source_dir).as_posix(): path.read_text(encoding="utf-8")
        for path in cpp_paths
    }
    header_files = {
        path.relative_to(source_dir).as_posix(): path.read_text(encoding="utf-8")
        for path in header_paths
    }
    cpp = "\n".join(cpp_files.values())
    header = "\n".join(header_files.values())
    lock_path = _project_path(config["experiment"]["protocol_lock_path"])
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else {}

    state_path = ext_root / "checkpoints" / "extension_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {"stages": {}}
    )
    pilot_stage = state.get("stages", {}).get("optix_pilot", {})
    pilot_summary_path = (
        Path(pilot_stage["summary_path"])
        if pilot_stage.get("summary_path")
        else None
    )
    pilot = (
        json.loads(pilot_summary_path.read_text(encoding="utf-8"))
        if pilot_summary_path and pilot_summary_path.is_file()
        else {}
    )
    pilot_summary_valid = bool(
        pilot_summary_path
        and pilot_summary_path.is_file()
        and pilot.get('status') == 'COMPLETE'
        and sha256_file(pilot_summary_path) == pilot_stage.get('summary_sha256')
    )

    if pilot_summary_valid:
        for item in pilot.get("artifacts", []):
            path = Path(item["path"])

            if not path.is_file() or sha256_file(path) != item.get("sha256"):
                pilot_summary_valid = False
                break

    pilot_aov_exact = sum(bool(row.get("all_exact")) for row in pilot.get("input_aov_parity", []))
    pilot_quality_valid = sum(
        row.get("quality_validity") == "VALIDATED_REFERENCE"
        for row in pilot.get("quality", [])
    )

    source_facts = {
        "crop_helper_line": _source_location(cpp_files, "OptixImage2D cropSpatialInput("),
        "mask_fixed_four_line": _source_location(cpp_files, "std::array<uint32_t, 4> spatialTileIdsFromMask"),
        "grid_and_active_count_guard_line": _source_location(cpp_files, "mSpatialGrid == 4 && mSpatialActiveTiles == 4"),
        "reuse_requires_reprojection_line": _source_location(cpp_files, 'mReuseMode == "reproject" && mDenoiser.modelKind'),
        "spatial_resource_query_line": _source_location(cpp_files, "optixDenoiserComputeMemoryResources(mSpatialDenoiser.denoiser"),
        "guide_crop_albedo_line": _source_location(cpp_files, "tileGuide.albedo = cropSpatialInput"),
        "guide_crop_normal_line": _source_location(cpp_files, "tileGuide.normal = cropSpatialInput"),
        "persistent_spatial_state_member": "CudaBuffer scratchBuffer, stateBuffer;" in header,
        "external_per_frame_region_schedule": (
            "spatialSelectionSchedule" in cpp
            or "spatialRegionSchedule" in cpp
            or "spatialSelectionSchedule" in header
        ),
        "arbitrary_core_dimensions": (
            "spatialCoreWidth" in cpp or "spatialCoreWidth" in header
        ),
    }

    status = "BLOCKED_BY_OPTIX_INTEGRATION"
    protocol_fingerprint = lock.get("design_fingerprint")
    evidence = {
        "schema": "optix_integration_audit_v1",
        "experiment_id": config["experiment"]["id"],
        "parent_experiment_id": config["experiment"]["parent_experiment_id"],
        "protocol_design_fingerprint": protocol_fingerprint,
        "status": status,
        "optix_environment": environment,
        "pilot": {
            "status": pilot_stage.get("status", "NOT_RUN"),
            "summary_path": (
                str(pilot_summary_path.resolve())
                if pilot_summary_path and pilot_summary_path.is_file()
                else None
            ),
            "summary_sha256": (
                sha256_file(pilot_summary_path)
                if pilot_summary_path and pilot_summary_path.is_file()
                else None
            ),
            "summary_and_artifact_hashes_valid": pilot_summary_valid,
            "frames": pilot.get("payload", {}).get("frames", pilot_stage.get("frames", [])),
            "exact_aov_frames": pilot_aov_exact,
            "validated_reference_quality_frames": pilot_quality_valid,
            "timing": "NOT_MEASURED",
            "regional_inference": "NOT_RUN",
        },
        "source_files": {
            "cpp": {
                "path": str(cpp_path.resolve()),
                "sha256": sha256_file(cpp_path) if cpp_path.is_file() else None,
            },
            "header": {
                "path": str(header_path.resolve()),
                "sha256": sha256_file(header_path) if header_path.is_file() else None,
            },
            "related_cpp": {
                path.relative_to(source_dir).as_posix(): {
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
                for path in cpp_paths
                if path != cpp_path
            },
            "internal_headers": {
                path.relative_to(source_dir).as_posix(): {
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
                for path in header_paths
                if path != header_path
            },
        },
        "source_facts": source_facts,
        "regional_adapter_gaps": _optix_regional_adapter_gaps(cpp, header),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path = report_dir / "optix_integration_audit.metadata.json"
    _atomic_json(metadata_path, evidence)
    return evidence


def generate_cross_denoiser_completion_reports() -> dict:
    from ..six_scene.confirmatory import optix_doctor

    optix_doctor()
    audit = generate_optix_integration_audit()
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    ext_cfg = yaml.safe_load(
        (ROOT / "configs" / "experiments" / "six_scene_extension.yaml").read_text(encoding="utf-8"),
    )
    cross_root = _project_path(config["experiment"]["output_root"])
    report_dir = cross_root / "reports"
    table_path = cross_root / "tables" / "optix_fullframe_pilot_vs_oidn.csv"
    table_metadata_path = table_path.with_suffix(".metadata.json")

    if not table_path.is_file() or not table_metadata_path.is_file():
        raise FileNotFoundError("The hash-validated full-frame pilot pairing table is missing")

    table_metadata = json.loads(table_metadata_path.read_text(encoding="utf-8"))

    if sha256_file(table_path) != table_metadata.get("csv_sha256"):
        raise ValueError("The saved full-frame pilot pairing table does not match its metadata hash")

    rows = _read_csv(table_path)
    pilot = audit["pilot"]
    from ..six_scene.confirmatory import output_root
    ext_root = output_root(ext_cfg)
    environment_path = ext_root / "reports" / "optix_environment.json"
    cpp_path = Path(audit["source_files"]["cpp"]["path"])
    header_path = Path(audit["source_files"]["header"]["path"])
    manifest_path = report_dir / "cross_denoiser_completion_manifest.json"
    checksum_path = cross_root / "SHA256SUMS.txt"
    checksum_files = [
        CONFIG_PATH,
        _project_path(config["experiment"]["protocol_lock_path"]),
        table_path,
        table_metadata_path,
        environment_path,
        cpp_path,
        header_path,
        report_dir / "optix_integration_audit.metadata.json",
        ext_root / "tables" / "quality_frame_samples.csv",
        ext_root / "datasets" / "dataset_registry.json",
        ext_root / "datasets" / "extension_hf_geometry_lateral_pan" / "input_manifest.json",
    ]

    pilot_summary_path = Path(pilot["summary_path"]) if pilot.get("summary_path") else None

    if pilot_summary_path and pilot_summary_path.is_file():
        checksum_files.append(pilot_summary_path)

        for item in pilot.get("artifacts", []):
            checksum_files.append(Path(item["path"]))

    for row in rows:
        source_summary = Path(row.get("oidn_summary_path", ""))

        if source_summary.is_file():
            checksum_files.append(source_summary)

    checksum_sha = _write_sha256sums(checksum_path, checksum_files)
    completion_manifest = {
        "schema": "cross_denoiser_completion_manifest_v1",
        "experiment_id": config["experiment"]["id"],
        "design_fingerprint": audit.get("protocol_design_fingerprint"),
        "status": audit["status"],
        "fullframe_pilot_frames": len(pilot.get("frames", [])),
        "pilot_validated_quality_frames": pilot["validated_reference_quality_frames"],
        "paired_fullframe_quality_rows": len(rows),
        "regional_optix_valid_units": 0,
        "regional_optix_timing_units": 0,
        "timing_validity": "NOT_MEASURED",
        "source_code_hashes": audit["source_files"],
        "sha256sums_path": str(checksum_path.resolve()),
        "sha256sums_sha256": checksum_sha,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(manifest_path, completion_manifest)
    return {
        "status": audit["status"],
        "paired_pilot_rows": len(rows),
        "regional_optix_units": 0,
        "manifest": str(manifest_path.resolve()),
        "timing_validity": "NOT_MEASURED",
    }


def _pair_pilot_rows(
    pilot_rows: list[dict],
    oidn_rows: list[dict],
    input_manifest_sha256: str,
) -> list[dict]:
    """Pair a pilot frame only with validated OIDN full-frame results on its source manifest."""
    matches = []

    for optix in pilot_rows:
        if (
            optix.get("quality_validity") != "VALIDATED_REFERENCE"
            or not optix.get("input_aov_exact_match")
        ):
            continue

        frame = str(int(optix["frame"]))

        for mode in ("HIGH", "BALANCED"):
            candidates = []
            for row in oidn_rows:
                if row.get("dataset_id") != optix.get("dataset_id"):
                    continue
                if str(int(float(row.get("frame", -1)))) != frame:
                    continue
                if row.get("policy") != "FullRUN":
                    continue
                if str(row.get("quality_mode", "")).upper() != mode:
                    continue
                if str(row.get("replicate")) != "1":
                    continue
                if row.get("validity") != "VALIDATED_REFERENCE":
                    continue
                if str(row.get("analysis_only_quality", "False")).lower() == "true":
                    continue

                candidates.append(row)

            if len(candidates) != 1:
                continue

            oidn = candidates[0]
            summary_path = Path(oidn["source_summary"]).expanduser()

            if not summary_path.is_file():
                continue

            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            if (
                summary.get("input_source_manifest_sha256") != input_manifest_sha256
                or summary.get("reference_source_manifest_sha256") != input_manifest_sha256
                or sha256_file(summary_path) != oidn.get("source_summary_sha256")
            ):
                continue

            matches.append({
                "scope": "TECHNICAL_PILOT_ONLY",
                "dataset_id": optix["dataset_id"],
                "scene_id": optix["scene_id"],
                "sequence_id": optix["sequence_id"],
                "frame": int(frame),
                "backend_a": "OptiX",
                "backend_b": "OIDN",
                "oidn_quality_mode": mode,
                "optix_model": optix["denoiser_model"],
                "optix_sdk": optix["denoiser_sdk"],
                "optix_hdr_rmse": float(optix["hdr_rmse"]),
                "oidn_hdr_rmse": float(oidn["rmse"]),
                "optix_minus_oidn_hdr_rmse": (
                    float(optix["hdr_rmse"]) - float(oidn["rmse"])
                ),
                "optix_hdr_flip": float(optix["hdr_flip_mean"]),
                "oidn_hdr_flip": float(oidn["hdr_flip_mean"]),
                "optix_minus_oidn_hdr_flip": (
                    float(optix["hdr_flip_mean"]) - float(oidn["hdr_flip_mean"])
                ),
                "oidn_summary_path": str(summary_path.resolve()),
                "oidn_summary_sha256": sha256_file(summary_path),
                "independent_reference_sha256": optix["reference_sha256"],
                "input_source_manifest_sha256": input_manifest_sha256,
                "optix_quality_validity": "VALIDATED_REFERENCE",
                "comparison_validity": "PAIRED_REFERENCE_AND_SOURCE_MANIFEST_MATCH",
                "timing_validity": "NOT_MEASURED",
            })

    return matches


def _locked_protocol(config: dict, pilot: dict | None, output_root: Path) -> dict:
    protocol_path = output_root / "reports" / "cross_denoiser_protocol.json"
    lock_path = _project_path(config["experiment"]["protocol_lock_path"])
    config_hash = sha256_file(CONFIG_PATH)
    pilot_summary_path = Path((pilot or {}).get("summary_path", ""))
    pilot_hash = sha256_file(pilot_summary_path) if pilot_summary_path.is_file() else None
    protocol = {
        "schema": "cross_denoiser_protocol_v1",
        "experiment_id": config["experiment"]["id"],
        "parent_experiment_id": config["experiment"]["parent_experiment_id"],
        "config_sha256": config_hash,
        "pilot_summary_sha256": pilot_hash,
        "configuration": config,
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))

        if lock.get("config_sha256") != config_hash:
            raise RuntimeError("Cross-denoiser configuration differs from its protocol lock")

        if lock.get("protocol_sha256") not in (None, protocol_hash):
            previous_design = lock.get("design_fingerprint")

            if previous_design is None:
                raise RuntimeError("Cross-denoiser protocol lock does not match the structured protocol")

        return lock

    _atomic_json(protocol_path, protocol)
    lock = {
        "schema": "cross_denoiser_protocol_lock_v1",
        "status": "LOCKED_AFTER_TECHNICAL_PILOT_BEFORE_CONFIRMATORY_RUN",
        "experiment_id": config["experiment"]["id"],
        "parent_experiment_id": config["experiment"]["parent_experiment_id"],
        "config_sha256": config_hash,
        "protocol_path": str(protocol_path.resolve()),
        "protocol_sha256": protocol_hash,
        "design_fingerprint": hashlib.sha256((config_hash + protocol_hash).encode("ascii")).hexdigest(),
        "pilot_summary_sha256_at_lock": pilot_hash,
        "confirmatory_execution_status": "BLOCKED_BACKEND_ADAPTER_NOT_IMPLEMENTED",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(lock_path, lock)
    return lock


def generate_cross_denoiser_reports() -> dict:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    ext_cfg = yaml.safe_load(
        (ROOT / "configs" / "experiments" / "six_scene_extension.yaml").read_text(encoding="utf-8"),
    )
    from ..six_scene.confirmatory import output_root

    ext_root = output_root(ext_cfg)
    cross_root = _project_path(config["experiment"]["output_root"])
    state_path = ext_root / "checkpoints" / "extension_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {"stages": {}}
    stage = state.get("stages", {}).get("optix_pilot", {})

    if not stage:
        return {"status": "PILOT_NOT_RUN", "experiment_id": config["experiment"]["id"]}

    summary_path = Path(stage.get("summary_path", ""))
    pilot = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    lock = _locked_protocol(config, stage, cross_root)
    protocol_path = Path(lock["protocol_path"]) if lock.get("protocol_path") else (
        cross_root / "reports" / "cross_denoiser_protocol.json"
    )
    tables_dir = cross_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comparisons = []
    pilot_status = stage.get("status", "NOT_RUN")
    input_manifest_sha = None
    input_manifest_path = None

    if pilot and pilot.get("payload"):
        input_manifest_sha = pilot["payload"].get("input_manifest_sha256")
        registry_path = ext_root / "datasets" / "dataset_registry.json"

        if registry_path.is_file():
            dataset_registry = json.loads(registry_path.read_text(encoding="utf-8"))
            dataset_entry = dataset_registry.get("datasets", {}).get(pilot["payload"].get("dataset_id"), {})

            if dataset_entry.get("input_manifest"):
                input_manifest_path = resolve_path(ROOT, dataset_entry["input_manifest"])

    capture_record_path = Path((pilot or {}).get("source_capture", {}).get("capture_validation", ""))
    pilot_integrity = bool(
        pilot
        and summary_path.is_file()
        and sha256_file(summary_path) == stage.get("summary_sha256")
        and input_manifest_path
        and input_manifest_path.is_file()
        and sha256_file(input_manifest_path) == input_manifest_sha
        and capture_record_path.is_file()
        and sha256_file(capture_record_path) == pilot.get("capture_validation_sha256")
        and all(
            Path(item["path"]).is_file() and sha256_file(Path(item["path"])) == item["sha256"]
            for item in pilot.get("artifacts", [])
        )
    )
    oidn_table = ext_root / "tables" / "quality_frame_samples.csv"

    if pilot_integrity and oidn_table.is_file() and isinstance(input_manifest_sha, str):
        comparisons = _pair_pilot_rows(pilot.get("quality", []), _read_csv(oidn_table), input_manifest_sha)

    comparison_path = tables_dir / "optix_fullframe_pilot_vs_oidn.csv"
    _write_csv(comparison_path, comparisons)
    comparison_metadata = {
        "schema": "cross_denoiser_pilot_pairing_metadata_v1",
        "experiment_id": config["experiment"]["id"],
        "status": "TECHNICAL_PILOT_ONLY_NOT_CONFIRMATORY",
        "source_pilot_summary": str(summary_path.resolve()) if summary_path.is_file() else None,
        "source_pilot_summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
        "oidn_quality_table": str(oidn_table.resolve()) if oidn_table.is_file() else None,
        "oidn_quality_table_sha256": sha256_file(oidn_table) if oidn_table.is_file() else None,
        "input_source_manifest_sha256": input_manifest_sha,
        "input_source_manifest_path": (
            str(input_manifest_path.resolve())
            if input_manifest_path and input_manifest_path.is_file()
            else None
        ),
        "rows": len(comparisons),
        "csv_sha256": sha256_file(comparison_path),
    }
    comparison_metadata_path = tables_dir / "optix_fullframe_pilot_vs_oidn.metadata.json"
    _atomic_json(comparison_metadata_path, comparison_metadata)

    pilot_ok = bool(
        pilot_integrity
        and pilot_status == "COMPLETE"
        and len(pilot.get("input_aov_parity", [])) == 3
        and all(row.get("all_exact") for row in pilot.get("input_aov_parity", []))
        and len(
            [row for row in pilot.get("quality", []) if row.get("quality_validity") == "VALIDATED_REFERENCE"],
        ) == 3
    )
    checksum_path = cross_root / "SHA256SUMS.txt"
    environment_path = ext_root / "reports" / "optix_environment.json"
    source_cpp_path = ROOT / "src" / "optix_denoiser" / "OptixDenoiser.cpp"
    source_header_path = ROOT / "src" / "optix_denoiser" / "OptixDenoiser.h"
    checksum_files = [
        CONFIG_PATH,
        protocol_path,
        _project_path(config["experiment"]["protocol_lock_path"]),
        comparison_path,
        comparison_metadata_path,
        environment_path,
        source_cpp_path,
        source_header_path,
        ext_root / "tables" / "quality_frame_samples.csv",
        ext_root / "datasets" / "dataset_registry.json",
        ext_root / "datasets" / "extension_hf_geometry_lateral_pan" / "input_manifest.json",
    ]

    if summary_path.is_file():
        checksum_files.extend([summary_path, capture_record_path])
        checksum_files.extend(Path(item["path"]) for item in (pilot or {}).get("artifacts", []))

    for row in comparisons:
        source_summary = Path(row.get("oidn_summary_path", ""))

        if source_summary.is_file():
            checksum_files.append(source_summary)

    checksum_sha = _write_sha256sums(checksum_path, checksum_files)

    blocked = "BLOCKED_BACKEND_ADAPTER_NOT_IMPLEMENTED"
    manifest_path = cross_root / "reports" / "cross_denoiser_manifest.json"
    manifest = {
        "schema": "cross_denoiser_phase_manifest_v1",
        "experiment_id": config["experiment"]["id"],
        "status": blocked,
        "protocol_lock": lock,
        "technical_pilot_status": pilot_status,
        "technical_pilot_artifact_integrity": pilot_integrity,
        "technical_pilot_summary": str(summary_path.resolve()) if summary_path.is_file() else None,
        "technical_pilot_summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
        "paired_pilot_row_count": len(comparisons),
        "paired_pilot_csv": str(comparison_path.resolve()),
        "paired_pilot_csv_sha256": sha256_file(comparison_path),
        "sha256sums_path": str(checksum_path.resolve()),
        "sha256sums_sha256": checksum_sha,
        "confirmatory_optix_region_process_units": 0,
        "timing_validity": "NOT_MEASURED",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(manifest_path, manifest)
    return {
        "status": blocked,
        "pilot_status": pilot_status,
        "paired_pilot_rows": len(comparisons),
        "cross_experiment_root": str(cross_root.resolve()),
        "protocol": str(protocol_path.resolve()),
        "comparison_csv": str(comparison_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "timing_validity": "NOT_MEASURED",
    }
