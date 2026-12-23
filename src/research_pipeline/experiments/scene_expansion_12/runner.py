import argparse
import csv
import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

from ...data.scene_expansion_protocol import canonical_state_fingerprint, capture_file_to_callback_frame
from ...core.hardware import gpu_execution_fingerprint
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir

from ...data.catalog import resolve_path
from ..diagnostics.gpu_cost_study import cuda_runtime_path


from ...core.io import (
    atomic_write_json_sorted_newline as _atomic_json,
    canonical_digest,
    sha256_file,
    utc_now,
)
from ...core.config import read_yaml_mapping as _load_yaml

ROOT = Path(__file__).resolve().parents[4]
SCHEMA = "scene_expansion_12_runner_v1"
UNIT_SCHEMA = "scene_expansion_12_unit_checkpoint_v1"
EXISTING_VIEW_CATALOG_SCHEMA = "reference_revalidation_all_input_views_v1"
EXISTING_VIEW_CATALOG_EXPERIMENT_ID = "denoising_reference_revalidation_20261113"
EXISTING_VIEW_MANIFEST_SCHEMA = "reference_revalidation_input_view_v1"
EXISTING_VIEW_CATALOG_ENV = "RESEARCH_EXISTING_VIEW_MANIFEST"
STATES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "VALIDATED"}
NEW_SCENE_IDS = (
    "IrregularAtrium", "ReflectiveTransitHall", "FiligreeWorkshop",
    "LayeredMesaVista", "ChiaroscuroStudio", "MovingOcclusionGallery",
)
ORIGINAL_SCENE_IDS = (
    "Arcade", "Bunny", "CornellBox", "DynamicOcclusion",
    "GlossyMaterials", "HFGeometry",
)
CORRECTED_ORIGINAL_CAPTURE_SCENE_IDS = frozenset({"DynamicOcclusion", "GlossyMaterials", "HFGeometry"})
CORRECTED_ORIGINAL_SCENE_FILES = {
    "DynamicOcclusion": "dynamic_occlusion.pyscene",
    "GlossyMaterials": "glossy_materials.pyscene",
    "HFGeometry": "hf_geometry.pyscene",
}
EXPECTED_FRAMES = tuple(range(24, 40))




def _rooted(value: str | Path, base: Path = ROOT) -> Path:
    return resolve_path(base, str(value))


def _existing_view_catalog_path(config: dict, *, required: bool = False) -> Path | None:
    raw = os.environ.get(EXISTING_VIEW_CATALOG_ENV) or config.get("existing_512spp_view_manifest")

    if not raw:
        if required:
            raise ValueError(f"No input-view catalog configured; set {EXISTING_VIEW_CATALOG_ENV}")

        return None

    return _rooted(raw)


def _asset_path(value: str | Path) -> Path:
    """Resolve repository assets first, then an explicitly configured scene root."""
    local = _rooted(value)

    if local.exists():
        return local

    external = os.environ.get("RESEARCH_SCENE_ASSET_ROOT")

    if external:
        candidate = (Path(external).expanduser() / str(value).replace("\\", "/")).resolve()

        if candidate.exists():
            return candidate

    return local


def load_configuration(config_path: Path) -> tuple[dict, Path]:
    config_path = _rooted(config_path)
    config = _load_yaml(config_path)

    if config.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported runner configuration schema in {config_path}")

    required = {
        "dataset_config", "generation_jobs", "scene_registry", "trajectory_manifest",
        "combined_trajectory_manifest", "output_root", "experiments", "runtime",
        "execution", "primary_oidn_high", "feature_predictor", "predictor_label_protocol"
    }
    missing = sorted(required - set(config))

    if missing:
        raise ValueError(f"Runner configuration is missing required keys: {missing}")

    return config, config_path


def _source_paths(config: dict, *, include_external: bool = True) -> dict[str, Path]:
    """Resolve declared inputs, including the effective external catalog for fingerprints.

    ``include_external=False`` is used when a caller needs only local protocol documents.
    Dependency fingerprints keep the default and therefore continue to pin the external
    catalog selected by RESEARCH_EXISTING_VIEW_MANIFEST or by the runner configuration.
    """
    paths = {}

    for key in (
            "dataset_config", "generation_jobs", "scene_registry", "trajectory_manifest",
            "streaming_manifest", "feature_predictor_manifest", "analysis_manifest",
            "predictor_label_protocol", "combined_trajectory_manifest",
            "existing_512spp_view_manifest", "existing_runtime_config"
    ):
        if key == "existing_512spp_view_manifest":
            if not include_external:
                continue

            path = _existing_view_catalog_path(config)

            if path is not None:
                paths[key] = path
        elif key in config:
            paths[key] = _rooted(config[key])

    return paths


def _experiment_root(config: dict) -> Path:
    root = _rooted(config["output_root"])
    approved_roots = [
        (ROOT / "runs" / "benchmark").resolve(),
        (ROOT / "runs" / "publication").resolve(),
    ]

    if not any(root == approved or approved in root.parents for approved in approved_roots):
        raise ValueError(f"Experiment output path is outside an approved isolated namespace: {root}")

    return root


def _source_experiment_root(config: dict) -> Path:
    """Resolve captured inputs from an explicit external data root or this run."""
    external = os.environ.get("RESEARCH_DATA_ROOT")

    if external:
        source = Path(external).expanduser().resolve()

        if not source.is_dir() or not (source / "datasets").is_dir():
            raise FileNotFoundError("RESEARCH_DATA_ROOT must contain a datasets/ directory: " + str(source))

        return source

    return _experiment_root(config)


def _load_document(path: Path) -> dict:
    """Load a local YAML or JSON mapping, using strict JSON parsing by extension."""
    text = path.read_text(encoding="utf-8")
    value = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)

    if not isinstance(value, dict):
        raise ValueError(f"Expected a document mapping: {path}")

    return value


def _load_documents(config: dict, *, include_external: bool = False) -> dict[str, dict]:
    """Load protocol documents; external data catalogs are opt-in and validated separately."""
    paths = _source_paths(config, include_external=include_external)
    return {key: _load_document(path) for key, path in paths.items()
            if key not in {"existing_runtime_config"}}


def _load_existing_view_catalog(
    config: dict,
    dataset_id: str | None = None,
    *,
    path: Path | None = None,
) -> tuple[dict, Path]:
    """Load and validate the pinned cohort catalog required for external input views."""
    catalog_path = path or _existing_view_catalog_path(config, required=True)

    if catalog_path is None:
        raise ValueError("An existing 512-SPP input-view catalog path is required")

    if not catalog_path.is_file():
        raise FileNotFoundError(f"Existing 512-SPP input-view catalog is missing: {catalog_path}")

    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Existing 512-SPP input-view catalog is not valid JSON: {catalog_path}") from exc

    if not isinstance(catalog, dict):
        raise ValueError(f"Existing 512-SPP input-view catalog must be a JSON object: {catalog_path}")

    if catalog.get("schema") != EXISTING_VIEW_CATALOG_SCHEMA:
        raise ValueError(f"Unsupported existing 512-SPP input-view catalog schema: {catalog_path}")

    if catalog.get("experiment_id") != EXISTING_VIEW_CATALOG_EXPERIMENT_ID:
        raise ValueError(f"Existing 512-SPP input-view catalog has an incompatible experiment ID: {catalog_path}")

    hashes = catalog.get("view_manifest_sha256")

    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"Existing 512-SPP input-view catalog has no view-manifest hash map: {catalog_path}")

    if type(catalog.get("dataset_count")) is not int or catalog["dataset_count"] != len(hashes):
        raise ValueError(
            f"Existing 512-SPP input-view catalog dataset_count does not match its hash map: {catalog_path}",
        )

    for identity, digest in hashes.items():
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f"Existing 512-SPP input-view catalog contains an invalid dataset ID: {catalog_path}")

        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(
                f"Existing 512-SPP input-view catalog contains an invalid SHA-256 for {identity}: {catalog_path}",
            )

    if dataset_id is not None and dataset_id not in hashes:
        raise ValueError(
            f"Existing 512-SPP input-view catalog does not declare dataset {dataset_id}: {catalog_path}",
        )

    return catalog, catalog_path


def _configuration_index(config: dict, include_secondary: bool = False) -> dict[str, dict]:
    values = {}
    rows = list(config.get("primary_oidn_high", []))

    if include_secondary:
        rows.extend(
            config.get("secondary_configurations", {}).get("oidn_balanced", {}).get("configurations", []),
        )
        rows.extend(
            config.get("secondary_configurations", {}).get("optix_spatial_aov", {}).get("configurations", []),
        )

    for row in rows:
        identifier = str(row.get("id", ""))

        if not identifier or identifier in values:
            raise ValueError(f"Missing or duplicate primary configuration id: {identifier}")

        values[identifier] = dict(row)

    return values


def _all_manifest_rows(combined: dict, include_optional: bool = False) -> list[dict]:
    rows = [dict(row) for row in combined.get("primary_trajectories", [])]

    if include_optional:
        rows.extend(dict(row) for row in combined.get("optional_not_in_primary_cohort", []))

    return rows


def _scene_and_job_indexes(documents: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    registry = documents["scene_registry"]
    jobs = documents["generation_jobs"]
    scene_rows = {str(row["scene_id"]): dict(row) for row in registry.get("new_scenes", [])}
    job_rows = {str(row["trajectory_id"]): dict(row) for row in jobs.get("jobs", [])}
    return scene_rows, job_rows


def _corrected_original_capture_ids(config: dict, job_rows: dict[str, dict]) -> set[str]:
    """Permit only explicitly authorized geometry-v2 backfills of original scenes."""
    requested = set(map(str, config.get("additional_corrected_capture_scene_ids", [])))

    if not requested:
        return set()

    if not requested <= CORRECTED_ORIGINAL_CAPTURE_SCENE_IDS:
        raise ValueError("Additional capture authorization may name only the three corrected original scene IDs")

    allowed: set[str] = set()

    for trajectory_id, job in job_rows.items():
        scene_id = str(job.get("scene_id", ""))
        scene_path = str(job.get("scene_path", "")).replace("\\", "/")

        if scene_id not in requested:
            continue

        expected_suffix = f"datasets/scenes/{CORRECTED_ORIGINAL_SCENE_FILES[scene_id]}"

        if not scene_path.endswith(expected_suffix):
            raise ValueError(f"Corrected original capture is not pinned to its geometry_v2 scene: {trajectory_id}")

        allowed.add(str(trajectory_id))

    return allowed


def _frame_rows(view_manifest: dict) -> dict[int, dict]:
    rows = view_manifest.get("frames", [])

    if not isinstance(rows, list):
        raise ValueError("Input-view manifest frames must be a list")

    result = {}

    for row in rows:
        frame = int(row["frame"])

        if frame in result:
            raise ValueError(f"Duplicate frame in input-view manifest: {frame}")

        result[frame] = row

    return result


def _scene_expansion_manifest_entry(config: dict, row: dict) -> dict:
    source_root = _source_experiment_root(config)
    trajectory_id = str(row["dataset_id"])
    output_root = _experiment_root(config)
    dataset_candidates = [output_root / "datasets" / trajectory_id]

    try:
        _, job_rows = _scene_and_job_indexes(_load_documents(config))
        job = job_rows.get(trajectory_id)

        if job and job.get("output_root_override"):
            override = _rooted(job["output_root_override"])

            if (
                not override.is_relative_to((ROOT / 'runs' / 'publication').resolve())
                and not override.is_relative_to((ROOT / 'runs' / 'benchmark').resolve())
            ):
                raise ValueError(f"Capture output override is outside an approved experiment namespace: {override}")

            dataset_candidates.insert(0, override / "datasets" / trajectory_id)
    except (KeyError, OSError):
        pass

    dataset_candidates.append(source_root / "datasets" / trajectory_id)
    dataset_root = next((candidate for candidate in dataset_candidates
                         if (candidate / "input_manifest.json").is_file()
                         and (candidate / "generation_complete.json").is_file()), dataset_candidates[0])
    checkpoint_roots = [
        output_root / "runner" / "checkpoints",
        source_root / "runner" / "checkpoints"
    ]
    checkpoint_roots = list(dict.fromkeys(path.resolve() for path in checkpoint_roots))

    for checkpoint_root in checkpoint_roots:
        capture_checkpoints = (checkpoint_root / str(config["experiments"]["input_and_reference"]) / "units")

        if not capture_checkpoints.is_dir():
            continue

        candidates = []

        for state_path in capture_checkpoints.glob("*/unit_state.json"):
            state = _read_unit_state(state_path)

            if state.get("trajectory_id") == str(row["dataset_id"]) and state.get("status") == "VALIDATED":
                manifest = Path(state.get("input_manifest", ""))
                complete = Path(state.get("generation_complete", ""))

                if manifest.is_file() and complete.is_file():
                    candidates.append((state_path.parent.name, manifest.parent, state))

        if candidates:
            _attempt_rank = lambda value: int(re.search(r"attempt(\d+)$", value[0]).group(1)) \
                if re.search(r"attempt(\d+)$", value[0]) else 0
            _, selected_root, _ = max(candidates, key=_attempt_rank)
            dataset_root = selected_root
            break

    manifest_path = dataset_root / "input_manifest.json"
    complete_path = dataset_root / "generation_complete.json"

    if not manifest_path.is_file() or not complete_path.is_file():
        raise FileNotFoundError(f"Scene-expansion data are not yet complete: {row['dataset_id']}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    complete = json.loads(complete_path.read_text(encoding="utf-8"))

    if complete.get("status") != "COMPLETE" or complete.get("input_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"Generated dataset is not hash-valid and complete: {row['dataset_id']}")

    frame_table = manifest.get("frames", {})

    if not isinstance(frame_table, dict):
        raise ValueError(f"Generated frame table is malformed: {row['dataset_id']}")

    frames = list(map(int, row.get("frames", EXPECTED_FRAMES)))

    if sorted(map(int, frame_table)) != list(EXPECTED_FRAMES):
        raise ValueError(f"Generated package does not contain exactly frames 24..39: {row['dataset_id']}")

    for frame in map(int, EXPECTED_FRAMES):
        frame_record = frame_table[str(frame)]
        identity = frame_record.get("state_identity")

        if (not identity or frame_record.get("frame_state_id") != identity.get("frame_state_id")
            or int(frame_record.get("callback_frame", -1)) != capture_file_to_callback_frame(frame)
            or canonical_state_fingerprint(identity) != frame_record.get("state_fingerprint")):
            raise ValueError(f"Reference state identity is incomplete or mismatched: {row['dataset_id']}/f{frame}")

    inputs_dir = dataset_root / "inputs"
    motion_first = Path(frame_table[str(frames[0])]["motion_vector"]["path"])
    motion_pattern = _pattern_for_frame_path(motion_first, frames[0])
    return {
        **row,
        "sequence_id": str(row["dataset_id"]),
        "frames": frames,
        "resolution": list(map(int, manifest.get("resolution", row.get("resolution", [960, 540])))),
        "input_dir": str(inputs_dir.resolve()),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "generation_complete": str(complete_path.resolve()),
        "generation_complete_sha256": sha256_file(complete_path),
        "inputs": {name: f"frame{{frame:04d}}_{name}.pfm" for name in ("color", "albedo", "normal")},
        "reference_pattern": "frame{frame:04d}_reference.pfm",
        "motion_vector_pattern": motion_pattern,
        "motion_vector_channels": [0, 1],
        "reference_kind": str(manifest.get("reference_kind", "independent_pathtracer_monte_carlo_mean")),
        "independent_reference_available": bool(manifest.get("independent_reference_available", True)),
        "artifact_sha256": complete.get("artifact_sha256", {}),
        "frame_manifest": frame_table,
    }


def _pattern_for_frame_path(path: Path, frame: int) -> str:
    path_text = str(path.resolve())
    token = re.compile(rf"(?<=\.){int(frame)}(?=\.exr$)")
    changed, count = token.subn("{frame}", path_text)

    if count != 1:
        raise ValueError(f"Cannot identify a unique motion frame token in {path}")

    return changed


def resolve_trajectory(config: dict, row: dict, require_files: bool = False) -> dict:
    if row.get("corrected_capture_override") is True or \
        row.get("source_kind") == "generated_scene_expansion_dataset" or \
        row.get("source_kind") == "prepared_original_backfill":
        entry = _scene_expansion_manifest_entry(config, row)

        if require_files:
            _validate_entry_files(config, entry)

        return entry

    dataset_id = str(row["dataset_id"])
    catalog, catalog_path = _load_existing_view_catalog(config, dataset_id)
    expected_view_hash = catalog["view_manifest_sha256"][dataset_id]
    view_root_raw = os.environ.get("RESEARCH_EXISTING_VIEW_ROOT") or config.get("existing_512spp_view_root")
    view_root = _rooted(view_root_raw) if view_root_raw else None

    if view_root is None:
        view_root = ROOT / "results/reference_512spp/manifests/input_views"

    manifest_path = view_root / dataset_id / "view_manifest.json"

    try:
        view = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Existing 512-SPP input-view manifest is not valid JSON: {manifest_path}") from exc

    if not isinstance(view, dict) or view.get("schema") != EXISTING_VIEW_MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported existing 512-SPP input-view manifest schema: {manifest_path}")

    if sha256_file(manifest_path) != expected_view_hash:
        raise ValueError(
            f"Existing 512-SPP input-view manifest is not pinned by its cohort catalog: {manifest_path}",
        )

    source_hash = view.get("source_manifest_sha256")

    if not isinstance(source_hash, str) or re.fullmatch(r"[0-9a-f]{64}", source_hash) is None:
        raise ValueError(
            f"Existing 512-SPP input-view manifest has an invalid source-manifest SHA-256: {manifest_path}",
        )

    if view.get("dataset_id") != dataset_id:
        raise ValueError(f"Existing 512-SPP view belongs to a different dataset: {manifest_path}")

    frames_map = _frame_rows(view)
    frames = list(map(int, row.get("frames", EXPECTED_FRAMES)))

    if set(frames_map) != set(frames):
        raise ValueError(f"Existing 512-SPP view has missing or extra frame records: {row['dataset_id']}")

    normalized_frames = {}

    for frame in frames:
        source_record = dict(frames_map[frame])
        reference_record = dict(source_record.get("reference", {}))
        declared_spp = source_record.get("combined_spp", reference_record.get("samples_per_pixel"))
        reference_record["samples_per_pixel"] = declared_spp
        source_record["reference"] = reference_record
        source_record["frame_state_id"] = str(source_record.get("state_id", f"{row['dataset_id']}/frame_{int(frame):04d}"))
        normalized_frames[str(frame)] = source_record

    input_dir = manifest_path.parent
    entry = {
        **row,
        "sequence_id": str(row["dataset_id"]),
        "frames": frames,
        "input_dir": str(input_dir.resolve()),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "input_view_catalog": str(catalog_path.resolve()),
        "input_view_catalog_sha256": sha256_file(catalog_path),
        "original_source_manifest_sha256": view.get("source_manifest_sha256"),
        "inputs": {name: f"frame{{frame:04d}}_{name}.pfm" for name in ("color", "albedo", "normal")},
        "reference_pattern": "frame{frame:04d}_reference.pfm",
        "motion_vector_pattern": str(view["motion_vector_pattern"]),
        "motion_vector_channels": [0, 1],
        "reference_kind": "independent_pathtracer_monte_carlo_mean",
        "independent_reference_available": True,
        "frame_manifest": normalized_frames,
        "source_motion_hashes": view.get("source_motion_hashes", {}),
    }

    if require_files:
        _validate_entry_files(config, entry)

    return entry


def _file_from_manifest(record: dict, role: str) -> tuple[Path, str | None]:
    if "outputs" in record:
        item = record["outputs"].get(role)
    else:
        item = record.get("inputs", {}).get(role)

        if role == "reference":
            item = record.get("reference")

    if not isinstance(item, dict) or "path" not in item:
        raise ValueError(f"Frame manifest lacks {role} path")

    return Path(item["path"]), item.get("sha256")


def _required_data_files(entry: dict) -> list[dict[str, Any]]:
    frames = list(map(int, entry["frames"]))

    if frames != list(EXPECTED_FRAMES):
        raise ValueError(f"Streaming trajectories must use frame IDs {EXPECTED_FRAMES}")

    manifest = entry["frame_manifest"]
    inventory: list[dict[str, Any]] = []

    for frame in frames:
        record = manifest[str(frame)]
        state_id = str(
            record.get("frame_state_id", record.get("state_id", f"{entry['dataset_id']}/frame_{int(frame):04d}")),
        )
        state_fingerprint = record.get("state_fingerprint")
        identity_provenance = ("complete_render_state_fingerprint" if state_fingerprint
                               else "pinned_existing_source_manifest_state_id")

        for role in ("color", "albedo", "normal", "reference"):
            path, expected = _file_from_manifest(record, role)
            inventory.append({
                "frame": frame, "role": role, "path": str(path.resolve()),
                "manifest_sha256": expected, "state_id": state_id,
                "state_fingerprint": state_fingerprint,
                "identity_provenance": identity_provenance
            })

        ref = record.get("reference", {})

        if "samples_per_pixel" in ref and int(ref["samples_per_pixel"]) != 512:
            raise ValueError(
                f"Reference is not the prepared nominal 512-SPP reference: {entry['dataset_id']}/f{frame}",
            )

        motion = entry["motion_vector_pattern"].format(frame=frame)
        motion_path = Path(motion)
        source_motion_hashes = entry.get("source_motion_hashes", {})
        expected_motion = source_motion_hashes.get(str(motion_path.resolve())) or (
            source_motion_hashes.get(str(motion_path))
        )

        if not expected_motion:
            expected_motion = (
                entry.get("artifact_sha256", {}).get(str(motion_path.resolve()))
                or entry.get("artifact_sha256", {}).get(str(motion_path))
            )

        inventory.append({
            "frame": frame, "role": "motion", "path": str(motion_path.resolve()),
            "manifest_sha256": expected_motion, "state_id": state_id,
            "state_fingerprint": state_fingerprint,
            "identity_provenance": identity_provenance
        })

    return inventory


def _dataset_audit_path(config: dict, trajectory_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(trajectory_id))
    return (_experiment_root(config) / "runner" / "dataset_audits" / f"{safe_id}.json")


def _audit_data_entry(config: dict, entry: dict) -> dict:
    """Hash input/reference files once, then store a stat-checked immutable audit marker."""
    manifest_path = Path(entry["input_manifest"])

    if not manifest_path.is_file() or sha256_file(manifest_path) != entry["input_manifest_sha256"]:
        raise ValueError(f"Input manifest is missing or changed: {manifest_path}")

    complete_path = Path(entry["generation_complete"]) if entry.get("generation_complete") else None

    if complete_path is not None:
        if not complete_path.is_file() or sha256_file(complete_path) != entry["generation_complete_sha256"]:
            raise ValueError(f"Generation completion record is missing or changed: {complete_path}")

    marker_path = _dataset_audit_path(config, str(entry["dataset_id"]))
    expected_inventory = _required_data_files(entry)
    manifest_spp: dict[int, int | None] = {}

    for frame in map(int, entry["frames"]):
        record = entry["frame_manifest"][str(frame)]
        ref = record.get("reference", {})
        spp = ref.get("samples_per_pixel") if isinstance(ref, dict) else None
        manifest_spp[frame] = int(spp) if isinstance(spp, (int, float, str)) else None

        if manifest_spp[frame] != 512:
            raise ValueError(
                f"Reference manifest must explicitly declare nominal 512 SPP: {entry['dataset_id']}/f{frame}",
            )

    if marker_path.exists():
        existing = json.loads(marker_path.read_text(encoding="utf-8"))

        if existing.get("schema") != "scene_expansion_12_dataset_audit_v1" or \
            existing.get("status") != "VALIDATED":
            raise ValueError(f"Existing dataset audit marker is not valid: {marker_path}")

        if (existing.get("input_manifest_sha256") != entry["input_manifest_sha256"] or
            existing.get("generation_complete_sha256") != entry.get("generation_complete_sha256") or
            existing.get("input_view_catalog_sha256") != entry.get("input_view_catalog_sha256")):
            raise ValueError("Source manifest changed after data audit; use a new experiment ID")

        old_by_key = {(row["frame"], row["role"], row["path"]): row
                      for row in existing.get("files", [])}

        if set(old_by_key) != {(row["frame"], row["role"], row["path"])
                               for row in expected_inventory}:
            raise ValueError("Required input/AOV/reference inventory changed after data audit")

        for item in expected_inventory:
            audited = old_by_key[(item["frame"], item["role"], item["path"])]
            path = Path(item["path"])

            if not path.is_file():
                raise FileNotFoundError(f"Audited source file is missing: {path}")

            stat = path.stat()

            if (stat.st_size != int(audited["size_bytes"]) or
                stat.st_mtime_ns != int(audited["mtime_ns"]) or
                item.get("manifest_sha256") not in (None, audited["sha256"])):
                raise ValueError(
                    f"Audited source file changed; preserve the old run and prepare a new dataset ID: {path}",
                )

        marker_sha = sha256_file(marker_path)
        return {
            "path": str(marker_path.resolve()), "sha256": marker_sha,
            "file_count": len(existing["files"]), "status": "REUSED_STAT_VALIDATED_AUDIT"
        }

    files = []
    state_to_reference: dict[str, str] = {}
    reference_to_state: dict[str, str] = {}

    for item in expected_inventory:
        path = Path(item["path"])

        if not path.is_file():
            raise FileNotFoundError(f"Missing {item['role']} frame {item['frame']}: {path}")

        digest = sha256_file(path)

        if item.get("manifest_sha256") and digest != item["manifest_sha256"]:
            raise ValueError(f"Hash mismatch for {item['role']} frame {item['frame']}: {path}")

        if item["role"] == "reference":
            previous = state_to_reference.setdefault(str(item["state_id"]), digest)

            if previous != digest:
                raise ValueError(f"One declared rendered state maps to multiple references: {item['state_id']}")

            previous_state = reference_to_state.setdefault(digest, str(item["state_id"]))

            if previous_state != str(item["state_id"]):
                raise ValueError(
                "A reference file is shared by distinct frame-state IDs; "
                "this runner requires explicit full-identity deduplication",
                )

        stat = path.stat()
        files.append({**item, "sha256": digest, "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})

    marker = {
        "schema": "scene_expansion_12_dataset_audit_v1", "status": "VALIDATED",
        "trajectory_id": str(entry["dataset_id"]), "scene_id": str(entry["scene_id"]),
        "source_kind": str(entry.get("source_kind", "generated_scene_expansion_dataset")),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": entry["input_manifest_sha256"],
        "input_view_catalog": entry.get("input_view_catalog"),
        "input_view_catalog_sha256": entry.get("input_view_catalog_sha256"),
        "generation_complete": str(complete_path.resolve()) if complete_path else None,
        "generation_complete_sha256": entry.get("generation_complete_sha256"),
        "frame_ids": list(map(int, entry["frames"])), "reference_spp_by_frame": manifest_spp,
        "inventory_sha256": canonical_digest(expected_inventory), "files": files, "audited_utc": utc_now()
    }
    marker["audit_fingerprint"] = canonical_digest({key: marker[key] for key in (
        "trajectory_id", "scene_id", "input_manifest_sha256", "input_view_catalog_sha256",
        "generation_complete_sha256",
        "frame_ids", "reference_spp_by_frame", "inventory_sha256", "files"
    )})
    _atomic_json(marker_path, marker)
    return {"path": str(marker_path.resolve()), "sha256": sha256_file(marker_path), "file_count": len(files), "status": "VALIDATED"}


def _validate_entry_files(config: dict, entry: dict) -> dict:
    """Require a completed one-time content audit; use cheap stat checks per unit."""
    marker_path = _dataset_audit_path(config, str(entry["dataset_id"]))

    if not marker_path.is_file():
        raise RuntimeError(f"Run the separately authorized one-time data audit first: {entry['dataset_id']}")

    marker = json.loads(marker_path.read_text(encoding="utf-8"))

    if marker.get("schema") != "scene_expansion_12_dataset_audit_v1" or marker.get("status") != "VALIDATED":
        raise ValueError(f"Dataset audit is not validated: {marker_path}")

    expected_audit_fingerprint = canonical_digest({key: marker[key] for key in (
        "trajectory_id", "scene_id", "input_manifest_sha256", "input_view_catalog_sha256",
        "generation_complete_sha256",
        "frame_ids", "reference_spp_by_frame", "inventory_sha256", "files"
    )})

    if marker.get("audit_fingerprint") != expected_audit_fingerprint:
        raise ValueError("Dataset audit marker failed its internal fingerprint check")

    if marker.get("input_manifest_sha256") != entry["input_manifest_sha256"] or \
        marker.get("inventory_sha256") != canonical_digest(_required_data_files(entry)):
        raise ValueError("Input inventory changed after its one-time content audit")

    if entry.get("generation_complete_sha256") != marker.get("generation_complete_sha256"):
        raise ValueError("Generated data completion manifest changed after audit")

    if entry.get("input_view_catalog_sha256") != marker.get("input_view_catalog_sha256"):
        raise ValueError("Existing input-view catalog changed after data audit")

    audited = {(row["frame"], row["role"], row["path"]): row for row in marker.get("files", [])}

    for item in _required_data_files(entry):
        key = (item["frame"], item["role"], item["path"])
        row = audited.get(key)
        path = Path(item["path"])

        if row is None or not path.is_file():
            raise FileNotFoundError(f"A required source file is absent from the completed audit: {path}")

        stat = path.stat()

        if stat.st_size != int(row["size_bytes"]) or stat.st_mtime_ns != int(row["mtime_ns"]):
            raise ValueError(f"Audited source file metadata changed: {path}")

        if item.get("manifest_sha256") not in (None, row["sha256"]):
            raise ValueError(f"Manifest hash does not match the audited source file: {path}")

    if sha256_file(Path(entry["input_manifest"])) != entry["input_manifest_sha256"]:
        raise ValueError(f"Input manifest hash changed: {entry['input_manifest']}")

    if entry.get("input_view_catalog"):
        catalog_path = Path(entry["input_view_catalog"])

        if not catalog_path.is_file() or sha256_file(catalog_path) != entry["input_view_catalog_sha256"]:
            raise ValueError(f"Existing input-view catalog is missing or changed: {catalog_path}")

    if entry.get("generation_complete"):
        complete_path = Path(entry["generation_complete"])

        if not complete_path.is_file() or sha256_file(complete_path) != entry["generation_complete_sha256"]:
            raise ValueError(f"Generation completion record is missing or changed: {complete_path}")

    return {"path": str(marker_path.resolve()), "sha256": sha256_file(marker_path), "audit_fingerprint": marker["audit_fingerprint"]}


def _regions(width: int, height: int, halo: int, core: int = 160) -> list[dict]:
    rows = []
    region_id = 0

    for y in range(0, height, core):
        for x in range(0, width, core):
            core_w, core_h = min(core, width - x), min(core, height - y)
            x0, y0 = max(0, x - halo), max(0, y - halo)
            x1, y1 = min(width, x + core_w + halo), min(height, y + core_h + halo)
            rows.append(
                {"region_id": region_id, "input_rect": [x0, y0, x1 - x0, y1 - y0], "core_rect": [x, y, core_w, core_h]},
            )
            region_id += 1

    return rows


def _sequence_type(row: dict) -> str:
    value = str(row.get("sequence_type", row.get("kind", ""))).lower()

    if value in {"camera_cut", "cut"} or "cut" in str(row.get("dataset_id", "")).lower():
        return "camera_cut"

    if value in {"lateral_pan", "pan"} or "pan" in str(row.get("dataset_id", "")).lower():
        return "lateral_pan"

    if value == "static":
        return "static"

    raise ValueError(f"Unknown sequence type for {row.get('dataset_id')}: {value}")


def static_audit(config_path: Path) -> dict:
    from .runner_audit import static_audit as implementation
    return implementation(config_path=config_path, load_documents=_load_documents)


def audit_data(
    config_path: Path,
    trajectory_ids: list[str] | None = None,
    include_optional: bool = False,
) -> dict:
    from .runner_audit import audit_data as implementation
    return implementation(
        config_path=config_path,
        trajectory_ids=trajectory_ids,
        include_optional=include_optional,
    )


def _build_plan(config: dict, include_optional_backfill: bool = False,
                include_optix: bool = False,
                trajectory_ids: list[str] | None = None,
                configuration_ids: list[str] | None = None) -> dict:
    """Expand the locked cohort and method design into fingerprinted process units.

    Ordinary methods receive one quality unit and the configured timing repetitions.
    FeaturePredictor gets separate transfer units for new scenes and leave-one-scene-out
    units for every scene; its model modes therefore do not share a generic unit key.
    Source, asset, model, and worker hashes bind the resulting plan to its design.
    """
    docs = _load_documents(config)
    combined = docs["combined_trajectory_manifest"]
    configurations = _configuration_index(config)
    primary_configuration_ids = set(configurations)

    if include_optix:
        configurations.update(
            {
                key: value
                for key, value in _configuration_index(config, include_secondary=True).items()
                if value.get("backend") == "optix_spatial_aov"
            }
        )

    trajectory_rows = _all_manifest_rows(combined, include_optional=include_optional_backfill)

    if trajectory_ids is not None:
        requested_trajectories = list(dict.fromkeys(map(str, trajectory_ids)))
        available_trajectories = {str(row["dataset_id"]) for row in trajectory_rows}
        unknown_trajectories = set(requested_trajectories) - available_trajectories

        if unknown_trajectories:
            raise ValueError(f"Unknown trajectory ID(s) for this plan: {sorted(unknown_trajectories)}")

        requested_set = set(requested_trajectories)
        trajectory_rows = [row for row in trajectory_rows if str(row["dataset_id"]) in requested_set]

        if not trajectory_rows:
            raise ValueError("The selected plan contains no trajectory units")

    if configuration_ids is not None:
        requested_configurations = list(dict.fromkeys(map(str, configuration_ids)))
        unknown_configurations = set(requested_configurations) - set(configurations)

        if unknown_configurations:
            raise ValueError(f"Unknown configuration ID(s) for this plan: {sorted(unknown_configurations)}")

        configurations = {key: value for key, value in configurations.items()
                          if key in set(requested_configurations)}

        if not configurations:
            raise ValueError("The selected plan contains no configuration units")

    units = []
    new_scenes = set(config["feature_predictor"]["transfer_test_scenes"])
    timing_repetitions = int(config["execution"]["timing_process_repetitions"])

    def add_unit(
        kind: str,
        experiment_id: str,
        trajectory: dict,
        configuration_id: str,
        repetition: int,
        model_mode: str | None,
        heldout_scene: str | None,
    ) -> None:
        units.append({
            "experiment_kind": kind, "experiment_id": experiment_id,
            "dataset_id": trajectory["dataset_id"], "scene_id": trajectory["scene_id"],
            "trajectory_id": trajectory["dataset_id"], "configuration_id": configuration_id,
            "model_mode": model_mode, "heldout_scene": heldout_scene,
            "repetition": repetition, "state": "PENDING",
            "optional_backfill": trajectory.get("source_kind") == "prepared_original_backfill"
        })

    for row in trajectory_rows:
        for configuration_id, setting in configurations.items():
            if setting["method"] != "FeaturePredictor":
                quality_exp = "optix_quality" if setting.get("backend") == "optix_spatial_aov" else "quality"
                timing_exp = "optix_timing" if setting.get("backend") == "optix_spatial_aov" else "timing"
                add_unit("quality", str(config["experiments"][quality_exp]), row, configuration_id, 1, None, None)

                for repetition in range(1, timing_repetitions + 1):
                    add_unit(
                        "timing",
                        str(config["experiments"][timing_exp]),
                        row,
                        configuration_id,
                        repetition,
                        None,
                        None,
                    )
            else:
                if row["scene_id"] in new_scenes:
                    transfer_id = str(config["experiments"]["six_to_six_transfer"])
                    add_unit("quality", transfer_id, row, configuration_id, 1, "transfer", None)

                    for repetition in range(1, timing_repetitions + 1):
                        add_unit("timing", transfer_id, row, configuration_id, repetition, "transfer", None)

                loso_id = str(config["experiments"]["twelve_scene_loso"])
                add_unit("quality", loso_id, row, configuration_id, 1, "loso", row["scene_id"])

                for repetition in range(1, timing_repetitions + 1):
                    add_unit("timing", loso_id, row, configuration_id, repetition, "loso", row["scene_id"])

    source_hashes = {}

    for key, path in _source_paths(config).items():
        if not path.is_file():
            raise FileNotFoundError(f"A declared runner source is missing: {path}")

        source_hashes[key] = sha256_file(path)

    implementation_paths = (
        "src/research_pipeline/cli.py",
        "src/research_pipeline/core/checkpoints.py",
        "src/research_pipeline/core/dataset_generation.py",
        "src/research_pipeline/core/dataset_validation.py",
        "src/research_pipeline/core/environment.py",
        "src/research_pipeline/core/hardware.py",
        "src/research_pipeline/core/provenance.py",
        "src/research_pipeline/core/regions.py",
        "src/research_pipeline/core/reporting.py",
        "src/research_pipeline/core/runtime.py",
        "src/research_pipeline/core/worker_execution.py",
        "src/research_pipeline/experiments/scene_expansion_12/runner.py",
        "src/research_pipeline/experiments/scene_expansion_12/runner_audit.py",
        "src/research_pipeline/experiments/scene_expansion_12/runner_execution.py",
        "src/research_pipeline/experiments/scene_expansion_12/runner_predictor.py",
        "src/research_pipeline/experiments/scene_expansion_12/runner_timing.py",
        "src/research_pipeline/data/scene_expansion_protocol.py",
        "src/research_pipeline/experiments/scene_expansion_12/execution.py",
        "src/research_pipeline/experiments/scene_expansion_12/manifest.py",
        "src/research_pipeline/experiments/scene_expansion_12/smoke.py",
        "src/research_pipeline/experiments/scene_expansion_12/predictor_labels.py",
        "src/research_pipeline/experiments/scene_expansion_12/analysis.py",
        "src/research_pipeline/data/generation.py",
        "src/research_pipeline/data/falcor_capture.py",
        "src/research_pipeline/workers/streaming.py",
        "src/research_pipeline/workers/shared_state_oracle.py",
        "src/research_pipeline/data/animation.py",
    )

    for relative in implementation_paths:
        path = _rooted(relative)

        if not path.is_file():
            raise FileNotFoundError(f"A required implementation source is missing: {path}")

        source_hashes[f"implementation:{relative}"] = sha256_file(path)

    asset_paths = set()

    for job in docs["generation_jobs"].get("jobs", []):
        for field in ("scene_path",):
            if job.get(field):
                asset_paths.add(_rooted(job[field]))

        animation = job.get("animation") or {}

        for field in ("source_animation_usda",):
            if animation.get(field):
                asset_paths.add(_rooted(animation[field]))

    for path in sorted(asset_paths, key=str):
        if not path.is_file():
            raise FileNotFoundError(f"A declared scene/animation asset is missing: {path}")

        source_hashes[f"asset:{path.relative_to(ROOT).as_posix()}"] = sha256_file(path)

    transfer_model = _rooted(config["feature_predictor"]["transfer_model"])

    if not transfer_model.is_file():
        raise FileNotFoundError(f"The original six-scene transfer model is missing: {transfer_model}")

    source_hashes["feature_predictor_transfer_model"] = sha256_file(transfer_model)

    for key in ("existing_training_labels_csv", "existing_training_manifest"):
        source = _rooted(config["feature_predictor"][key])

        if not source.is_file():
            raise FileNotFoundError(f"A pinned original FeaturePredictor source is missing: {source}")

        hash_key = "existing_training_labels_sha256" if key.endswith("_csv") else "existing_training_manifest_sha256"
        expected = str(config["feature_predictor"][hash_key])

        if sha256_file(source) != expected.lower():
            raise ValueError(f"Pinned original FeaturePredictor source changed: {source}")

        source_hashes[f"feature_predictor:{key}"] = expected.lower()

    design = {
        "schema": "scene_expansion_12_design_fingerprint_v1",
        "runner_config": config, "source_hashes": source_hashes,
        "worker_sha256": sha256_file(ROOT / config["runtime"]["worker"]),
        "trajectory_ids": [row["dataset_id"] for row in trajectory_rows],
        "configuration_ids": list(configurations)
    }
    return {
        "schema": "scene_expansion_12_execution_plan_v1", "status": "PREPARED_UNTESTED",
        "created_utc": utc_now(), "design_fingerprint": canonical_digest(design),
        "design": design, "units": units,
        "counts": {
            "trajectories": len(trajectory_rows), "frames_per_trajectory": len(EXPECTED_FRAMES),
            "configuration_count": len(configurations),
            "primary_configurations": sum(key in primary_configuration_ids for key in configurations),
            "optix_configurations": sum(value.get("backend") == "optix_spatial_aov" for value in configurations.values()),
            "quality_units": sum(unit["experiment_kind"] == "quality" for unit in units),
            "timing_process_units": sum(unit["experiment_kind"] == "timing" for unit in units),
            "frame_states": len(trajectory_rows) * len(EXPECTED_FRAMES)
        }
    }


def _runtime(config: dict, backend: str = "oidn_cuda") -> dict:
    """Resolve native paths only when a future execution command is explicit."""

    if backend == "optix_spatial_aov":
        runtime = config["runtime"]
        device_id = int(runtime.get("optix_device_id", 0))

        if device_id != 0:
            raise ValueError("The current OptiX C ABI implementation is pinned to CUDA device 0")

        library = _rooted(runtime.get("optix_native_library", "tmp/optix_standalone/research_optix_backend.dll"))

        if not library.is_file():
            raise FileNotFoundError(f"Standalone OptiX native library is missing: {library}")

        return {
            "backend": backend, "optix_native_library": str(library),
            "optix_device_id": device_id,
            "runtime_hashes": {str(library.resolve()): sha256_file(library)}
        }

    if backend != "oidn_cuda":
        raise ValueError(f"Unsupported streaming backend: {backend}")


    full = _load_yaml(_rooted(config["existing_runtime_config"]))
    oidn = full["oidn"]
    binary_dir = resolve_oidn_binary_dir(oidn.get("binary_dir"), ROOT)
    implementation = oidn_implementation_record()
    cuda_override = os.environ.get("RESEARCH_CUDART_DLL")
    cuda_path = Path(cuda_override).expanduser().resolve() if cuda_override else cuda_runtime_path()

    if cuda_override and not cuda_path.is_file():
        raise FileNotFoundError(f"RESEARCH_CUDART_DLL is missing: {cuda_path}")

    paths = [binary_dir / "OpenImageDenoise.dll", binary_dir / "OpenImageDenoise_device_cuda.dll", cuda_path]
    missing = [str(path) for path in paths if not path.is_file()]

    if missing:
        raise FileNotFoundError("Missing OIDN/CUDA runtime files: " + ", ".join(missing))

    return {
        "backend": backend, "binary_dir": str(binary_dir), "oidn_implementation": implementation,
        "cudart_path": str(cuda_path),
        "input_scale": float(oidn.get("input_scale", 1.0)),
        "runtime_hashes": {str(path.resolve()): sha256_file(path) for path in paths}
    }


def _regions_by_halo(width: int, height: int, halo: int) -> dict[str, list[dict]]:
    return {str(halo): _regions(width, height, halo)}


def _predictor_feature_names(payload: dict) -> list[str]:
    """Read the feature contract from supported predictor checkpoint layouts."""
    names = payload.get("feature_names") or payload.get("features") or \
            payload.get("model", {}).get("feature_names", [])
    return list(names)


def _model_payload(
    config: dict,
    config_id: str,
    trajectory: dict,
    model_mode: str | None,
    heldout_scene: str | None,
) -> tuple[dict | None, str | None]:
    setting = _configuration_index(config, include_secondary=True)[config_id]

    if setting["method"] != "FeaturePredictor":
        if model_mode is not None or heldout_scene is not None:
            raise ValueError("Model mode/fold was supplied for a non-FeaturePredictor configuration")

        return None, None

    if model_mode == "transfer":
        if trajectory["scene_id"] not in config["feature_predictor"]["transfer_test_scenes"]:
            raise ValueError("Six-to-six transfer may be evaluated only on the six new scenes")

        path = _rooted(config["feature_predictor"]["transfer_model"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected_scenes = set(config["feature_predictor"]["transfer_training_scenes"])

        if set(payload.get("training_scenes", [])) != expected_scenes:
            raise ValueError("Transfer checkpoint training scenes differ from the locked original six")

        if payload.get("schema") != "targeted_validation_feature_predictor_v1" or \
            payload.get("ridge_alpha") != float(config["feature_predictor"]["ridge_alpha"]):
            raise ValueError("Transfer checkpoint schema or alpha does not match the prepared model")

        if _predictor_feature_names(payload) != list(config["feature_predictor"]["feature_names"]):
            raise ValueError("Transfer checkpoint feature set differs from the locked runner configuration")

        label_csv = Path(payload["label_csv"])

        if not label_csv.is_file() or sha256_file(label_csv) != payload.get("label_csv_sha256"):
            raise ValueError("Transfer checkpoint label provenance is missing or hash-invalid")

        return payload["model"], sha256_file(path)

    if model_mode == "loso":
        if not heldout_scene or heldout_scene != trajectory["scene_id"]:
            raise ValueError("LOSO model evaluation requires the trajectory scene to equal the held-out scene")

        if not _transfer_frozen_path(config).is_file():
            raise ValueError("The six-to-six transfer evaluation must be analyzed and frozen before LOSO fitting")

        loso_root = (Path(os.environ["RESEARCH_LOSO_MODEL_ROOT"]).expanduser().resolve()
                     if os.environ.get("RESEARCH_LOSO_MODEL_ROOT")
                     else _rooted(config["feature_predictor"]["loso_model_root"]))
        model_path = loso_root / f"test_{heldout_scene}.json"
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        expected_training = sorted((set(ORIGINAL_SCENE_IDS) | set(NEW_SCENE_IDS)) - {heldout_scene})

        if (payload.get("schema") != "scene_expansion_12_feature_predictor_loso_v1"
            or payload.get("test_scene") != heldout_scene
            or sorted(payload.get("training_scenes", [])) != expected_training
            or payload.get("feature_names") != list(config["feature_predictor"]["feature_names"])
            or float(payload.get("ridge_alpha", -1.0)) != float(config["feature_predictor"]["ridge_alpha"])):
            raise ValueError(f"LOSO checkpoint is not scene-disjoint: {model_path}")

        labels_path = Path(payload.get("training_labels_csv", ""))

        if not labels_path.is_file() or sha256_file(labels_path) != payload.get("training_labels_sha256"):
            raise ValueError(f"LOSO training-label provenance is missing or hash-invalid: {model_path}")

        labels_manifest_path = Path(payload.get("training_labels_manifest", ""))

        if (not labels_manifest_path.is_file()
            or sha256_file(labels_manifest_path) != payload.get("training_labels_manifest_sha256")):
            raise ValueError(f"LOSO training-label manifest is missing or hash-invalid: {model_path}")

        expected_fold = canonical_digest({key: payload[key] for key in (
            "test_scene", "training_scenes", "feature_names", "ridge_alpha",
            "training_labels_sha256", "training_labels_manifest_sha256", "training_rows"
        )})

        if payload.get("fold_fingerprint") != expected_fold:
            raise ValueError(f"LOSO fold fingerprint is missing or inconsistent: {model_path}")

        unit_key = f"loso_fold__{heldout_scene}__{payload['training_labels_sha256'][:12]}"
        _, state_path = _unit_paths(config, str(config["experiments"]["twelve_scene_loso"]), unit_key)
        fold_state = _read_unit_state(state_path)

        if (not fold_state or fold_state.get("status") != "VALIDATED"
            or fold_state.get("model_sha256") != sha256_file(model_path)):
            raise ValueError(f"LOSO model lacks a matching VALIDATED training checkpoint: {model_path}")

        return payload["model"], sha256_file(model_path)

    raise ValueError("FeaturePredictor requires --model-mode transfer or --model-mode loso")


def _transfer_frozen_path(config: dict) -> Path:
    return _experiment_root(config) / "runner" / "checkpoints" / str(config["experiments"]["six_to_six_transfer"]) / "transfer_evaluation_frozen.json"


def _worker_job(config: dict, entry: dict, configuration: dict, runtime: dict,
                output_dir: Path, repetition: int, predictor: dict | None,
                experiment_kind: str, configuration_sha256: str,
                report_frames: list[int] | None = None) -> dict:
    width, height = map(int, entry["resolution"])
    backend = str(configuration.get("backend", "oidn_cuda"))

    if backend == "optix_spatial_aov":
        context_contract = configuration.get("context_contract")

        if context_contract not in {"full_frame", "sdk_owned_overlap"}:
            raise ValueError("OptiX configuration must declare full_frame or sdk_owned_overlap")

        active_halo = 0  # Internal core-grid key only; OptiX overlap remains SDK-owned.
        regions_by_context = {"0": _regions(width, height, 0)}
        context_label = "SDK_OVERLAP" if context_contract == "sdk_owned_overlap" else "all"
    else:
        halo = configuration.get("halo")
        active_halo = 48 if halo is None else int(str(halo))

        if active_halo not in (48, 96):
            raise ValueError(f"Unsupported OIDN regional halo: {active_halo}")

        regions_by_context = _regions_by_halo(width, height, active_halo)
        context_label = "OIDN_HALO"

    method = str(configuration["method"])
    budget = 1 if method == "FullRUN" else int(configuration["K"])

    if method == "FeaturePredictor" and budget != 4:
        raise ValueError("Only the existing FeaturePredictor K=4 configuration is declared")

    if method == "AgeMotion" and budget not in (1, 4, 8):
        raise ValueError("Age/Motion budget is outside the prepared K set")

    manifest_sha = str(entry["input_manifest_sha256"])
    return {
        "schema": "research_streaming_worker_job_v1",
        "dataset_id": str(entry["dataset_id"]), "scene_id": str(entry["scene_id"]),
        "sequence_id": str(entry["sequence_id"]), "sequence_type": _sequence_type(entry),
        "frames": list(map(int, entry["frames"])), "resolution": [width, height],
        "report_frames": list(map(int, report_frames or entry["frames"])),
        "input_dir": str(entry["input_dir"]), "input_patterns": dict(entry["inputs"]),
        "reference_pattern": str(entry["reference_pattern"]),
        "reference_kind": str(entry["reference_kind"]),
        "independent_reference_available": bool(entry["independent_reference_available"]),
        "motion_vector_pattern": str(entry["motion_vector_pattern"]),
        "motion_vector_channels": list(map(int, entry["motion_vector_channels"])),
        "backend": backend,
        "regions_by_halo": regions_by_context,
        "region_context_label": context_label,
        "active_halos": [active_halo], "predictor_model": predictor,
        "predictor_model_sha256": canonical_digest(predictor) if predictor else None,
        "input_source_manifest_sha256": manifest_sha,
        "reference_source_manifest_sha256": manifest_sha,
        "source_data_audit_sha256": entry.get("dataset_audit", {}).get("sha256"),
        "oidn_implementation": runtime.get("oidn_implementation"), "binary_dir": runtime.get("binary_dir"),
        "cudart_path": runtime.get("cudart_path"),
        "optix_native_library": runtime.get("optix_native_library"),
        "optix_device_id": int(runtime.get("optix_device_id", 0)),
        "optix_validate_cache_preservation": bool(config["runtime"].get("optix_validate_cache_preservation", False)),
        "quality": (int(config["runtime"]["oidn_quality_enum"][str(configuration["quality"])])
                    if backend == "oidn_cuda" else None),
        "quality_name": str(configuration["quality"]), "input_scale": float(runtime.get("input_scale", 1.0)),
        "cuda_device_id": int(config["runtime"].get("cuda_device_id", 0)),
        "cuda_stream_flags": int(config["runtime"].get("cuda_stream_flags", 1)),
        "warmup_groups": int(config["runtime"]["warmup_groups"]),
        "budgets_regions": [1, 4, 8], "replicate": int(repetition),
        "seed": int(config["execution"].get("random_seed", 20261115)) + int(repetition) - 1,
        "measurement_order_seed": int(config["execution"]["randomized_timing_order_seed"]) + 971 * int(repetition),
        "sample_frames": list(map(int, config["execution"]["sample_frames"])),
        "verify_frame": int(config["execution"]["verify_frame"]),
        "compute_hdr_flip": experiment_kind == "quality" and bool(config["runtime"].get("compute_hdr_flip", True)),
        "compute_quality_metrics": experiment_kind == "quality",
        "hdr_flip_ppd": float(config["runtime"].get("hdr_flip_ppd", 67)),
        "analysis_only_quality": experiment_kind == "quality",
        "replay_mode": "actual_streaming",
        "lifecycle": (str(config["runtime"]["lifecycle"]) if backend == "oidn_cuda" else "native_optix_cabi"),
        "filter_sharing_mode": (str(config["runtime"]["filter_sharing_mode"])
                                if backend == "oidn_cuda" else "not_applicable_native_backend"),
        "implementation_variant": ("persistent_shape_slot_reuse_v1" if backend == "oidn_cuda"
                                   else "optix_direct_cabi_sdk_owned_overlap_v1"),
        "policy": method, "budget_regions": int(budget),
        "design_fingerprint": configuration_sha256,
        "timeout_seconds": int(config["runtime"]["timeout_seconds"]),
        "out_dir": str(output_dir.resolve()),
    }


def _unit_key(kind: str, trajectory_id: str, config_id: str, repetition: int) -> str:
    safe = lambda value: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    base = f"{safe(trajectory_id)}__{safe(config_id)}__rep{int(repetition):03d}"
    # Quality and timing workers may share the same trajectory/configuration
    # and repetition number. Keep their checkpoint namespaces distinct.
    return f"{base}__timing" if kind == "timing" else base


def _assert_checkpoint_kind(state: dict | None, requested_kind: str, unit_key: str) -> None:
    """Reject checkpoint reuse across quality and timing experiments."""

    if state and state.get("experiment_kind") != requested_kind:
        raise ValueError(
            "Checkpoint namespace kind mismatch for "
            f"{unit_key}: found {state.get('experiment_kind')}, "
            f"requested {requested_kind}",
        )


def _unit_paths(config: dict, experiment_id: str, unit_key: str) -> tuple[Path, Path]:
    unit_root = (_experiment_root(config) / "runner" / "checkpoints" / experiment_id / "units" / unit_key)
    return unit_root, unit_root / "unit_state.json"


def _read_unit_state(state_path: Path) -> dict | None:
    if not state_path.is_file():
        return None

    state = json.loads(state_path.read_text(encoding="utf-8"))

    if state.get("schema") != UNIT_SCHEMA or state.get("status") not in STATES:
        raise ValueError(f"Invalid scene-expansion checkpoint: {state_path}")

    return state


def _write_unit_state(state_path: Path, state: dict) -> None:
    if state.get("status") not in STATES:
        raise ValueError(f"Unknown checkpoint status: {state.get('status')}")

    state["updated_utc"] = utc_now()
    _atomic_json(state_path, state)


def _validate_worker_summary(summary_path: Path, fingerprint: str, timing: bool) -> dict:
    if not summary_path.is_file():
        raise FileNotFoundError(f"Worker did not produce its completion summary: {summary_path}")

    record = json.loads(summary_path.read_text(encoding="utf-8"))

    if record.get("status") != "COMPLETE" or record.get("unit_fingerprint") != fingerprint:
        raise ValueError("Worker summary is incomplete or has a different unit fingerprint")

    recorded_hardware = record.get("hardware_identity", {})
    recorded_devices = recorded_hardware.get("devices")
    recorded_hardware_fingerprint = recorded_hardware.get("fingerprint")

    if recorded_devices is not None:
        if "cuda_visible_devices" not in recorded_hardware or "selected_device_ordinal" not in recorded_hardware:
            raise ValueError("Worker GPU identity record omits its CUDA device selection")

        if recorded_hardware_fingerprint != gpu_execution_fingerprint(
            recorded_devices,
            cuda_visible_devices=recorded_hardware["cuda_visible_devices"],
            selected_device_ordinal=int(recorded_hardware["selected_device_ordinal"])):
            raise ValueError("Worker GPU identity record failed its fingerprint check")

    if record.get("parity_failure_count") != 0 or record.get("parity_validation", {}).get("status") != "PASS":
        raise ValueError("Worker parity/cache-composition gate did not pass")

    reported_frames = list(map(int, record.get("reported_frames", EXPECTED_FRAMES)))

    if not reported_frames or not set(reported_frames).issubset(set(EXPECTED_FRAMES)):
        raise ValueError("Worker summary has an invalid reported frame selection")

    quality_enabled = bool(record.get("quality_metrics_enabled", True))
    expected_quality = len(reported_frames) if quality_enabled else 0
    expected_timing = len(set(reported_frames) - {EXPECTED_FRAMES[0]})

    if int(record.get("quality_samples", -1)) != expected_quality:
        raise ValueError("Worker quality frame count does not match 16 declared frames")

    if timing and int(record.get("timing_samples", -1)) != expected_timing:
        raise ValueError("Worker timing sample count does not match the 15 post-initial frames")

    for artifact, digest in record.get("artifact_sha256", {}).items():
        path = Path(artifact)

        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Worker artifact failed SHA-256 validation: {artifact}")

    return record


def run_worker_unit(
    config_path: Path,
    trajectory_id: str,
    configuration_id: str,
    experiment_kind: str,
    repetition: int = 1,
    model_mode: str | None = None,
    heldout_scene: str | None = None,
    retry_failed: bool = False,
    report_frames: list[int] | None = None,
    include_optional_backfill: bool = False,
) -> dict:
    from .runner_execution import run_worker_unit as implementation
    return implementation(
        config_path=config_path,
        trajectory_id=trajectory_id,
        configuration_id=configuration_id,
        experiment_kind=experiment_kind,
        repetition=repetition,
        model_mode=model_mode,
        heldout_scene=heldout_scene,
        retry_failed=retry_failed,
        report_frames=report_frames,
        include_optional_backfill=include_optional_backfill,
    )


def run_capture_unit(
    config_path: Path,
    trajectory_id: str,
    attempt_number: int = 1,
    retry_failed: bool = False,
    include_optional_backfill: bool = False,
) -> dict:
    from .runner_execution import run_capture_unit as implementation
    return implementation(
        config_path=config_path,
        trajectory_id=trajectory_id,
        attempt_number=attempt_number,
        retry_failed=retry_failed,
        include_optional_backfill=include_optional_backfill,
    )


def validate_unit(config_path: Path, unit_key: str, experiment_id: str | None = None) -> dict:
    from .runner_execution import validate_unit as implementation
    return implementation(config_path=config_path, unit_key=unit_key, experiment_id=experiment_id)


def resolve_stale_unit(
    config_path: Path,
    unit_key: str,
    reason: str,
    process_confirmed_exited: bool,
) -> dict:
    from .runner_execution import resolve_stale_unit as implementation
    return implementation(
        config_path=config_path,
        unit_key=unit_key,
        reason=reason,
        process_confirmed_exited=process_confirmed_exited,
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")

        if columns:
            writer.writeheader()
            writer.writerows(rows)

        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temp, path)


def _csv_sha256(rows: list[dict]) -> str:
    columns = list(rows[0]) if rows else []
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\r\n")

    if columns:
        writer.writeheader()
        writer.writerows(rows)

    return hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()


def train_transfer_model(config_path: Path, labels_csv: Path) -> dict:
    from .runner_predictor import train_transfer_model as implementation
    return implementation(config_path=config_path, labels_csv=labels_csv)


def prepare_loso_fold(config_path: Path, labels_csv: Path, heldout_scene: str) -> dict:
    from .runner_predictor import prepare_loso_fold as implementation
    return implementation(config_path=config_path, labels_csv=labels_csv, heldout_scene=heldout_scene)


def analyze_transfer(config_path: Path) -> dict:
    from .runner_predictor import analyze_transfer as implementation
    return implementation(config_path=config_path)


def prepare_timing_order(
    config_path: Path,
    trajectory_ids: list[str] | None = None,
    configuration_ids: list[str] | None = None,
    repetitions: int | None = None,
    model_mode: str | None = None,
    report_frames: list[int] | None = None,
    include_optional_backfill: bool = False,
    include_optix: bool = False,
) -> dict:
    from .runner_timing import prepare_timing_order as implementation
    return implementation(
        config_path=config_path,
        trajectory_ids=trajectory_ids,
        configuration_ids=configuration_ids,
        repetitions=repetitions,
        model_mode=model_mode,
        report_frames=report_frames,
        include_optional_backfill=include_optional_backfill,
        include_optix=include_optix,
    )


def run_timing_batch(
    config_path: Path,
    timing_plan_path: Path,
    limit: int | None = None,
    retry_failed: bool = False,
) -> dict:
    from .runner_timing import run_timing_batch as implementation
    return implementation(
        config_path=config_path,
        timing_plan_path=timing_plan_path,
        limit=limit,
        retry_failed=retry_failed,
    )


def aggregate(config_path: Path, experiment_kind: str, experiment_id: str | None = None) -> dict:
    from .runner_timing import aggregate as implementation
    return implementation(
        config_path=config_path,
        experiment_kind=experiment_kind,
        experiment_id=experiment_id,
    )


def plan(config_path: Path, include_optional_backfill: bool = False,
         include_optix: bool = False,
         trajectory_ids: list[str] | None = None,
         configuration_ids: list[str] | None = None) -> dict:
    config, _ = load_configuration(config_path)
    document = _build_plan(
        config,
        include_optional_backfill,
        include_optix,
        trajectory_ids,
        configuration_ids,
    )
    suffix = ("_with_optional_backfill" if include_optional_backfill else "") + ("_with_optix" if include_optix else "")
    plan_path = (_experiment_root(config) / "runner" / "plans" /
                 f"execution_plan{suffix}_{document['design_fingerprint'][:12]}.json")
    document["plan_path"] = str(plan_path.resolve())
    document["plan_sha256"] = canonical_digest(document)

    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))

        if existing.get("design_fingerprint") != document["design_fingerprint"]:
            raise FileExistsError("A plan with a different design already exists; use a new experiment ID")

        existing_digest = canonical_digest({key: value for key, value in existing.items() if key != "plan_sha256"})

        if existing.get("plan_sha256") != existing_digest:
            raise ValueError("Existing execution plan failed its content fingerprint")
    else:
        _atomic_json(plan_path, document)

    return {
        "status": "PLAN_WRITTEN_UNTESTED", "plan_path": str(plan_path.resolve()),
        "design_fingerprint": document["design_fingerprint"], "counts": document["counts"]
    }


def status(config_path: Path) -> dict:
    config, _ = load_configuration(config_path)
    root = _experiment_root(config) / "runner" / "checkpoints"
    records = []

    if root.is_dir():
        for state_path in sorted(root.glob("**/unit_state.json")):
            raw_state = json.loads(state_path.read_text(encoding="utf-8"))

            if raw_state.get("schema") == UNIT_SCHEMA:
                state = _read_unit_state(state_path)
            elif raw_state.get("schema") == "scene_expansion_12_predictor_label_unit_v1" \
                and raw_state.get("status") in STATES:
                state = raw_state
            else:
                raise ValueError(f"Unrecognized or invalid runner checkpoint: {state_path}")

            records.append({
                "unit_key": state.get("unit_key"), "experiment_id": state.get("experiment_id"),
                "status": state.get("status"), "trajectory_id": state.get("trajectory_id"),
                "configuration_id": state.get("configuration_id"), "repetition": state.get("repetition")
            })

    return {
        "schema": "scene_expansion_12_runner_status_v1", "status": "CHECKPOINTS_ENUMERATED",
        "checkpoint_root": str(root.resolve()), "unit_count": len(records), "units": records
    }


def _require_stage_two(args: argparse.Namespace) -> None:
    if not bool(getattr(args, "authorize_stage_two", False)):
        raise PermissionError(
            "This command is reserved for the separately authorized execution stage; pass --authorize-stage-two then",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Explicit experiment-isolated scene-expansion runner YAML",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    plan_cmd = sub.add_parser(
        "plan",
        help="Write deterministic pending unit definitions only; does not start a renderer",
    )
    plan_cmd.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    plan_cmd.add_argument(
        "--include-optix",
        action="store_true",
        help="Include the separately declared OptiX matrix (plan only)",
    )
    plan_cmd.add_argument(
        "--trajectory-id",
        action="append",
        help="Limit the plan to selected manifest trajectories; repeat for multiple IDs",
    )
    plan_cmd.add_argument(
        "--configuration-id",
        action="append",
        help="Limit the plan to selected declared configurations; repeat for multiple IDs",
    )
    sub.add_parser(
        "audit",
        help="Check manifests/assets and optionally completed dataset files; no denoising",
    )
    data_audit = sub.add_parser(
        "audit-data",
        help="One-time SHA audit of captured inputs/AOV/references; stage two only",
    )
    data_audit.add_argument("--trajectory-id", action="append")
    data_audit.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    data_audit.add_argument("--authorize-stage-two", action="store_true")
    sub.add_parser("status", help="Read checkpoint states only")
    smoke = sub.add_parser("scene-smoke", help="Capture two 1-SPP frames/AOVs for one scene; stage two only")
    smoke.add_argument("--trajectory-id", required=True)
    smoke.add_argument(
        "--frame-id",
        type=int,
        default=33,
        help="One-based output frame to check; its preceding frame is also captured",
    )
    smoke.add_argument("--retry-failed", action="store_true")
    smoke.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    smoke.add_argument("--authorize-stage-two", action="store_true")
    reference_pilot = sub.add_parser(
        "reference-pilot",
        help="Capture one isolated A/B 256-SPP pose before cohort capture; stage two only",
    )
    reference_pilot.add_argument("--trajectory-id", default="irregular_atrium_cut")
    reference_pilot.add_argument("--frame-id", type=int, default=33)
    reference_pilot.add_argument("--authorize-stage-two", action="store_true")
    capture = sub.add_parser("capture", help="Capture one declared new-scene trajectory; stage two only")
    capture.add_argument("--trajectory-id", required=True)
    capture.add_argument("--attempt", type=int, default=1)
    capture.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    capture.add_argument("--authorize-stage-two", action="store_true")
    inference = sub.add_parser("quality", help="Run one quality trajectory/configuration; stage two only")
    inference.add_argument("--trajectory-id", required=True)
    inference.add_argument("--configuration-id", required=True)
    inference.add_argument("--model-mode", choices=("transfer", "loso"))
    inference.add_argument("--heldout-scene")
    inference.add_argument("--frame-id", type=int, action="append", dest="report_frames")
    inference.add_argument("--retry-failed", action="store_true")
    inference.add_argument("--authorize-stage-two", action="store_true")
    inference.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    timing = sub.add_parser("timing", help="Run one separate process timing unit; stage two only")
    timing.add_argument("--trajectory-id", required=True)
    timing.add_argument("--configuration-id", required=True)
    timing.add_argument("--repetition", type=int, required=True)
    timing.add_argument("--model-mode", choices=("transfer", "loso"))
    timing.add_argument("--heldout-scene")
    timing.add_argument("--frame-id", type=int, action="append", dest="report_frames")
    timing.add_argument("--retry-failed", action="store_true")
    timing.add_argument("--authorize-stage-two", action="store_true")
    timing.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    validate = sub.add_parser("validate-unit", help="Hash and row-count validate one completed worker unit")
    validate.add_argument("--unit-key", required=True)
    validate.add_argument("--experiment-id", help="Disambiguate the isolated checkpoint namespace")
    validate.add_argument("--authorize-stage-two", action="store_true")
    stale = sub.add_parser(
        "resolve-stale",
        help="Mark a dead RUNNING attempt failed without deleting or overwriting its artifacts",
    )
    stale.add_argument("--unit-key", required=True)
    stale.add_argument("--reason", required=True)
    stale.add_argument("--confirm-process-exited", action="store_true")
    stale.add_argument("--authorize-stage-two", action="store_true")
    timing_order = sub.add_parser(
        "prepare-timing-order",
        help="Prepare a randomized, block-balanced timing order without executing it",
    )
    timing_order.add_argument("--trajectory-id", action="append")
    timing_order.add_argument("--configuration-id", action="append")
    timing_order.add_argument("--repetitions", type=int)
    timing_order.add_argument("--model-mode", choices=("transfer", "loso"))
    timing_order.add_argument("--frame-id", type=int, action="append", dest="report_frames")
    timing_order.add_argument("--include-optional-dynamic-occlusion-backfill", action="store_true")
    timing_order.add_argument("--include-optix", action="store_true")
    timing_batch = sub.add_parser("run-timing-batch", help="Run a prepared randomized timing schedule; stage two only")
    timing_batch.add_argument("--plan-path", type=Path, required=True)
    timing_batch.add_argument(
        "--limit",
        type=int,
        help="Execute only the first N entries (for an authorized pilot)",
    )
    timing_batch.add_argument("--retry-failed", action="store_true")
    timing_batch.add_argument("--authorize-stage-two", action="store_true")
    labels = sub.add_parser(
        "predictor-labels",
        help="Build reference-conditioned labels for the existing FeaturePredictor; stage two only",
    )
    label_actions = labels.add_subparsers(dest="label_action", required=True)
    label_plan = label_actions.add_parser("prepare", help="Prepare immutable per-trajectory common-state label jobs")
    label_plan.add_argument("--authorize-stage-two", action="store_true")
    label_run = label_actions.add_parser("run-unit", help="Run one label worker with checkpointed resume")
    label_run.add_argument("--trajectory-id", required=True)
    label_run.add_argument("--retry-failed", action="store_true")
    label_run.add_argument("--authorize-stage-two", action="store_true")
    label_assemble = label_actions.add_parser("assemble", help="Merge pinned original and validated new-scene labels")
    label_assemble.add_argument("--authorize-stage-two", action="store_true")
    fit = sub.add_parser("train-loso", help="Fit one scene-disjoint model from a completed label table")
    fit.add_argument("--labels-csv", type=Path, required=True)
    fit.add_argument("--heldout-scene", required=True)
    fit.add_argument("--authorize-stage-two", action="store_true")
    transfer_fit = sub.add_parser("train-transfer", help="Fit the locked six-scene transfer model before LOSO")
    transfer_fit.add_argument("--labels-csv", type=Path, required=True)
    transfer_fit.add_argument("--authorize-stage-two", action="store_true")
    freeze = sub.add_parser("analyze-transfer", help="Aggregate and freeze six-to-six transfer before LOSO")
    freeze.add_argument("--authorize-stage-two", action="store_true")
    aggregate_cmd = sub.add_parser("aggregate", help="Aggregate validated quality or process timing rows")
    aggregate_cmd.add_argument("--experiment-kind", choices=("quality", "timing"), required=True)
    aggregate_cmd.add_argument(
        "--experiment-id",
        help="Optional separate transfer/LOSO/BALANCED result namespace",
    )
    aggregate_cmd.add_argument("--authorize-stage-two", action="store_true")
    analyze_cmd = sub.add_parser(
        "analyze",
        help="Derive paired quality, latency, discrete Pareto and recovery tables",
    )
    analyze_cmd.add_argument("--authorize-stage-two", action="store_true")
    args = parser.parse_args(argv)

    if args.action == "plan":
        result = plan(
            args.config,
            args.include_optional_dynamic_occlusion_backfill,
            args.include_optix,
            args.trajectory_id,
            args.configuration_id,
        )
    elif args.action == "audit":
        result = static_audit(args.config)
    elif args.action == "status":
        result = status(args.config)
    elif args.action == "scene-smoke":
        _require_stage_two(args)
        from .smoke import run_scene_smoke
        result = run_scene_smoke(
            args.config,
            args.trajectory_id,
            args.frame_id,
            args.retry_failed,
            args.include_optional_dynamic_occlusion_backfill,
        )
    elif args.action == "reference-pilot":
        _require_stage_two(args)
        from .reference_pilot import run_reference_pilot
        result = run_reference_pilot(args.config, args.trajectory_id, args.frame_id)
    elif args.action == "audit-data":
        _require_stage_two(args)
        result = audit_data(args.config, args.trajectory_id, args.include_optional_dynamic_occlusion_backfill)
    elif args.action == "capture":
        _require_stage_two(args)
        result = run_capture_unit(
            args.config,
            args.trajectory_id,
            args.attempt,
            retry_failed=args.attempt > 1,
            include_optional_backfill=args.include_optional_dynamic_occlusion_backfill,
        )
    elif args.action in {"quality", "timing"}:
        _require_stage_two(args)
        result = run_worker_unit(args.config, args.trajectory_id, args.configuration_id,
            args.action, int(getattr(args, "repetition", 1)), getattr(args, "model_mode", None),
            getattr(args, "heldout_scene", None), bool(getattr(args, "retry_failed", False)),
            getattr(args, "report_frames", None),
            bool(getattr(args, "include_optional_dynamic_occlusion_backfill", False)))
    elif args.action == "validate-unit":
        _require_stage_two(args)
        result = validate_unit(args.config, args.unit_key, args.experiment_id)
    elif args.action == "resolve-stale":
        _require_stage_two(args)
        result = resolve_stale_unit(args.config, args.unit_key, args.reason, args.confirm_process_exited)
    elif args.action == "prepare-timing-order":
        result = prepare_timing_order(args.config, args.trajectory_id, args.configuration_id,
            args.repetitions, args.model_mode, args.report_frames,
            args.include_optional_dynamic_occlusion_backfill, args.include_optix)
    elif args.action == "run-timing-batch":
        _require_stage_two(args)
        result = run_timing_batch(args.config, args.plan_path, args.limit, args.retry_failed)
    elif args.action == "predictor-labels":
        _require_stage_two(args)
        from . import predictor_labels as label_workflow

        if args.label_action == "prepare":
            result = label_workflow.prepare_jobs(args.config)
        elif args.label_action == "run-unit":
            result = label_workflow.run_unit(args.config, args.trajectory_id, args.retry_failed)
        else:
            result = label_workflow.assemble_labels(args.config)
    elif args.action == "train-loso":
        _require_stage_two(args)
        result = prepare_loso_fold(args.config, args.labels_csv, args.heldout_scene)
    elif args.action == "train-transfer":
        _require_stage_two(args)
        result = train_transfer_model(args.config, args.labels_csv)
    elif args.action == "analyze-transfer":
        _require_stage_two(args)
        result = analyze_transfer(args.config)
    elif args.action == "aggregate":
        _require_stage_two(args)
        result = aggregate(args.config, args.experiment_kind, args.experiment_id)
    elif args.action == "analyze":
        _require_stage_two(args)
        from .analysis import analyze as analyze_scene_expansion
        config, _ = load_configuration(args.config)
        result = analyze_scene_expansion(_rooted(config["analysis_manifest"]))
    else:
        return 2

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("status") not in {"STATIC_CONFIG_INCOMPLETE", "PARTIAL"} else 2


all_manifest_rows = _all_manifest_rows
experiment_root = _experiment_root
load_documents = _load_documents
load_existing_view_catalog = _load_existing_view_catalog
rooted = _rooted
runtime = _runtime
source_paths = _source_paths


if __name__ == "__main__":
    raise SystemExit(main())
