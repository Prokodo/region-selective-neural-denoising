import json
import os
from pathlib import Path
import re

import numpy as np

from ..core.config import read_yaml_mapping
from ..core.io import sha256_file
from ..denoising.native_runtime import read_exr

load_yaml = read_yaml_mapping

__all__ = [
    "dataset_frame_paths",
    "load_yaml",
    "parse_pfm_header",
    "profile_input_files",
    "read_exr",
    "resolve_path",
    "validate_dataset",
    "validate_pfm",
    "verify_path_sha256",
]


def validate_dataset(root: Path, dataset: dict, frames: list[int]) -> dict:
    width, height = map(int, dataset["resolution"])
    if frames != sorted(set(frames)):
        raise ValueError("Dataset frames must be unique and in strictly increasing order")

    manifest_path = resolve_path(root, dataset["input_manifest"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"OIDN input manifest missing: {manifest_path}")

    input_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    independent = bool(dataset.get("independent_reference_available", False))

    if independent:
        complete_path = manifest_path.parent / "generation_complete.json"
        if not complete_path.is_file():
            raise FileNotFoundError(f"Independent-reference completion record missing: {complete_path}")

        complete = json.loads(complete_path.read_text(encoding="utf-8"))
        if complete.get("input_manifest_sha256") != sha256_file(manifest_path):
            raise ValueError("Independent-reference input manifest hash differs from completion record")

        for artifact_text, expected_hash in complete.get("artifact_sha256", {}).items():
            artifact = Path(artifact_text)

            if not artifact.is_file() or sha256_file(artifact) != expected_hash:
                raise ValueError(f"Independent-reference artifact hash mismatch: {artifact}")

    validated: list[dict] = []
    frame_records = input_manifest.get("frames", {})
    for frame in frames:
        rec = frame_records.get(str(frame))
        if rec is None:
            raise ValueError(f"Frame {frame} is not listed in the input hash manifest")

        frame_result = {"frame": frame, "files": {}}
        paths = dataset_frame_paths(root, dataset, frame)
        for role in ("color", "albedo", "normal", "reference"):
            path = paths[role]
            if not path.is_file():
                raise FileNotFoundError(f"Missing {role} frame {frame}: {path}")

            info = validate_pfm(path, width, height)
            manifest_role = ("proxy_reference" if role == "reference" and "reference" not in rec.get("outputs", {}) else role)

            expected = rec.get("outputs", {}).get(manifest_role, {}).get("sha256")
            if expected and expected.lower() != info["sha256"].lower():
                raise ValueError(f"Hash mismatch for {role} frame {frame}: expected {expected}, got {info['sha256']}")

            if dataset.get("independent_reference_available") and not expected:
                raise ValueError(f"Independent reference frame {frame} has no registered SHA-256")

            frame_result["files"][role] = info

        motion_path = paths["motion"]
        if not motion_path.is_file():
            raise FileNotFoundError(f"Missing motion vector frame {frame}: {motion_path}")

        motion = read_exr(motion_path)
        if motion.shape[:2] != (height, width):
            raise ValueError(f"Motion vector dimensions mismatch at frame {frame}: {motion.shape}")

        motion_record = rec.get("motion_vector", {})
        expected_motion_hash = motion_record.get("sha256")
        if expected_motion_hash and sha256_file(motion_path) != expected_motion_hash:
            raise ValueError(f"Motion-vector SHA-256 mismatch at frame {frame}: {motion_path}")

        if independent:
            source_paths = rec.get("source_file_paths", {})
            source_hashes = rec.get("source_files_sha256", {})
            if set(source_paths) != set(source_hashes):
                raise ValueError(f"Source file paths and hashes are incomplete for frame {frame}")

            for role, source_text in source_paths.items():
                source = Path(source_text)
                if not source.is_file() or sha256_file(source) != source_hashes[role]:
                    raise ValueError(f"Immutable source capture hash mismatch for frame {frame}, {role}: {source}")

        frame_result["files"]["motion"] = {
            "path": str(motion_path.resolve()),
            "sha256": sha256_file(motion_path),
            "resolution": [width, height],
            "channels": int(motion.shape[2]),
            "finite": bool(np.isfinite(motion).all()),
        }

        if independent:
            alignment = input_manifest.get("reference_provenance", {}).get("aov_alignment_verified")

            frame_reference = rec.get("reference", {})
            if alignment is not True or frame_reference.get("kind") != "independent_pathtracer_monte_carlo_mean":
                raise ValueError(f"Independent-reference alignment/provenance was not verified for frame {frame}")

        validated.append(frame_result)

    reference_kind = dataset["reference_kind"]
    return {
        "schema": "research_dataset_validation_v2",
        "status": "VALID" if independent else "VALID_PROXY_ONLY",
        "scene_id": dataset["scene_id"],
        "sequence_id": dataset["sequence_id"],
        "split": dataset["split"],
        "frames": validated,
        "reference_kind": reference_kind,
        "independent_reference_available": independent,
        "quality_scope": (
            "Independent high-SPP PathTracer Monte Carlo radiance reference; not a mathematical ground truth."
            if independent else "Full OIDN same-frame output is a proxy target; no independent reference is registered."
        ),
        "input_manifest": str(manifest_path.resolve()),
        "input_manifest_sha256": sha256_file(manifest_path),
        "reference_provenance": input_manifest.get("reference_provenance"),
        "warnings": (
            []
            if independent else ["Only a same-frame Full OIDN proxy reference is registered."]
        ) + (
            [
                "Only one scene is registered; scene-level generalization and cross-scene "
                "training/test evaluation are unavailable."
            ]
            if dataset.get("split") not in {"train", "training"} else []
        ),
    }


def profile_input_files(root: Path, dataset: dict, frame: int) -> list[Path]:
    paths = dataset_frame_paths(root, dataset, frame)
    return [paths[k] for k in ("color", "albedo", "normal", "reference", "motion")]


def dataset_frame_paths(root: Path, dataset: dict, frame: int) -> dict[str, Path]:
    input_dir = resolve_path(root, dataset["input_dir"])
    paths = {key: input_dir / pattern.format(frame=frame) for key, pattern in dataset["inputs"].items()}
    reference_pattern = dataset.get("reference_pattern", dataset.get("proxy_reference"))

    if not reference_pattern:
        raise ValueError("Dataset manifest must define reference_pattern or proxy_reference")

    if not isinstance(reference_pattern, str):
        raise ValueError("Dataset reference pattern must be a string")

    paths["reference"] = input_dir / reference_pattern.format(frame=frame)
    paths["motion"] = resolve_path(root, dataset["motion_vector_pattern"].format(frame=frame))
    return paths


def validate_pfm(path: Path, width: int, height: int) -> dict:
    actual_width, actual_height, dtype, offset = parse_pfm_header(path)
    if (actual_width, actual_height) != (width, height):
        raise ValueError(
            f"Dimension mismatch at {path}: {actual_width}x{actual_height}; expected {width}x{height}",
        )

    payload = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(height, width, 3))
    finite = bool(np.isfinite(payload).all())
    if not finite:
        raise ValueError(f"PFM has NaN or infinity: {path}")

    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "resolution": [width, height],
        "channels": 3,
        "finite": finite,
    }


def parse_pfm_header(path: Path) -> tuple[int, int, str, int]:
    with path.open("rb") as stream:
        magic = stream.readline().strip()
        if magic != b"PF":
            raise ValueError(f"Expected RGB PFM (PF), got {magic!r}: {path}")

        dims = stream.readline().decode("ascii").split()
        if len(dims) != 2:
            raise ValueError(f"Malformed PFM dimensions: {path}")

        width, height = map(int, dims)
        scale_line = stream.readline().decode("ascii").strip()
        scale = float(scale_line)
        offset = stream.tell()

    if width <= 0 or height <= 0 or scale == 0:
        raise ValueError(f"Invalid PFM dimensions or scale: {path}")

    expected_bytes = width * height * 3 * 4
    if path.stat().st_size - offset != expected_bytes:
        raise ValueError(f"PFM payload length mismatch for {path}: expected {expected_bytes}")

    return width, height, ("<f4" if scale < 0 else ">f4"), offset


def resolve_path(root: Path, value: str | Path) -> Path:
    raw = str(value).replace("\\", "/")
    if raw.startswith("@"):
        raise ValueError(
            "Historical path tokens are provenance only; provide an explicit repository or external path",
        )

    def expand_external(match: re.Match[str]) -> str:
        variable = match.group(1)
        if variable not in {"RESEARCH_DATA_ROOT", "FALCOR_MEDIA_ROOT", "FALCOR_ROOT"}:
            raise ValueError(f"Unsupported external data root: {variable}")

        configured = os.environ.get(variable)
        if not configured:
            raise ValueError(f"Set {variable} to resolve this external data path")

        return configured

    expanded = re.sub(r"\$\{([A-Z0-9_]+)}", expand_external, raw)
    if "${" in expanded:
        raise ValueError(f"Unresolved external path variable in: {value}")

    path = Path(expanded)

    if path.is_absolute():
        # Absolute paths outside the checkout are explicit external inputs.
        try:
            raw = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.resolve()

    return (root / Path(raw)).resolve()


def verify_path_sha256(path: Path, expected_sha256: str) -> str:
    """Verify a resolved artifact against its declared SHA-256, failing closed."""
    expected = str(expected_sha256).lower()
    if len(expected) != 64 or any(char not in "0123456789abcdef" for char in expected):
        raise ValueError(f"Malformed SHA-256 for {path}")

    if not path.is_file():
        raise FileNotFoundError(path)

    actual = sha256_file(path).lower()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")

    return actual
