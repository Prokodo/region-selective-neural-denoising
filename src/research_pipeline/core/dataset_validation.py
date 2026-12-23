import json
from pathlib import Path

from ..data.catalog import resolve_path, validate_dataset
from .io import sha256_file
from .runtime import ROOT


def _resolve_valid_dataset_attempt(
    dataset_id: str,
    entry: dict,
    frames: list[int],
) -> tuple[dict, dict]:
    """Resolve the registered dataset or a complete, hash-valid sibling attempt.

    The registry path is checked first, followed by attempt directories newest-first.
    A candidate is returned only after its manifest identity, completion hash, frame
    set, and independent-reference dataset validation all agree with the registry.
    """
    generation = entry.get("generation", {})
    manifest_path = resolve_path(ROOT, entry["input_manifest"])
    output_dir = resolve_path(ROOT, generation.get("output_dir", str(manifest_path.parent)))
    # Prefer the registered output, then inspect alternative attempts newest first.
    candidates = [
        output_dir,
        *sorted(
            output_dir.parent.glob(output_dir.name + "_attempt_*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        ),
    ]

    failures = []

    for candidate in candidates:
        candidate_manifest = candidate / "input_manifest.json"
        complete_path = candidate / "generation_complete.json"
        if not candidate_manifest.is_file() or not complete_path.is_file():
            continue

        try:
            manifest_payload = json.loads(candidate_manifest.read_text(encoding="utf-8"))
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if (
                manifest_payload.get("dataset_id") != dataset_id
                or manifest_payload.get("scene_id") != entry.get("scene_id")
                or manifest_payload.get("sequence_id") != entry.get("sequence_id")
                or manifest_payload.get("split") != entry.get("split")
                or sorted(map(int, manifest_payload.get("frames", {}).keys())) != list(map(int, generation.get("frames", frames)))
                or complete.get("input_manifest_sha256") != sha256_file(candidate_manifest)
            ):
                continue

            resolved = dict(entry)
            resolved["input_dir"] = str((candidate / "inputs").resolve())
            resolved["input_manifest"] = str(candidate_manifest.resolve())

            # Recover the motion-vector pattern from the original capture paths.
            first_frame = int(frames[0])
            frame_suffix = f"{first_frame}.exr"
            frame_paths = manifest_payload.get("frames", {})
            source_motion = Path(frame_paths[str(first_frame)].get("source_file_paths", {}).get("motion", ""))
            if source_motion.is_file() and source_motion.name.endswith(frame_suffix):
                prefix = source_motion.name[:-len(frame_suffix)]
                resolved["motion_vector_pattern"] = str(source_motion.with_name(prefix + "{frame}.exr"))

            validation = validate_dataset(ROOT, resolved, frames)
            if validation.get("status") != "VALID" or not validation.get("independent_reference_available"):
                raise ValueError("candidate did not validate against an independent reference")

            return resolved, validation

        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            failures.append(f"{candidate}: {type(exc).__name__}: {exc}")

    raise FileNotFoundError(
        f"No complete hash-valid dataset attempt for {dataset_id}; checked {len(candidates)} location(s). "
        + ("; ".join(failures[-3:]) if failures else "No candidate had a complete manifest.")
    )


resolve_valid_dataset_attempt = _resolve_valid_dataset_attempt
