import json
from pathlib import Path
from typing import Any
import numpy as np
from ...core.io import sha256_file, write_json
from .targeted import (
    EXPERIMENT_ID,
    OUT,
    ROOT,
    archive_incomplete_unit,
    capture_accumulated_reference_poses,
    load_locked,
    mark_execution_started,
    record_execution_failure,
    record_preflight_no_renderer,
)

from ...data.generation import read_exr_raw, read_exr_rgb, write_pfm_atomic


def _load_valid_accumulated_capture(
    path: Path,
    scene_path: Path,
    frames_per_batch: int,
    poses: list[dict],
) -> dict | None:
    validation_path = path / "capture_validation.json"

    if not validation_path.is_file():
        return None

    try:
        validation = json.loads(validation_path.read_text(encoding="utf-8"))

        if (
            validation.get("status") != "COMPLETE"
            or validation.get("scene_sha256") != sha256_file(scene_path)
            or int(validation.get("pathtracer_spp_per_frame", 0)) != 16
            or validation.get("accumulation_pass")
            != "Falcor AccumulatePass, SingleCompensated, fixed pose per batch"
        ):
            return None

        captures = validation.get("captures", {})

        if set(captures) != {str(row["frame"]) for row in poses}:
            return None

        for capture in captures.values():
            for key in ("batch_a", "batch_b"):
                item = capture[key]
                image = Path(item["path"])

                if not image.is_file() or sha256_file(image) != item["sha256"]:
                    return None

                if int(item.get("samples_per_pixel", -1)) != frames_per_batch * 16:
                    return None

                expected_start = int(item["captured_runtime_frame"]) - frames_per_batch

                expected_seeds = list(
                    range(expected_start, expected_start + frames_per_batch)
                )
                if item.get("pathtracer_framecount_seeds") != expected_seeds:
                    return None

            for role in ("albedo", "normal", "motion"):
                guide_rows = capture.get("guides", {}).get(role, {})

                if set(guide_rows) != {"batch_a", "batch_b"}:
                    return None

                for guide in guide_rows.values():
                    image = Path(guide["path"])

                    if not image.is_file() or sha256_file(image) != guide["sha256"]:
                        return None

        if validation.get("log_spp_clamp_warning"):
            return None

        return validation
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _write_reference_frame_unit(frame_unit: dict, capture: dict, capture_validation: dict) -> dict:

    output = OUT / "datasets" / "reference_robustness" / frame_unit["new_reference_dataset_id"]
    existing_path = output / "reference_validation.json"

    if existing_path.is_file():
        try:
            previous = json.loads(existing_path.read_text(encoding="utf-8"))
            files = previous.get("artifact_sha256", {})
            validation_hash_path = existing_path.with_suffix(".sha256")

            if (
                previous.get("status") == "COMPLETE"
                and files
                and validation_hash_path.is_file()
                and validation_hash_path.read_text(encoding="ascii").strip() == sha256_file(existing_path)
                and all(
                    Path(path).is_file() and sha256_file(Path(path)) == digest
                    for path, digest in files.items()
                )
            ):
                previous["validation_sha256"] = sha256_file(existing_path)
                return previous
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    if output.exists():
        archive_incomplete_unit(output, frame_unit["new_reference_dataset_id"])

    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    width, height = map(int, frame_unit["resolution"])
    batch_arrays = []

    for label in ("batch_a", "batch_b"):
        exr = Path(capture[label]["path"])
        array = read_exr_rgb(exr, width, height)

        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite accumulated PathTracer image: {exr}")

        batch_arrays.append(array.astype(np.float32, copy=False))

    if np.array_equal(batch_arrays[0], batch_arrays[1]):
        raise ValueError(
            f"The two accumulated reference batches are identical for {frame_unit['new_reference_dataset_id']}",
        )

    mean = (
        (batch_arrays[0].astype(np.float64) + batch_arrays[1].astype(np.float64)) * 0.5
    ).astype(np.float32)
    a_pfm = images / "reference_a_256spp.pfm"
    b_pfm = images / "reference_b_256spp.pfm"
    mean_pfm = images / "reference_mean_512spp.pfm"
    write_pfm_atomic(a_pfm, batch_arrays[0])
    write_pfm_atomic(b_pfm, batch_arrays[1])
    write_pfm_atomic(mean_pfm, mean)
    diff = batch_arrays[0].astype(np.float64) - batch_arrays[1].astype(np.float64)
    split_rmse = float(np.sqrt(np.mean(diff * diff)))
    capture_validation_path = Path(capture_validation["capture_validation"])
    artifact_paths = [
        a_pfm,
        b_pfm,
        mean_pfm,
        Path(capture["batch_a"]["path"]),
        Path(capture["batch_b"]["path"]),
        capture_validation_path,
    ]
    hashes = {str(path.resolve()): sha256_file(path) for path in artifact_paths}
    record: dict[str, Any] = {
        "schema": "targeted_reference_robustness_frame_v1",
        "status": "COMPLETE",
        "experiment_id": EXPERIMENT_ID,
        "dataset_id": frame_unit["dataset_id"],
        "scene_id": frame_unit["scene_id"],
        "sequence_id": frame_unit["sequence_id"],
        "frame": int(frame_unit["frame"]),
        "resolution": [width, height],
        "original_reference_files_sha256": frame_unit["old_reference_sha256"],
        "source_capture_config_sha256": frame_unit["source_capture_config_sha256"],
        "new_reference_spp_per_batch": 256, "new_reference_combined_spp": 512,
        "pathtracer_spp_per_frame": 16, "frames_per_batch": 16,
        "sample_seed_ranges": {
            key: capture[key]["pathtracer_framecount_seeds"]
            for key in ("batch_a", "batch_b")
        },
        "capture_validation": capture_validation["capture_validation"],
        "capture_validation_sha256": capture_validation["capture_validation_sha256"],
        "references": {
                "a": {"path": str(a_pfm.resolve()), "sha256": sha256_file(a_pfm)},
                "b": {"path": str(b_pfm.resolve()), "sha256": sha256_file(b_pfm)},
                "mean": {"path": str(mean_pfm.resolve()), "sha256": sha256_file(mean_pfm)},
        },
        "batch_disagreement_rmse": split_rmse,
        'independence_statement': (
            'Distinct non-overlapping PathTracer frameCount seed intervals were accumulated; this '
            'verifies disjoint RNG seed inputs, not statistical independence of every pixel.'
        ),
        "artifact_sha256": hashes,
    }
    write_json(output / "reference_validation.json", record)
    record["validation_sha256"] = sha256_file(output / "reference_validation.json")
    sidecar = output / "reference_validation.sha256"

    sidecar.write_text(record["validation_sha256"] + "\n", encoding="ascii", newline="\n")
    record["artifact_sha256"][str(sidecar.resolve())] = sha256_file(sidecar)
    return record


def generate_high_spp_references(limit: int | None = None) -> dict:
    protocol, _, _ = load_locked()
    checkpoint_path = OUT / "checkpoints" / "high_spp_reference_units.json"
    checkpoint = (
        json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint_path.is_file()
        else {"units": {}}
    )
    records = []
    planned_rows = protocol["phase2"]["frames"]

    if limit is not None:
        planned_rows = planned_rows[: max(0, int(limit))]

    for row in planned_rows:
        dataset_id = row["new_reference_dataset_id"]
        output_unit = OUT / "datasets" / "reference_robustness" / dataset_id
        existing = checkpoint.setdefault("units", {}).get(dataset_id)

        if existing and existing.get("status") == "COMPLETE":
            try:
                validation_path = Path(existing.get("validation_path", ""))
                capture_validation_path = Path(existing.get("capture_validation", ""))

                if (
                    validation_path.is_file()
                    and existing.get("validation_sha256") == sha256_file(validation_path)
                    and capture_validation_path.is_file()
                    and existing.get("capture_validation_sha256") == sha256_file(capture_validation_path)
                    and all(
                        Path(path).is_file() and sha256_file(Path(path)) == digest
                        for path, digest in existing.get("artifact_sha256", {}).items()
                    )
                ):
                    records.append(existing)
                    continue
            except (OSError, TypeError):
                pass
        # Preserve and archive the earlier no-output attempt under the old capture path.
        if output_unit.exists() and not (output_unit / "reference_validation.json").is_file():
            archive_incomplete_unit(output_unit, dataset_id)

        source_dir = Path(row["source_capture_dir"])
        source_cfg_path = source_dir / "capture_config.json"

        if sha256_file(source_cfg_path) != row["source_capture_config_sha256"]:
            raise ValueError(f"Original capture config hash mismatch: {source_cfg_path}")

        source_cfg = json.loads(source_cfg_path.read_text(encoding="utf-8"))
        scene_value = source_cfg.get("scene_path") or source_cfg.get("scene")

        if not scene_value:
            raise ValueError(f"Original capture config lacks a scene path: {source_cfg_path}")

        scene_path = Path(scene_value)

        if not scene_path.is_absolute():
            scene_path = ROOT / scene_path

        scene_path = scene_path.resolve(strict=True)
        native_id = f"native_{dataset_id}"
        capture_dir = OUT / "datasets" / "reference_robustness" / "native_captures" / native_id
        poses = [{"frame": int(row["frame"])}]
        capture = _load_valid_accumulated_capture(capture_dir, scene_path, 16, poses)

        if capture is None:
            if capture_dir.exists():
                archive_incomplete_unit(capture_dir, native_id)

            mark_execution_started("phase2_high_spp_references")

            try:
                result = capture_accumulated_reference_poses(
                    unit_id=native_id,
                    scene_path=scene_path,
                    source_capture_config=source_cfg,
                    poses=poses,
                    frames_per_batch=16,
                    output_dir=capture_dir,
                )
                capture = json.loads(Path(result["capture_validation"]).read_text(encoding="utf-8"))
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"

                if (capture_dir / "started.json").is_file():
                    record_execution_failure("phase2_high_spp_references", dataset_id, message)
                else:
                    record_preflight_no_renderer("phase2_high_spp_references", dataset_id, message)

                raise

        capture["capture_validation"] = str((capture_dir / "capture_validation.json").resolve())
        capture["capture_validation_sha256"] = sha256_file(capture_dir / "capture_validation.json")
        frame_capture = capture["captures"][str(row["frame"])]
        for role in ("albedo", "normal"):
            source = Path(row["input_paths"][role]["path"])
            source_manifest = json.loads(
                Path(row["input_manifest"]).read_text(encoding="utf-8")
            )
            source_capture_validation = source_manifest["frames"][str(row["frame"])]
            source_path = source_capture_validation["source_file_paths"][role]
            resolution = tuple(map(int, row["resolution"]))
            source_image = read_exr_raw(Path(source_path), *resolution)
            target_image = read_exr_raw(
                Path(frame_capture["guides"][role]["batch_a"]["path"]),
                *resolution,
            )

            if source_image.shape != target_image.shape or not np.array_equal(source_image, target_image):
                max_abs = float(np.max(
                    np.abs(
                        source_image.astype(np.float64)
                        - target_image.astype(np.float64)
                    )
                ))
                raise ValueError(
                    f"Accumulated reference pose does not align with the original {role} AOV at {dataset_id}/f{row['frame']}; max_abs={max_abs}",
                )

        output_record = _write_reference_frame_unit(row, frame_capture, capture)
        output_record["validation_path"] = str((output_unit / "reference_validation.json").resolve())
        checkpoint["units"][dataset_id] = output_record
        write_json(checkpoint_path, checkpoint)
        records.append(output_record)

    return {
        "status": "COMPLETE",
        "unit_count": len(records),
        "reference_frames": len(records),
        "captured_output_images": len(records) * 2,
        "pathtracer_frame_count": len(records) * 32,
        "units": records
    }


def generate_reference_technical_pilot() -> dict:
    result = generate_high_spp_references(limit=1)
    result["stage"] = "single-selected-frame-accumulation-pilot"
    result["not_a_new_sample"] = (
        "The first preselected frame is retained and reused in the full "
        "reference-quality analysis."
    )
    return result


load_valid_accumulated_capture = _load_valid_accumulated_capture
