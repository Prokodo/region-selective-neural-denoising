import json
from pathlib import Path
import numpy as np
from ...core.io import sha256_file, write_json
from .targeted import (
    EXPERIMENT_ID,
    EXT_ROOT,
    OLD_EXPERIMENT,
    OUT,
    _dataset_root,
    _load_locked,
    _write_csv,
)

from ...data.generation import read_exr_rgb
from ...denoising.native_runtime import read_pfm
from ...denoising.hdr_flip import evaluate_hdr_flip
from ...analysis.metrics import image_metrics
import glob
from ...core.io import read_csv_dicts as _csv_rows



def _recovery_confirming_frame(
    frame_ratios: dict[int, float | None],
    threshold: float,
) -> int | None:
    """Return the second of two consecutive observed frames meeting a diagnostic RMSE ratio."""

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Recovery threshold must be finite and positive")

    frames = sorted(frame_ratios)

    for first, second in zip(frames, frames[1:]):
        if second != first + 1:
            continue

        a, b = frame_ratios[first], frame_ratios[second]

        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a <= threshold and b <= threshold:
            return second

    return None


def _reference_arrays(frame_unit: dict) -> tuple[dict, dict]:

    width, height = map(int, frame_unit["resolution"])
    dataset_dir = _dataset_root(frame_unit["dataset_id"])
    manifest = json.loads(Path(frame_unit["input_manifest"]).read_text(encoding="utf-8"))
    frame_record = manifest["frames"][str(frame_unit["frame"])]
    old_paths = [Path(value).resolve(strict=True) for value in frame_unit["old_reference_images"]]
    old_arrays, old_spp_audit = [], []

    for index, path in enumerate(old_paths):
        validation_path = Path(
            manifest["reference_provenance"]["reference_batches"][index][
                "capture_validation"
            ]
        ).resolve(strict=True)
        batch = manifest["reference_provenance"]["reference_batches"][index]

        if sha256_file(validation_path) != batch["capture_validation_sha256"]:
            raise ValueError(f"Original reference validation hash mismatch: {validation_path}")

        validation = json.loads(validation_path.read_text(encoding="utf-8"))

        if not validation.get("log_spp_clamp_warning"):
            raise ValueError(f"Could not verify original PathTracer SPP clamp in {validation_path}")

        old_arrays.append(read_exr_rgb(path, width, height))
        old_spp_audit.append({
            "batch": "A" if index == 0 else "B",
            "requested_spp": 64, "actual_spp": 16,
            "fixed_seed": int(frame_unit["old_reference_seeds"][index]),
            "validation_path": str(validation_path.resolve()), "validation_sha256": sha256_file(validation_path),
            "clamp_warning": True, "reference_path": str(path), "reference_sha256": sha256_file(path)
        })

    old_mean_path = Path(frame_record["outputs"]["reference"]["path"]).resolve(strict=True)

    if sha256_file(old_mean_path) != frame_record["outputs"]["reference"]["sha256"]:
        raise ValueError(f"Original mean-reference hash mismatch: {old_mean_path}")

    old_mean = read_pfm(old_mean_path)

    new_dir = OUT / "datasets" / "reference_robustness" / frame_unit["new_reference_dataset_id"]
    validation_path = new_dir / "reference_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    sidecar = validation_path.with_suffix(".sha256")

    if (validation.get("status") != "COMPLETE" or not sidecar.is_file()
        or sidecar.read_text(encoding="ascii").strip() != sha256_file(validation_path)):
        raise ValueError(f"High-SPP reference validation hash/sidecar failed: {validation_path}")

    for file_path, expected_hash in validation.get("artifact_sha256", {}).items():
        path = Path(file_path)

        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"High-SPP reference artifact hash mismatch: {path}")

    new_arrays = {key: read_pfm(Path(validation["references"][key]["path"])) for key in ("a", "b", "mean")}
    refs = {
        "original_A_actual_16spp": old_arrays[0],
        "original_B_actual_16spp": old_arrays[1],
        "original_combined_actual_32spp": old_mean,
        "new_A_256spp": new_arrays["a"],
        "new_B_256spp": new_arrays["b"],
        "new_combined_512spp": new_arrays["mean"],
    }
    spp = {
        "original_A_actual_16spp": 16, "original_B_actual_16spp": 16,
        "original_combined_actual_32spp": 32, "new_A_256spp": 256,
        "new_B_256spp": 256, "new_combined_512spp": 512
    }
    paths = {
        "original_A_actual_16spp": old_paths[0], "original_B_actual_16spp": old_paths[1],
        "original_combined_actual_32spp": old_mean_path,
        "new_A_256spp": Path(validation["references"]["a"]["path"]).resolve(strict=True),
        "new_B_256spp": Path(validation["references"]["b"]["path"]).resolve(strict=True),
        "new_combined_512spp": Path(validation["references"]["mean"]["path"]).resolve(strict=True)
    }

    for label, image in refs.items():
        if image.shape != (height, width, 3) or not np.isfinite(image).all() or float(image.min()) < 0:
            raise ValueError(f"Invalid reference array for {frame_unit['new_reference_dataset_id']} / {label}")

    provenance = {
        "path": {key: str(value) for key, value in paths.items()},
        "sha256": {key: sha256_file(value) for key, value in paths.items()}, "actual_spp": spp,
        "new_reference_validation": str(validation_path.resolve()),
        "new_reference_validation_sha256": sha256_file(validation_path),
        "new_batch_disagreement_rmse": validation.get("batch_disagreement_rmse"),
        "new_sample_seed_ranges": validation.get("sample_seed_ranges"),
        "original_reference_batches": old_spp_audit,
        'original_combined_mean_max_abs_reconstruction_error': float(
            np.max(
                np.abs(
                    (
                        (old_arrays[0].astype(np.float64) + old_arrays[1].astype(np.float64))
                        * 0.5
                    ).astype(np.float32).astype(np.float64)
                    - old_mean.astype(np.float64)
                )
            )
        ),
        "independence_statement": validation.get("independence_statement")
    }
    return refs, provenance


def _verified_stream_sample(dataset_id: str, method: str, frame: int) -> dict:
    unit = (f"{dataset_id}__HIGH__FullRUN_k1__rep1" if method == "FullRUN" else
            f"{dataset_id}__HIGH__AgeMotion_k4__rep1" if method == "AgeMotion" else
            f"{dataset_id}__HIGH__FeaturePredictor_k4__rep1")
    name = f"FullRUN_hfull_frame{frame:04d}.pfm" if method == "FullRUN" else f"{method}_h48_frame{frame:04d}.pfm"
    root = EXT_ROOT / "measurements" / "streaming" / unit

    for attempt in sorted(root.glob("attempt_*"), reverse=True):
        summary_path, image_path = attempt / "summary.json", attempt / "samples" / name

        if not summary_path.is_file() or not image_path.is_file():
            continue

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = summary.get("artifact_sha256", {}).get(str(image_path.resolve()))

        has_valid_image = (
            summary.get("status") == "COMPLETE"
            and summary.get("parity_failure_count") == 0
            and expected
            and sha256_file(image_path) == expected
        )
        if has_valid_image:
            return {
                "path": str(image_path.resolve()), "sha256": sha256_file(image_path),
                "summary_path": str(summary_path.resolve()), "summary_sha256": sha256_file(summary_path), "unit": unit
            }

    raise FileNotFoundError(f"No valid hash-checked streaming image: {dataset_id}/{method}/frame{frame}")


def _original_reference_arrays(frame_unit: dict) -> tuple[dict, dict]:

    width, height = [int(value) for value in frame_unit["resolution"]]
    manifest = json.loads(Path(frame_unit["input_manifest"]).read_text(encoding="utf-8"))
    frame_record = manifest["frames"][str(frame_unit["frame"])]
    paths = [Path(value).resolve(strict=True) for value in frame_unit["old_reference_images"]]
    arrays, batch_provenance = [], []

    for index, path in enumerate(paths):
        batch = manifest["reference_provenance"]["reference_batches"][index]
        validation_path = Path(batch["capture_validation"]).resolve(strict=True)

        if sha256_file(validation_path) != batch["capture_validation_sha256"]:
            raise ValueError(f"Original reference validation hash mismatch: {validation_path}")

        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        log_paths = [validation_path.parent / "logs" / name for name in
                     ("mogwai.falcor.log", "mogwai.stdout.log")]
        log_path = next((candidate for candidate in log_paths if candidate.is_file()
                         and "samplesPerPixel" in candidate.read_text(encoding="utf-8", errors="replace")
                         and "Clamping to this range" in candidate.read_text(encoding="utf-8", errors="replace")), None)

        if int(validation.get("samples_per_pixel", -1)) != 64 or log_path is None:
            raise ValueError(
                "Could not verify requested 64 SPP and observed 16-SPP clamp "
                f"from original capture logs: {validation_path}",
            )

        validated_file = next(
            (item for item in validation.get("files", []) if Path(item.get("path", "")).resolve() == path),
            None,
        )

        if validated_file is None or sha256_file(path) != validated_file.get("sha256"):
            raise ValueError(f"Original reference EXR is not hash-verified by its capture validation: {path}")

        expected_image_hash = batch.get("reference_image_sha256") or batch.get("image_sha256")

        if expected_image_hash and sha256_file(path) != expected_image_hash:
            raise ValueError(f"Original reference image hash mismatch: {path}")

        arrays.append(read_exr_rgb(path, width, height))
        batch_provenance.append({
            "batch": "A" if index == 0 else "B", "requested_spp": 64,
            "actual_spp": 16, "fixed_seed": int(frame_unit["old_reference_seeds"][index]),
            "validation_path": str(validation_path), "validation_sha256": sha256_file(validation_path),
            "clamp_log_path": str(log_path.resolve()), "clamp_log_sha256_at_audit": sha256_file(log_path),
            "reference_path": str(path), "reference_sha256": sha256_file(path),
            "clamp_warning": True
        })

    mean_path = Path(frame_record["outputs"]["reference"]["path"]).resolve(strict=True)

    if sha256_file(mean_path) != frame_record["outputs"]["reference"]["sha256"]:
        raise ValueError(f"Original mean-reference hash mismatch: {mean_path}")

    mean = read_pfm(mean_path)
    reconstructed = ((arrays[0].astype(np.float64) + arrays[1].astype(np.float64)) * .5).astype(np.float32)

    if not np.allclose(reconstructed, mean, rtol=0, atol=1e-7):
        raise ValueError(
            f"Original combined reference does not reconstruct from A/B for {frame_unit['dataset_id']} frame {frame_unit['frame']}",
        )

    refs = {
        "original_A_actual_16spp": arrays[0],
        "original_B_actual_16spp": arrays[1],
        "original_combined_actual_32spp": mean,
    }
    provenance = {
        "path": {
            "original_A_actual_16spp": str(paths[0]),
            "original_B_actual_16spp": str(paths[1]), "original_combined_actual_32spp": str(mean_path)
        },
        "sha256": {
            "original_A_actual_16spp": sha256_file(paths[0]),
            "original_B_actual_16spp": sha256_file(paths[1]), "original_combined_actual_32spp": sha256_file(mean_path)
        },
        "actual_spp": {
            "original_A_actual_16spp": 16,
            "original_B_actual_16spp": 16,
            "original_combined_actual_32spp": 32,
        },
        "original_reference_batches": batch_provenance,
        "original_combined_mean_max_abs_reconstruction_error": float(
            np.max(
                np.abs(
                    reconstructed.astype(np.float64) - mean.astype(np.float64)
                )
            )
        ),
    }
    return refs, provenance


def _reference_sensitivity(protocol: dict) -> tuple[list[dict], list[dict], list[dict]]:

    metric_rows, pair_rows, provenance_rows = [], [], []

    for unit in protocol["phase2"]["frames"]:
        new_validation_path = (
            OUT
            / "datasets"
            / "reference_robustness"
            / unit["new_reference_dataset_id"]
            / "reference_validation.json"
        )
        refs, provenance = _original_reference_arrays(unit)
        high_spp_available = new_validation_path.is_file()

        if high_spp_available:
            refs, provenance = _reference_arrays(unit)

        methods = {}

        for method in ("FullRUN", "AgeMotion", "FeaturePredictor"):
            sample = _verified_stream_sample(unit["dataset_id"], method, int(unit["frame"]))
            methods[method] = read_pfm(Path(sample["path"]))
            reference_shape = next(iter(refs.values())).shape

            if methods[method].shape != reference_shape:
                raise ValueError(f"Denoiser/reference dimensions differ for {unit['dataset_id']} frame {unit['frame']}")

            provenance_rows.append({
                "dataset_id": unit["dataset_id"], "scene_id": unit["scene_id"],
                "sequence_id": unit["sequence_id"], "frame": unit["frame"], "method": method,
                "image_path": sample["path"], "image_sha256": sample["sha256"],
                "worker_summary_path": sample["summary_path"], "worker_summary_sha256": sample["summary_sha256"]
            })

        exposure_anchor = "new_combined_512spp" if high_spp_available else "original_combined_actual_32spp"
        flip_params = evaluate_hdr_flip(refs[exposure_anchor], refs[exposure_anchor], ppd=67.0)["parameters"]
        scored = {}

        for condition, reference in refs.items():
            if not np.isfinite(reference).all() or reference.min() < 0:
                raise ValueError(f"Invalid comparison reference: {condition}")

            for method, image in methods.items():
                if image.min() < 0:
                    raise ValueError(
                        "Negative denoiser output prevents official HDR-FLIP: "
                        f"{unit['dataset_id']}/{method}"
                    )

                metrics = image_metrics(image, reference)
                flip = evaluate_hdr_flip(reference, image, ppd=67.0, parameters=flip_params)
                row = {
                    "dataset_id": unit["dataset_id"],
                    "scene_id": unit["scene_id"],
                    "sequence_id": unit["sequence_id"],
                    "sequence_type": unit["sequence_type"],
                    "frame": int(unit["frame"]),
                    "method": method,
                    "reference_condition": condition,
                    "reference_spp_actual": provenance["actual_spp"][condition],
                    "mse": metrics["mse"],
                    "rmse": metrics["rmse"],
                    "hdr_flip_mean": flip["mean"],
                    "flip_parameters_json": json.dumps(flip_params, sort_keys=True),
                    "flip_exposure_anchor": exposure_anchor,
                    "evidence_scope": (
                        "HIGH_SPP_ROBUSTNESS"
                        if high_spp_available
                        else "LEGACY_REFERENCE_DIAGNOSTIC_ONLY"
                    ),
                    "reference_path": provenance["path"][condition],
                    "reference_sha256": provenance["sha256"][condition],
                }
                metric_rows.append(row)
                scored[(condition, method)] = row

            for method, baseline in (
                    ("AgeMotion", "FullRUN"), ("FeaturePredictor", "FullRUN"),
                    ("FeaturePredictor", "AgeMotion")
            ):
                left, right = scored[(condition, method)], scored[(condition, baseline)]
                pair_rows.append({
                    "dataset_id": unit["dataset_id"],
                    "scene_id": unit["scene_id"],
                    "sequence_id": unit["sequence_id"],
                    "sequence_type": unit["sequence_type"],
                    "frame": int(unit["frame"]),
                    "reference_condition": condition,
                    "method": method,
                    "baseline": baseline,
                    "delta_rmse_method_minus_baseline": (
                        left["rmse"] - right["rmse"]
                    ),
                    "delta_hdr_flip_method_minus_baseline": (
                        left["hdr_flip_mean"] - right["hdr_flip_mean"]
                    ),
                    "quality_better_rmse": left["rmse"] < right["rmse"],
                    "quality_better_hdr_flip": (
                        left["hdr_flip_mean"] < right["hdr_flip_mean"]
                    ),
                })

        provenance_rows.append({
            "dataset_id": unit["dataset_id"], "scene_id": unit["scene_id"],
            "sequence_id": unit["sequence_id"], "frame": int(unit["frame"]),
            "status": "HIGH_SPP_REFERENCE_SCORED" if high_spp_available else "LEGACY_ONLY_HIGH_SPP_MISSING",
            "reference_provenance": json.dumps(provenance, sort_keys=True)
        })

    return metric_rows, pair_rows, provenance_rows


def _fixed_oracle_independent_check(protocol: dict) -> list[dict]:

    rows = []
    selected = [
        unit
        for unit in protocol["phase2"]["frames"]
        if unit["sequence_type"] == "camera_cut" and int(unit["frame"]) == 33
    ]

    if len(selected) != 3:
        raise ValueError("Expected the three original camera-cut frame-33 oracle units")

    summary_paths = [Path(p) for p in glob.glob(
        str(OLD_EXPERIMENT / "measurements" / "denoiser_error_decomposition" / "**" / "summary.json"),
        recursive=True,
    )]
    npz_paths = [
        Path(p)
        for p in glob.glob(
            str(
                OLD_EXPERIMENT / 'measurements' / 'denoiser_error_decomposition' / '**' / '*frame33_matched_regional48_oracle_k8.npz',
            ),
            recursive=True,
        )
    ]

    for unit in selected:
        independent_validation = (
            OUT
            / "datasets"
            / "reference_robustness"
            / unit["new_reference_dataset_id"]
            / "reference_validation.json"
        )

        if not independent_validation.is_file():
            continue

        scene = str(unit["scene_id"])
        matching_npz = [p for p in npz_paths if scene.lower() in p.name.lower()]

        if len(matching_npz) != 1:
            raise ValueError(f"Expected one saved original fixed-action NPZ for {scene}")

        npz_path = matching_npz[0]
        summaries = []

        for summary_path in summary_paths:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

            for record in summary.get("visual_sample_records", []):
                if (
                    int(record.get("frame", -1)) == 33
                    and record.get("selection_source")
                    == "regional OIDN 48 one-step oracle, K=8, mean reference"
                    and scene.lower() in str(summary_path).lower()
                ):
                    summaries.append((record, summary_path))

        if len(summaries) != 1:
            raise ValueError(f"Expected one matching validation summary/action for {scene}")

        record, summary_path = summaries[0]

        if not record.get("cache_hash_match"):
            raise ValueError(f"Oracle cache-state validation failed for {scene}")

        w, h = map(int, unit["resolution"])
        expected_mask = np.zeros((h, w), bool)
        coords = record["selected_core_coordinates"]

        for rect in coords:
            x, y, rw, rh = [int(rect[k]) for k in ("x", "y", "width", "height")]
            expected_mask[y:y + rh, x:x + rw] = True

        with np.load(npz_path, allow_pickle=False) as arrays:
            mask = arrays["selected_region_mask"].astype(bool)

            if mask.shape != expected_mask.shape or not np.array_equal(mask, expected_mask):
                raise ValueError(f"Saved fixed-action mask differs from validated selection for {scene}")

            reuse = arrays["always_reuse"].astype(np.float32)
            regional = arrays["regional_oidn_48"].astype(np.float32)
            old_ref = arrays["reference_mean"].astype(np.float32)

        new_record = json.loads(independent_validation.read_text(encoding="utf-8"))
        new_ref = read_pfm(Path(new_record["references"]["mean"]["path"]))
        old_metrics = {name: image_metrics(image, old_ref)["mse"] for name, image in
                       (("reuse", reuse), ("fixed_action", regional))}
        new_metrics = {name: image_metrics(image, new_ref)["mse"] for name, image in
                       (("reuse", reuse), ("fixed_action", regional))}
        old_gain = old_metrics["reuse"] - old_metrics["fixed_action"]
        new_gain = new_metrics["reuse"] - new_metrics["fixed_action"]
        declared = record["global_mse_by_method"]

        if not np.isclose(old_metrics["fixed_action"], float(declared["regional_oidn_48"]), rtol=1e-6, atol=1e-12):
            raise ValueError(f"Saved oracle action score does not reproduce the old summary for {scene}")

        rows.append({
            "scene_id": scene,
            "dataset_id": unit["dataset_id"],
            "frame": 33,
            "npz_path": str(npz_path.resolve()), "npz_sha256": sha256_file(npz_path),
            "summary_path": str(summary_path.resolve()), "summary_sha256": sha256_file(summary_path),
            "selection_source": record["selection_source"],
            "selected_region_ids": record["selected_region_ids"],
            "selected_core_coordinates": coords, "cache_state_sha256": record["state_sha256"],
            "cache_hash_match": record["cache_hash_match"], "selected_mask_area_pixels": int(mask.sum()),
            "old_validated_mse": declared, "old_reuse_mse_recomputed": old_metrics["reuse"],
            "old_fixed_action_mse_recomputed": old_metrics["fixed_action"],
            "old_fixed_action_gain_mse": old_gain,
            "new_reference_reuse_mse": new_metrics["reuse"],
            "new_reference_fixed_action_mse": new_metrics["fixed_action"],
            "new_reference_fixed_action_gain_mse": new_gain,
            "new_reference_fixed_action_gain_fraction_of_reuse": (
                new_gain / new_metrics["reuse"]
                if new_metrics["reuse"] > 0
                else None
            ),
        })

    return rows


def _heldout_analysis(protocol: dict) -> dict:
    run_path = OUT / "checkpoints" / "heldout_streaming_run.json"

    if not run_path.is_file():
        execution_marker = OUT / "checkpoints" / "execution_started.json"
        marker = json.loads(execution_marker.read_text(encoding="utf-8")) if execution_marker.is_file() else {}
        blocked_by_phase2 = any(
            item.get("stage") == "phase2_high_spp_references"
            and item.get(
                "renderer_may_have_started",
                item.get("renderer_launched", False),
            )
            for item in marker.get("execution_failures", [])
        )
        return {
            "status": "NOT_RUN_DUE_TO_PHASE2_RENDERER_FAILURE" if blocked_by_phase2 else "NOT_RUN",
            'completed_worker_units': 0,
            "expected_worker_units": (
                len(protocol["phase3"]["trajectories"])
                * 3
                * int(protocol["phase3"]["process_repetitions"])
            ),
            'trajectory_summary': [],
            "scene_summary": [], "paired_vs_fullrun": []
        }

    run = json.loads(run_path.read_text(encoding="utf-8"))

    if run.get("status") not in {"COMPLETE", "PARTIALLY_COMPLETE"}:
        raise ValueError("Held-out streaming checkpoint has an unsupported status")

    quality_rows, timing_rows, replicate_rows = [], [], []

    for unit in run.get("completed_or_reused", []):
        summary_path = Path(unit["summary_path"]).resolve(strict=True)

        if sha256_file(summary_path) != unit["summary_sha256"]:
            raise ValueError(f"Held-out summary hash mismatch: {summary_path}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        if summary.get("status") != "COMPLETE" or int(summary.get("parity_failure_count", -1)) != 0:
            raise ValueError(f"Held-out streaming unit failed completeness/parity checks: {summary_path}")

        qpath, tpath = Path(summary["quality_log"]).resolve(strict=True), Path(summary["raw_samples_csv"]).resolve(strict=True)

        for path in (qpath, tpath):
            expected = summary.get("artifact_sha256", {}).get(str(path))

            if expected is None or sha256_file(path) != expected:
                raise ValueError(f"Held-out CSV hash mismatch: {path}")

        ds, method, rep = unit["dataset_id"], unit["policy"], int(unit["replicate"])
        qrows = [row for row in _csv_rows(qpath) if row.get("replay_mode") == "actual_streaming"]
        # Regional workers log multiple halo rows in the source study; this held-out
        # protocol only schedules H48. FullRUN has an all-frame row.
        wanted = []

        for row in qrows:
            try:
                frame = int(row["frame"])
            except (KeyError, ValueError):
                continue

            halo = str(row.get("halo_each_side_pixels", ""))

            if method == "FullRUN" or halo in {"48", "all"}:
                planned_frames = next(s["frames"] for s in protocol["phase3"]["trajectories"] if s["dataset_id"] == ds)

                if frame in set(map(int, planned_frames)):
                    wanted.append(row)

        if len(wanted) != 16:
            raise ValueError(f"Expected 16 held-out quality rows for {ds}/{method}/rep{rep}; found {len(wanted)}")

        wanted.sort(key=lambda row: int(row["frame"]))
        traw = [row for row in _csv_rows(tpath) if row.get("replay_mode") == "actual_streaming"
                and row.get("pipeline_latency_ms") not in (None, "")]
        trows = [row for row in traw if (method == "FullRUN" or str(row.get("halo_each_side_pixels", "")) in {"48", "all"})]
        by_frame = {}

        for row in trows:
            frame = int(row["frame"])
            by_frame[frame] = float(row["pipeline_latency_ms"])
        # Streaming timings exclude the initial cold FullRUN cache creation;
        # the protocol's steady-state comparison therefore has 15 rows.
        if len(by_frame) != 15:
            raise ValueError(
                f"Expected 15 held-out steady-state timing rows for {ds}/{method}/rep{rep}; found {len(by_frame)}",
            )

        for row in wanted:
            quality_rows.append(
                {**row, "dataset_id": ds, "method": method, "replicate": rep, "worker_summary_sha256": unit["summary_sha256"]},
            )

        for row in trows:
            timing_rows.append(
                {**row, "dataset_id": ds, "method": method, "replicate": rep, "worker_summary_sha256": unit["summary_sha256"]},
            )

        rmse_values = [float(row["rmse"]) for row in wanted]
        flip_values = [float(row["hdr_flip_mean"]) for row in wanted if row.get("hdr_flip_mean") not in (None, "")]
        pre = [float(row["rmse"]) for row in wanted if int(row["frame"]) < 32]
        # The pre-registered pose changes at frame 32; include it in the eight
        # available post-change frames and also report the first seven-frame window.
        post8 = [float(row["rmse"]) for row in wanted if int(row["frame"]) >= 32]
        post7 = [float(row["rmse"]) for row in wanted if 32 <= int(row["frame"]) <= 38]
        replicate_rows.append({
            "dataset_id": ds, "scene_id": wanted[0]["scene_id"],
            "sequence_type": wanted[0]["sequence_type"], "method": method, "replicate": rep,
            "frame_count": len(wanted), "mean_rmse_trajectory": float(np.mean(rmse_values)),
            "mean_hdr_flip_trajectory": float(np.mean(flip_values)) if flip_values else None,
            "pre_change_mean_rmse_frames24_31": float(np.mean(pre)) if pre else None,
            "post_change_mean_rmse_frames32_39": float(np.mean(post8)) if post8 else None,
            "post_change_mean_rmse_first7_frames32_38": float(np.mean(post7)) if post7 else None,
            "median_frame_pipeline_latency_ms": float(np.median(list(by_frame.values()))),
            "p90_frame_pipeline_latency_ms": float(np.percentile(list(by_frame.values()), 90)),
            "triggered_or_detected_frame_count": sum(str(row.get("camera_cut_detected", "")).lower() == "true" for row in trows),
            "frame_latency_count": len(by_frame)
        })

    trajectory_summary = []
    datasets = sorted({row["dataset_id"] for row in replicate_rows})
    methods = ("FullRUN", "AgeMotion", "FeaturePredictor")

    for ds in datasets:
        for method in methods:
            rows = [row for row in replicate_rows if row["dataset_id"] == ds and row["method"] == method]

            if not rows:
                continue

            trajectory_summary.append({
                "dataset_id": ds,
                "scene_id": rows[0]["scene_id"],
                "sequence_type": rows[0]["sequence_type"],
                "method": method,
                "process_repetitions": len(rows),
                "mean_rmse_across_processes": float(np.mean([
                    row["mean_rmse_trajectory"] for row in rows
                ])),
                "sd_rmse_across_processes": (
                    float(np.std([
                        row["mean_rmse_trajectory"] for row in rows
                    ], ddof=1))
                    if len(rows) > 1
                    else None
                ),
                'mean_hdr_flip_across_processes': (
                    float(
                        np.mean(
                            [
                                row["mean_hdr_flip_trajectory"]
                                for row in rows
                                if row["mean_hdr_flip_trajectory"] is not None
                            ],
                        ),
                    )
                    if any(row['mean_hdr_flip_trajectory'] is not None for row in rows)
                    else None
                ),
                "median_process_trajectory_latency_ms": float(np.median([
                    row["median_frame_pipeline_latency_ms"] for row in rows
                ])),
                'median_process_p90_frame_latency_ms': float(
                    np.median([
                        row['p90_frame_latency_ms']
                        if 'p90_frame_latency_ms' in row
                        else row['p90_frame_pipeline_latency_ms']
                        for row in rows
                    ])
                ),
                "post_change_rmse_frames32_39": float(np.mean([
                    row["post_change_mean_rmse_frames32_39"] for row in rows
                ])),
                "post_change_rmse_first7_frames32_38": float(np.mean([
                    row["post_change_mean_rmse_first7_frames32_38"] for row in rows
                ])),
            })

    paired = []

    for ds in datasets:
        lookup = {row["method"]: row for row in trajectory_summary if row["dataset_id"] == ds}

        if not all(method in lookup for method in methods):
            continue

        full = lookup["FullRUN"]

        for method in ("AgeMotion", "FeaturePredictor"):
            value = lookup[method]
            paired.append({
                "dataset_id": ds,
                "scene_id": value["scene_id"],
                "sequence_type": value["sequence_type"],
                "method": method,
                "delta_mean_trajectory_rmse_vs_fullrun": (
                    value["mean_rmse_across_processes"]
                    - full["mean_rmse_across_processes"]
                ),
                'delta_mean_hdr_flip_vs_fullrun': (
                    value['mean_hdr_flip_across_processes'] - full['mean_hdr_flip_across_processes']
                    if value['mean_hdr_flip_across_processes'] is not None
                       and full['mean_hdr_flip_across_processes'] is not None
                    else None
                ),
                "delta_post_change_rmse_first7_vs_fullrun": (
                    value["post_change_rmse_first7_frames32_38"]
                    - full["post_change_rmse_first7_frames32_38"]
                ),
                "median_latency_ms": value["median_process_trajectory_latency_ms"],
                "fullrun_median_latency_ms": full["median_process_trajectory_latency_ms"],
                "latency_ratio_method_over_fullrun": (
                    value["median_process_trajectory_latency_ms"]
                    / full["median_process_trajectory_latency_ms"]
                ),
            })

    recovery_rows = []
    quality_by_frame = {}

    for row in quality_rows:
        process_key = (
            row["dataset_id"],
            row["method"],
            int(row["replicate"]),
        )
        quality_by_frame.setdefault(process_key, {})[int(row["frame"])] = row

    for ds in datasets:
        scene_spec = next(s for s in protocol["phase3"]["trajectories"] if s["dataset_id"] == ds)
        cut_frame = int(scene_spec["motion"].get("cut_frame", 32))

        for method in ("AgeMotion", "FeaturePredictor"):
            for rep in range(1, int(protocol["phase3"]["process_repetitions"]) + 1):
                candidate = quality_by_frame.get((ds, method, rep), {})
                baseline = quality_by_frame.get((ds, "FullRUN", rep), {})
                valid_frames = sorted(set(candidate) & set(baseline))
                post_frames = [frame for frame in valid_frames if frame >= cut_frame]
                ratios = {}

                for frame in post_frames:
                    base_rmse = float(baseline[frame]["rmse"])
                    ratios[frame] = float(candidate[frame]["rmse"]) / base_rmse if base_rmse > 0 else None

                result = {}

                for threshold in (1.10, 1.25):
                    recovered_second = _recovery_confirming_frame(ratios, threshold)
                    result[f"recovery_second_frame_le_{threshold:.2f}x"] = recovered_second
                    result[f"recovered_le_{threshold:.2f}x"] = recovered_second is not None

                seven = [frame for frame in post_frames if frame <= cut_frame + 6]
                recovery_rows.append({
                    "dataset_id": ds, "scene_id": scene_spec["scene_id"],
                    "sequence_type": scene_spec["motion"]["sequence"], "method": method, "replicate": rep,
                    "cut_frame_from_protocol": cut_frame, "observed_post_cut_frames": post_frames,
                    "first_seven_post_cut_frames": seven,
                    "max_rmse_ratio_post_cut": max(
                        (value for value in ratios.values() if value is not None),
                        default=None,
                    ),
                    **result,
                    "censored_at_last_observed_frame": {
                        "1.10": result["recovery_second_frame_le_1.10x"] is None,
                        "1.25": result["recovery_second_frame_le_1.25x"] is None,
                    },
                })

    recovery_summary = []

    for ds in datasets:
        for method in ("AgeMotion", "FeaturePredictor"):
            rows = [row for row in recovery_rows if row["dataset_id"] == ds and row["method"] == method]

            if rows:
                recovery_summary.append({
                    "dataset_id": ds,
                    "scene_id": rows[0]["scene_id"],
                    "method": method,
                    "process_repetitions": len(rows),
                    "recoveries_1.10": sum(row["recovered_le_1.10x"] for row in rows),
                    "censored_1.10": sum(row["censored_at_last_observed_frame"]["1.10"] for row in rows),
                    "recoveries_1.25": sum(row["recovered_le_1.25x"] for row in rows),
                    "censored_1.25": sum(row["censored_at_last_observed_frame"]["1.25"] for row in rows),
                    'median_second_frame_1.10': (
                        float(
                            np.median(
                                [
                                    row["recovery_second_frame_le_1.10x"]
                                    for row in rows
                                    if row["recovery_second_frame_le_1.10x"] is not None
                                ],
                            ),
                        )
                        if any(row['recovery_second_frame_le_1.10x'] is not None for row in rows)
                        else None
                    ),
                    'median_second_frame_1.25': (
                        float(
                            np.median(
                                [
                                    row["recovery_second_frame_le_1.25x"]
                                    for row in rows
                                    if row["recovery_second_frame_le_1.25x"] is not None
                                ],
                            ),
                        )
                        if any(row['recovery_second_frame_le_1.25x'] is not None for row in rows)
                        else None
                    )
                })

    scene_summary = []

    for scene in sorted({row["scene_id"] for row in trajectory_summary}):
        for method in methods:
            rows = [row for row in trajectory_summary if row["scene_id"] == scene and row["method"] == method]

            if rows:
                scene_summary.append({
                    "scene_id": scene, "method": method, "trajectory_count": len(rows),
                    "mean_trajectory_rmse": float(np.mean([row["mean_rmse_across_processes"] for row in rows])),
                    'mean_trajectory_hdr_flip': (
                        float(
                            np.mean(
                                [
                                    row["mean_hdr_flip_across_processes"]
                                    for row in rows
                                    if row["mean_hdr_flip_across_processes"] is not None
                                ],
                            ),
                        )
                        if any(row['mean_hdr_flip_across_processes'] is not None for row in rows)
                        else None
                    )
                })

    return {
        "status": run.get("status"),
        "completed_worker_units": len(replicate_rows),
        "expected_worker_units": (
            len(protocol["phase3"]["trajectories"])
            * 3
            * int(protocol["phase3"]["process_repetitions"])
        ),
        "worker_unit_summary": replicate_rows,
        "trajectory_summary": trajectory_summary,
        "scene_summary": scene_summary,
        "paired_vs_fullrun": paired,
        "post_cut_recovery_by_process": recovery_rows,
        "post_cut_recovery_summary": recovery_summary,
        "raw_quality_rows": quality_rows,
        "raw_timing_rows": timing_rows,
        "latency_pairing": (
            "Process repetition IDs align corresponding independent process "
            "runs by label; methods were not jointly executed in one process."
        ),
        "timing_validity": "EXPLORATORY_WDDM",
    }


def analyze() -> dict:
    protocol, lock, _ = _load_locked()
    analysis_dir = OUT / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, pair_rows, provenance_rows = _reference_sensitivity(protocol)
    oracle_rows = _fixed_oracle_independent_check(protocol)
    heldout = _heldout_analysis(protocol)
    metric_path = analysis_dir / "reference_sensitivity_metrics.csv"
    pair_path = analysis_dir / "reference_sensitivity_comparisons.csv"
    provenance_path = analysis_dir / "reference_sensitivity_provenance.json"
    oracle_path = analysis_dir / "fixed_action_oracle_independent_reference.json"
    heldout_path = analysis_dir / "heldout_scene_analysis.json"
    _write_csv(metric_path, metric_rows, [
        "dataset_id", "scene_id", "sequence_id", "sequence_type", "frame", "method",
        "reference_condition", "reference_spp_actual", "evidence_scope", "mse", "rmse", "hdr_flip_mean",
        "flip_parameters_json", "flip_exposure_anchor", "reference_path", "reference_sha256"
    ])
    _write_csv(pair_path, pair_rows, [
        "dataset_id", "scene_id", "sequence_id", "sequence_type", "frame",
        "reference_condition", "method", "baseline", "delta_rmse_method_minus_baseline",
        "delta_hdr_flip_method_minus_baseline", "quality_better_rmse", "quality_better_hdr_flip"
    ])
    write_json(provenance_path, {
        "schema": "targeted_reference_sensitivity_provenance_v1",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": lock["design_fingerprint"], "sources": provenance_rows
    })
    write_json(oracle_path, {
        "schema": "targeted_fixed_action_oracle_independent_reference_v1",
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": lock["design_fingerprint"], "scenes": oracle_rows
    })
    write_json(heldout_path, heldout)
    summary_path = analysis_dir / "analysis_summary.json"
    high_spp_frames = {(row["dataset_id"], int(row["frame"])) for row in metric_rows
                       if row.get("evidence_scope") == "HIGH_SPP_ROBUSTNESS"}
    legacy_frames = {(row["dataset_id"], int(row["frame"])) for row in metric_rows
                     if row.get("evidence_scope") == "LEGACY_REFERENCE_DIAGNOSTIC_ONLY"}
    marker_path = OUT / "checkpoints" / "execution_started.json"
    execution_marker = json.loads(marker_path.read_text(encoding="utf-8")) if marker_path.is_file() else {}
    renderer_failures = [item for item in execution_marker.get("execution_failures", [])
                         if item.get("stage") == "phase2_high_spp_references"]
    all_high_spp = len(high_spp_frames) == len(protocol["phase2"]["frames"])
    analysis_status = "COMPLETE" if all_high_spp and len(oracle_rows) == 3 and heldout["status"] == "COMPLETE" else (
        "PARTIAL_BLOCKED_BY_RENDERER" if renderer_failures else "PARTIAL")
    summary = {
        "schema": "targeted_validation_analysis_v1", "status": analysis_status,
        "experiment_id": EXPERIMENT_ID, "design_fingerprint": lock["design_fingerprint"],
        "reference_frame_count": len(protocol["phase2"]["frames"]), "reference_metric_rows": len(metric_rows),
        "high_spp_reference_frames_complete": len(high_spp_frames),
        "legacy_reference_diagnostic_frames": len(legacy_frames),
        "high_spp_reference_frames_missing": len(protocol["phase2"]["frames"]) - len(high_spp_frames),
        "reference_comparison_rows": len(pair_rows), "fixed_oracle_scenes": len(oracle_rows),
        "heldout_status": heldout["status"], "heldout_worker_units": heldout.get("completed_worker_units", 0),
        'hdr_flip': (
            'NVlabs flip-evaluator 1.7 HDR, 67 PPD, ACES; parameters are derived once per frame from '
            'the highest available common reference mean and reused across methods/conditions. '
            'Legacy-only diagnostics anchor exposure to the original 32-SPP mean.'
        ),
        "historical_reference_spp": (
            "Original two captures were 16 SPP each (32 combined) due the "
            "verified Falcor clamp. New batches are 256 SPP each (512 combined)."
        ),
        'seed_independence': (
            'New batches use distinct non-overlapping PathTracer frameCount ranges at fixed poses; '
            'this verifies disjoint RNG seed inputs, not independent pixels.'
        ),
        "timing_status": "EXPLORATORY_WDDM; ten process runs if all held-out units complete.",
        "renderer_execution_failures": renderer_failures,
        "heldout_streaming_started": (OUT / "checkpoints" / "heldout_streaming_run.json").is_file(),
        "original_data_modified": False
    }
    write_json(summary_path, summary)
    artifacts = [
        metric_path, pair_path, provenance_path, oracle_path, heldout_path, summary_path,
    ]
    manifest_rows = [{"path": str(path.resolve()), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                     for path in artifacts if path.is_file()]
    write_json(OUT / "metadata" / "analysis_artifact_manifest.json", {
        "schema": "targeted_validation_analysis_artifact_manifest_v1", "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": lock["design_fingerprint"], "files": manifest_rows
    })
    return {
        "status": analysis_status, "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": lock["design_fingerprint"], "reference_metric_rows": len(metric_rows),
        "oracle_scenes": len(oracle_rows), "heldout_status": heldout["status"],
        "analysis_summary": str(summary_path.resolve()), "manifest": str((OUT / "metadata" / "analysis_artifact_manifest.json").resolve())
    }
