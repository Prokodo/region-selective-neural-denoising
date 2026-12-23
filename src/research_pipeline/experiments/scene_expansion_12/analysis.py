import csv
import io
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

import yaml

from ...core.io import canonical_digest, sha256_file, read_csv_dicts as _read_csv


ROOT = Path(__file__).resolve().parents[4]
EXPECTED_MODES = ("shared", "transfer", "loso")
THRESHOLDS = (1.10, 1.25)
ORIGINAL_512_QUALITY = Path(
    os.environ.get(
        'RESEARCH_EXISTING_512_QUALITY_CSV',
        str(ROOT / 'results/reference_512spp/tables/quality_frames_512spp.csv'),
    )
).expanduser().resolve()
ORIGINAL_512_QUALITY_SHA256 = "5835628fcb98a198c214d2ac9463b5708cf4d3f80a5bec16d4432f9bb8d1aa80"
ORIGINAL_SCENES = {"Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"}
UNCHANGED_ORIGINAL_SCENES = {"Arcade", "Bunny", "CornellBox"}



def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"Existing analysis manifest differs; refusing to overwrite: {path}")

        return

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\r\n")

    if fields:
        writer.writeheader()
        writer.writerows(rows)

    encoded = buffer.getvalue().encode("utf-8")

    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(f"Existing analysis output differs; refusing to overwrite: {path}")

        return

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None



def _load_validated_aggregate(
    root: Path,
    experiment_id: str,
    kind: str,
) -> tuple[list[dict], dict] | None:
    directory = root / "runner" / "aggregates" / experiment_id
    candidates = list((directory / "snapshots" / kind).glob("*/aggregate_manifest.json")) \
        if (directory / "snapshots" / kind).is_dir() else []

    if not candidates:
        return None

    loaded = []

    for manifest_path in candidates:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if manifest.get("status") not in {"COMPLETE", "PARTIAL"} or \
            manifest.get("experiment_id") != experiment_id or manifest.get("experiment_kind") != kind:
            raise ValueError(f"Aggregate snapshot has an invalid status or identity: {manifest_path}")

        rows_path = Path(manifest.get("frame_rows_csv", ""))

        if not rows_path.is_absolute():
            rows_path = manifest_path.parent / rows_path

        expected_hash = manifest.get("frame_rows_sha256")

        if not rows_path.is_file() or not expected_hash or sha256_file(rows_path) != expected_hash:
            raise ValueError(f"Aggregate CSV failed SHA-256 verification: {rows_path}")

        loaded.append((manifest, manifest_path, rows_path))
    # Validated unit sets only grow when a pilot is continued. Select the
    # snapshot with greatest coverage; timestamp breaks equal-coverage ties.
    manifest, manifest_path, rows_path = max(loaded, key=lambda item: (
        int(item[0].get("validated_unit_count", 0)), int(item[0].get("frame_row_count", 0)),
        str(item[0].get("created_utc", "")), str(item[0].get("frame_rows_sha256", ""))
    ))
    return _read_csv(rows_path), {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path), "csv": str(rows_path.resolve()),
        "csv_sha256": manifest["frame_rows_sha256"], "status": manifest["status"],
        "validated_unit_count": int(manifest.get("validated_unit_count", 0))
    }


def _load_original_quality_512(experiment_id: str) -> tuple[list[dict], dict]:
    """Import the pinned 512-SPP quality replay for the original six-scene cohort.

    Only existing quality rows are mapped into the new analysis schema; no
    source file or legacy checkpoint is modified. The halo-independent initial
    cache frame is duplicated into H48/H96 because both configurations begin
    from the same declared initial cache state.
    """

    if not ORIGINAL_512_QUALITY.is_file() or sha256_file(ORIGINAL_512_QUALITY) != ORIGINAL_512_QUALITY_SHA256:
        raise ValueError("Pinned original 512-SPP quality source is missing or changed")

    source_rows = _read_csv(ORIGINAL_512_QUALITY)
    output = []

    for source in source_rows:
        if (source.get("quality_mode") != "HIGH" or source.get("reference_spp") != "512"
            or str(source.get("quality_replay_only", "")).lower() != "true"
            or source.get("scene_id") not in ORIGINAL_SCENES
            or source.get("sequence_type") not in {"camera_cut", "lateral_pan"}):
            continue

        policy = str(source.get("policy", ""))
        budget = int(source.get("budget_regions") or 1)
        frame = int(source["frame"])
        halo_raw = str(source.get("halo_each_side_pixels", "all"))

        if policy == "FullRUN":
            configurations = ["FullRUN_HIGH"]
        elif policy == "AgeMotion" and budget in (1, 4, 8):
            configurations = ([f"AgeMotion_K{budget}_H{halo_raw}_HIGH"] if halo_raw in {"48", "96"}
                              else [f"AgeMotion_K{budget}_H{halo}_HIGH" for halo in (48, 96)]
            if halo_raw == "all" and frame == 24 else [])
        else:
            continue

        for configuration in configurations:
            output.append({
                **source, "experiment_kind": "quality", "experiment_id": experiment_id,
                "trajectory_id": str(source["dataset_id"]), "configuration_id": configuration,
                "process_repetition": 1, "legacy_quality_source": True
            })

    return output, {
        "path": str(ORIGINAL_512_QUALITY.resolve()), "sha256": sha256_file(ORIGINAL_512_QUALITY),
        "status": "COMPLETE", "reference_spp": 512, "quality_replay_only": True,
        "imported_unit_count": len({(row["trajectory_id"], row["configuration_id"]) for row in output}),
        "frame_row_count": len(output), "role": "original six-scene validated quality source; no inference repeated"
    }


def _mode(experiment_id: str, experiments: dict) -> str:
    if experiment_id == str(experiments["six_to_six_transfer"]):
        return "transfer"

    if experiment_id == str(experiments["twelve_scene_loso"]):
        return "loso"

    return "shared"


def _timing_experiment(quality_experiment: str, experiments: dict) -> str:
    if quality_experiment == str(experiments["quality"]):
        return str(experiments["timing"])

    if quality_experiment == str(experiments["oidn_balanced_quality"]):
        return str(experiments["oidn_balanced_timing"])

    return quality_experiment


def _quality_by_trajectory(rows: list[dict], experiment_id: str, source_mode: str) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}

    for row in rows:
        key = (str(row["scene_id"]), str(row["trajectory_id"]), str(row["configuration_id"]))
        grouped.setdefault(key, []).append(row)

    output = []

    for (scene, trajectory, configuration), values in sorted(grouped.items()):
        frames = [int(row["frame"]) for row in values]

        if len(frames) != len(set(frames)):
            raise ValueError(f"Duplicate quality frame rows for {trajectory}/{configuration}")

        rmses = [_number(row.get("rmse")) for row in values]
        flips = [_number(row.get("hdr_flip_mean")) for row in values]
        rmses = [value for value in rmses if value is not None]
        flips = [value for value in flips if value is not None]

        if not rmses:
            raise ValueError(f"No finite RMSE rows for {trajectory}/{configuration}")

        output.append({
            "scene_id": scene, "trajectory_id": trajectory,
            "configuration_id": configuration, "quality_experiment_id": experiment_id,
            "source_mode": source_mode, "quality_frame_count": len(values),
            "quality_frames": ";".join(map(str, sorted(frames))),
            "rmse_frame_count": len(rmses), "hdr_flip_frame_count": len(flips),
            "mean_frame_hdr_rmse": statistics.fmean(rmses),
            "mean_frame_hdr_flip": statistics.fmean(flips) if flips else None
        })

    return output


def _timing_by_trajectory(rows: list[dict], experiment_id: str, source_mode: str) -> list[dict]:
    per_process: dict[tuple, list[float]] = {}
    frames_by_process: dict[tuple, set[int]] = {}

    for row in rows:
        value = _number(row.get("pipeline_latency_ms"))

        if value is None:
            continue

        key = (
            str(row["scene_id"]), str(row["trajectory_id"]),
            str(row["configuration_id"]), int(row["process_repetition"])
        )
        per_process.setdefault(key, []).append(value)
        frames_by_process.setdefault(key, set()).add(int(row["frame"]))

    grouped: dict[tuple, list[tuple[int, float]]] = {}
    grouped_frames: dict[tuple, list[tuple[int, set[int]]]] = {}

    for (scene, trajectory, configuration, repetition), frame_values in per_process.items():
        group_key = (scene, trajectory, configuration)
        grouped.setdefault(group_key, []).append((repetition, statistics.median(frame_values)))
        grouped_frames.setdefault(group_key, []).append(
            (
                repetition,
                frames_by_process[(scene, trajectory, configuration, repetition)],
            )
        )

    output = []

    for (scene, trajectory, configuration), values in sorted(grouped.items()):
        process_values = [value for _, value in sorted(values)]
        frame_sets = [frames for _, frames in sorted(grouped_frames[(scene, trajectory, configuration)])]

        if frame_sets and any(frames != frame_sets[0] for frames in frame_sets[1:]):
            raise ValueError(f"Timing repetitions use different reported frame sets: {trajectory}/{configuration}")

        rank = max(0, math.ceil(0.90 * len(process_values)) - 1)
        output.append({
            "scene_id": scene, "trajectory_id": trajectory,
            "configuration_id": configuration, "timing_experiment_id": experiment_id,
            "source_mode": source_mode, "process_count": len(process_values),
            "process_repetitions": ";".join(str(rep) for rep, _ in sorted(values)),
            "reported_frames": ";".join(str(frame) for frame in sorted(frame_sets[0])) if frame_sets else "",
            "reported_frame_count_per_process": len(frame_sets[0]) if frame_sets else 0,
            "median_process_frame_median_ms": statistics.median(process_values),
            "p90_process_frame_median_ms_nearest_rank": sorted(process_values)[rank],
        })

    return output


def _quality_key(row: dict) -> tuple[str, str, str]:
    return (row["scene_id"], row["trajectory_id"], row["configuration_id"])


def _latency_key(row: dict) -> tuple[str, str, str]:
    return _quality_key(row)


def _expected_design_coverage(runner_config_path: Path, analysis_config: dict) -> dict:
    """Derive full-design unit/frame expectations without opening image data."""
    runner_path = runner_config_path if runner_config_path.is_absolute() else ROOT / runner_config_path
    runner = yaml.safe_load(runner_path.read_text(encoding="utf-8"))
    combined_path = Path(runner["combined_trajectory_manifest"])

    if not combined_path.is_absolute():
        combined_path = ROOT / combined_path

    combined = yaml.safe_load(combined_path.read_text(encoding="utf-8"))
    trajectories = [dict(row) for row in combined.get("primary_trajectories", [])]
    new_scenes = set(runner["feature_predictor"]["transfer_test_scenes"])
    experiments = analysis_config["experiments"]
    repetitions = int(runner["execution"]["timing_process_repetitions"])
    timing_frames = sorted(set(map(int, runner["execution"]["sample_frames"])))
    quality_expected: dict[str, dict[tuple[str, str, int], set[int]]] = {}
    timing_expected: dict[str, dict[tuple[str, str, int], set[int]]] = {}

    def expect(
        target: dict,
        experiment_id: str,
        trajectory_id: str,
        configuration_id: str,
        repetition: int,
        frames: set[int],
    ) -> None:
        target.setdefault(experiment_id, {})[(trajectory_id, configuration_id, repetition)] = set(frames)

    for trajectory in trajectories:
        trajectory_id = str(trajectory["dataset_id"])
        frames = set(map(int, trajectory.get("frames", range(24, 40))))

        if not frames:
            raise ValueError(f"Trajectory manifest has no frame IDs: {trajectory_id}")

        for setting in runner["primary_oidn_high"]:
            configuration_id = str(setting["id"])

            if setting["method"] == "FeaturePredictor":
                modes = []

                if trajectory["scene_id"] in new_scenes:
                    modes.append(str(experiments["six_to_six_transfer"]))

                modes.append(str(experiments["twelve_scene_loso"]))

                for experiment_id in modes:
                    expect(quality_expected, experiment_id, trajectory_id, configuration_id, 1, frames)

                    for repetition in range(1, repetitions + 1):
                        expect(
                            timing_expected,
                            experiment_id,
                            trajectory_id,
                            configuration_id,
                            repetition,
                            set(timing_frames),
                        )
            else:
                quality_id = str(experiments["quality"])
                timing_id = str(experiments["timing"])
                expect(quality_expected, quality_id, trajectory_id, configuration_id, 1, frames)

                for repetition in range(1, repetitions + 1):
                    expect(
                        timing_expected,
                        timing_id,
                        trajectory_id,
                        configuration_id,
                        repetition,
                        set(timing_frames),
                    )
        # The corrected geometry-v2 runs also include the explicitly declared
        # secondary OIDN BALANCED arm. Non-predictor rows live in the dedicated
        # balanced experiment; predictor rows remain in their transfer/LOSO
        # namespaces so that the model provenance is preserved.
        for setting in runner.get("secondary_configurations", {}).get("oidn_balanced", {}).get("configurations", []):
            configuration_id = str(setting["id"])

            if setting["method"] == "FeaturePredictor":
                modes = []

                if trajectory["scene_id"] in new_scenes:
                    modes.append(str(experiments["six_to_six_transfer"]))

                modes.append(str(experiments["twelve_scene_loso"]))

                for experiment_id in modes:
                    expect(quality_expected, experiment_id, trajectory_id, configuration_id, 1, frames)

                    for repetition in range(1, repetitions + 1):
                        expect(
                            timing_expected,
                            experiment_id,
                            trajectory_id,
                            configuration_id,
                            repetition,
                            set(timing_frames),
                        )
            else:
                quality_id = str(experiments.get("oidn_balanced_quality", ""))
                timing_id = str(experiments.get("oidn_balanced_timing", ""))

                if not quality_id or not timing_id:
                    raise ValueError(
                        "The BALANCED arm is declared but its isolated quality/timing experiment IDs are missing",
                    )

                expect(quality_expected, quality_id, trajectory_id, configuration_id, 1, frames)

                for repetition in range(1, repetitions + 1):
                    expect(
                        timing_expected,
                        timing_id,
                        trajectory_id,
                        configuration_id,
                        repetition,
                        set(timing_frames),
                    )

    return {
        "quality": quality_expected, "timing": timing_expected,
        "timing_frames": timing_frames, "trajectory_count": len(trajectories),
        "frames_by_trajectory": {str(row["dataset_id"]): sorted(map(int, row.get("frames", range(24, 40))))
                                 for row in trajectories}
    }


def _audit_frame_coverage(rows: list[dict], expected: dict, kind: str) -> dict:
    actual: dict[str, dict[tuple[str, str, int], set[int]]] = {}

    for row in rows:
        experiment_id = str(row["experiment_id"])
        key = (
            str(row["trajectory_id"]), str(row["configuration_id"]),
            int(row.get("process_repetition", 1))
        )
        actual.setdefault(experiment_id, {}).setdefault(key, set()).add(int(row["frame"]))

    missing_units = []
    incomplete_frames = []
    unexpected_units = []
    invalid_quality_metric_rows = []
    expected_unit_count = 0
    actual_expected_unit_count = 0

    for experiment_id, expected_units in expected.items():
        actual_units = actual.get(experiment_id, {})
        expected_unit_count += len(expected_units)

        for key, expected_frames in expected_units.items():
            actual_frames = actual_units.get(key)

            if not isinstance(actual_frames, set):
                missing_units.append({
                    "experiment_id": experiment_id,
                    "trajectory_id": key[0],
                    "configuration_id": key[1],
                    "repetition": key[2],
                })
                continue

            frame_ids: set[int] = actual_frames

            actual_expected_unit_count += 1

            if frame_ids != expected_frames:
                incomplete_frames.append({
                    "experiment_id": experiment_id, "trajectory_id": key[0],
                    "configuration_id": key[1], "repetition": key[2],
                    "expected_frames": sorted(expected_frames), "actual_frames": sorted(frame_ids)
                })

        for key in sorted(set(actual_units) - set(expected_units)):
            unexpected_units.append({
                "experiment_id": experiment_id,
                "trajectory_id": key[0],
                "configuration_id": key[1],
                "repetition": key[2],
            })

    for experiment_id in set(actual) - set(expected):
        unexpected_units.extend(
            {
                "experiment_id": experiment_id,
                "trajectory_id": key[0],
                "configuration_id": key[1],
                "repetition": key[2],
            }
            for key in sorted(actual[experiment_id])
        )

    if kind == "quality":
        for row in rows:
            if _number(row.get("rmse")) is None or _number(row.get("hdr_flip_mean")) is None:
                invalid_quality_metric_rows.append({
                    "experiment_id": row.get("experiment_id"),
                    "trajectory_id": row.get("trajectory_id"), "configuration_id": row.get("configuration_id"),
                    "frame": row.get("frame"), "rmse_present": _number(row.get("rmse")) is not None,
                    "hdr_flip_present": _number(row.get("hdr_flip_mean")) is not None
                })

    return {
        "experiment_kind": kind, "expected_unit_count": expected_unit_count,
        "matched_expected_unit_count": actual_expected_unit_count,
        "missing_unit_count": len(missing_units), "incomplete_frame_unit_count": len(incomplete_frames),
        "unexpected_unit_count": len(unexpected_units),
        "invalid_quality_metric_row_count": len(invalid_quality_metric_rows),
        "invalid_quality_metric_rows": invalid_quality_metric_rows[:50],
        "missing_units": missing_units[:50],
        "incomplete_frames": incomplete_frames[:50], "unexpected_units": unexpected_units[:50]
    }


def _pareto_dominates(left: dict, right: dict, quality_field: str) -> bool:
    lq, rq = left.get(quality_field), right.get(quality_field)
    lt = left.get("median_pipeline_latency_ms", left.get("median_process_frame_median_ms"))
    rt = right.get("median_pipeline_latency_ms", right.get("median_process_frame_median_ms"))

    if None in (lq, rq, lt, rt):
        return False

    return lq <= rq and lt <= rt and (lq < rq or lt < rt)


def _core_budget_and_halo(configuration_id: str) -> tuple[str, str]:
    if "_H48_" in configuration_id:
        return "48", "HIGH" if configuration_id.endswith("HIGH") else "BALANCED"

    if "_H96_" in configuration_id:
        return "96", "HIGH" if configuration_id.endswith("HIGH") else "BALANCED"

    if configuration_id.endswith("BALANCED"):
        return "all", "BALANCED"

    return "all", "HIGH"


def _recovery_rows(quality_rows: list[dict], quality_sources: dict[str, list[dict]]) -> list[dict]:
    by_source: dict[str, dict[tuple[str, str, str], dict[int, dict]]] = {}

    for source_id, rows in quality_sources.items():
        for row in rows:
            if str(row.get("sequence_type", "")).lower() not in {"camera_cut", "cut"}:
                continue

            key = (str(row["scene_id"]), str(row["trajectory_id"]), str(row["configuration_id"]))
            by_source.setdefault(source_id, {}).setdefault(key, {})[int(row["frame"])] = row

    output = []

    for candidate in quality_rows:
        if candidate["configuration_id"] == "FullRUN_HIGH" or candidate["configuration_id"] == "FullRUN_BALANCED":
            continue

        scene = candidate["scene_id"]
        trajectory = candidate["trajectory_id"]
        configuration = candidate["configuration_id"]
        mode = candidate["source_mode"]
        candidate_source = candidate["quality_experiment_id"]

        quality_mode = _core_budget_and_halo(configuration)[1]
        full_id = "FullRUN_BALANCED" if quality_mode == "BALANCED" else "FullRUN_HIGH"
        candidate_has_fullrun = (
            candidate_source in by_source
            and (scene, trajectory, full_id) in by_source[candidate_source]
        )
        full_source = candidate_source if candidate_has_fullrun else None

        if full_source is None:
            full_source = next(
                (
                    source
                    for source, keyed in by_source.items()
                    if source not in {str(candidate['quality_experiment_id'])}
                       and (scene, trajectory, full_id) in keyed
                ),
                None,
            )

        if full_source is None:
            full_source = next(
                (
                    source
                    for source, keyed in by_source.items()
                    if (scene, trajectory, full_id) in keyed
                ),
                None,
            )

        if full_source is None:
            continue

        candidate_frames = by_source.get(candidate_source, {}).get(
            (scene, trajectory, configuration),
            {},
        )
        full_frames = by_source[full_source].get((scene, trajectory, full_id), {})
        matching = sorted(frame for frame in range(33, 40) if frame in candidate_frames and frame in full_frames)
        complete_window = matching == list(range(33, 40))

        for metric, field in (("RMSE", "rmse"), ("HDR-FLIP", "hdr_flip_mean")):
            ratios = {}

            for frame in matching:
                numerator = _number(candidate_frames[frame].get(field))
                denominator = _number(full_frames[frame].get(field))

                if numerator is not None and denominator is not None and denominator > 0:
                    ratios[frame] = numerator / denominator

            for threshold in THRESHOLDS:
                confirming = None

                for frame in sorted(ratios):
                    if frame + 1 in ratios and ratios[frame] <= threshold and ratios[frame + 1] <= threshold:
                        confirming = frame + 1
                        break

                output.append({
                    "scene_id": scene, "trajectory_id": trajectory,
                    "source_mode": mode, "configuration_id": configuration,
                    "metric": metric, "threshold_ratio": threshold,
                    "matching_post_cut_frames": len(ratios),
                    "first_qualifying_frame": confirming - 1 if confirming is not None else None,
                    "second_confirming_frame": confirming,
                    "status": ("RECOVERED_DIAGNOSTIC" if confirming is not None else
                               "RIGHT_CENSORED_AT_FRAME_39" if complete_window and len(ratios) == 7 else
                               "INCOMPLETE_WINDOW_NOT_CLASSIFIED"),
                    "window": "frames 33..39; two consecutive frames; diagnostic, not perceptually validated"
                })

    return output


def _paired_scheduler_rows(points: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple, dict[str, dict]] = {}

    for row in points:
        configuration = str(row["configuration_id"])

        if not (configuration.startswith("AgeMotion_K4_") or
                configuration.startswith("FeaturePredictor_K4_")):
            continue

        key = (
            row["scene_id"], row["trajectory_id"], row["model_mode"],
            row["halo"], row["quality_mode"]
        )
        grouped.setdefault(key, {})[configuration.split("_")[0]] = row

    paired = []

    for key, pair in sorted(grouped.items()):
        if set(pair) != {"AgeMotion", "FeaturePredictor"}:
            continue

        age, feature = pair["AgeMotion"], pair["FeaturePredictor"]

        if age["quality_frames"] != feature["quality_frames"]:
            raise ValueError(f"FeaturePredictor and Age/Motion quality-frame sets differ: {key}")

        if age["quality_experiment_id"] == feature["quality_experiment_id"]:
            # Baseline and predictor were evaluated in one experiment namespace,
            # so their image-quality rows share the same selected frame cohort.
            quality_pairing = "same_quality_experiment_id"
        else:
            quality_pairing = "same_trajectory_and_reported_frame_protocol; separate predictor experiment"

        paired.append({
            "scene_id": key[0], "trajectory_id": key[1], "model_mode": key[2],
            "halo": key[3], "quality_mode": key[4],
            "age_motion_configuration_id": age["configuration_id"],
            "feature_predictor_configuration_id": feature["configuration_id"],
            "age_motion_quality_experiment_id": age["quality_experiment_id"],
            "feature_predictor_quality_experiment_id": feature["quality_experiment_id"],
            "quality_pairing": quality_pairing,
            "age_motion_frame_count": age["quality_frame_count"],
            "feature_predictor_frame_count": feature["quality_frame_count"],
            "matched_quality_frames": age["quality_frames"],
            "rmse_delta_fp_minus_am": feature["mean_frame_hdr_rmse"] - age["mean_frame_hdr_rmse"],
            "hdr_flip_delta_fp_minus_am": (
                feature["mean_frame_hdr_flip"] - age["mean_frame_hdr_flip"]
                if feature["mean_frame_hdr_flip"] is not None
                and age["mean_frame_hdr_flip"] is not None
                else None
            ),
            "latency_delta_fp_minus_am_ms": feature["median_pipeline_latency_ms"] - age["median_pipeline_latency_ms"],
            "fp_lower_rmse": feature["mean_frame_hdr_rmse"] < age["mean_frame_hdr_rmse"],
            "fp_lower_hdr_flip": (
                feature["mean_frame_hdr_flip"] < age["mean_frame_hdr_flip"]
                if feature["mean_frame_hdr_flip"] is not None
                and age["mean_frame_hdr_flip"] is not None
                else None
            ),
            "fp_lower_latency": feature["median_pipeline_latency_ms"] < age["median_pipeline_latency_ms"],
            "fp_pareto_dominates_am_rmse_latency": _pareto_dominates(feature, age, "mean_frame_hdr_rmse"),
            "fp_pareto_dominates_am_flip_latency": _pareto_dominates(feature, age, "mean_frame_hdr_flip"),
            "age_motion_median_latency_ms": age["median_pipeline_latency_ms"],
            "feature_predictor_median_latency_ms": feature["median_pipeline_latency_ms"],
            "age_motion_process_count": age["process_count"],
            "feature_predictor_process_count": feature["process_count"]
        })

    by_scene: dict[tuple, list[dict]] = {}

    for row in paired:
        by_scene.setdefault((row["scene_id"], row["model_mode"], row["halo"], row["quality_mode"]), []).append(
            row,
        )

    scene_rows = []

    for (scene, mode, halo, quality_mode), values in sorted(by_scene.items()):
        flip_values = [row for row in values if row["hdr_flip_delta_fp_minus_am"] is not None]
        scene_rows.append({
            "scene_id": scene, "model_mode": mode, "halo": halo,
            "quality_mode": quality_mode, "trajectory_count": len(values),
            "fp_lower_rmse_trajectory_count": sum(bool(row["fp_lower_rmse"]) for row in values),
            "fp_lower_hdr_flip_trajectory_count": sum(bool(row["fp_lower_hdr_flip"]) for row in flip_values),
            "hdr_flip_comparable_trajectory_count": len(flip_values),
            "fp_lower_latency_trajectory_count": sum(bool(row["fp_lower_latency"]) for row in values),
            "mean_trajectory_rmse_delta_fp_minus_am": statistics.fmean(row["rmse_delta_fp_minus_am"] for row in values),
            "mean_trajectory_hdr_flip_delta_fp_minus_am": (
                statistics.fmean(
                    row["hdr_flip_delta_fp_minus_am"] for row in flip_values
                )
                if flip_values
                else None
            ),
            "mean_trajectory_latency_delta_fp_minus_am_ms": statistics.fmean(row["latency_delta_fp_minus_am_ms"] for row in values),
        })

    return paired, scene_rows


def analyze(config_path: Path) -> dict:
    """Build scene-level quality/latency summaries from validated aggregate snapshots.

    Current geometry-v2 rows take precedence. Pinned 512-SPP quality rows may fill
    missing combinations only for unchanged original scenes, and never replace a
    current row for the same scene, trajectory, and configuration.
    """
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["output_root"])

    if not root.is_absolute():
        root = ROOT / root

    root = root.resolve()
    allowed = (ROOT / "runs" / "scene_expansion_12" / "geometry_v2").resolve()

    if root != allowed and allowed not in root.parents:
        raise ValueError("Analysis output must remain inside the isolated scene-expansion result root")

    experiment_ids = config["experiments"]
    quality_ids = [str(experiment_ids[key]) for key in (
        "quality", "six_to_six_transfer", "twelve_scene_loso"
    )]
    timing_ids = [str(experiment_ids[key]) for key in (
        "timing", "six_to_six_transfer", "twelve_scene_loso"
    )]
    optional_quality_id = str(experiment_ids.get("oidn_balanced_quality", ""))
    optional_timing_id = str(experiment_ids.get("oidn_balanced_timing", ""))
    quality_rows: list[dict] = []
    timing_rows: list[dict] = []
    quality_sources: dict[str, list[dict]] = {}
    timing_raw_sources: dict[str, list[dict]] = {}
    timing_sources = []
    source_records = []

    for experiment_id in dict.fromkeys(quality_ids):
        loaded = _load_validated_aggregate(root, experiment_id, "quality")

        if loaded is None:
            continue

        rows, provenance = loaded
        source_records.append({**provenance, "experiment_id": experiment_id, "kind": "quality"})
        quality_sources[experiment_id] = rows
        quality_rows.extend(
            _quality_by_trajectory(rows, experiment_id, _mode(experiment_id, experiment_ids)),
        )

        if experiment_id == str(experiment_ids["quality"]):
            original_rows, original_provenance = _load_original_quality_512(experiment_id)
            # Never let legacy rows silently override a geometry_v2 scene. The
            # current corrected cohort should provide these rows; the pinned
            # replay is only a fallback for unchanged original scene states.
            current_keys = {(
                str(row.get("scene_id")), str(row.get("trajectory_id")),
                str(row.get("configuration_id"))
            ) for row in rows}
            original_rows = [row for row in original_rows
                             if str(row.get("scene_id")) in UNCHANGED_ORIGINAL_SCENES
                             and (
                                 str(row.get("scene_id")), str(row.get("trajectory_id")),
                                 str(row.get("configuration_id"))
                             ) not in current_keys]

            if original_rows:
                quality_sources[experiment_id].extend(original_rows)
                quality_rows.extend(_quality_by_trajectory(original_rows, experiment_id, "shared"))
                source_records.append({
                    **original_provenance, "experiment_id": experiment_id,
                    "kind": "quality", "source_type": "pinned_unchanged_original_512spp_fallback"
                })

    for experiment_id in dict.fromkeys(timing_ids):
        loaded = _load_validated_aggregate(root, experiment_id, "timing")

        if loaded is None:
            continue

        rows, provenance = loaded
        source_records.append({**provenance, "experiment_id": experiment_id, "kind": "timing"})
        timing_raw_sources[experiment_id] = rows
        timing_sources.extend(
            _timing_by_trajectory(rows, experiment_id, _mode(experiment_id, experiment_ids)),
        )

    optional_quality = _load_validated_aggregate(root, optional_quality_id, "quality") if optional_quality_id else None
    optional_timing = _load_validated_aggregate(root, optional_timing_id, "timing") if optional_timing_id else None

    if optional_quality:
        rows, provenance = optional_quality
        source_records.append({**provenance, "experiment_id": optional_quality_id, "kind": "quality"})
        quality_sources[optional_quality_id] = rows
        quality_rows.extend(_quality_by_trajectory(rows, optional_quality_id, "shared"))

    if optional_timing:
        rows, provenance = optional_timing
        source_records.append({**provenance, "experiment_id": optional_timing_id, "kind": "timing"})
        timing_raw_sources[optional_timing_id] = rows
        timing_sources.extend(_timing_by_trajectory(rows, optional_timing_id, "shared"))

    expected_quality_ids = quality_ids + (
        [optional_quality_id] if optional_quality_id else []
    )
    expected_timing_ids = timing_ids + (
        [optional_timing_id] if optional_timing_id else []
    )
    expected_aggregates = list(dict.fromkeys(
        [
            (experiment_id, "quality")
            for experiment_id in expected_quality_ids
        ]
        + [
            (experiment_id, "timing")
            for experiment_id in expected_timing_ids
        ]
    ))
    present_aggregates = {(str(record["experiment_id"]), str(record["kind"])) for record in source_records}
    missing_aggregates = sorted(set(expected_aggregates) - present_aggregates)

    if not source_records:
        raise RuntimeError("No hash-validated aggregate snapshots are available to analyze")

    quality_by_source = {(row["quality_experiment_id"], *_quality_key(row)): row for row in quality_rows}
    timing_by_source = {(row["timing_experiment_id"], *_latency_key(row)): row for row in timing_sources}
    points = []
    unmatched_timing_points = []
    missing_fullrun_quality = []
    missing_fullrun_timing = []

    for mode in EXPECTED_MODES:
        if mode == "shared":
            source_ids = {
                str(experiment_ids["quality"]),
                str(experiment_ids["oidn_balanced_quality"]),
            }
        elif mode == "transfer":
            source_ids = {str(experiment_ids["six_to_six_transfer"])}
        else:
            source_ids = {str(experiment_ids["twelve_scene_loso"])}

        mode_quality = [
            row
            for row in quality_rows
            if row["quality_experiment_id"] in source_ids
            and (
                mode != "shared"
                or row["configuration_id"].split("_")[0] != "FeaturePredictor"
            )
        ]

        if mode != "shared":
            shared_ids = {str(experiment_ids["quality"]), str(experiment_ids["oidn_balanced_quality"])}
            mode_quality.extend(
                row
                for row in quality_rows
                if row["quality_experiment_id"] in shared_ids
                and not row["configuration_id"].startswith("FeaturePredictor")
            )

        seen = set()

        for quality in mode_quality:
            if quality["configuration_id"].startswith("FeaturePredictor") and quality["source_mode"] != mode:
                continue

            key = (quality["quality_experiment_id"], *_quality_key(quality))

            if key in seen:
                continue

            seen.add(key)
            time_id = _timing_experiment(quality["quality_experiment_id"], experiment_ids)
            timing = timing_by_source.get((time_id, *_latency_key(quality)))

            if timing is None:
                unmatched_timing_points.append({
                    "quality_experiment_id": quality["quality_experiment_id"],
                    "scene_id": quality["scene_id"], "trajectory_id": quality["trajectory_id"],
                    "configuration_id": quality["configuration_id"], "model_mode": mode,
                    "reason": "no corresponding validated timing trajectory/configuration"
                })
                continue

            halo, quality_mode = _core_budget_and_halo(quality["configuration_id"])
            full_id = (
                "FullRUN_BALANCED" if quality_mode == "BALANCED" else "FullRUN_HIGH"
            )
            full_quality = next(
                (
                    row
                    for row in quality_rows
                    if row["scene_id"] == quality["scene_id"]
                    and row["trajectory_id"] == quality["trajectory_id"]
                    and row["configuration_id"] == full_id
                    and row["source_mode"] == "shared"
                ),
                None,
            )
            full_time = timing_by_source.get((
                time_id if quality["source_mode"] == "shared" else
                _timing_experiment(str(experiment_ids["quality"]), experiment_ids),
                quality["scene_id"], quality["trajectory_id"], full_id
            ))

            if full_time is None:
                full_time = next(
                    (
                        row
                        for row in timing_sources
                        if row["scene_id"] == quality["scene_id"]
                        and row["trajectory_id"] == quality["trajectory_id"]
                        and row["configuration_id"] == full_id
                    ),
                    None,
                )

            if full_quality is None:
                missing_fullrun_quality.append({
                    "scene_id": quality["scene_id"],
                    "trajectory_id": quality["trajectory_id"], "configuration_id": quality["configuration_id"],
                    "model_mode": mode, "reason": "matching FullRUN quality row is absent"
                })

            if full_time is None:
                missing_fullrun_timing.append({
                    "scene_id": quality["scene_id"],
                    "trajectory_id": quality["trajectory_id"], "configuration_id": quality["configuration_id"],
                    "model_mode": mode, "reason": "matching FullRUN timing row is absent"
                })

            full_latency = full_time["median_process_frame_median_ms"] if full_time else None
            regional_latency = timing["median_process_frame_median_ms"]
            points.append({
                "scene_id": quality["scene_id"], "trajectory_id": quality["trajectory_id"],
                "model_mode": mode, "configuration_id": quality["configuration_id"],
                "halo": halo,
                "quality_mode": quality_mode,
                "quality_experiment_id": quality["quality_experiment_id"],
                "timing_experiment_id": time_id,
                "quality_frame_count": quality["quality_frame_count"],
                "quality_frames": quality["quality_frames"],
                "mean_frame_hdr_rmse": quality["mean_frame_hdr_rmse"],
                "mean_frame_hdr_flip": quality["mean_frame_hdr_flip"],
                "rmse_delta_vs_fullrun": (
                    quality["mean_frame_hdr_rmse"] - full_quality["mean_frame_hdr_rmse"]
                    if full_quality
                    else None
                ),
                'hdr_flip_delta_vs_fullrun': (
                    quality['mean_frame_hdr_flip'] - full_quality['mean_frame_hdr_flip']
                    if full_quality
                       and quality['mean_frame_hdr_flip'] is not None
                       and full_quality['mean_frame_hdr_flip'] is not None
                    else None
                ),
                "median_pipeline_latency_ms": regional_latency,
                "p90_pipeline_latency_ms_nearest_rank": timing["p90_process_frame_median_ms_nearest_rank"],
                "fullrun_median_pipeline_latency_ms": full_latency,
                "speedup_fullrun_over_regional": (
                    full_latency / regional_latency
                    if full_latency and regional_latency > 0
                    else None
                ),
                "process_count": timing["process_count"]
            })

    pareto_rows = []
    pareto_keys: dict[tuple, list[dict]] = {}

    for row in points:
        halo, quality_mode = row["halo"], row["quality_mode"]

        for metric, quality_field in (("HDR_RMSE", "mean_frame_hdr_rmse"), ("HDR_FLIP", "mean_frame_hdr_flip")):
            key = (row["scene_id"], row["trajectory_id"], row["model_mode"], halo, quality_mode, metric)
            pareto_keys.setdefault(key, []).append({**row, "_metric": quality_field, "_metric_name": metric})

    for key, values in sorted(pareto_keys.items()):
        for candidate in values:
            field = candidate["_metric"]
            dominators = [other["configuration_id"] for other in values
                          if other["configuration_id"] != candidate["configuration_id"]
                          and _pareto_dominates(other, candidate, field)]
            pareto_rows.append({
                "scene_id": key[0], "trajectory_id": key[1], "model_mode": key[2],
                "halo": key[3], "quality_mode": key[4], "metric": key[5],
                "configuration_id": candidate["configuration_id"],
                "nondominated": not dominators, "dominated_by": ";".join(sorted(dominators)),
                "latency_ms": candidate["median_pipeline_latency_ms"], "quality_value": candidate.get(field)
            })

    paired_rows, scene_comparisons = _paired_scheduler_rows(points)
    recovery = _recovery_rows(quality_rows, quality_sources)
    runner_config_path = Path(config["runner_config"])

    if not runner_config_path.is_absolute():
        runner_config_path = ROOT / runner_config_path

    expected = _expected_design_coverage(runner_config_path, config)
    audited_quality_ids = quality_ids + ([optional_quality_id] if optional_quality_id else [])
    audited_timing_ids = timing_ids + ([optional_timing_id] if optional_timing_id else [])
    quality_coverage = _audit_frame_coverage(
        [
            row
            for experiment_id in audited_quality_ids
            for row in quality_sources.get(experiment_id, [])
        ],
        expected["quality"],
        "quality",
    )
    timing_coverage = _audit_frame_coverage(
        [
            row
            for experiment_id in audited_timing_ids
            for row in timing_raw_sources.get(experiment_id, [])
        ],
        expected["timing"],
        "timing",
    )
    source_partial = any(
        record.get("status") != "COMPLETE"
        for record in source_records
        if (record["experiment_id"], record["kind"]) in set(expected_aggregates)
    )
    coverage_complete = (not missing_aggregates and not source_partial
                         and quality_coverage["missing_unit_count"] == 0
                         and quality_coverage["incomplete_frame_unit_count"] == 0
                         and quality_coverage["unexpected_unit_count"] == 0
                         and quality_coverage["invalid_quality_metric_row_count"] == 0
                         and timing_coverage["missing_unit_count"] == 0
                         and timing_coverage["incomplete_frame_unit_count"] == 0
                         and timing_coverage["unexpected_unit_count"] == 0)
    coverage_fingerprint = canonical_digest({
        "sources": sorted(source_records, key=lambda item: (item["kind"], item["experiment_id"])),
        "missing_aggregates": missing_aggregates, "quality_coverage": quality_coverage,
        "timing_coverage": timing_coverage
    })
    out_dir = root / "runner" / "analysis" / coverage_fingerprint[:16]
    outputs = {
        "quality_latency_by_trajectory.csv": points,
        "feature_predictor_vs_age_motion_by_trajectory.csv": paired_rows,
        "feature_predictor_vs_age_motion_by_scene.csv": scene_comparisons,
        "discrete_pareto_by_trajectory.csv": pareto_rows,
        "post_cut_diagnostic_recovery.csv": recovery,
    }
    outputs["unmatched_quality_timing_points.csv"] = unmatched_timing_points
    outputs["missing_fullrun_quality_points.csv"] = missing_fullrun_quality
    outputs["missing_fullrun_timing_points.csv"] = missing_fullrun_timing
    output_hashes = {}

    for filename, rows in outputs.items():
        path = out_dir / filename
        _write_csv(path, rows)
        output_hashes[str(path.resolve())] = sha256_file(path)

    manifest = {
        "schema": "scene_expansion_12_analysis_manifest_v1",
        "status": "ANALYZED_FULL_COHORT_VALIDATED_INPUTS" if coverage_complete
        else "ANALYZED_PARTIAL_VALIDATED_INPUTS",
        "source_aggregates": source_records, "outputs_sha256": output_hashes,
        "statistical_units": (
            "Scenes are generalization units; trajectories are nested; frames "
            "are repeated observations; process repetitions estimate timing variability."
        ),
        "coverage_audit": {
            "quality_trajectory_configuration_points": len(points),
            "unmatched_quality_timing_points": len(unmatched_timing_points),
            "missing_fullrun_quality_points": len(missing_fullrun_quality),
            "missing_fullrun_timing_points": len(missing_fullrun_timing),
            "primary_aggregate_ids_required": sorted(set(quality_ids + timing_ids)),
            "missing_primary_aggregates": missing_aggregates,
            "quality": quality_coverage, "timing": timing_coverage,
            "expected_trajectory_count": expected["trajectory_count"],
            "expected_timing_report_frames": expected["timing_frames"],
            "coverage_fingerprint": coverage_fingerprint
        },
    }
    manifest_path = out_dir / "analysis_manifest.json"
    _atomic_json(manifest_path, manifest)
    return {
        "status": manifest["status"], "manifest": str(manifest_path.resolve()),
        "source_aggregate_count": len(source_records), "output_rows": {key: len(value) for key, value in outputs.items()},
        "outputs_sha256": output_hashes, "coverage_fingerprint": coverage_fingerprint
    }
