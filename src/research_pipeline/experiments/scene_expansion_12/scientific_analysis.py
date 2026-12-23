import argparse
import csv
import io
import json
import math
import statistics
from pathlib import Path
from typing import Any


from ...publication.paths import resolve_packet_path
from ...core.io import sha256_file, read_csv_dicts as _csv


ROOT = Path(__file__).resolve().parents[4]
PACKET = ROOT / "results"


OLD_QUALITY = ROOT / "results/reference_512spp/tables/quality_frames_512spp.csv"
OLD_QUALITY_SHA = "5835628fcb98a198c214d2ac9463b5708cf4d3f80a5bec16d4432f9bb8d1aa80"
OLD_SCENES = {"Arcade", "Bunny", "CornellBox", "DynamicOcclusion", "GlossyMaterials", "HFGeometry"}
NEW_SCENES = {
    "IrregularAtrium", "ReflectiveTransitHall", "FiligreeWorkshop",
    "LayeredMesaVista", "ChiaroscuroStudio", "MovingOcclusionGallery"
}
HALOS = (48, 96)




def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    buffer = io.StringIO(newline="")

    if fields:
        writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore", lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)

    raw = buffer.getvalue().encode("utf-8")

    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError(f"Derived analysis is immutable; output differs: {path}")

    if not path.exists():
        path.write_bytes(raw)


def _latest_aggregate(experiment_id: str) -> Path:
    source_paths = {
        "denoising_scene_expansion_12_quality": "streaming/tables/high_quality_frame_rows.csv",
        "denoising_scene_expansion_12_transfer_original_six": "streaming/tables/transfer_quality_frame_rows.csv",
        "denoising_scene_expansion_12_loso_twelve": "streaming/tables/loso_quality_frame_rows.csv",
    }

    try:
        path = resolve_packet_path(source_paths[experiment_id], packet_root=PACKET)
    except KeyError as exc:
        raise ValueError(f"Unknown public aggregate identity: {experiment_id}") from exc

    manifest_path = path.parent / "aggregate_manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"The public packet contains the hash-locked aggregate CSV but not its required COMPLETE aggregate manifest: {path}",
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if (manifest.get("status") != "COMPLETE"
        or manifest.get("experiment_id") != experiment_id
        or manifest.get("frame_rows_sha256") != sha256_file(path)):
        raise ValueError(f"Aggregate is not a complete hash-validated quality snapshot: {path}")

    return path


def _mean(rows: list[dict[str, str]], column: str) -> float | None:
    values = []

    for row in rows:
        value = row.get(column)

        if value in (None, ""):
            continue

        parsed = float(value)

        if math.isfinite(parsed):
            values.append(parsed)

    return statistics.fmean(values) if values else None


def _load_old_quality() -> tuple[dict[tuple[str, str], list[dict]], dict[str, Any]]:
    actual_sha = sha256_file(OLD_QUALITY)

    if actual_sha != OLD_QUALITY_SHA:
        raise ValueError("The pinned original six-scene quality table changed")

    source = _csv(OLD_QUALITY)
    grouped: dict[tuple[str, str], list[dict]] = {}

    for row in source:
        if (row.get("quality_mode") != "HIGH" or row.get("reference_spp") != "512"
            or str(row.get("quality_replay_only", "")).lower() != "true"):
            continue

        scene = row.get("scene_id", "")

        if scene not in OLD_SCENES or row.get("sequence_type") not in {"camera_cut", "lateral_pan"}:
            continue

        method = row.get("policy")
        budget = int(row.get("budget_regions") or 1)
        halo_raw = row.get("halo_each_side_pixels", "all")

        if method == "FullRUN":
            configuration = "FullRUN_HIGH"
        elif method in {"AgeMotion", "FeaturePredictor"} and \
            ((method == "AgeMotion" and budget in (1, 4, 8)) or
             (method == "FeaturePredictor" and budget == 4)) and halo_raw in ("48", "96"):
            configuration = (f"AgeMotion_K{budget}_H{halo_raw}_HIGH" if method == "AgeMotion" else
                             f"FeaturePredictor_K4_H{halo_raw}_HIGH")
            grouped.setdefault((str(row["dataset_id"]), configuration), []).append(row)
            continue
        elif method in {"AgeMotion", "FeaturePredictor"} and halo_raw == "all" \
            and int(row.get("frame", -1)) == 24:
            # At the initial frame the regional cache is copied without an
            # inference call, so the source has one shared halo-independent
            # row. Attach that same pre-decision state to both halo series.
            for halo in HALOS:
                configuration = (f"AgeMotion_K{budget}_H{halo}_HIGH" if method == "AgeMotion" else
                                 f"FeaturePredictor_K4_H{halo}_HIGH")
                grouped.setdefault((str(row["dataset_id"]), configuration), []).append(row)

            continue
        else:
            continue

        grouped.setdefault((str(row["dataset_id"]), configuration), []).append(row)

    return grouped, {
        "path": str(OLD_QUALITY.relative_to(ROOT)), "sha256": actual_sha,
        "frame_row_count": len(source), "reference_spp": 512,
        "quality_replay_only": True, "validity": "VALIDATED_REFERENCE"
    }


def _load_new_quality() -> tuple[dict[tuple[str, str, str], list[dict]], list[dict[str, Any]]]:
    base_path = _latest_aggregate("denoising_scene_expansion_12_quality")
    transfer_path = _latest_aggregate("denoising_scene_expansion_12_transfer_original_six")
    loso_path = _latest_aggregate("denoising_scene_expansion_12_loso_twelve")
    source_rows = []

    for path, expected_experiment in (
            (base_path, "denoising_scene_expansion_12_quality"),
            (transfer_path, "denoising_scene_expansion_12_transfer_original_six"),
            (loso_path, "denoising_scene_expansion_12_loso_twelve")
    ):
        rows = _csv(path)

        if any(row.get("experiment_id") != expected_experiment for row in rows):
            raise ValueError(f"Aggregate mixes experiment identities: {path}")

        source_rows.extend(rows)
    # Keep experiment namespaces in the key. Transfer and LOSO intentionally
    # use the same configuration IDs, but their predictions are different.
    grouped: dict[tuple[str, str, str], list[dict]] = {}

    for row in source_rows:
        grouped.setdefault(
            (str(row["experiment_id"]), str(row["trajectory_id"]), str(row["configuration_id"])),
            [],
        ).append(
            row,
        )

    return grouped, [
        {
            "path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "row_count": len(_csv(path)),
            "status": "COMPLETE_HASH_VALIDATED"
        }
        for path in (base_path, transfer_path, loso_path)]


def _quality_comparisons(old: dict, new: dict, metric: str) -> list[dict]:
    if metric not in {"rmse", "hdr_flip_mean"}:
        raise ValueError(f"Unsupported quality metric: {metric}")

    rows = []
    transfer_id = "denoising_scene_expansion_12_transfer_original_six"
    base_id = "denoising_scene_expansion_12_quality"
    loso_id = "denoising_scene_expansion_12_loso_twelve"

    for mode in ("original_six_scene_loso", "transfer", "loso"):
        for halo in HALOS:
            fp_config = f"FeaturePredictor_K4_H{halo}_HIGH"

            if mode == "original_six_scene_loso":
                fp_keys = sorted(key for key in old if key[1] == fp_config)
                selected = [(None, trajectory) for trajectory, _ in fp_keys]
            else:
                fp_experiment = transfer_id if mode == "transfer" else loso_id
                fp_keys = sorted(key for key in new if key[0] == fp_experiment and key[2] == fp_config)
                selected = [(fp_experiment, trajectory) for _, trajectory, _ in fp_keys]

            for fp_experiment, trajectory in selected:
                age_config = f"AgeMotion_K4_H{halo}_HIGH"

                if mode == "original_six_scene_loso":
                    age_rows = old.get((trajectory, age_config))
                    fp_rows = old.get((trajectory, fp_config))
                else:
                    age_rows = (new.get((base_id, trajectory, age_config)) or
                                old.get((trajectory, age_config)))
                    fp_rows = new.get((fp_experiment, trajectory, fp_config))

                age_rows = list(age_rows or [])
                fp_rows = list(fp_rows or [])

                if not age_rows or not fp_rows:
                    continue

                if mode == "transfer" and str(fp_rows[0].get("scene_id", "")) not in NEW_SCENES:
                    continue

                age_frames = {int(row["frame"]) for row in age_rows}
                fp_frames = {int(row["frame"]) for row in fp_rows}

                if age_frames != fp_frames:
                    raise ValueError(f"FeaturePredictor/AgeMotion frame mismatch: {trajectory}/{halo}/{mode}")

                age_value, fp_value = _mean(age_rows, metric), _mean(fp_rows, metric)

                if age_value is None or fp_value is None:
                    continue

                scene = str((fp_rows[0].get("scene_id") or ""))

                if not scene:
                    raise ValueError(f"Missing scene identity for {trajectory}")

                rows.append({
                    "cohort": mode, "scene_id": scene, "trajectory_id": trajectory,
                    "halo": halo, "metric": metric, "age_motion_mean": age_value,
                    "feature_predictor_mean": fp_value, "fp_minus_age_motion": fp_value - age_value,
                    "feature_predictor_lower": fp_value < age_value,
                    "frame_count": len(fp_frames),
                })

    return rows


def _recovery(old: dict, new: dict, mode: str, halo: int) -> list[dict]:
    full_config = "FullRUN_HIGH"
    expected_experiment = ("denoising_scene_expansion_12_transfer_original_six" if mode == "transfer"
                           else "denoising_scene_expansion_12_loso_twelve")
    base_experiment = "denoising_scene_expansion_12_quality"
    output = []

    if mode == "transfer":
        trajectory_ids = sorted({str(trajectory) for experiment, trajectory, configuration in new
                                 if experiment == expected_experiment and
                                 configuration == f"FeaturePredictor_K4_H{halo}_HIGH" and
                                 new[(experiment, trajectory, configuration)] and
                                 new[(experiment, trajectory, configuration)][0].get("sequence_type") == "camera_cut"})
        candidates: list[tuple[str, str, str]] = [
            (base_experiment, trajectory, f"AgeMotion_K{k}_H{halo}_HIGH")
            for trajectory in trajectory_ids
            for k in (1, 4, 8)
        ]
        candidates.extend([
            (expected_experiment, trajectory, f"FeaturePredictor_K4_H{halo}_HIGH")
            for trajectory in trajectory_ids
        ])
    else:
        trajectory_ids = sorted(
            {
                key[1]
                for key in new
                if key[0] == expected_experiment
                   and new[key]
                   and new[key][0].get("sequence_type") == "camera_cut"
            }
        )
        # Age/Motion runs are shared across predictor cohorts; FP runs are
        # selected separately from the 12-scene LOSO namespace.
        candidates = [(
            base_experiment if (
                                   base_experiment, trajectory,
                                   f"AgeMotion_K{k}_H{halo}_HIGH"
                               ) in new else "original_512spp",
            trajectory, f"AgeMotion_K{k}_H{halo}_HIGH"
        )
            for trajectory in trajectory_ids for k in (1, 4, 8)]
        candidates.extend(
            (expected_experiment, trajectory, f"FeaturePredictor_K4_H{halo}_HIGH")
            for trajectory in trajectory_ids
        )

    for candidate_experiment, trajectory, candidate_config in candidates:
        candidate_rows = (new.get((candidate_experiment, trajectory, candidate_config))
                          if candidate_experiment != "original_512spp" else
                          old.get((trajectory, candidate_config), [])) or []

        if not candidate_rows:
            continue

        full_rows = (new.get((base_experiment, trajectory, full_config)) or
                     old.get((trajectory, full_config), []))
        by_frame = {int(row["frame"]): row for row in candidate_rows}
        full_by_frame: dict[int, list[dict]] = {}

        for row in full_rows:
            full_by_frame.setdefault(int(row["frame"]), []).append(row)

        frames = [frame for frame in range(33, 40) if frame in by_frame and frame in full_by_frame]
        complete = frames == list(range(33, 40))

        for metric, column in (("RMSE", "rmse"), ("HDR-FLIP", "hdr_flip_mean")):
            ratios = {}

            for frame in frames:
                num = _mean([by_frame[frame]], column)
                den = _mean(full_by_frame[frame], column)

                if num is not None and den is not None and den > 0:
                    ratios[frame] = num / den

            for threshold in (1.10, 1.25):
                first, second = None, None

                for frame in sorted(ratios):
                    if frame + 1 in ratios and ratios[frame] <= threshold and ratios[frame + 1] <= threshold:
                        first, second = frame, frame + 1
                        break

                status = "RECOVERED_DIAGNOSTIC" if second is not None else (
                    "RIGHT_CENSORED_AT_FRAME_39" if complete and len(ratios) == 7 else "INCOMPLETE_WINDOW")
                output.append({
                    "cohort": mode, "scene_id": candidate_rows[0]["scene_id"],
                    "trajectory_id": trajectory, "configuration_id": candidate_config,
                    "metric": metric, "threshold_ratio": threshold, "frames_in_window": len(ratios),
                    "max_error_ratio": max(ratios.values()) if ratios else None,
                    "first_qualifying_frame": first, "second_confirming_frame": second,
                    "status": status, "diagnostic_only": True,
                    "cumulative_ratio_excess": sum(max(0.0, value - 1.0) for value in ratios.values())
                })

    return output


def analyze() -> dict:
    old, old_source = _load_old_quality()
    new, new_sources = _load_new_quality()
    out_root = ROOT / "runs/benchmark/derived/quality_v6"
    comparison_rows = []

    for metric in ("rmse", "hdr_flip_mean"):
        comparison_rows.extend(_quality_comparisons(old, new, metric))

    recovery_rows = []

    for mode in ("transfer", "loso"):
        for halo in HALOS:
            recovery_rows.extend(_recovery(old, new, mode, halo))

    scene_summary = []
    by_scene_metric: dict[tuple[str, str, int, str], list[dict]] = {}

    for row in comparison_rows:
        by_scene_metric.setdefault((row["cohort"], row["scene_id"], row["halo"], row["metric"]), []).append(
            row,
        )

    for (cohort, scene, halo, metric), rows in sorted(by_scene_metric.items()):
        scene_summary.append({
            "cohort": cohort, "scene_id": scene, "halo": halo, "metric": metric,
            "trajectory_count": len(rows), "fp_lower_count": sum(bool(row["feature_predictor_lower"]) for row in rows),
            "mean_trajectory_delta_fp_minus_am": statistics.fmean(row["fp_minus_age_motion"] for row in rows),
        })

    paths = {
        "predictor_vs_age_motion_by_trajectory.csv": comparison_rows,
        "predictor_vs_age_motion_by_scene.csv": scene_summary,
        "post_cut_recovery.csv": recovery_rows
    }
    outputs = []

    for filename, rows in paths.items():
        path = out_root / filename
        _write_csv(path, rows)
        outputs.append({"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path), "row_count": len(rows)})

    manifest = {
        "schema": "scene_expansion_12_quality_analysis_v6", "status": "COMPLETE_VALIDATED_SOURCES",
        "old_quality_source": old_source, "new_quality_sources": new_sources,
        "source_experiment_counts": {"transfer_quality_units": 24, "base_quality_units": 84, "twelve_scene_loso_quality_units": 46},
        "trajectory_level_comparison_rows": len(comparison_rows),
        "scene_level_comparison_rows": len(scene_summary), "recovery_rows": len(recovery_rows),
        "definitions": {
            "trajectory_quality": "Arithmetic mean over the same 16 frames for each configuration within one trajectory.",
            "scene_summary": "Equal-weighted mean of trajectory means within a scene; no absolute HDR RMSE pooling across scenes.",
            'recovery': (
                'Frames 33..39; two consecutive frames with candidate metric <= threshold times matched '
                'FullRUN; includes Age/Motion K=1/4/8 and FeaturePredictor K=4 where the source cohort '
                'provides the method; thresholds 1.10 and 1.25 are diagnostic only.'
            ),
            'cohort_keys': (
                'Original six-scene LOSO, six-to-six transfer, and 12-scene LOSO comparisons are distinct; '
                'transfer and 12-scene LOSO rows are keyed by experiment_id, and identical configuration '
                'IDs are never merged.'
            ),
            "missing_dynamic_occlusion_lateral_pan": "Remains excluded; no replacement value was generated."
        },
        "outputs": outputs
    }
    manifest_path = out_root / "quality_analysis_manifest.json"
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    if manifest_path.exists() and manifest_path.read_bytes() != encoded:
        raise FileExistsError(f"Quality analysis manifest differs and is immutable: {manifest_path}")

    if not manifest_path.exists():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        manifest_path.write_bytes(encoded)

    return {
        "status": manifest["status"], "manifest": str(manifest_path.resolve()),
        "comparison_rows": len(comparison_rows), "scene_rows": len(scene_summary),
        "recovery_rows": len(recovery_rows)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    print(json.dumps(analyze(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
