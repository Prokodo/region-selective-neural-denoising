import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
from .paths import resolve_packet_path
from ..core.io import sha256_file as _hash_file


NEW_SCENES = {
    "IrregularAtrium", "ReflectiveTransitHall", "FiligreeWorkshop",
    "LayeredMesaVista", "ChiaroscuroStudio", "MovingOcclusionGallery",
}
ORIGINAL_SCENES = {
    "Arcade", "Bunny", "CornellBox", "DynamicOcclusion",
    "GlossyMaterials", "HFGeometry",
}


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def rel(path: Path) -> str:
    resolved = path.expanduser().resolve()

    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_input_path(raw: str) -> Path:
    """Resolve an extant repository path or one canonical packet-relative path."""
    candidate = Path(raw).expanduser()

    if str(raw).startswith("@"):
        raise ValueError("Historical path tokens are provenance only; pass an explicit input path")

    if candidate.is_absolute():
        return candidate.resolve()

    rooted = (ROOT / candidate).resolve()

    if rooted.is_relative_to(ROOT.resolve()) and rooted.is_file():
        return rooted

    return resolve_packet_path(str(raw).replace("\\", "/"))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def num(row: dict[str, str], key: str) -> float:
    value = row.get(key)

    if value is None:
        raise ValueError(f"Missing numeric field {key}: {row}")

    if value in ("", "NA", "nan"):
        raise ValueError(f"Missing numeric field {key}: {row}")

    return float(value)


def nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot take a quantile of no values")

    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def source_records(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    aggregate_records: list[dict[str, Any]] = []

    for item in manifest["source_aggregates"]:
        rec = dict(item)

        for path_key, hash_key in (("csv", "csv_sha256"), ("manifest", "manifest_sha256"), ("path", "sha256")):
            raw = rec.get(path_key)
            expected = rec.get(hash_key)

            if raw and expected:
                if not isinstance(raw, str) or not isinstance(expected, str):
                    raise ValueError(f"Source aggregate path and hash must be strings: {rec}")

                path = resolve_input_path(raw)

                if not path.is_file() or sha256(path) != expected:
                    raise ValueError(f"Source aggregate hash mismatch: {raw}")

                rec[path_key] = rel(path)

        aggregate_records.append(rec)

    output_records: list[dict[str, Any]] = []

    for raw, expected in manifest["outputs_sha256"].items():
        path = resolve_input_path(raw)

        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Analysis output hash mismatch: {raw}")

        output_records.append({"path": rel(path), "sha256": expected})

    return aggregate_records, output_records


def timing_process_summary(
    aggregates: list[dict[str, Any]],
    out_csv: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    timing_sources = [x for x in aggregates if x.get("kind") == "timing" and x.get("csv")]
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    raw_counts: dict[str, int] = {}

    for source in timing_sources:
        p = resolve_input_path(source["csv"])
        rows = read_csv(p)
        raw_counts[source["experiment_id"]] = len(rows)

        for row in rows:
            key = (row["experiment_id"], row["scene_id"], row["trajectory_id"], row["configuration_id"])
            grouped[key].append(row)

    records: list[dict[str, Any]] = []
    expected_frames = {"33", "34", "37", "39"}

    for key, rows in sorted(grouped.items()):
        by_rep: dict[str, list[dict[str, str]]] = defaultdict(list)

        for row in rows:
            by_rep[row["process_repetition"]].append(row)

        process_medians = []
        observed_frames: set[str] | None = None
        for repetition, frame_rows in sorted(by_rep.items(), key=lambda x: int(x[0])):
            frames = {row["frame"] for row in frame_rows}
            if frames != expected_frames or len(frame_rows) != 4:
                raise ValueError(f"Invalid process frame set for {key}, rep {repetition}: {frames}")

            if observed_frames is None:
                observed_frames = frames
            elif frames != observed_frames:
                raise ValueError(f"Process frame sets differ for {key}")

            process_medians.append(statistics.median(num(row, "pipeline_latency_ms") for row in frame_rows))

        if len(process_medians) != 10:
            raise ValueError(f"Expected 10 process repetitions for {key}; got {len(process_medians)}")

        eid, scene, trajectory, configuration = key
        frame = by_rep[next(iter(by_rep))][0]
        records.append({
            "experiment_id": eid,
            "scene_id": scene,
            "trajectory_id": trajectory,
            "configuration_id": configuration,
            "model_mode": ("transfer" if "transfer_original_six" in eid else
                           "loso" if "loso_twelve" in eid else "shared"),
            "halo": frame["halo_each_side_pixels"],
            "process_count": len(process_medians),
            "frame_count_per_process": 4,
            "frames": "33;34;37;39",
            "median_process_frame_median_ms": statistics.median(process_medians),
            "p10_process_frame_median_ms_nearest_rank": nearest_rank(process_medians, 0.10),
            "p90_process_frame_median_ms_nearest_rank": nearest_rank(process_medians, 0.90),
            "min_process_frame_median_ms": min(process_medians),
            "max_process_frame_median_ms": max(process_medians),
        })

    expected_records = sum(
        len({(row['experiment_id'], row['scene_id'], row['trajectory_id'], row['configuration_id']) for row in read_csv(ROOT / source['csv'])},)
        for source in timing_sources
    )

    if len(records) != expected_records:
        raise ValueError(f"Timing process summaries incomplete: {len(records)}/{expected_records}")

    fields = list(records[0])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    return records, raw_counts


def paired_summary(
    rows: list[dict[str, str]],
    scene_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    output = []

    for mode in ("transfer", "loso"):
        for halo in ("48", "96"):
            for quality_mode in ("HIGH", "BALANCED"):
                cohort = [r for r in rows if r["model_mode"] == mode and r["halo"] == halo and r["quality_mode"] == quality_mode]
                scene_cohort = [r for r in scene_rows if r["model_mode"] == mode and r["halo"] == halo and r["quality_mode"] == quality_mode]
                if not cohort:
                    continue

                output.append({
                    "model_mode": mode,
                    "halo_px_each_side": int(halo),
                    "quality_mode": quality_mode,
                    "trajectory_pairs": len(cohort),
                    "scene_count": len({r["scene_id"] for r in cohort}),
                    "fp_lower_rmse_trajectories": sum(r["fp_lower_rmse"] == "True" for r in cohort),
                    "fp_lower_hdr_flip_trajectories": sum(r["fp_lower_hdr_flip"] == "True" for r in cohort),
                    "fp_lower_latency_trajectories": sum(r["fp_lower_latency"] == "True" for r in cohort),
                    "fp_rmse_latency_pareto_dominates_am": sum(r["fp_pareto_dominates_am_rmse_latency"] == "True" for r in cohort),
                    "fp_hdr_flip_latency_pareto_dominates_am": sum(r["fp_pareto_dominates_am_flip_latency"] == "True" for r in cohort),
                    "scene_mean_rmse_improved": sum(num(r, "mean_trajectory_rmse_delta_fp_minus_am") < 0 for r in scene_cohort),
                    "scene_mean_hdr_flip_improved": sum(num(r, "mean_trajectory_hdr_flip_delta_fp_minus_am") < 0 for r in scene_cohort),
                    "mean_trajectory_latency_delta_fp_minus_am_ms": statistics.mean(num(r, "latency_delta_fp_minus_am_ms") for r in cohort),
                    "median_trajectory_latency_delta_fp_minus_am_ms": statistics.median(num(r, "latency_delta_fp_minus_am_ms") for r in cohort),
                })

    return output


def scene_rows_for_new_scenes(
    pairs: list[dict[str, str]],
    scenes: list[dict[str, str]],
) -> list[dict[str, Any]]:
    paired_scene = {(r["model_mode"], r["halo"], r["quality_mode"], r["scene_id"]): r for r in scenes}
    output = []

    for mode in ("transfer", "loso"):
        for halo in ("48", "96"):
            for quality_mode in ("HIGH", "BALANCED"):
                for scene in sorted(NEW_SCENES):
                    traj = [r for r in pairs if r["model_mode"] == mode and r["halo"] == halo
                            and r["quality_mode"] == quality_mode and r["scene_id"] == scene]

                    if not traj:
                        continue

                    sr = paired_scene[(mode, halo, quality_mode, scene)]
                    output.append({
                        "scene_id": scene,
                        "model_mode": mode,
                        "halo_px_each_side": int(halo),
                        "quality_mode": quality_mode,
                        "trajectory_count": len(traj),
                        "fp_lower_rmse_trajectory_count": sum(r["fp_lower_rmse"] == "True" for r in traj),
                        "fp_lower_hdr_flip_trajectory_count": sum(r["fp_lower_hdr_flip"] == "True" for r in traj),
                        "fp_lower_latency_trajectory_count": sum(r["fp_lower_latency"] == "True" for r in traj),
                        "mean_trajectory_rmse_delta_fp_minus_am": num(sr, "mean_trajectory_rmse_delta_fp_minus_am"),
                        "mean_trajectory_hdr_flip_delta_fp_minus_am": num(sr, "mean_trajectory_hdr_flip_delta_fp_minus_am"),
                        "mean_trajectory_latency_delta_fp_minus_am_ms": num(sr, "mean_trajectory_latency_delta_fp_minus_am_ms"),
                    })

    return output


def recovery_summaries(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        groups[(row["source_mode"], row["configuration_id"], row["metric"], row["threshold_ratio"])].append(
            row,
        )

    out = []

    for key, group in sorted(groups.items()):
        recovered = sum(r["status"] == "RECOVERED_DIAGNOSTIC" for r in group)
        censored = sum(r["status"] == "RIGHT_CENSORED_AT_FRAME_39" for r in group)
        incomplete = len(group) - recovered - censored
        out.append({
            "source_mode": key[0], "configuration_id": key[1], "metric": key[2],
            "threshold_ratio": float(key[3]), "trajectory_count": len(group),
            "recovered": recovered, "right_censored": censored, "incomplete_or_other": incomplete,
            "window": "frames 33-39; second of two consecutive qualifying frames; diagnostic only",
        })

    return out


def direction_and_crossover(quality_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    shared = [r for r in quality_rows if r["model_mode"] == "shared"]
    out = []

    for halo in ("48", "96"):
        for k in (1, 4, 8):
            cfg = f"AgeMotion_K{k}_H{halo}_HIGH"
            points = [r for r in shared if r["halo"] == halo and r["configuration_id"] == cfg]
            if not points:
                continue

            ratios = [num(r, "speedup_fullrun_over_regional") for r in points]
            out.append({
                "halo_px_each_side": int(halo), "K": k,
                "trajectory_count": len(points),
                "regional_faster_than_fullrun_trajectories": sum(x > 1 for x in ratios),
                "median_speedup_fullrun_over_regional": statistics.median(ratios),
                "median_regional_pipeline_latency_ms": statistics.median(num(r, "median_pipeline_latency_ms") for r in points),
            })

    return out


def build(out_dir: Path, analysis_dir: Path) -> tuple[dict[str, Any], str]:
    analysis_dir = analysis_dir.resolve()
    manifest_path = analysis_dir / "analysis_manifest.json"
    manifest = read_json(manifest_path)

    if manifest.get("status") != "ANALYZED_FULL_COHORT_VALIDATED_INPUTS":
        raise ValueError(f"Unexpected full analysis status: {manifest.get('status')}")

    audit = manifest["coverage_audit"]

    if (audit["quality"]["expected_unit_count"] != 358
        or audit["quality"]["matched_expected_unit_count"] != 358
        or audit["quality"]["missing_unit_count"]
        or audit["quality"]["incomplete_frame_unit_count"]
        or audit["quality"]["unexpected_unit_count"]):
        raise ValueError("Quality coverage audit is incomplete or has unexpected units")

    if (audit["timing"]["expected_unit_count"] != 3580
        or audit["timing"]["matched_expected_unit_count"] != 3580
        or audit["timing"]["missing_unit_count"]
        or audit["timing"]["incomplete_frame_unit_count"]
        or audit["timing"]["unexpected_unit_count"]):
        raise ValueError("Timing coverage audit is incomplete or has unexpected units")

    if audit["expected_trajectory_count"] != 23 or audit["unmatched_quality_timing_points"]:
        raise ValueError("Trajectory or quality/timing matching audit failed")

    aggregates, analysis_exports = source_records(manifest)
    quality_rows = read_csv(analysis_dir / "quality_latency_by_trajectory.csv")
    pair_rows = read_csv(analysis_dir / "feature_predictor_vs_age_motion_by_trajectory.csv")
    scene_rows = read_csv(analysis_dir / "feature_predictor_vs_age_motion_by_scene.csv")
    pareto_rows = read_csv(analysis_dir / "discrete_pareto_by_trajectory.csv")
    recovery_rows = read_csv(analysis_dir / "post_cut_diagnostic_recovery.csv")

    if len(quality_rows) != 864 or len(pair_rows) != 105 or len(scene_rows) != 54 or len(recovery_rows) != 648:
        raise ValueError("Derived analysis row counts differ from validated manifest summary")

    process_rows, raw_timing_row_counts = timing_process_summary(aggregates, out_dir / "process_level_timing_summary.csv")

    if len(process_rows) != 358 or sum(raw_timing_row_counts.values()) != 14320:
        raise ValueError("Process-level timing source coverage is not complete")

    process_csv = out_dir / "process_level_timing_summary.csv"

    # Every published measure remains tied to a named cohort. The original static control,
    # oracle rows, frames, and trajectories are deliberately not treated as exchangeable.
    cohort_summary = paired_summary(pair_rows, scene_rows)
    new_scene_detail = scene_rows_for_new_scenes(pair_rows, scene_rows)
    recovery = recovery_summaries(recovery_rows)
    crossover = direction_and_crossover(quality_rows)

    expected_pairs = {
        ("transfer", 48, "HIGH"): 12, ("transfer", 96, "HIGH"): 12,
        ("transfer", 48, "BALANCED"): 12,
        ("loso", 48, "HIGH"): 23, ("loso", 96, "HIGH"): 23,
        ("loso", 48, "BALANCED"): 23,
    }

    for row in cohort_summary:
        if row["trajectory_pairs"] != expected_pairs[(row["model_mode"], row["halo_px_each_side"], row["quality_mode"])]:
            raise ValueError(f"Unexpected pair count: {row}")

        if not (0 <= row["fp_lower_rmse_trajectories"] <= row["trajectory_pairs"]
                and 0 <= row["fp_lower_hdr_flip_trajectories"] <= row["trajectory_pairs"]
                and 0 <= row["fp_lower_latency_trajectories"] <= row["trajectory_pairs"]):
            raise ValueError(f"Comparison counts outside the validated cohort: {row}")

    source_input_hash = {
        "analysis_manifest": {"path": rel(manifest_path), "sha256": sha256(manifest_path)},
        "analysis_exports": analysis_exports,
        "aggregate_sources": aggregates,
        "process_level_timing_summary": {"path": rel(process_csv), "sha256": sha256(process_csv), "row_count": len(process_rows)},
        "generator": {"path": rel(Path(__file__)), "sha256": sha256(Path(__file__))},
    }
    data: dict[str, Any] = {
        "schema": "region_selective_denoising_12scene_publication_numbers_v1",
        "status": "FROZEN_FOR_MANUSCRIPT",
        "study_title": "Quantifying the Limits of Region-Selective Neural Denoising: Information, Scheduling, and GPU Execution Costs",
        "cohorts": {
            'original_three_scene_oracle': {
                'scenes': sorted({'Arcade', 'Bunny', 'CornellBox'}),
                'cache_states': 270,
                'matched_action_rows': 58320,
                'status': 'separate_original_one_step_oracle; not expanded to new scenes',
            },
            'original_six_scene_streaming': {
                'scene_count': 6,
                'valid_trajectory_count': 11,
                'frame_count': 176,
                'missing': ['DynamicOcclusion lateral-pan'],
                'role': 'original streaming cohort; prior OIDN timing records retained separately',
            },
            'six_to_six_transfer': {
                'scene_count': 6,
                'trajectory_count': 12,
                'frame_count': 192,
                'test_scenes': sorted(NEW_SCENES),
                'model_training_scenes': sorted(ORIGINAL_SCENES),
                'role': 'held-out-scene test of the original-six-trained predictor',
            },
            'twelve_scene_loso': {
                'scene_count': 12,
                'valid_trajectory_count': 23,
                'frame_count': 368,
                'missing': ['DynamicOcclusion lateral-pan'],
                'role': 'twelve-scene LOSO predictors; the missing trajectory is not imputed',
            },
            "static_control": {"frame_count": 64, "role": "separate original static control; excluded from streaming comparisons"},
        },
        "design_constants": {
            "input_spp": 1, "reference_spp_nominal_combined": 512,
            "reference_batches_spp": [256, 256], "passes_per_batch": 16,
            "spp_per_pass": 16, "sequence_frame_ids": list(range(24, 40)),
            "camera_cut_frame_id": 33, "output_core_px": [160, 160],
            "K_values": [1, 4, 8], "OIDN_halos_px_each_side": [48, 96],
            "quality_mode": "OIDN HIGH", "timing_repetition_target": 10,
            "timing_frames": [33, 34, 37, 39],
        },
        "coverage": {
            "quality_units_expected_and_matched": audit["quality"]["expected_unit_count"],
            "timing_units_expected_and_matched": audit["timing"]["expected_unit_count"],
            "quality_timing_points_unmatched": audit["unmatched_quality_timing_points"],
            "valid_trajectory_count": audit["expected_trajectory_count"],
            "quality_units_by_source": {x["experiment_id"]: x.get("validated_unit_count", x.get("imported_unit_count")) for x in aggregates if x["kind"] == "quality"},
            "timing_units_by_source": {x["experiment_id"]: x.get("validated_unit_count") for x in aggregates if x["kind"] == "timing"},
            "raw_timing_rows_by_experiment": raw_timing_row_counts,
            "process_configuration_summaries": len(process_rows),
            "process_configuration_repetitions": 3580,
            "frames_per_process": 4,
            "timing_process_count_per_configuration": 10,
        },
        "feature_predictor_vs_age_motion": cohort_summary,
        "new_scene_detail": new_scene_detail,
        "oidn_latency_crossover": crossover,
        "post_cut_recovery": recovery,
        "quality_latency_points": quality_rows,
        "paired_trajectory_comparisons": pair_rows,
        "paired_scene_comparisons": scene_rows,
        "finite_pareto_points": pareto_rows,
        "recovery_rows": recovery_rows,
        "timing_process_summary": process_rows,
        "provenance": source_input_hash,
        "timing_classification": "EXPLORATORY_WDDM",
    }
    md = render_markdown(data)
    return data, md


def render_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# Publication numbers for the 12-scene extension",
        "",
        "## Cohort-level FeaturePredictor comparisons",
        "",
        (
            '| Evaluation | Quality | Halo | Trajectory pairs | Lower RMSE | Lower HDR-FLIP | Faster | '
            'Scenes with lower mean RMSE | Scenes with lower mean HDR-FLIP | Median latency delta (ms) '
            '|'
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in data["feature_predictor_vs_age_motion"]:
        lines.append((
            '| '
            f"{r['model_mode']}"
            ' | '
            f"{r['quality_mode']}"
            ' | '
            f"{r['halo_px_each_side']}"
            ' | '
            f"{r['trajectory_pairs']}"
            ' | '
            f"{r['fp_lower_rmse_trajectories']}"
            '/'
            f"{r['trajectory_pairs']}"
            ' | '
            f"{r['fp_lower_hdr_flip_trajectories']}"
            '/'
            f"{r['trajectory_pairs']}"
            ' | '
            f"{r['fp_lower_latency_trajectories']}"
            '/'
            f"{r['trajectory_pairs']}"
            ' | '
            f"{r['scene_mean_rmse_improved']}"
            '/'
            f"{r['scene_count']}"
            ' | '
            f"{r['scene_mean_hdr_flip_improved']}"
            '/'
            f"{r['scene_count']}"
            ' | '
            f"{r['median_trajectory_latency_delta_fp_minus_am_ms']:.3f}"
            ' |'
        ))

    lines += [
        "",
        "## Six new scenes, per-scene outcomes at halo 48",
        "",
        "| Scene | Evaluation | Quality | Trajectories | FP lower RMSE | FP lower HDR-FLIP | FP faster | Mean latency delta (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for r in data["new_scene_detail"]:
        if r["halo_px_each_side"] == 48:
            lines.append((
                '| '
                f"{r['scene_id']}"
                ' | '
                f"{r['model_mode']}"
                ' | '
                f"{r['quality_mode']}"
                ' | '
                f"{r['trajectory_count']}"
                ' | '
                f"{r['fp_lower_rmse_trajectory_count']}"
                '/'
                f"{r['trajectory_count']}"
                ' | '
                f"{r['fp_lower_hdr_flip_trajectory_count']}"
                '/'
                f"{r['trajectory_count']}"
                ' | '
                f"{r['fp_lower_latency_trajectory_count']}"
                '/'
                f"{r['trajectory_count']}"
                ' | '
                f"{r['mean_trajectory_latency_delta_fp_minus_am_ms']:+.3f}"
                ' |'
            ))

    lines += [
        "",
        "## Age/Motion regional latency relative to FullRUN",
        "",
        "| Halo | K | Faster regional points | Median speedup | Median regional latency (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]

    for r in data["oidn_latency_crossover"]:
        lines.append((
            '| '
            f"{r['halo_px_each_side']}"
            ' | '
            f"{r['K']}"
            ' | '
            f"{r['regional_faster_than_fullrun_trajectories']}"
            '/'
            f"{r['trajectory_count']}"
            ' | '
            f"{r['median_speedup_fullrun_over_regional']:.3f}"
            'x | '
            f"{r['median_regional_pipeline_latency_ms']:.3f}"
            ' |'
        ))

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analysis-dir", type=Path, required=True,
        help="Path to the complete validated cohort analysis directory; the compact release packet does not include that full analysis bundle.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs/benchmark/derived/publication_numbers",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=ROOT / "runs/benchmark/reports/publication_numbers.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=ROOT / "runs/benchmark/reports/publication_numbers.md",
    )
    args = parser.parse_args()
    data, markdown = build(args.out_dir, args.analysis_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)

    args.json.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    args.markdown.write_text(markdown, encoding="utf-8")

    args.json.with_suffix(args.json.suffix + ".sha256").write_text(
        f"{sha256(args.json)}  {args.json.name}\n",
        encoding="ascii",
    )

    print(json.dumps({
        "status": data["status"], "quality_units": data["coverage"]["quality_units_expected_and_matched"],
        "timing_units": data["coverage"]["timing_units_expected_and_matched"],
        "process_rows": len(data["timing_process_summary"]),
        "json": str(args.json), "markdown": str(args.markdown)
    }, indent=2))


if __name__ == "__main__":
    main()
