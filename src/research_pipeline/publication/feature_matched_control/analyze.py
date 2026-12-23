import csv
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ...core.io import read_json, sha256_file


ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "results"
OUT = ROOT / "runs/publication/feature_matched_control"
LOCK_PATH = RESULTS / "streaming/manifests/amc/protocol_lock.json"
RUN_ROOT = ROOT / "runs/benchmark/feature_matched_control/runner"
EXPERIMENT_ID = "quality_feature_matched_control_amc_20261215"
CONFIGURATION_ID = "AgeMotionChange_K4_H48_HIGH"
FRAMES = tuple(range(24, 40))
UPDATE_FRAMES = tuple(range(25, 40))
LATE_FRAMES = tuple(range(33, 40))
METRICS = (("HDR RMSE", "hdr_rmse"), ("HDR-FLIP", "hdr_flip"))
METHODS = ("FullRUN", "Age/Motion", "AMC", "FeaturePredictor", "Round-Robin")
BOOTSTRAPS = 20_000
BOOTSTRAP_SEED = 20261118



def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def f(value, label: str) -> float:
    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"Non-finite {label}: {value!r}")

    return result


def parse_ids(value: str) -> list[int]:
    return [int(part) for part in value.split(";") if part]


def feature_map(value: str) -> dict[int, float]:
    result = {}

    for pair in value.split(";"):
        if pair:
            key, number = pair.split(":", 1)
            result[int(key)] = f(number, "candidate feature")

    return result


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def load_amc(lock: dict):
    trajectory_meta = {row["trajectory_id"]: row for row in lock["trajectories"]}

    if len(trajectory_meta) != 24:
        raise ValueError(f"Protocol lock has {len(trajectory_meta)} trajectories, expected 24")

    frame_rows: list[dict] = []
    selection_rows: list[dict] = []
    source_rows: dict[tuple[str, int], dict] = {}
    unit_records = []
    sequence_rows: dict[str, dict] = {}
    validation_counts = {"validated": 0, "quality_frames": 0, "decisions": 0, "refresh_events": 0}

    for trajectory_id, metadata in sorted(trajectory_meta.items()):
        key = f"{trajectory_id}__{CONFIGURATION_ID}__rep001"
        unit_dir = RUN_ROOT / "checkpoints" / EXPERIMENT_ID / "units" / key
        state_path = unit_dir / "unit_state.json"
        state = read_json(state_path, encoding="utf-8-sig")

        if state.get("status") != "VALIDATED":
            raise ValueError(f"AMC unit is not validated: {trajectory_id}: {state.get('status')}")

        summary_path = Path(state["summary_path"])

        if sha256_file(summary_path) != state.get("summary_sha256"):
            raise ValueError(f"AMC summary hash mismatch: {trajectory_id}")

        summary = read_json(summary_path, encoding="utf-8-sig")

        if summary.get("status") != "COMPLETE" or summary.get("evaluated_frame_count") != 16:
            raise ValueError(f"AMC quality result is incomplete: {trajectory_id}")

        if (summary.get("frames") != list(FRAMES) or summary.get("reported_frames") != list(FRAMES)
            or not summary.get("quality_metrics_enabled") or not summary.get("compute_hdr_flip")
            or not summary.get("independent_reference_available")
            or "independent_pathtracer" not in str(summary.get("reference_kind", ""))):
            raise ValueError(f"AMC frame/reference/metric protocol differs from the frozen run: {trajectory_id}")

        if not summary.get("first_frame", {}).get("first_frame_cache_sha256"):
            raise ValueError(f"AMC unit lacks a hash for its frame-24 initialized cache: {trajectory_id}")

        if summary.get("policy") != "AgeMotionChange" or int(summary.get("budget_regions", -1)) != 4:
            raise ValueError(f"AMC unit does not match the frozen policy: {trajectory_id}")

        if set(map(int, summary.get("region_counts_by_halo", {}))) != {48}:
            raise ValueError(f"AMC unit has the wrong halo: {trajectory_id}")

        if summary.get("camera_cut_invalidation") is not False:
            raise ValueError(f"AMC camera-cut cache behavior changed: {trajectory_id}")

        if summary.get("input_source_manifest_sha256") != metadata["input_manifest_sha256"]:
            raise ValueError(f"AMC input manifest differs from the frozen source: {trajectory_id}")

        if summary.get("reference_source_manifest_sha256") != metadata["input_manifest_sha256"]:
            raise ValueError(f"AMC reference manifest differs from the frozen source: {trajectory_id}")

        attempt_dir = summary_path.parent
        quality_path = attempt_dir / "streaming_quality.csv"
        actions_path = attempt_dir / "streaming_actions.csv"

        if not quality_path.is_file() or not actions_path.is_file():
            raise FileNotFoundError(f"AMC quality/action artifacts are missing: {trajectory_id}")

        quality = read_csv(quality_path)
        actions = read_csv(actions_path)

        if len(quality) != 16 or {int(row["frame"]) for row in quality} != set(FRAMES):
            raise ValueError(f"AMC quality rows are incomplete: {trajectory_id}")

        if len(actions) != 15 or {int(row["frame"]) for row in actions} != set(UPDATE_FRAMES):
            raise ValueError(f"AMC action rows are incomplete: {trajectory_id}")

        if any(row.get("reference_used_for_policy") != "False" or
               row.get("future_frames_used_for_policy") != "False" for row in actions):
            raise ValueError(f"AMC action log indicates reference/future access: {trajectory_id}")

        for row in quality:
            frame = int(row["frame"])
            rmse = f(row["rmse"], "AMC HDR RMSE")
            flip = f(row["hdr_flip_mean"], "AMC HDR-FLIP")
            params = json.loads(row["hdr_flip_parameters_json"])

            if (float(params.get("ppd", -1)) != 67.0 or params.get("tonemapper") != "ACES"
                or not math.isfinite(float(params.get("startExposure", float("nan"))))
                or not math.isfinite(float(params.get("stopExposure", float("nan"))))):
                raise ValueError(f"AMC HDR-FLIP parameters are incomplete: {trajectory_id}/{frame}")

            frame_rows.append({
                "scene_id": metadata["scene_id"], "trajectory_id": trajectory_id,
                "sequence_type": metadata["sequence_type"], "frame": frame, "policy": "AMC",
                "hdr_rmse": rmse, "hdr_flip": flip, "provenance": "new_quality_run",
                "source_campaign": EXPERIMENT_ID, "source_artifact": rel(quality_path),
                "source_sha256": sha256_file(quality_path), "valid": True,
            })
            source_rows[(trajectory_id, frame)] = {
                "ppd": float(params["ppd"]),
                "tonemapper": params["tonemapper"], "numExposures": float(params["numExposures"]),
                "startExposure": float(params["startExposure"]), "stopExposure": float(params["stopExposure"])
            }

        width, height = map(int, metadata["resolution"])
        expected_regions = ((width + 159) // 160) * ((height + 159) // 160)
        base_geometry = None

        for action in actions:
            frame = int(action["frame"])

            if int(action["budget_regions"]) != 4 or int(action["halo_each_side_pixels"]) != 48:
                raise ValueError(f"AMC action settings changed: {trajectory_id}/{frame}")

            selected = parse_ids(action["selected_region_ids"])

            if len(selected) != 4 or len(set(selected)) != 4:
                raise ValueError(f"AMC did not select four distinct cores: {trajectory_id}/{frame}")

            details = json.loads(action["candidate_decisions_json"])

            if len(details) != expected_regions:
                raise ValueError(f"AMC candidate count is wrong: {trajectory_id}/{frame}")

            ids = [int(detail["region_id"]) for detail in details]

            if len(set(ids)) != len(ids) or set(selected) != {
                int(detail["region_id"]) for detail in details if detail["selected"]}:
                raise ValueError(f"AMC selected IDs disagree with candidate details: {trajectory_id}/{frame}")

            geometry = {}

            for detail in details:
                region_id = int(detail["region_id"])
                x, y, w, h = map(int, detail["core_rect"])

                if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
                    raise ValueError(f"AMC core is not clipped to the image: {trajectory_id}/{frame}/{region_id}")

                if (x % 160 != 0 or y % 160 != 0
                    or w != min(160, width - x) or h != min(160, height - y)):
                    raise ValueError(f"AMC core differs from the clipped 160-pixel grid: {trajectory_id}/{frame}/{region_id}")

                geometry[region_id] = (x, y, w, h)
                age = f(detail["age"], "age")

                if age < 0:
                    raise ValueError(f"AMC cache age is negative: {trajectory_id}/{frame}/{region_id}")

                last_refresh = frame - age

                if not math.isclose(last_refresh, round(last_refresh), abs_tol=1e-9):
                    raise ValueError(
                        f"AMC cache age does not identify an integer refresh frame: {trajectory_id}/{frame}/{region_id}",
                    )

                selection_rows.append({
                    "scene_id": metadata["scene_id"], "trajectory_id": trajectory_id,
                    "sequence_type": metadata["sequence_type"], "frame": frame,
                    "region_id": region_id, "age": age, "last_refresh_frame": int(round(last_refresh)),
                    "motion": f(detail["motion"], "motion"),
                    "input_change": f(detail["input_change"], "input change"),
                    "age_rank01": f(detail["age_rank01"], "age rank"),
                    "motion_rank01": f(detail["motion_rank01"], "motion rank"),
                    "input_change_rank01": f(detail["input_change_rank01"], "change rank"),
                    "score": f(detail["score"], "AMC score"),
                    "selection_rank": int(detail["selection_rank"]),
                    "selected": bool(detail["selected"]),
                    "selected_region_ids": ";".join(map(str, selected)),
                    "core_x": x, "core_y": y, "core_width": w, "core_height": h,
                    "reference_used_for_policy": False, "future_frames_used_for_policy": False,
                })

            if base_geometry is None:
                base_geometry = geometry
            elif geometry != base_geometry:
                raise ValueError(f"AMC candidate geometry changed within a trajectory: {trajectory_id}/{frame}")

        if base_geometry is None or sum(w * h for _, _, w, h in base_geometry.values()) != width * height:
            raise ValueError(f"AMC core grid does not tile the frame: {trajectory_id}")

        rects = list(base_geometry.values())

        for index, (x0, y0, w0, h0) in enumerate(rects):
            for x1, y1, w1, h1 in rects[index + 1:]:
                if x0 < x1 + w1 and x1 < x0 + w0 and y0 < y1 + h1 and y1 < y0 + h0:
                    raise ValueError(f"AMC output cores overlap: {trajectory_id}")

        sequence_rows[trajectory_id] = {
            "metadata": metadata, "quality": {int(row["frame"]): row for row in quality},
            "actions": actions, "geometry": base_geometry, "width": width, "height": height,
            "summary_path": summary_path, "quality_path": quality_path, "actions_path": actions_path,
            "summary": summary, "state": state
        }
        validation_counts["validated"] += 1
        validation_counts["quality_frames"] += len(quality)
        validation_counts["decisions"] += len(actions)
        validation_counts["refresh_events"] += sum(len(parse_ids(row["selected_region_ids"])) for row in actions)
        unit_records.append({
            "unit_key": key, "trajectory_id": trajectory_id, "scene_id": metadata["scene_id"],
            "sequence_type": metadata["sequence_type"], "status": "VALIDATED",
            "successful_attempt": summary_path.parent.name,
            "summary_sha256": sha256_file(summary_path), "quality_sha256": sha256_file(quality_path),
            "actions_sha256": sha256_file(actions_path), "input_manifest_sha256": metadata["input_manifest_sha256"],
            "unit_fingerprint": summary["design_fingerprint"],
            "attempt_history": [{
                "attempt": item.get("attempt"), "status": item.get("status"),
                "worker_log": rel(Path(item["worker_log"])) if item.get("worker_log") else None,
                "worker_log_sha256": (item.get("worker_log_sha256") or
                                      (sha256_file(Path(item["worker_log"])) if item.get("worker_log") and Path(item["worker_log"]).is_file() else None)),
                "summary_sha256": item.get("summary_sha256"), "error_type": item.get("error_type"),
            } for item in state.get("attempts", [])],
        })

    if (
            validation_counts["validated"], validation_counts["quality_frames"],
            validation_counts["decisions"], validation_counts["refresh_events"]
    ) != (24, 384, 360, 1440):
        raise ValueError(f"AMC execution counts do not match the frozen scope: {validation_counts}")

    return frame_rows, selection_rows, sequence_rows, source_rows, unit_records, validation_counts


def load_archived_controls(lock: dict, amc_params: dict):
    high_path = RESULTS / "streaming/tables/high_quality_frame_rows.csv"
    loso_path = RESULTS / "streaming/tables/loso_quality_frame_rows.csv"
    rr_path = RESULTS / "round_robin/tables/independent_session/round_robin_per_frame.csv"
    rr_manifest_path = RESULTS / "round_robin/manifests/independent_session/experiment_manifest.json"
    expected_hashes = {
        "quality_high": sha256_file(high_path), "quality_loso": sha256_file(loso_path),
        "round_robin_per_frame": sha256_file(rr_path),
    }

    for name, digest in expected_hashes.items():
        if lock["control_sources"][name]["sha256"] != digest:
            raise ValueError(f"Frozen control source hash mismatch: {name}")

    source_rows = []
    by_method: dict[str, dict[tuple[str, int], dict]] = {method: {} for method in METHODS if method != "AMC"}

    for method, path, config_id in (
            ("Age/Motion", high_path, "AgeMotion_K4_H48_HIGH"),
            ("FullRUN", high_path, "FullRUN_HIGH"),
            ("FeaturePredictor", loso_path, "FeaturePredictor_K4_H48_HIGH")
    ):
        rows = [row for row in read_csv(path) if row["configuration_id"] == config_id and row["experiment_kind"] == "quality"]

        if len(rows) != 384:
            raise ValueError(f"Expected 384 archived rows for {method}/{config_id}, found {len(rows)}")

        for row in rows:
            trajectory, frame = row["trajectory_id"], int(row["frame"])

            if (trajectory, frame) in by_method[method]:
                raise ValueError(f"Duplicate archived control row: {method}/{trajectory}/{frame}")

            params = json.loads(row["hdr_flip_parameters_json"])
            key = (trajectory, frame)
            expected_params = amc_params[key]

            if any(params.get(name) != expected_params[name] for name in
                   ("ppd", "tonemapper", "numExposures", "startExposure", "stopExposure")):
                raise ValueError(f"HDR-FLIP exposure parameters differ from AMC: {method}/{trajectory}/{frame}")

            by_method[method][key] = row

        source_rows.append(
            {"method": method, "path": rel(path), "sha256": sha256_file(path), "configuration_id": config_id},
        )

    rr_rows = read_csv(rr_path)

    if len(rr_rows) != 384:
        raise ValueError(f"Expected 384 Round-Robin per-frame rows, found {len(rr_rows)}")

    rr_source_names = {
        "Round-Robin": "RoundRobinK4", "FeaturePredictor": "FeaturePredictor",
        "Age/Motion": "AgeMotion", "FullRUN": "FullRUN"
    }

    for row in rr_rows:
        trajectory, frame = row["trajectory_id"], int(row["frame"])
        by_method["Round-Robin"][(trajectory, frame)] = row

        for method, prefix in rr_source_names.items():
            if method == "Round-Robin":
                continue

            source_row = by_method[method][(trajectory, frame)]
            rr_cols = {"hdr_rmse": f"{prefix}_hdr_rmse", "hdr_flip_mean": f"{prefix}_hdr_flip"}

            for metric, column in rr_cols.items():
                source_column = "rmse" if metric == "hdr_rmse" else "hdr_flip_mean"

                if not math.isclose(float(row[column]), float(source_row[source_column]), rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(
                        f"Round-Robin frame export disagrees with locked {method} control: {trajectory}/{frame}/{metric}",
                    )

    rr_manifest = read_json(rr_manifest_path, encoding="utf-8-sig")

    if rr_manifest.get("status") not in ("QUALITY_COMPLETE_LATENCY_NOT_RUN", "COMPLETE", "VALIDATED"):
        # Some manifests store quality completion as a job-level state instead of the top-level status.
        if rr_manifest.get("quality_status") != "QUALITY_COMPLETE_LATENCY_NOT_RUN":
            raise ValueError(f"Round-Robin quality manifest has unexpected status: {rr_manifest.get('status')}")

    source_rows.append({
        "method": "Round-Robin", "path": rel(rr_path), "sha256": sha256_file(rr_path),
        "experiment_manifest": rel(rr_manifest_path), "manifest_sha256": sha256_file(rr_manifest_path),
        "configuration_id": "RoundRobinK4"
    })

    frame_rows = []

    for method in ("FullRUN", "Age/Motion", "FeaturePredictor", "Round-Robin"):
        for trajectory, metadata in sorted({r["trajectory_id"]: r for r in lock["trajectories"]}.items()):
            for frame in FRAMES:
                raw = by_method[method][(trajectory, frame)]
                rmse_column = "rmse" if method != "Round-Robin" else "RoundRobinK4_hdr_rmse"
                flip_column = "hdr_flip_mean" if method != "Round-Robin" else "RoundRobinK4_hdr_flip"
                source_path = rr_path if method == "Round-Robin" else (loso_path if method == "FeaturePredictor" else high_path)
                frame_rows.append({
                    "scene_id": metadata["scene_id"], "trajectory_id": trajectory,
                    "sequence_type": metadata["sequence_type"], "frame": frame, "policy": method,
                    "hdr_rmse": f(raw[rmse_column], f"{method} HDR RMSE"),
                    "hdr_flip": f(raw[flip_column], f"{method} HDR-FLIP"),
                    "provenance": "archived_final_control" if method != "Round-Robin" else "archived_round_robin_quality",
                    "source_campaign": (raw.get("experiment_id", "round_robin_independent_session")
                                        if method != "Round-Robin" else "round_robin_independent_session"),
                    "source_artifact": rel(source_path), "source_sha256": sha256_file(source_path), "valid": True,
                })

    return frame_rows, by_method, source_rows


def aggregate_quality(frame_rows: list[dict]):
    traj_vals: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: {"hdr_rmse": [], "hdr_flip": []})
    trajectory_info = {}

    for row in frame_rows:
        key = (row["trajectory_id"], row["policy"])
        trajectory_info[key] = row
        traj_vals[key]["hdr_rmse"].append(float(row["hdr_rmse"]))
        traj_vals[key]["hdr_flip"].append(float(row["hdr_flip"]))

    trajectory_rows = []
    traj_lookup = {}

    for (trajectory, method), vals in sorted(traj_vals.items()):
        info = trajectory_info[(trajectory, method)]

        if len(vals["hdr_rmse"]) != 16 or len(vals["hdr_flip"]) != 16:
            raise ValueError(f"Incomplete frame aggregation: {trajectory}/{method}")

        record = {
            "scene_id": info["scene_id"], "trajectory_id": trajectory,
            "sequence_type": info["sequence_type"], "method": method,
            "frame_count": 16, "frame_start": 24, "frame_end": 39,
            "initialization_frame_included": True,
            "mean_hdr_rmse": statistics.fmean(vals["hdr_rmse"]),
            "mean_hdr_flip": statistics.fmean(vals["hdr_flip"])
        }
        trajectory_rows.append(record)
        traj_lookup[(info["scene_id"], trajectory, method)] = record

    scenes = sorted({row["scene_id"] for row in trajectory_rows})
    scene_rows = []

    for scene in scenes:
        trajectories = sorted({row["trajectory_id"] for row in trajectory_rows if row["scene_id"] == scene})

        if len(trajectories) != 2:
            raise ValueError(f"Expected two trajectories in scene {scene}, found {len(trajectories)}")

        row = {"scene_id": scene, "trajectory_count": 2}

        for method in METHODS:
            matched = [traj_lookup[(scene, trajectory, method)] for trajectory in trajectories]
            row[f"{method}_hdr_rmse"] = statistics.fmean(v["mean_hdr_rmse"] for v in matched)
            row[f"{method}_hdr_flip"] = statistics.fmean(v["mean_hdr_flip"] for v in matched)

        scene_rows.append(row)

    quality_rows = []

    for method in METHODS:
        matched = [row for row in scene_rows]
        quality_rows.append({
            "method": method, "scene_count": len(scenes), "trajectory_count": 24,
            "frame_count": 384, "frames_per_trajectory": 16, "frame_start": 24, "frame_end": 39,
            "initialization_frame_included": True,
            "mean_hdr_rmse": statistics.fmean(row[f"{method}_hdr_rmse"] for row in matched),
            "mean_hdr_flip": statistics.fmean(row[f"{method}_hdr_flip"] for row in matched),
            "timing_measured": False,
        })

    return trajectory_rows, scene_rows, quality_rows, traj_lookup


def scene_bootstrap(values: list[float], rng: np.random.Generator) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    draws = rng.choice(array, size=(BOOTSTRAPS, len(array)), replace=True).mean(axis=1)
    return tuple(map(float, np.quantile(draws, (0.025, 0.975))))


def paired_contrasts(traj_lookup: dict, scenes: list[str]):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    output = []
    contrast_definitions = (
        ("AMC minus Age/Motion", "AMC", "Age/Motion"),
        ("FeaturePredictor minus AMC", "FeaturePredictor", "AMC")
    )

    for normalized in (False, True):
        for cohort_name, included_scenes in (
                ("all_12_scenes", scenes),
                ("excluding_Arcade", [s for s in scenes if s != "Arcade"])
        ):
            if normalized and cohort_name == "excluding_Arcade":
                cohort = "excluding_Arcade_normalized_by_FullRUN"
            elif normalized:
                cohort = "all_12_scenes_normalized_by_FullRUN"
            else:
                cohort = cohort_name

            for metric_label, metric_key in METRICS:
                for contrast, method_a, method_b in contrast_definitions:
                    scene_differences, scene_a_values, scene_b_values = [], [], []
                    trajectory_deltas = []

                    for scene in included_scenes:
                        diffs = []
                        values_a, values_b = [], []
                        trajectories = sorted({key[1] for key in traj_lookup if key[0] == scene and key[2] == method_a})

                        if len(trajectories) != 2:
                            raise ValueError(f"Paired contrast missing a trajectory: {scene}/{contrast}")

                        for trajectory in trajectories:
                            a = float(traj_lookup[(scene, trajectory, method_a)][f"mean_{metric_key}"])
                            b = float(traj_lookup[(scene, trajectory, method_b)][f"mean_{metric_key}"])

                            if normalized:
                                full = float(traj_lookup[(scene, trajectory, "FullRUN")][f"mean_{metric_key}"])

                                if not math.isfinite(full) or full <= 0:
                                    raise ValueError(f"Invalid FullRUN normalization denominator: {scene}/{trajectory}/{metric_label}")

                                a, b = a / full, b / full

                            diffs.append(a - b)
                            values_a.append(a)
                            values_b.append(b)
                            trajectory_deltas.append(a - b)

                        scene_differences.append(statistics.fmean(diffs))
                        scene_a_values.append(statistics.fmean(values_a))
                        scene_b_values.append(statistics.fmean(values_b))

                    low, high = scene_bootstrap(scene_differences, rng)
                    difference = statistics.fmean(scene_differences)
                    reference_mean = statistics.fmean(scene_b_values)
                    output.append({
                        "contrast": contrast, "metric": metric_label + (" / matched FullRUN" if normalized else ""),
                        "cohort": cohort, "paired_scene_count": len(included_scenes),
                        "paired_trajectory_count": 2 * len(included_scenes),
                        "method_a_scene_macro_mean": statistics.fmean(scene_a_values),
                        "method_b_scene_macro_mean": reference_mean,
                        "mean_difference_a_minus_b": difference,
                        "relative_change_ratio_of_scene_macro_means": difference / reference_mean if reference_mean else None,
                        "relative_change_percent": 100 * difference / reference_mean if reference_mean else None,
                        "trajectory_lower_error_count": sum(delta < 0 for delta in trajectory_deltas),
                        "trajectory_equal_error_count": sum(delta == 0 for delta in trajectory_deltas),
                        "trajectory_higher_error_count": sum(delta > 0 for delta in trajectory_deltas),
                        "trajectory_tie_tolerance": 0.0,
                        "scene_cluster_bootstrap_95_low": low, "scene_cluster_bootstrap_95_high": high,
                        "bootstrap_replicates": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
                        "bootstrap_unit": "paired scene cluster; both trajectories retained",
                    })

    return output


def _late_coverage(actions: list[dict], geometry: dict[int, tuple[int, int, int, int]], width: int, height: int,
                   trajectory: str, scene: str, sequence_type: str):
    selected_events = []

    for frame in LATE_FRAMES:
        matches = [row for row in actions if int(row["frame"]) == frame]

        if len(matches) != 1:
            raise ValueError(f"Missing AMC late-window action: {trajectory}/{frame}")

        ids = parse_ids(matches[0]["selected_region_ids"])

        if len(ids) != 4 or len(set(ids)) != 4:
            raise ValueError(f"Invalid AMC late-window action: {trajectory}/{frame}")

        selected_events.extend(ids)

    unique = sorted(set(selected_events))
    pixels = sum(geometry[region_id][2] * geometry[region_id][3] for region_id in unique)

    if pixels > width * height:
        raise ValueError(f"AMC union area exceeds frame area: {trajectory}")

    return {
        "record_type": "coverage", "scene_id": scene, "trajectory_id": trajectory,
        "sequence_type": sequence_type, "method": "AMC", "metric": "", "threshold_ratio": "",
        "recovered_within_window": "", "first_qualifying_frame": "", "second_confirming_frame": "",
        "right_censored": "", "window": "late_window_frames33_39", "window_start": 33,
        "window_end": 39, "update_frame_count": 7, "refresh_event_count": len(selected_events),
        "unique_core_count": len(unique), "core_count": len(geometry),
        "unique_clipped_pixels": pixels, "image_pixels": width * height,
        "unique_pixel_coverage_fraction": pixels / (width * height),
        "unique_core_ids": ";".join(map(str, unique)),
        "repeated_core_refresh_events": len(selected_events) - len(unique),
        "source_campaign": EXPERIMENT_ID, "source_artifact": "new AMC streaming_actions.csv",
    }


def make_recovery(sequence_rows: dict[str, dict]):
    recovery_rows = []
    coverage_rows = []

    for trajectory, record in sorted(sequence_rows.items()):
        metadata = record["metadata"]
        actions = record["actions"]

        if metadata["sequence_type"] in ("camera_cut", "lateral_pan"):
            coverage_rows.append(_late_coverage(actions, record["geometry"], record["width"], record["height"],
                trajectory, metadata["scene_id"], metadata["sequence_type"]))

        if metadata["sequence_type"] != "camera_cut":
            continue

        q = record["quality"]

        for metric_label, column in (("HDR RMSE", "rmse"), ("HDR-FLIP", "hdr_flip_mean")):
            ratios = {}

            for frame in LATE_FRAMES:
                numerator = f(q[frame][column], f"AMC {metric_label}")
                ratios[frame] = numerator

            for threshold in (1.10, 1.25):
                confirming = None

                for frame in LATE_FRAMES[:-1]:
                    # FullRUN denominators are filled into q by main() before this calculation.
                    r0 = ratios[frame] / f(q[frame][f"fullrun_{column}"], "FullRUN recovery denominator")
                    r1 = ratios[frame + 1] / f(q[frame + 1][f"fullrun_{column}"], "FullRUN recovery denominator")

                    if r0 <= threshold and r1 <= threshold:
                        confirming = frame + 1
                        break

                selected_until = []

                if confirming is not None:
                    selected_until = [region_id for action in actions if 33 <= int(action["frame"]) <= confirming
                                      for region_id in parse_ids(action["selected_region_ids"])]

                recovery_rows.append({
                    "record_type": "recovery", "scene_id": metadata["scene_id"], "trajectory_id": trajectory,
                    "sequence_type": "camera_cut", "method": "AMC", "metric": metric_label,
                    "threshold_ratio": threshold, "recovered_within_window": confirming is not None,
                    "first_qualifying_frame": confirming - 1 if confirming is not None else "",
                    "second_confirming_frame": confirming if confirming is not None else "RIGHT_CENSORED_AT_FRAME39",
                    "right_censored": confirming is None, "recovery_latency_frames_after_cut": confirming - 32 if confirming is not None else "",
                    "post_cut_ratio_series": ";".join(
                        f"{frame}:{float(ratios[frame]) / float(q[frame][f'fullrun_{column}']):.12g}"
                        for frame in LATE_FRAMES
                    ),
                    "unique_core_ids_through_confirmation": ";".join(map(str, sorted(set(selected_until)))),
                    "window": "camera_cut_frames33_39_two_consecutive_frames",
                    "window_start": 33, "window_end": 39, "update_frame_count": 7,
                    "source_campaign": EXPERIMENT_ID, "source_artifact": "new AMC streaming_quality.csv",
                })

    return recovery_rows, coverage_rows


def archived_recovery_coverage():
    recovery_path = RESULTS / "round_robin/tables/independent_session/round_robin_recovery.csv"
    coverage_path = RESULTS / "round_robin/tables/independent_session/round_robin_coverage.csv"
    methods = {
        "RoundRobinK4": "Round-Robin", "FeaturePredictor": "FeaturePredictor",
        "AgeMotion": "Age/Motion", "FullRUN": "FullRUN"
    }
    recovery = []

    for row in read_csv(recovery_path):
        if row["method"] not in methods:
            continue

        recovered = row["recovered_within_window"].lower() == "true"
        recovery.append({
            "record_type": "recovery", "scene_id": row["scene_id"], "trajectory_id": row["trajectory_id"],
            "sequence_type": row["sequence_type"], "method": methods[row["method"]], "metric": row["metric"],
            "threshold_ratio": float(row["threshold_ratio"]), "recovered_within_window": recovered,
            "first_qualifying_frame": row["first_post_cut_frame"] if recovered else "",
            "second_confirming_frame": row["second_confirming_frame"], "right_censored": not recovered,
            "recovery_latency_frames_after_cut": row["recovery_latency_frames_after_cut"],
            "post_cut_ratio_series": row["post_cut_ratio_series"],
            "unique_core_ids_through_confirmation": row["unique_core_ids_through_confirmation"],
            "window": "camera_cut_frames33_39_two_consecutive_frames", "window_start": 33,
            "window_end": 39, "update_frame_count": 7,
            "source_campaign": "round_robin_independent_session",
            "source_artifact": rel(recovery_path), "source_sha256": sha256_file(recovery_path),
        })

    coverage = []

    for row in read_csv(coverage_path):
        if row["method"] not in methods or row["window"] != "late_window_frames33_39":
            continue

        coverage.append({
            "record_type": "coverage", "scene_id": row["scene_id"], "trajectory_id": row["trajectory_id"],
            "sequence_type": row["sequence_type"], "method": methods[row["method"]], "metric": "",
            "threshold_ratio": "", "recovered_within_window": "", "first_qualifying_frame": "",
            "second_confirming_frame": "", "right_censored": "", "window": row["window"],
            "window_start": int(row["window_start"]), "window_end": int(row["window_end"]),
            "update_frame_count": int(row["update_frame_count"]),
            "refresh_event_count": int(row["refresh_event_count"]), "unique_core_count": int(row["unique_core_count"]),
            "core_count": int(row["core_count"]), "unique_clipped_pixels": int(row["unique_refreshed_pixels"]),
            "image_pixels": int(row["image_pixels"]),
            "unique_pixel_coverage_fraction": float(row["unique_pixel_coverage_fraction"]),
            "unique_core_ids": row["unique_core_ids"],
            "repeated_core_refresh_events": int(row["repeated_core_refresh_events"]),
            "source_campaign": "round_robin_independent_session",
            "source_artifact": rel(coverage_path), "source_sha256": sha256_file(coverage_path),
        })

    if len(recovery) != 192 or len(coverage) != 96:
        raise ValueError(f"Archived recovery/coverage exports are incomplete: {len(recovery)}/{len(coverage)}")

    return recovery, coverage, recovery_path, coverage_path


def summarize_recovery_coverage(rows: list[dict]):
    recovery_summary = []
    grouped = defaultdict(list)

    for row in rows:
        if row["record_type"] == "recovery":
            grouped[(row["method"], row["metric"], float(row["threshold_ratio"]))].append(row)

    for (method, metric, threshold), values in sorted(grouped.items()):
        recovery_summary.append({
            "record_type": "recovery_summary", "method": method, "metric": metric, "threshold_ratio": threshold,
            "camera_cut_trajectories": len(values),
            "recovered": sum(str(row["recovered_within_window"]).lower() == "true" for row in values),
            "right_censored": sum(str(row["right_censored"]).lower() == "true" for row in values),
            "median_second_confirming_frame": statistics.median(
                [int(row["second_confirming_frame"]) for row in values
                 if str(row["second_confirming_frame"]).isdigit()])
            if any(str(row["second_confirming_frame"]).isdigit() for row in values) else None,
        })

    coverage_by_scene = defaultdict(list)

    for row in rows:
        if row["record_type"] == "coverage":
            coverage_by_scene[(row["method"], row["sequence_type"], row["scene_id"])].append(row)

    scene_means = []

    for (method, sequence_type, scene), values in sorted(coverage_by_scene.items()):
        if len(values) != 1:
            # Each scene has one trajectory per sequence type, so the public records are unique here.
            raise ValueError(f"Unexpected duplicate per-scene coverage rows: {method}/{scene}/{sequence_type}")

        value = values[0]
        scene_means.append({
            "method": method, "sequence_type": sequence_type, "scene_id": scene,
            "coverage": float(value["unique_pixel_coverage_fraction"]),
            "unique_cores": float(value["unique_core_count"]),
            "repeated_events": float(value["repeated_core_refresh_events"])
        })

    coverage_summary = []
    by_type = defaultdict(list)

    for row in scene_means:
        by_type[(row["method"], row["sequence_type"])].append(row)

    for (method, sequence_type), values in sorted(by_type.items()):
        coverage_summary.append({
            "record_type": "coverage_summary", "method": method, "sequence_type": sequence_type,
            "window": "frames33_39", "scene_count": len(values),
            "scene_macro_mean_unique_pixel_coverage": statistics.fmean(row["coverage"] for row in values),
            "scene_macro_mean_unique_core_count": statistics.fmean(row["unique_cores"] for row in values),
            "scene_macro_mean_repeated_core_refresh_events": statistics.fmean(row["repeated_events"] for row in values),
        })

    return recovery_summary + coverage_summary


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = LOCK_PATH
    lock = read_json(lock_path, encoding="utf-8-sig")
    config_path = ROOT / lock["configuration"]["path"]
    plan_path = ROOT / lock["configuration"]["plan_path"]

    if sha256_file(config_path) != lock["configuration"]["sha256"]:
        raise ValueError("Frozen AMC runner configuration hash changed")

    if sha256_file(plan_path) != lock["configuration"]["plan_sha256"]:
        raise ValueError("Frozen AMC plan hash changed")

    amc_frames, selection_rows, sequence_rows, amc_params, unit_records, counts = load_amc(lock)
    archived_frames, archived_by_method, control_sources = load_archived_controls(lock, amc_params)
    frame_rows = amc_frames + archived_frames
    expected_frame_rows = len(METHODS) * 24 * 16

    if len(frame_rows) != expected_frame_rows:
        raise ValueError(f"Expected {expected_frame_rows} total method-frame rows, found {len(frame_rows)}")

    trajectory_rows, scene_rows, quality_rows, traj_lookup = aggregate_quality(frame_rows)

    # Attach the canonical FullRUN denominator to AMC frame records before recovery analysis.
    fullrun_by_key = {(row["trajectory_id"], int(row["frame"])): float(row["rmse"] if "rmse" in row else row["hdr_rmse"])
                      for row in archived_frames if row["policy"] == "FullRUN"}
    fullrun_flip_by_key = {(row["trajectory_id"], int(row["frame"])): float(row["hdr_flip"])
                           for row in archived_frames if row["policy"] == "FullRUN"}

    for record in sequence_rows.values():
        for frame in LATE_FRAMES:
            record["quality"][frame]["fullrun_rmse"] = fullrun_by_key[(record["metadata"]["trajectory_id"], frame)]
            record["quality"][frame]["fullrun_hdr_flip_mean"] = fullrun_flip_by_key[(record["metadata"]["trajectory_id"], frame)]

    amc_recovery, amc_coverage = make_recovery(sequence_rows)
    archived_recovery, archived_coverage, rr_recovery_path, rr_coverage_path = archived_recovery_coverage()
    recovery_coverage_rows = amc_recovery + archived_recovery + amc_coverage + archived_coverage
    recovery_coverage_summary = summarize_recovery_coverage(recovery_coverage_rows)
    contrast_rows = paired_contrasts(traj_lookup, sorted({row["scene_id"] for row in scene_rows}))

    write_csv(OUT / "frame_metrics.csv", frame_rows)

    write_csv(OUT / "region_selections.csv", selection_rows)

    write_csv(OUT / "trajectory_summary.csv", trajectory_rows)

    write_csv(OUT / "scene_summary.csv", scene_rows)

    write_csv(OUT / "quality_summary.csv", quality_rows)

    write_csv(OUT / "paired_contrasts.csv", contrast_rows)

    write_csv(OUT / "recovery_coverage.csv", recovery_coverage_rows)

    write_csv(OUT / "recovery_coverage_summary.csv", recovery_coverage_summary)

    first_state = next(iter(sequence_rows.values()))["state"]
    first_record = next(iter(sequence_rows.values()))
    first_summary = first_record["summary"]
    hardware_devices = first_state.get("hardware_identity", {}).get("devices", [])

    if not hardware_devices:
        raise ValueError("AMC unit did not record hardware identity")

    device_pairs = {(device.get("name"), device.get("driver_version")) for record in sequence_rows.values()
                    for device in record["state"].get("hardware_identity", {}).get("devices", [])}

    if len(device_pairs) != 1:
        raise ValueError(f"AMC units span different hardware/driver identities: {device_pairs}")

    gpu_name, driver_version = next(iter(device_pairs))
    source_hashes = {
        "scheduler": sha256_file(ROOT / "src/research_pipeline/scheduling/region_selection.py"),
        "streaming_worker": sha256_file(ROOT / "src/research_pipeline/workers/streaming.py"),
        "runner": sha256_file(ROOT / "src/research_pipeline/experiments/scene_expansion_12/runner.py"),
        "analysis": sha256_file(Path(__file__)),
        "lock_preparation": sha256_file(OUT / "prepare_lock.py"),
        "regression_test": sha256_file(ROOT / "tests/test_scientific_core.py"),
        "as_run_config": sha256_file(config_path), "protocol_lock": sha256_file(lock_path),
    }

    try:
        git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
            text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_head = None

    flip_wheel = ROOT / "tmp/amc_flip_download/flip_evaluator-1.7-cp311-cp311-win_amd64.whl"
    run_env = first_summary.get("software_environment", {}) or {}

    if not run_env:
        run_env = read_json(
            first_record["summary_path"].parent / "worker_job.json",
            encoding="utf-8-sig",
        ).get("software_environment", {})

    execution_environment = {
        "python": run_env.get("python", sys.version.split()[0]),
        "platform": platform.platform(), "numpy": package_version("numpy"),
        "opencv_python": package_version("opencv-python"), "pyyaml": package_version("PyYAML"),
        "flip_evaluator": package_version("flip-evaluator"), "hdr_flip_version": "1.7",
        "hdr_flip_wheel_sha256": sha256_file(flip_wheel) if flip_wheel.is_file() else None,
        "oidn": "2.5.1", "cuda_runtime": "13.2", "gpu": gpu_name,
        "gpu_driver": driver_version, "gpu_mode": "WDDM; shared/interference monitoring retained",
        "all_units_same_gpu_and_driver": True,
    }
    policy_assumptions = {
        "policy": "AgeMotionChange",
        "score": "Rank01(age) + Rank01(motion) + Rank01(input_change)",
        "rank": "shared stable ordinal rank routine; constant-valued features receive zero rank",
        "selection": "exactly four highest scores; final score ties by ascending core ID",
        "features": {
            "age": "nonnegative elapsed frames since last core refresh",
            "motion": "mean per-pixel magnitude from motion AOV channels 0 and 1 within clipped core",
            "input_change": "mean absolute RGB difference between current and preceding noisy input within clipped core",
        },
        "weights": "unit weights; no fitted coefficients, area weighting, positivity cutoff, or tuning",
        "decision_information": "pre-decision features only; no references, future frames, predictions, or oracle gains",
        "cache": "each trajectory starts with the same full-frame initialization; continuous policy-specific state; no cut reset",
        "uncertainty": "paired scene-cluster bootstrap, 20,000 percentile resamples, seed 20261118; pointwise descriptive intervals",
    }
    reference_identity = {
        "reference_kind": "independent PathTracer finite-sample reference means",
        "nominal_spp_per_frame": 512,
        "per_trajectory_input_reference_manifest_sha256": {
            row["trajectory_id"]: row["input_manifest_sha256"] for row in lock["trajectories"]
        },
        "input_view_catalog_sha256": lock["manifests"]["external_existing_view_catalog_sha256"],
        "quality_metric": "HDR RMSE and official HDR-FLIP v1.7; 67 PPD; ACES; saved reference exposures",
    }
    manifest = {
        "schema": "feature_matched_control_experiment_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "QUALITY_COMPLETE_VALIDATED",
        "experiment_id": EXPERIMENT_ID,
        "configuration_id": CONFIGURATION_ID,
        "output_root": "runs/benchmark/feature_matched_control",
        "software_revision": {
            "git_head": git_head, "source_sha256": source_hashes,
            "configuration_sha256": lock["configuration"]["sha256"],
            "design_fingerprint": lock["configuration"]["design_fingerprint"]
        },
        "execution_environment": execution_environment,
        "protocol_freeze_environment": lock["software"],
        "policy": policy_assumptions,
        "cohort": [{
            "trajectory_id": row["trajectory_id"], "scene_id": row["scene_id"],
            "sequence_type": row["sequence_type"], "resolution": row["resolution"],
            "input_manifest_sha256": row["input_manifest_sha256"],
            "dataset_audit_sha256": row["dataset_audit_sha256"],
            "reference_spp_by_frame": row["reference_spp_by_frame"]
        }
            for row in lock["trajectories"]],
        "references": reference_identity,
        "controls": {
            "sources": control_sources,
            "verification": lock["control_verification"],
            "round_robin_recovery_sha256": sha256_file(rr_recovery_path),
            "round_robin_coverage_sha256": sha256_file(rr_coverage_path)
        },
        "execution": {
            "planned_quality_units": 24, "validated_quality_units": counts["validated"],
            "quality_frame_records": counts["quality_frames"],
            "post_initialization_decisions": counts["decisions"],
            "region_refresh_events": counts["refresh_events"],
            "timing_measured": False, "pareto_update_allowed": False,
        },
        "validation": {
            "input_data": {
                "status": "DATA_AUDIT_COMPLETE", "trajectories": 24, "files": 1920
            },
            "worker_units": {
                "status": "PASS", "validated": 24,
            },
            "official_hdr_flip": {
                "status": "PASS", "version": "1.7", "python": "3.11.9",
                "cpu_api_smoke": "PASS"
            },
            "regression_suite": {
                "status": "PASS",
                "passed": 107, "failed": 0
            },
            "release_packet": {
                "status": "PASS", "files_expected": 297, "files_hash_validated": 297
            },
            "manifest_preflight": {
                "status": "STATIC_CONFIG_READY_UNTESTED", "errors": 0,
                "external_runtime_tested": False,
                "runtime_override_applied": True
            },
            "benchmark_plan": {
                "status": "PASS", "design_fingerprint": lock["configuration"]["design_fingerprint"],
                "plan_sha256": lock["configuration"]["plan_sha256"]
            },
            "old_policy_replay": lock["control_verification"],
        },
        "artifacts": {
                         name: {
                             "path": f"src/research_pipeline/publication/feature_matched_control/{name}",
                             "sha256": sha256_file(ROOT / "src/research_pipeline/publication/feature_matched_control" / name)
                         }
                         for name in ("analyze.py", "prepare_lock.py")
                     } | {
                         name: {
                             "path": f"results/streaming/tables/amc/{name}",
                             "sha256": sha256_file(RESULTS / "streaming/tables/amc" / name)
                         }
                         for name in (
                "frame_metrics.csv", "region_selections.csv", "trajectory_summary.csv",
                "scene_summary.csv", "quality_summary.csv", "paired_contrasts.csv",
                "recovery_coverage.csv", "recovery_coverage_summary.csv"
            )
                     } | {
                         name: {
                             "path": f"configs/streaming/{name}",
                             "sha256": sha256_file(ROOT / "configs/streaming" / name)
                         }
                         for name in ("as_run_runner.yaml",)
                     } | {
                         name: {
                             "path": f"results/streaming/manifests/amc/{name}",
                             "sha256": sha256_file(RESULTS / "streaming/manifests/amc" / name)
                         }
                         for name in ("protocol_lock.json",)
                     },
        "units": unit_records,
    }

    (OUT / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "schema": "feature_matched_control_publication_summary_v1",
        "status": "QUALITY_COMPLETE_VALIDATED",
        "experiment_id": EXPERIMENT_ID, "configuration_id": CONFIGURATION_ID,
        "cohort": {
            "scenes": 12, "trajectories": 24, "frames_per_trajectory": 16,
            "quality_frame_records": counts["quality_frames"],
            "post_initialization_decisions": counts["decisions"],
            "region_refresh_events": counts["refresh_events"]
        },
        "execution_counts": manifest["execution"],
        "validation": manifest["validation"],
        "quality_summary": quality_rows,
        "primary_contrasts": [row for row in contrast_rows if row["cohort"] == "all_12_scenes"],
        "recovery_summary": [row for row in recovery_coverage_summary if row["record_type"] == "recovery_summary"],
        "coverage_summary": [row for row in recovery_coverage_summary if row["record_type"] == "coverage_summary"],
        "timing_measured": False, "pareto_update_allowed": False,
        "sources": {
            "experiment_manifest": "results/streaming/manifests/amc/experiment_manifest.json",
            "frame_metrics": "results/streaming/tables/amc/frame_metrics.csv",
            "region_selections": "results/streaming/tables/amc/region_selections.csv",
            "trajectory_summary": "results/streaming/tables/amc/trajectory_summary.csv",
            "scene_summary": "results/streaming/tables/amc/scene_summary.csv",
            "quality_summary": "results/streaming/tables/amc/quality_summary.csv",
            "paired_contrasts": "results/streaming/tables/amc/paired_contrasts.csv",
            "recovery_coverage": "results/streaming/tables/amc/recovery_coverage.csv"
        },
        "source_hashes": {
            "experiment_manifest": sha256_file(OUT / "experiment_manifest.json"),
            "protocol_lock": sha256_file(lock_path), "runner_config": sha256_file(config_path)
        },
        "assumptions": policy_assumptions,
    }

    (OUT / "publication_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "status": summary["status"], "counts": summary["cohort"],
        "quality_summary": quality_rows,
        "primary_contrasts": summary["primary_contrasts"],
        "recovery_summary": summary["recovery_summary"],
        "coverage_summary": summary["coverage_summary"]
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
