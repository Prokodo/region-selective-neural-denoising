import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .paths import resolve_packet_path


from ..core.io import sha256_file as _shared_sha

ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "results"
LABELS_REL = "feature_predictor/tables/training_labels_twelve_scene.csv"
LABEL_MANIFEST_REL = "feature_predictor/tables/training_labels_twelve_scene.manifest.json"
MODEL_DIR_REL = Path("feature_predictor/models/loso")
FEATURES = ("age", "motion", "input_change")
K_VALUES = (1, 4, 8)


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _packet_hashes() -> dict[str, dict[str, Any]]:
    document = json.loads((PACKET / "manifest.json").read_text(encoding="utf-8"))
    return {str(row["path"]): row for row in document.get("files", [])}


def _image_area(scene: str) -> int:
    return 1600 * 900 if scene == "Arcade" else 960 * 540


def _core_area(scene: str, region_id: int) -> int:
    width, height = (1600, 900) if scene == "Arcade" else (960, 540)
    columns = math.ceil(width / 160)
    x, y = (region_id % columns) * 160, (region_id // columns) * 160

    if x >= width or y >= height:
        raise ValueError(f"Invalid 160x160 core id {scene}:{region_id}")

    return min(160, width - x) * min(160, height - y)


def _predict(model: dict[str, Any], row: dict[str, str]) -> float:
    record = model["model"]
    values = [float(row[name]) for name in FEATURES]
    coefficients = record["coef"]
    means = record["mean"]
    scales = record["scale"]

    if not (len(coefficients) == len(means) == len(scales) == len(FEATURES)):
        raise ValueError(f"Invalid ridge model dimensions for {model.get('test_scene')}")

    return float(record["intercept"]) + sum(float(coef) * ((value - float(mean)) / float(scale))
                                            for coef, value, mean, scale in zip(coefficients, values, means, scales))


def _top(rows: list[dict[str, Any]], score: str, k: int) -> list[int]:
    ordered = sorted(rows, key=lambda row: (-float(row[score]), int(row["region_id"])))
    return [int(row["region_id"]) for row in ordered[:k]]


def _jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty S13 result: {path.name}")

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _compare_rows(
    computed: list[dict[str, Any]],
    expected: list[dict[str, str]],
    keys: tuple[str, ...],
    numeric: tuple[str, ...],
) -> dict[str, Any]:
    left = {tuple(str(row[key]) for key in keys): row for row in computed}
    right = {tuple(str(row[key]) for key in keys): row for row in expected}
    errors = []

    if left.keys() != right.keys():
        errors.append({
            "key_mismatch": True, "computed_rows": len(left), "expected_rows": len(right),
            "computed_only": [list(key) for key in sorted(left.keys() - right.keys())[:5]],
            "expected_only": [list(key) for key in sorted(right.keys() - left.keys())[:5]]
        })

    for key in sorted(left.keys() & right.keys()):
        for column in numeric:
            actual_value = float(left[key][column])
            expected_value = float(right[key][column])

            if not math.isclose(actual_value, expected_value, rel_tol=1e-11, abs_tol=1e-12):
                errors.append({
                    "key": list(key), "column": column, "computed": actual_value,
                    "stored": expected_value, "delta": actual_value - expected_value
                })

    return {"status": "MATCH" if not errors else "MISMATCH", "rows_compared": len(left), "mismatches": errors}


def recompute(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()

    if not output_dir.is_relative_to(ROOT):
        raise ValueError("S13 output must be written inside this checkout")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty S13 output directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    locks = _packet_hashes()
    labels_path = resolve_packet_path(LABELS_REL, packet_root=PACKET)
    labels_manifest_path = resolve_packet_path(LABEL_MANIFEST_REL, packet_root=PACKET)

    if _sha(labels_path) != locks[LABELS_REL]["sha256"]:
        raise RuntimeError("Distributed training labels fail the public packet hash lock")

    if _sha(labels_manifest_path) != locks[LABEL_MANIFEST_REL]["sha256"]:
        raise RuntimeError("Distributed training-label manifest fails the public packet hash lock")

    label_manifest = json.loads(labels_manifest_path.read_text(encoding="utf-8"))

    if label_manifest.get("status") != "COMPLETE_VALIDATED" or tuple(label_manifest.get("features", ())) != FEATURES:
        raise RuntimeError("Training-label manifest has an unexpected status or feature set")

    label_manifest_hash = _sha(labels_manifest_path)
    source_label_manifest_hash = label_manifest.get("source_manifest_sha256")
    source_label_hash = label_manifest.get("source_labels_csv_sha256")

    if source_label_hash != "e37a521c273a048d90e4f05fb40efcad32b1aa79f5b246d39332838ce11c9766":
        raise RuntimeError("Training-label manifest no longer identifies the frozen original label source")

    model_dir = PACKET / MODEL_DIR_REL
    models: dict[str, dict[str, Any]] = {}

    for path in sorted(model_dir.glob("model_heldout_*.json")):
        rel = path.relative_to(PACKET).as_posix()

        if rel not in locks or _sha(path) != locks[rel]["sha256"]:
            raise RuntimeError(f"LOSO checkpoint is absent from or differs from packet manifest: {path.name}")

        model = json.loads(path.read_text(encoding="utf-8"))
        scene = path.stem.removeprefix("model_heldout_")

        if (model.get("test_scene") != scene or tuple(model.get("feature_names", ())) != FEATURES
            or model.get("training_labels_sha256") != source_label_hash
            or model.get("training_labels_manifest_sha256") != source_label_manifest_hash):
            raise RuntimeError(f"LOSO checkpoint provenance mismatch: {path.name}")

        models[scene] = model

    if len(models) != 12:
        raise RuntimeError(f"Expected 12 hash-locked LOSO model files, found {len(models)}")

    with labels_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    if len(rows) != int(label_manifest.get("row_count", -1)) or len(rows) != 21960:
        raise RuntimeError(f"Unexpected training-label row count: {len(rows)}")
    # S13 uses the 17 trajectories listed as newly validated sources in the
    # manifest; retained labels from the original cohort are excluded.
    new_source_hashes = {str(item["regions_csv_sha256"]) for item in label_manifest.get("new_label_sources", [])}
    eligible = [row for row in rows if row.get("new_label_source_sha256") in new_source_hashes]

    if len(eligible) != 18360 or len({row["dataset_id"] for row in eligible}) != 17:
        raise RuntimeError("S13 requires the 17 new trajectories (18,360 label rows)")

    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)

    for source_row in eligible:
        scene = source_row["scene_id"]

        if scene not in models:
            raise RuntimeError(f"No scene-held-out checkpoint for {scene}")

        row = dict(source_row)
        row["region_id"] = int(row["region_id"])
        row["gain_mse"] = float(row["gain_mse"])
        row["area"] = _core_area(scene, row["region_id"])
        row["local_actual_score"] = row["gain_mse"]
        row["area_actual_score"] = row["gain_mse"] * row["area"]
        row["fp_local_score"] = _predict(models[scene], row)
        row["fp_area_score"] = row["fp_local_score"] * row["area"]
        key = (row["dataset_id"], row["state_schedule"], row["state_sha256"], int(row["frame"]))
        groups[key].append(row)

    if len(groups) != 765:
        raise RuntimeError(f"Expected 765 S13 shared state contexts, found {len(groups)}")

    replay_rows: list[dict[str, Any]] = []

    for key, state_rows in sorted(groups.items()):
        scene = state_rows[0]["scene_id"]
        region_ids = [row["region_id"] for row in state_rows]

        if len(region_ids) != len(set(region_ids)):
            raise RuntimeError(f"Duplicate region in S13 state {key}")

        local_actual = set(_top(state_rows, "local_actual_score", max(K_VALUES)))
        area_actual_order = _top(state_rows, "area_actual_score", max(K_VALUES))
        fp_local_order = _top(state_rows, "fp_local_score", max(K_VALUES))
        fp_area_order = _top(state_rows, "fp_area_score", max(K_VALUES))
        lookup = {int(row["region_id"]): row for row in state_rows}

        for k in K_VALUES:
            local_ids = set(fp_local_order[:k])
            area_ids = set(fp_area_order[:k])
            oracle_ids = set(area_actual_order[:k])
            denominator = float(_image_area(scene))
            oracle_gain = sum(lookup[region]["gain_mse"] * lookup[region]["area"] for region in oracle_ids) / denominator
            local_gain = sum(lookup[region]["gain_mse"] * lookup[region]["area"] for region in local_ids) / denominator
            area_gain = sum(lookup[region]["gain_mse"] * lookup[region]["area"] for region in area_ids) / denominator
            positive_oracle = oracle_gain > 0.0
            local_regret = (oracle_gain - local_gain) / oracle_gain if positive_oracle else ""
            area_regret = (oracle_gain - area_gain) / oracle_gain if positive_oracle else ""
            replay_rows.append({
                "scene_id": scene, "dataset_id": key[0], "state_schedule": key[1], "state_sha256": key[2],
                "frame": key[3], "K": k, "candidate_count": len(state_rows),
                "fp_area_rerank_changed_set": int(local_ids != area_ids),
                "fp_local_vs_area_jaccard": _jaccard(local_ids, area_ids),
                "positive_area_oracle_gain": int(positive_oracle),
                "local_score_normalized_regret": local_regret,
                "area_reranked_normalized_regret": area_regret,
                "global_frame_gain_fp_local": local_gain,
                "global_frame_gain_fp_area_reranked": area_gain,
                "global_frame_gain_delta": area_gain - local_gain,
                "fp_local_boundary_core_count": sum(lookup[region]["area"] < 25600 for region in local_ids),
                "fp_area_boundary_core_count": sum(lookup[region]["area"] < 25600 for region in area_ids),
            })

    per_scene: list[dict[str, Any]] = []
    overall: list[dict[str, Any]] = []

    for k in K_VALUES:
        rows_k = [row for row in replay_rows if row["K"] == k]
        eligible_rows = [row for row in rows_k if row["positive_area_oracle_gain"]]
        by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for row in rows_k:
            by_scene[row["scene_id"]].append(row)

        for scene, scene_rows in sorted(by_scene.items()):
            positive = [row for row in scene_rows if row["positive_area_oracle_gain"]]
            changed = sum(row["fp_area_rerank_changed_set"] for row in scene_rows)
            per_scene.append({
                "scene_id": scene, "K": k, "state_count": len(scene_rows),
                "fp_rerank_changed_count": changed,
                "fp_rerank_changed_fraction": changed / len(scene_rows),
                "mean_selected_set_jaccard": sum(row["fp_local_vs_area_jaccard"] for row in scene_rows) / len(scene_rows),
                "local_regret_defined_contexts": len(positive),
                "mean_fp_local_regret_fraction_of_area_oracle": sum(float(row["local_score_normalized_regret"]) for row in positive) / len(positive),
                "area_regret_defined_contexts": len(positive),
                "mean_fp_area_regret_fraction_of_area_oracle": sum(float(row["area_reranked_normalized_regret"]) for row in positive) / len(positive),
                "mean_delta_global_frame_mse_gain": sum(row["global_frame_gain_delta"] for row in scene_rows) / len(scene_rows),
                "mean_saved_fp_boundary_core_count": sum(row["fp_local_boundary_core_count"] for row in scene_rows) / len(scene_rows),
                "mean_area_reranked_boundary_core_count": sum(row["fp_area_boundary_core_count"] for row in scene_rows) / len(scene_rows),
            })

        changed_count = sum(row["fp_area_rerank_changed_set"] for row in rows_k)
        overall.append({
            "K": k, "candidate_support": "full_grid", "full_grid_contexts": len(rows_k),
            "changed_selected_sets": changed_count, "changed_fraction": changed_count / len(rows_k),
            "mean_set_jaccard": sum(row["fp_local_vs_area_jaccard"] for row in rows_k) / len(rows_k),
            "positive_oracle_gain_contexts": len(eligible_rows),
            "mean_state_normalized_local_regret": sum(float(row["local_score_normalized_regret"]) for row in eligible_rows) / len(eligible_rows),
            "mean_state_normalized_area_reranked_regret": sum(float(row["area_reranked_normalized_regret"]) for row in eligible_rows) / len(eligible_rows),
            "mean_global_gain_local": sum(row["global_frame_gain_fp_local"] for row in rows_k) / len(rows_k),
            "mean_global_gain_area_reranked": sum(row["global_frame_gain_fp_area_reranked"] for row in rows_k) / len(rows_k),
            "mean_global_gain_delta": sum(row["global_frame_gain_delta"] for row in rows_k) / len(rows_k),
        })

    expected_by_scene_path = resolve_packet_path("oracle/tables/S13_area_weighting_by_scene_27_cells.csv", packet_root=PACKET)
    expected_overall_path = resolve_packet_path("oracle/tables/S13_area_weighting_overall_3_budgets.csv", packet_root=PACKET)

    with expected_by_scene_path.open("r", encoding="utf-8-sig", newline="") as stream:
        expected_by_scene = list(csv.DictReader(stream))

    with expected_overall_path.open("r", encoding="utf-8-sig", newline="") as stream:
        expected_overall = list(csv.DictReader(stream))

    by_scene_numeric = tuple(key for key in per_scene[0] if key not in ("scene_id", "K"))
    overall_numeric = tuple(key for key in overall[0] if key not in ("candidate_support", "K"))
    comparison = {
        "by_scene_27_cells": _compare_rows(per_scene, expected_by_scene, ("scene_id", "K"), by_scene_numeric),
        "overall_3_budgets": _compare_rows(overall, expected_overall, ("K",), overall_numeric),
        "stored_source_csv_sha256": {"by_scene": _sha(expected_by_scene_path), "overall": _sha(expected_overall_path)},
    }
    _write_csv(output_dir / "area_weighting_by_scene.csv", per_scene)
    _write_csv(output_dir / "area_weighting_overall.csv", overall)
    _write_csv(output_dir / "area_weighting_context_replay.csv", replay_rows)
    result = {
        "schema": "area_weighting_recalculation_v1",
        "status": "NUMERICAL_MATCH" if all(item["status"] == "MATCH" for item in comparison.values() if isinstance(item, dict) and "status" in item) else "NUMERICAL_MISMATCH",
        "context_count": len(groups), "trajectory_count": 17, "scene_count": 9,
        "training_label_rows_total": len(rows), "training_label_rows_used": len(eligible),
        "heldout_models_validated": len(models), "features": list(FEATURES), "budgets": list(K_VALUES),
        "training_labels_sha256": _sha(labels_path), "label_manifest_sha256": label_manifest_hash,
        "source_label_manifest_sha256": source_label_manifest_hash,
        "source_manifest_sha256": _sha(PACKET / "manifest.json"),
        "comparison": comparison,
        "outputs": [
            {"path": name, "sha256": _sha(output_dir / name), "bytes": (output_dir / name).stat().st_size}
            for name in ["area_weighting_by_scene.csv", "area_weighting_overall.csv", "area_weighting_context_replay.csv"]
        ],
    }

    (output_dir / "area_weighting_recalculation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if result["status"] != "NUMERICAL_MATCH":
        raise RuntimeError(
            f"Area-weighting recalculation did not match the archived published values; see {output_dir / 'area_weighting_recalculation.json'}",
        )

    return result
