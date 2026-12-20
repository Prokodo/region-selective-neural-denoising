import json
from pathlib import Path

import numpy as np

from ..reference import impact_revalidation as impact
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions


ROOT = impact.ROOT
OUT = impact.OUT / "oracle_revalidation"


def _read(path: Path) -> list[dict]:
    return impact._read_csv(path)


def _write(path: Path, rows: list[dict]) -> None:
    impact._write_csv(path, rows)


def _parse_ids(text: str) -> list[int]:
    if not text:
        return []

    return sorted(map(int, str(text).replace(";", ",").split(",")))


def _key(row: dict) -> tuple:
    return (
        str(row["dataset_id"]), str(row["state_schedule"]), int(row["frame"]),
        int(row["budget_regions"])
    )


def run() -> dict:
    impact._locked()
    state = impact._state()

    if state.get("stages", {}).get("oracle_labels", {}).get("status") != "COMPLETE":
        raise RuntimeError("New-reference shared-state oracle labels are incomplete")

    model_manifest = impact._read_json(OUT.parent / "checkpoints/feature_predictor_loso/manifest.json")
    models = {
        str(f["test_scene"]): RidgeFeaturePredictor.from_dict(
            impact._read_json(Path(f["model_path"]))["model"]
        )
        for f in model_manifest["folds"]
    }
    new_regions, new_metrics, old_metrics, source_jobs = {}, {}, {}, {}
    original_scenes = {"Arcade", "Bunny", "CornellBox"}
    seen_source_hashes: set[tuple[str, str]] = set()

    for key, unit in state["units"].items():
        if not key.startswith("oracle_labels:") or unit.get("status") != "COMPLETE":
            continue

        src = unit["source"]
        dataset_id = str(src["dataset_id"])
        # Only the six trajectories in the original three-scene one-step cohort
        # belong in this analysis. The extension labels are retained elsewhere.
        if str(src.get("scene_id")) not in original_scenes:
            continue
        # Arcade camera-cut was captured twice in the source registry. The
        # source files and derived outputs are byte-identical; count it once.
        source_csv = Path(src["source_csv"])
        source_hash = impact._sha(source_csv)
        dedup_key = (dataset_id, source_hash)

        if dedup_key in seen_source_hashes:
            continue

        seen_source_hashes.add(dedup_key)
        result_dir = Path(unit["result"]["summary_path"]).parent

        for r in _read(result_dir / "oracle_state_regions.csv"):
            k = (dataset_id, str(r["state_schedule"]), int(r["frame"]))
            existing = new_regions.setdefault(k, [])
            rid = int(r["region_id"])

            if any(int(prior["region_id"]) == rid for prior in existing):
                prior = next(prior for prior in existing if int(prior["region_id"]) == rid)

                if prior != r:
                    raise ValueError(f"Duplicate but non-identical candidate row: {dataset_id}/{k[1]}/{k[2]}/r{rid}")

                continue

            existing.append(r)

        for r in _read(result_dir / "oracle_state_metrics.csv"):
            new_metrics[_key(r) + (str(r["policy"]), int(r["replicate"]))] = r

        old_path = Path(src["source_csv"]).with_name("oracle_state_metrics.csv")

        if not old_path.is_file():
            raise FileNotFoundError(old_path)

        source_jobs[dataset_id] = impact._read_json(Path(src["job_path"]))

        for r in _read(old_path):
            old_metrics[_key(r) + (str(r["policy"]), int(r["replicate"]))] = r

    rows = []
    state_keys = sorted(new_regions)

    if len(state_keys) != 270:
        raise ValueError(
            f"Expected 270 common cache states from the original six trajectories, found {len(state_keys)}",
        )

    for ds, schedule, frame in state_keys:
        region_rows = new_regions[(ds, schedule, frame)]
        region_map = {int(r["region_id"]): r for r in region_rows}

        if len(region_map) != len(region_rows):
            raise ValueError(f"Duplicate candidate region rows in {ds}/{schedule}/{frame}")

        scene = str(region_rows[0]["scene_id"])
        job = source_jobs[ds]
        region_areas = {int(r["region_id"]): int(r["core_rect"][2]) * int(r["core_rect"][3])
                        for r in job["regions"]}
        width, height = map(int, job["resolution"])
        frame_pixels = width * height

        for budget in (1, 4, 8):
            # The archived one-step shared-state study did not include FP; its
            # refit LOSO one-step action is computed below as a separate method.
            for policy in ("AgeMotion", "ClairvoyantOracle"):
                # The archived action is fixed; only its score changes with the new reference.
                old = old_metrics.get((ds, schedule, frame, budget, policy, 1))
                new = new_metrics.get((ds, schedule, frame, budget, policy, 1))

                if old is None or new is None:
                    raise KeyError(f"Missing matched old/new one-step row: {ds}/{schedule}/f{frame}/{policy}/K{budget}")

                if old.get("state_sha256") != new.get("state_sha256"):
                    raise ValueError(f"Shared cache snapshot changed across reference versions: {ds}/{schedule}/f{frame}")

                old_ids = _parse_ids(old["selected_region_ids"])
                new_ids = _parse_ids(new["selected_region_ids"])

                if len(old_ids) != budget or len(new_ids) != budget:
                    raise ValueError(f"Action cardinality mismatch for {ds}/{schedule}/f{frame}/{policy}/K{budget}")

                reuse_mse = float(new["reuse_rmse"]) ** 2
                gain_sum = sum(float(region_map[r]["gain_mse"]) * region_areas[r] for r in old_ids)
                old_action_new_ref_mse = reuse_mse - gain_sum / frame_pixels
                old_action_new_ref_rmse = float(np.sqrt(max(0.0, old_action_new_ref_mse)))
                gain_new = sum(float(region_map[r]["gain_mse"]) * region_areas[r] for r in new_ids) / frame_pixels
                new_action_mse = reuse_mse - gain_new
                # The candidate worker's metric is an independent implementation check.
                if abs(new_action_mse - float(new["quality_mse"])) > 2e-8 * max(1.0, abs(new_action_mse)):
                    raise ValueError(
                        f"Reconstructed one-step quality disagrees with worker metric: {ds}/{schedule}/f{frame}/{policy}/K{budget}",
                    )

                rows.append({
                    "dataset_id": ds, "scene_id": scene, "sequence_id": region_rows[0]["sequence_id"],
                    "state_schedule": schedule, "state_sha256": old["state_sha256"], "frame": frame,
                    "budget_regions": budget, "policy": policy,
                    "old_reference_action_ids": ";".join(map(str, old_ids)),
                    "new_reference_action_ids": ";".join(map(str, new_ids)),
                    "action_ids_equal": old_ids == new_ids,
                    "old_reference_action_rmse_scored_on_new_reference": old_action_new_ref_rmse,
                    "new_reference_action_rmse": float(new["quality_rmse"]),
                    "reuse_rmse_new_reference": float(new["reuse_rmse"]),
                    "new_reference_gain_mse_of_old_action": reuse_mse - old_action_new_ref_mse,
                    "new_reference_gain_mse_of_new_action": reuse_mse - new_action_mse,
                    "new_reference_oracle_regret_of_old_action_mse": old_action_new_ref_mse - float(new["oracle_rmse"]) ** 2,
                    "reference_spp": 512, "quality_scope": "one_step_common_cache_state"
                })

            # New LOSO FeaturePredictor action, selected from pre-decision features only.
            observation_rows = [
                RegionObservation(
                    int(r['region_id']),
                    int(float(r['cache_age'])),
                    float(r['motion_magnitude_mean']),
                    float(r['input_change_mean']),
                )
                for r in region_rows
            ]
            predictor = models[scene]
            selected = sorted(select_regions("FeaturePredictor", observation_rows, 8, np.random.default_rng(0), predictor))
            reuse_rows = new_metrics[(ds, schedule, frame, 8, "AgeMotion", 1)]
            reuse_mse = float(reuse_rows["reuse_rmse"]) ** 2
            gain_sum = sum(float(region_map[r]["gain_mse"]) * region_areas[r] for r in selected)
            pred_mse = reuse_mse - gain_sum / frame_pixels
            oracle = new_metrics[(ds, schedule, frame, 8, "ClairvoyantOracle", 1)]
            rows.append({
                "dataset_id": ds, "scene_id": scene, "sequence_id": region_rows[0]["sequence_id"],
                "state_schedule": schedule, "state_sha256": region_rows[0]["state_sha256"], "frame": frame,
                "budget_regions": 8, "policy": "FeaturePredictor_refit_LOSO_512SPP",
                "old_reference_action_ids": "", "new_reference_action_ids": ";".join(map(str, selected)),
                "action_ids_equal": "", "old_reference_action_rmse_scored_on_new_reference": "",
                "new_reference_action_rmse": float(np.sqrt(max(0.0, pred_mse))),
                "reuse_rmse_new_reference": float(reuse_rows["reuse_rmse"]),
                "new_reference_gain_mse_of_old_action": "",
                "new_reference_gain_mse_of_new_action": reuse_mse - pred_mse,
                "new_reference_oracle_regret_of_old_action_mse": pred_mse - float(oracle["oracle_rmse"]) ** 2,
                "reference_spp": 512
            })

    out_csv = OUT / "one_step_action_revalidation_512spp.csv"
    _write(out_csv, rows)
    summary_rows = []
    keys = sorted(
        {(r["scene_id"], r["sequence_id"], r["budget_regions"], r["policy"]) for r in rows if r["policy"] != "FeaturePredictor_refit_LOSO_512SPP"},
    )

    for scene, sequence, budget, policy in keys:
        subset = [r for r in rows if (r["scene_id"], r["sequence_id"], r["budget_regions"], r["policy"])
                  == (scene, sequence, budget, policy)]
        summary_rows.append({
            "scene_id": scene, "sequence_id": sequence, "budget_regions": budget,
            "policy": policy, "common_state_count": len(subset),
            "action_id_stability_count": sum(str(r["action_ids_equal"]).lower() == "true" for r in subset),
            "mean_old_action_rmse_on_new_reference": float(np.mean([float(r["old_reference_action_rmse_scored_on_new_reference"]) for r in subset])),
            "mean_new_action_rmse": float(np.mean([float(r["new_reference_action_rmse"]) for r in subset])),
            "mean_new_reference_oracle_regret_mse": float(np.mean([float(r["new_reference_oracle_regret_of_old_action_mse"]) for r in subset])),
            "reference_spp": 512
        })

    summary_csv = OUT / "one_step_trajectory_summary_512spp.csv"
    _write(summary_csv, summary_rows)
    result = {
        "status": "COMPLETE", "states": len(state_keys), "rows": len(rows),
        "trajectory_summary_rows": len(summary_rows), "csv": {str(p): impact._sha(p) for p in (out_csv, summary_csv)},
        "design_fingerprint": impact._locked()["design_fingerprint"],
    }
    impact._write_json(OUT / "summary.json", result)
    result["summary_sha256"] = impact._sha(OUT / "summary.json")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
