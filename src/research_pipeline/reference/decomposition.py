import json
from pathlib import Path

import numpy as np

from . import impact_revalidation as impact
from ..core.io import read_json, sha256_file, write_json

from ..publication.paths import resolve_packet_path


ROOT = impact.ROOT
NEW = impact.OUT
OUT = NEW / "oracle_revalidation"
ORIGINAL_MATCHED_PACKAGE_PATH = "oracle/tables/historical/denoiser_matched_selection_results.csv"


def _rows(path: Path) -> list[dict]:
    return impact.read_csv(path)


def _ids(value: str) -> list[int]:
    return sorted(int(x) for x in str(value).replace(",", ";").split(";") if x.strip())


def run() -> dict:
    impact.locked_design()
    original_matched_path = resolve_packet_path(ORIGINAL_MATCHED_PACKAGE_PATH)

    state = impact.read_state()
    original_scenes = {"Arcade", "Bunny", "CornellBox"}

    labels: dict[str, dict] = {}
    old_jobs: dict[str, dict] = {}
    dedup_sources: set[tuple[str, str]] = set()
    for key, unit in state["units"].items():
        if not key.startswith("oracle_labels:") or unit.get("status") != "COMPLETE":
            continue

        src = unit["source"]
        ds, scene = str(src["dataset_id"]), str(src["scene_id"])
        if scene not in original_scenes:
            continue

        source_hash = sha256_file(Path(src["source_csv"]))
        dedup = (ds, source_hash)
        if dedup in dedup_sources:
            continue

        dedup_sources.add(dedup)
        result_dir = Path(unit["result"]["summary_path"]).parent
        labels[ds] = {
            "source": src,
            "regions": _rows(result_dir / "oracle_state_regions.csv"),
            "metrics": _rows(result_dir / "oracle_state_metrics.csv"),
        }
        old_jobs[ds] = read_json(Path(src["job_path"]))

    if len(labels) != 6:
        raise RuntimeError(f"Expected six unique source trajectories in original cohort, found {len(labels)}")

    old_selection_rows = [
        r for r in _rows(original_matched_path)
        if r.get("validity") == "VALIDATED_REFERENCE"
           and r.get("coverage_set") == "original"
           and r.get("reference_variant") == "mean_128spp"
           and r.get("selection_source") == "PerfectRepairOracle"
           and int(r["budget_regions"]) == 8
    ]

    old_actions: dict[tuple[str, str, int], dict] = {}
    for r in old_selection_rows:
        k = (str(r["dataset_id"]), str(r["state_schedule"]), int(r["frame"]))

        # PerfectRepairOracle can leave slots unused when the archived action
        # generator found fewer positive-gain candidate cores; retain its exact
        # stored action rather than fabricating a K-sized set.
        ids = _ids(r["selected_region_ids"])
        if len(ids) > 8:
            raise ValueError(f"Archived action exceeds K=8: {k} -> {ids}")

        action_record = {"ids": ids, "stored_count": int(r["selected_region_count"]), "candidate_count": int(r["candidate_region_count"])}
        if len(ids) != action_record["stored_count"]:
            raise ValueError(f"Archived ID list/count mismatch for {k}: {action_record}")

        if k in old_actions and old_actions[k] != action_record:
            raise ValueError(f"Conflicting historical fixed action A for {k}")

        old_actions[k] = action_record

    region_lookup: dict[tuple[str, str, int], dict[int, dict]] = {}
    metric_lookup: dict[tuple[str, str, int, int, str], dict] = {}
    geometry: dict[str, dict[int, int]] = {}
    image_pixels: dict[str, int] = {}
    for ds, item in labels.items():
        job = old_jobs[ds]
        w, h = map(int, job["resolution"])
        image_pixels[ds] = w * h

        geometry[ds] = {int(r["region_id"]): int(r["core_rect"][2]) * int(r["core_rect"][3]) for r in job["regions"]}
        for r in item["regions"]:
            k = (ds, str(r["state_schedule"]), int(r["frame"]))
            region_lookup.setdefault(k, {})[int(r["region_id"])] = r

        for r in item["metrics"]:
            if int(r["replicate"]) == 1:
                k = (ds, str(r["state_schedule"]), int(r["frame"]), int(r["budget_regions"]), str(r["policy"]))
                metric_lookup[k] = r

    if len(old_actions) != 270:
        raise RuntimeError(f"Expected 270 archived matched states, found {len(old_actions)}")

    output = []
    for (ds, schedule, frame), action in sorted(old_actions.items()):
        selected = action["ids"]
        rmap = region_lookup[(ds, schedule, frame)]

        if not set(selected) <= set(rmap):
            raise ValueError(f"Historical action references a missing candidate: {ds}/{schedule}/{frame}")

        base = metric_lookup[(ds, schedule, frame, 8, "AgeMotion")]
        e_reuse = float(base["reuse_rmse"]) ** 2
        total = image_pixels[ds]
        a_reuse = sum(float(rmap[i]["reuse_mse"]) * geometry[ds][i] for i in selected) / total
        a_run = sum(float(rmap[i]["run_mse"]) * geometry[ds][i] for i in selected) / total
        a_regional = sum((float(rmap[i]["reuse_mse"]) - float(rmap[i]["gain_mse"])) * geometry[ds][i] for i in selected) / total

        e_perfect = e_reuse - a_reuse
        e_fullpatch = e_reuse - a_reuse + a_run
        e_regional = e_reuse - a_reuse + a_regional
        d_denoiser = e_fullpatch - e_perfect
        d_regional = e_regional - e_fullpatch
        d_total = e_regional - e_perfect
        identity_residual = d_total - d_denoiser - d_regional

        if abs(identity_residual) > 5e-12 * max(1.0, abs(d_total)):
            raise ValueError(
                f"Fixed-A decomposition identity failed for {ds}/{schedule}/{frame}: {identity_residual}",
            )

        worker_oracle = metric_lookup[(ds, schedule, frame, 8, "ClairvoyantOracle")]
        oracle_mse = float(worker_oracle["oracle_rmse"]) ** 2
        output.append({
            "dataset_id": ds, "scene_id": str(base["scene_id"]), "sequence_id": str(base["sequence_id"]),
            "state_schedule": schedule, "state_sha256": str(base["state_sha256"]), "frame": frame,
            "selected_action_provenance": "historical 32-nominal-SPP PerfectRepairOracle; held fixed",
            "selected_region_ids_A": ";".join(map(str, selected)), "budget_regions": 8,
            "selected_region_count_A": action["stored_count"],
            "candidate_region_count": action["candidate_count"],
            "reference_spp": 512, "E_REUSE_MSE": e_reuse, "E_PERFECT_MSE_A": e_perfect,
            "E_FULLPATCH_MSE_A": e_fullpatch, "E_REGIONAL_MSE_A": e_regional,
            "D_DENOISER_A": d_denoiser, "D_REGIONAL_A": d_regional, "D_TOTAL_A": d_total,
            "identity_residual": identity_residual,
            "new_reference_regional_oracle_MSE": oracle_mse,
            "old_A_selection_regret_vs_new_reference_oracle_MSE": e_regional - oracle_mse,
            "perfect_repair_gain_fraction_of_reuse": a_reuse / e_reuse if e_reuse else None,
            "regional_gain_fraction_of_reuse": (e_reuse - e_regional) / e_reuse if e_reuse else None,
            "area_weighting": "pixel-weighted global linear-HDR MSE; candidate core area / full frame pixels",
        })

    output_csv = OUT / "fixed_action_decomposition_512spp.csv"
    impact.write_csv(output_csv, output)
    summary = []

    for scene in sorted({str(r["scene_id"]) for r in output}):
        rows = [r for r in output if r["scene_id"] == scene]
        means: dict[str, float] = {k: float(np.mean([float(r[k]) for r in rows])) for k in(
            "E_REUSE_MSE", "E_PERFECT_MSE_A", "E_FULLPATCH_MSE_A", "E_REGIONAL_MSE_A",
            "D_DENOISER_A", "D_REGIONAL_A", "D_TOTAL_A", "new_reference_regional_oracle_MSE"
        )}
        summary.append({
            "scene_id": scene,
            **means,
            "state_count": len(rows),
            "mean_identity_residual_abs": float(np.mean([abs(float(r["identity_residual"])) for r in rows])),
            "max_identity_residual_abs": max(abs(float(r["identity_residual"])) for r in rows),
            "perfect_repair_gain_fraction_of_mean_reuse": 1.0 - means["E_PERFECT_MSE_A"] / means["E_REUSE_MSE"],
            "regional_gain_fraction_of_mean_reuse": 1.0 - means["E_REGIONAL_MSE_A"] / means["E_REUSE_MSE"],
        })

    summary_csv = OUT / "fixed_action_decomposition_scene_summary_512spp.csv"
    impact.write_csv(summary_csv, summary)
    result = {
        "status": "COMPLETE", "source_rows": len(output), "shared_states": len(old_actions),
        "scene_summary_rows": len(summary), "csv_sha256": sha256_file(output_csv),
        "summary_csv_sha256": sha256_file(summary_csv),
    }
    write_json(OUT / "fixed_action_decomposition_summary.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
