import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..publication.paths import resolve_packet_path
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/reference_512spp/oracle_revalidation_512spp_20261114"
REPORTS = ROOT / "runs/reference_512spp/reports"
OLD_SOURCE_PACKAGE_PATH = "oracle/tables/historical/denoiser_matched_selection_results.csv"
NEW = OUT / "tables/full_grid_matched_actions_512spp.csv"
CROSS = OUT / "tables/cross_reference_oracle_512spp.csv"


def _old_source_path() -> Path:

    return resolve_packet_path(OLD_SOURCE_PACKAGE_PATH)


REF_MAP = {
    "mean_128spp": "reference_combined_512spp",
    "seed_a_64spp": "reference_A_256spp",
    "seed_b_64spp": "reference_B_256spp",
}


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict[str, str]]:
    return _shared_read_csv(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError(f"Refusing to write an empty analytical table: {path}")

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict, key: str) -> float:
    return float(row[key])


def avg(values: list[float]) -> float:
    if not values:
        raise ValueError("Empty aggregation")

    return sum(values) / len(values)


def action_set(value: str) -> set[int]:
    return {int(v) for v in value.split(";") if v.strip()}


def grouped(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)

    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)

    return out


def analyze() -> dict:
    aggregate_manifest = json.loads(
        (OUT / "oracle512_grid_aggregate.json").read_text(encoding="utf-8")
    )

    if (
        aggregate_manifest.get("status") != "COMPLETE"
        or aggregate_manifest.get("matched_rows") != 58320
    ):
        raise RuntimeError("A complete, exact 58,320-row oracle grid is required")

    old_source = _old_source_path()
    old_rows, new_rows, cross_rows = (
        read_csv(old_source),
        read_csv(NEW),
        read_csv(CROSS),
    )

    if (
        len(old_rows) != 58320
        or len(new_rows) != 58320
        or len(cross_rows) != 4860
    ):
        raise RuntimeError(
            f"Unexpected source/output row counts: {len(old_rows)}, {len(new_rows)}, {len(cross_rows)}"
        )

    join_keys = (
        "dataset_id",
        "state_schedule",
        "state_sha256",
        "frame",
        "reference_variant",
        "coverage_set",
        "budget_regions",
        "selection_source",
    )
    old_lookup = {}

    for row in old_rows:
        key = tuple(
            REF_MAP.get(row[k], row[k])
            if k == "reference_variant"
            else str(row[k])
            for k in join_keys
        )

        if key in old_lookup:
            raise RuntimeError(f"Duplicate historical oracle-grid key: {key}")

        old_lookup[key] = row

    new_lookup = {}

    for row in new_rows:
        key = tuple(str(row[k]) for k in join_keys)

        if key in new_lookup:
            raise RuntimeError(f"Duplicate rebuilt oracle-grid key: {key}")

        new_lookup[key] = row

    if set(old_lookup) != set(new_lookup):
        missing = len(set(old_lookup) - set(new_lookup))
        extra = len(set(new_lookup) - set(old_lookup))
        raise RuntimeError(f"The old and rebuilt factorial keys differ: missing={missing}, extra={extra}")

    online = {"Age", "Motion", "AgeMotion", "FeaturePredictor"}
    selection_checks = defaultdict(lambda: {"n": 0, "same": 0})

    for key, old in old_lookup.items():
        new = new_lookup[key]

        if old["selection_source"] in online:
            metric = selection_checks[(old["selection_source"], old["reference_variant"])]
            metric["n"] += 1
            metric["same"] += int(
                action_set(old["selected_region_ids"])
                == action_set(new["selected_region_ids"])
            )

    # Preserve the source study's one-step, full-grid K=8 scene aggregation.
    focus = [
        r
        for r in new_rows
        if r["reference_variant"] == "reference_combined_512spp"
           and r["coverage_set"] == "full_grid"
           and int(r["budget_regions"]) == 8
    ]
    old_focus = [
        r
        for r in old_rows
        if r["reference_variant"] == "mean_128spp"
           and r["coverage_set"] == "full_grid"
           and int(r["budget_regions"]) == 8
    ]
    sources = [
        "PerfectRepairOracle",
        "FullRUNPatchOracle",
        "RegionalOIDN48Oracle",
        "RegionalOIDN96Oracle",
        "AgeMotion",
        "FeaturePredictor",
    ]
    scene_rows = []

    for scene in ("Arcade", "Bunny", "CornellBox"):
        new_scene = [r for r in focus if r["scene_id"] == scene]
        old_scene = [r for r in old_focus if r["scene_id"] == scene]
        reuse = avg([f(r, "E_REUSE_MSE") for r in new_scene])
        old_reuse = avg([f(r, "E_REUSE_MSE") for r in old_scene])

        for source in sources:
            nsrc = [r for r in new_scene if r["selection_source"] == source]
            osrc = [r for r in old_scene if r["selection_source"] == source]
            # The relevant quality target for this source is the selected-set regional h48 output.
            new_mse = avg([f(r, "E_REGIONAL_48_MSE") for r in nsrc])
            old_mse = avg([f(r, "E_REGIONAL_48_MSE") for r in osrc])
            scene_rows.append({
                "scene_id": scene,
                "cohort": "original three-scene one-step grid",
                "reference_variant": "512-SPP combined" if nsrc else "",
                "selection_source": source,
                "budget_regions": 8,
                "coverage_set": "full_grid",
                "cache_state_n": len(nsrc),
                "reference_512_REUSE_MSE_mean": reuse,
                "reference_512_selected_regional_MSE_mean": new_mse,
                "reference_512_gain_MSE": reuse - new_mse,
                "reference_512_gain_percent_of_REUSE": (
                    (reuse - new_mse) / reuse * 100 if reuse else None
                ),
                "historical_32_nominal_REUSE_MSE_mean": old_reuse,
                "historical_32_nominal_selected_regional_MSE_mean": old_mse,
                "historical_32_nominal_gain_MSE": old_reuse - old_mse,
                "historical_32_nominal_gain_percent_of_REUSE": (
                    (old_reuse - old_mse) / old_reuse * 100 if old_reuse else None
                ),
                "regional_delta_512_minus_historical_32_nominal_MSE": new_mse - old_mse,
            })

    scene_csv = OUT / "tables/scene_k8_canonical_vs_historical.csv"

    write_csv(scene_csv, scene_rows)

    # Canonical K=8 oracle selection stability against each individual 256-SPP batch.
    selection_by_state = {}

    for row in new_rows:
        if (
            row["coverage_set"] == "full_grid"
            and int(row["budget_regions"]) == 8
            and row["selection_source"] == "RegionalOIDN48Oracle"
        ):
            key = (row["dataset_id"], row["state_schedule"], row["state_sha256"], row["frame"])
            selection_by_state[(key, row["reference_variant"])] = action_set(row["selected_region_ids"])

    stability_rows = []

    for (state_key, ref_id), selected in selection_by_state.items():
        for other_id in ("reference_combined_512spp", "reference_A_256spp", "reference_B_256spp"):
            if ref_id >= other_id:
                continue

            other = selection_by_state.get((state_key, other_id))

            if other is None:
                continue

            union = selected | other
            stability_rows.append({
                "dataset_id": state_key[0],
                "state_schedule": state_key[1],
                "state_sha256": state_key[2],
                "frame": state_key[3],
                "budget_regions": 8,
                "coverage_set": "full_grid",
                "selection_a": ref_id,
                "selection_b": other_id,
                "selection_a_n": len(selected),
                "selection_b_n": len(other),
                "jaccard": len(selected & other) / len(union) if union else 1.0,
                "exact_match": selected == other,
            })

    stability_csv = OUT / "tables/oracle_selection_stability_512spp.csv"

    write_csv(stability_csv, stability_rows)

    cross_summary = []

    for (scene, direction, budget, coverage), group in grouped(
        cross_rows,
        ("scene_id", "selection_reference", "budget_regions", "coverage_set"),
    ).items():
        cross_summary.append({
            "scene_id": scene,
            "selection_reference": direction,
            "evaluation_reference": (
                "reference_B_256spp"
                if direction == "reference_A_256spp"
                else "reference_A_256spp"
            ),
            "budget_regions": int(budget),
            "coverage_set": coverage,
            "state_context_n": len(group),
            "transfer_gain_fraction_mean": avg(
                [float(r["gain_fraction_of_evaluation_REUSE"]) for r in group]
            ),
            "same_eval_reference_oracle_gain_fraction_mean": avg(
                [
                    float(r["local_oracle_gain_fraction_of_evaluation_REUSE"])
                    for r in group
                ]
            ),
            "selection_regret_MSE_mean": avg([f(r, "selection_regret_MSE") for r in group]),
            "selection_jaccard_mean": avg(
                [f(r, "selection_jaccard_vs_eval_local_oracle") for r in group]
            ),
        })

    cross_summary_csv = OUT / "tables/cross_reference_oracle_summary.csv"

    write_csv(cross_summary_csv, cross_summary)

    # Check the exact fixed-action identity over every row and both halo values.
    max_identity = max(
        max(f(r, "identity_residual_48"), f(r, "identity_residual_96"))
        for r in new_rows
    )
    online_selection_summary = [
        {
            "selection_source": p,
            "historical_reference_variant": r,
            "cells": d["n"],
            "same_selected_set_cells": d["same"],
            "same_selected_set_fraction": (
                d["same"] / d["n"] if d["n"] else None
            ),
        }
        for (p, r), d in sorted(selection_checks.items())
    ]

    invariant_rows = []

    for (policy, _historical_ref), d in sorted(selection_checks.items()):
        invariant_rows.append({
            "selection_source": policy,
            "cells": d["n"],
            "same_selected_set_cells": d["same"],
            "different_selected_set_cells": d["n"] - d["same"],
            "same_fraction": d["same"] / d["n"] if d["n"] else None,
        })

    invariant_csv = OUT / "tables/online_policy_selection_reference_invariance.csv"

    write_csv(invariant_csv, invariant_rows)

    manifest_paths = [
        NEW,
        CROSS,
        scene_csv,
        stability_csv,
        cross_summary_csv,
        invariant_csv,
        OUT / "oracle512_grid_aggregate.json",
    ]
    result = {
        "schema": "oracle512_analysis_v1",
        "status": "COMPLETE",
        "historical_rows": len(old_rows),
        "new_rows": len(new_rows),
        "cross_reference_rows": len(cross_rows),
        "matched_factorial_keys": len(new_lookup),
        "max_fixed_action_identity_residual": max_identity,
        "online_selection_reference_invariance": online_selection_summary,
        "scene_summary_rows": len(scene_rows),
        "oracle_selection_stability_rows": len(stability_rows),
        "cross_reference_summary_rows": len(cross_summary),
        "reference_coverage_map": {
            "generated_separately": True,
            "required_inputs": "external 512-SPP reference images",
        },
        "outputs": {str(p.relative_to(ROOT)): sha256(p) for p in manifest_paths},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (OUT / "oracle512_analysis_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, ensure_ascii=False))
