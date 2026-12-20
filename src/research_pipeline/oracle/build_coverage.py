import csv
import argparse
import json
from collections import Counter
from pathlib import Path

from ..publication.paths import resolve_packet_path
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "runs/reference_512spp/oracle_revalidation_512spp_20261114/coverage"
REFERENCE_EXPERIMENT = ROOT / "results/reference_512spp"


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict[str, str]]:
    return _shared_read_csv(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])

        if rows:
            w.writeheader()
            w.writerows(rows)


def build(reference_root: Path) -> dict:
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    original_rows = read_csv(resolve_packet_path("oracle/tables/historical/candidate_coverage_cache_states.csv"))
    matched_rows = read_csv(resolve_packet_path("oracle/tables/historical/denoiser_matched_selection_results.csv"))
    refmap = json.loads((REFERENCE_EXPERIMENT / "reference_frame_map.json").read_text(encoding="utf-8"))
    reference_root = reference_root.expanduser().resolve(strict=True)

    if len(original_rows) != 270:
        raise RuntimeError(f"Expected 270 original cache-state records, found {len(original_rows)}")

    if len(matched_rows) != 58320:
        raise RuntimeError(f"Expected 58,320 original matched-action records, found {len(matched_rows)}")

    map_rows = []
    missing = []
    scene_counts = Counter()
    camera_state_ids: set[str] = set()

    for cache in original_rows:
        ds = cache["dataset_id"]
        frame = str(int(cache["frame"]))
        scene = cache["scene_id"]
        seq = cache["sequence_id"]
        frame_item = refmap.get("datasets", {}).get(ds, {}).get(frame)

        if not frame_item:
            missing.append({
                "dataset_id": ds, "sequence_id": seq, "frame": frame,
                "state_schedule": cache["state_schedule"], "reason": "no dataset/frame reference map entry"
            })
            continue

        state_id = str(frame_item["state_id"])
        camera_state_ids.add(state_id)
        state_dir = reference_root / state_id
        entries = {
            "combined": state_dir / "reference_combined_512spp.pfm",
            "a": state_dir / "reference_A_256spp.pfm",
            "b": state_dir / "reference_B_256spp.pfm",
        }
        expected_hash = str(frame_item["reference_sha256"])
        ok = True
        hashes = {}

        for role, path in entries.items():
            if not path.is_file():
                ok = False
                hashes[role] = "MISSING"
            else:
                hashes[role] = sha256(path)

        if hashes.get("combined") != expected_hash:
            ok = False

        if any(v in ("MISSING",) for v in hashes.values()):
            ok = False

        scene_counts[scene] += 1
        map_rows.append({
            "dataset_id": ds, "scene_id": scene, "sequence_id": seq, "frame": frame,
            "state_schedule": cache["state_schedule"], "cache_sha256": cache["cache_sha256"],
            "cache_match": cache["cache_match"], "reference_state_id": state_id,
            "reference_nominal_spp": frame_item["combined_spp"],
            "reference_combined_path": str(entries["combined"]),
            "reference_combined_expected_sha256": expected_hash,
            "reference_combined_actual_sha256": hashes.get("combined"),
            "reference_a_path": str(entries["a"]), "reference_a_sha256": hashes.get("a"),
            "reference_b_path": str(entries["b"]), "reference_b_sha256": hashes.get("b"),
            "reference_files_present_and_verified": ok,
            "cache_state_is_distinct_from_reference_state": True,
        })

        if not ok:
            missing.append({
                "dataset_id": ds, "sequence_id": seq, "frame": frame,
                "state_schedule": cache["state_schedule"], "reason": "reference file absent or SHA mismatch"
            })

    if len(map_rows) + len(missing) != 270:
        raise RuntimeError("Coverage map did not account for every source cache state")

    # Distinct one-step rows are a factorial grid over the source cache states,
    # not 58,320 independently rendered images.
    dimensions = {}

    for key in ("state_schedule", "frame", "reference_variant", "coverage_set", "budget_regions", "selection_source"):
        dimensions[key] = len(set(row[key] for row in matched_rows))

    if set(dimensions.values()) != {3, 15, 8}:
        # This check is intentionally explicit below; the dimensions are 3,15,3,3,3,8.
        expected = {
            "state_schedule": 3, "frame": 15, "reference_variant": 3,
            "coverage_set": 3, "budget_regions": 3, "selection_source": 8
        }

        if dimensions != expected:
            raise RuntimeError(f"Unexpected original matched-grid dimensions: {dimensions}")

    expected_product = 270 * 3 * 3 * 3 * 8

    if expected_product != len(matched_rows):
        raise RuntimeError(
            f"Original factorial grid dimensions imply {expected_product}, not {len(matched_rows)}",
        )

    write_csv(EXPERIMENT / "original_cache_state_reference_coverage.csv", map_rows)

    write_csv(EXPERIMENT / "original_cache_state_reference_gaps.csv", missing)
    summary = {
        "schema": "original_oracle_reference_coverage_v1",
        "source_experiment_id": "denoising_independent_pilot_79f6192b19f8",
        "reference_experiment_id": "denoising_reference_revalidation_20261113",
        "source_cache_state_records": len(original_rows),
        "source_matched_action_rows": len(matched_rows),
        "unique_cache_content_hashes": len({r["cache_sha256"] for r in original_rows}),
        "unique_dataset_frame_inputs": len({(r["dataset_id"], r["frame"]) for r in original_rows}),
        "unique_reference_camera_states_used": len(camera_state_ids),
        'unique_reference_camera_states_present_in_full_map': len(
            {
                str(frame_item['state_id'])
                for dataset_frames in refmap.get('datasets', {}).values()
                for frame_item in dataset_frames.values()
            }
        ),
        "mapped_cache_state_records": len(map_rows),
        "valid_reference_assignments": sum(r["reference_files_present_and_verified"] for r in map_rows),
        "missing_or_invalid_assignments": len(missing),
        "cache_state_records_by_scene": dict(scene_counts),
        "original_grid_dimensions": dimensions,
        "original_grid_expected_product": expected_product,
        "candidate_inference_reuse_plan": {
            "input_dataset_frames_after_seed_frame": 90,
            "unique_input_camera_time_states": len({(r["dataset_id"], r["frame"]) for r in original_rows}),
            "full_grid_core_inferences_per_frame": 60 * 30 + 24 * 60,
            "regional_halo_variants": [48, 96],
            "unique_regional_core_outputs_estimate": (60 * 30 + 24 * 60) * 2,
            "fullrun_frame_outputs_required": len({(r["dataset_id"], r["frame"]) for r in original_rows}),
        },
        "status": "COVERAGE_COMPLETE" if not missing and len(map_rows) == 270 else "COVERAGE_INCOMPLETE",
    }

    (EXPERIMENT / "original_cache_state_reference_coverage.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Map archived cache states to explicitly supplied reference images.",
    )
    parser.add_argument("--reference-root", type=Path, required=True,
        help="Directory containing one subdirectory per reference state ID.")
    args = parser.parse_args(argv)

    print(json.dumps(build(args.reference_root), indent=2))


if __name__ == "__main__":
    main()
