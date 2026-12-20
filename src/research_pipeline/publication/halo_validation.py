import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/denoiser_comparison/halo_validation"
COMPARISONS = OUT / "halo_region_comparisons.csv"
SCENES = ("Arcade", "Bunny", "CornellBox")
EXPECTED_COUNTS = {"Arcade": 1800, "Bunny": 720, "CornellBox": 720}
SOURCE_ATTEMPTS = (
    "measurements/quality_limit_validation/arcade_camera_cut_independent_128spp_dev_camera_cut_64f_frames24_39_fixed_grid_v1/attempt_20261104T132749182241Z_743c7de2",
    "measurements/quality_limit_validation/arcade_lateral_pan_independent_128spp_dev_lateral_pan_64f_frames24_39_fixed_grid_v1/attempt_20261104T132850448222Z_f7fad7e9",
    "measurements/quality_limit_validation/bunny_camera_cut_independent_128spp_bunny_camera_cut_frames24_39_fixed_grid_v1/attempt_20261104T132950769068Z_d39e32d5",
    "measurements/quality_limit_validation/bunny_lateral_pan_independent_128spp_bunny_lateral_pan_frames24_39_fixed_grid_v1/attempt_20261104T133010952445Z_7cb43055",
    "measurements/quality_limit_validation/cornell_box_camera_cut_independent_128spp_cornell_box_camera_cut_frames24_39_fixed_grid_v1/attempt_20261104T133031247924Z_c62c5523",
    "measurements/quality_limit_validation/cornell_box_lateral_pan_independent_128spp_cornell_box_lateral_pan_frames24_39_fixed_grid_v1/attempt_20261104T133050877919Z_6693decb",
)


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict[str, str]]:
    return _shared_read_csv(path)


def import_archive(archive_root: Path) -> dict:
    source_root = archive_root / "results/denoising_independent_pilot_79f6192b19f8"
    rows = []
    sources = []
    worker_path = archive_root / "src/research_pipeline/candidate_coverage_worker.py"

    if not worker_path.is_file():
        raise FileNotFoundError(worker_path)

    worker_hash = sha256(worker_path)

    for relative_attempt in SOURCE_ATTEMPTS:
        path = source_root / relative_attempt / "quality_limit_halo_region_comparison.csv"

        if not path.is_file():
            raise FileNotFoundError(path)

        source_hash = sha256(path)
        summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
        recorded_hash = summary.get("artifact_sha256", {}).get(str(path.resolve()))

        if recorded_hash != source_hash:
            raise ValueError(f"Archived summary hash does not verify its comparison CSV: {path}")

        if summary.get("worker_sha256") != worker_hash:
            raise ValueError(f"Archived worker hash does not match the retained source: {path.parent}")

        source_rows = read_csv(path)

        if not source_rows:
            raise ValueError(f"Empty archived comparison file: {path}")

        for row in source_rows:
            row["source_archive_path"] = f"results/denoising_independent_pilot_79f6192b19f8/{relative_attempt}/quality_limit_halo_region_comparison.csv"
            row["source_csv_sha256"] = source_hash

        rows.extend(source_rows)
        sources.append({
            "path": f"results/denoising_independent_pilot_79f6192b19f8/{relative_attempt}/quality_limit_halo_region_comparison.csv",
            "rows": len(source_rows), "bytes": path.stat().st_size, "sha256": source_hash,
            "summary_sha256": sha256(path.parent / "summary.json"),
            "worker_sha256": worker_hash
        })

    expected_fields = set(rows[0])

    if any(set(row) != expected_fields for row in rows):
        raise ValueError("Archived comparison CSV schemas differ")

    destination = OUT / "halo_region_comparisons.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return {"sources": sources, "rows": len(rows), "sha256": sha256(destination), "bytes": destination.stat().st_size}


def analyze() -> tuple[list[dict], dict]:
    rows = read_csv(COMPARISONS)
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)

    for row in rows:
        scene = row["scene_id"]
        halo = int(row["halo_each_side_pixels"])

        if scene not in SCENES or halo not in (48, 96):
            raise ValueError(f"Unexpected scene/halo pair: {scene}/{halo}")

        grouped[(scene, halo)].append(row)

    summaries = []

    for scene in SCENES:
        for halo in (48, 96):
            subset = grouped[(scene, halo)]
            expected = EXPECTED_COUNTS[scene]

            if len(subset) != expected:
                raise ValueError(f"Expected {expected} {scene} halo-{halo} core-frame rows, found {len(subset)}")

            frames = sorted({int(row["frame"]) for row in subset})
            sequences = sorted({row["sequence_id"] for row in subset})
            widths = {int(row["boundary_band_width_pixels"]) for row in subset}

            if widths != {16}:
                raise ValueError(f"Expected 16-pixel boundary bands, found {widths} for {scene}/H{halo}")

            boundary_mean = sum(float(row["boundary_band_MSE"]) for row in subset) / len(subset)
            interior_mean = sum(float(row["interior_MSE"]) for row in subset) / len(subset)
            core_mean = sum(float(row["regional_vs_fullrun_MSE"]) for row in subset) / len(subset)
            boundary_pixels = 0
            interior_pixels = 0

            for row in subset:
                width = int(row["core_width"])
                height = int(row["core_height"])
                band = int(row["boundary_band_width_pixels"])
                core_area = width * height
                interior_area = max(0, width - 2 * band) * max(0, height - 2 * band)
                boundary_pixels += core_area - interior_area
                interior_pixels += interior_area

            summaries.append({
                "scene_id": scene,
                "halo_each_side_pixels": halo,
                "comparison_count": len(subset),
                "sequence_count": len(sequences),
                "sequence_ids": ";".join(sequences),
                "frame_count": len(frames),
                "frame_min": min(frames),
                "frame_max": max(frames),
                "boundary_band_width_pixels": 16,
                "boundary_pixel_count": boundary_pixels,
                "interior_pixel_count": interior_pixels,
                "mean_core_mse_unweighted_by_region_frame": format(core_mean, ".17g"),
                "mean_boundary_mse_unweighted_by_region_frame": format(boundary_mean, ".17g"),
                "mean_interior_mse_unweighted_by_region_frame": format(interior_mean, ".17g"),
                "boundary_to_interior_mse_ratio_unweighted_by_region_frame":
                    format(boundary_mean / interior_mean, ".17g") if interior_mean else "",
                "zero_core_mse_count": sum(float(row["regional_vs_fullrun_MSE"]) == 0.0 for row in subset),
                "nonzero_core_mse_count": sum(float(row["regional_vs_fullrun_MSE"]) != 0.0 for row in subset),
                "metric_source": "archived worker CSV fields; pixel differences were accumulated before CSV serialization",
            })

    by_halo_scene = defaultdict(int)

    for (scene, halo), subset in grouped.items():
        by_halo_scene[(scene, halo)] = len(subset)

    if len(rows) != 6480:
        raise ValueError(f"Expected 6,480 archived H48/H96 rows; found {len(rows)}")

    for scene in SCENES:
        for halo in (48, 96):
            if by_halo_scene[(scene, halo)] != EXPECTED_COUNTS[scene]:
                raise ValueError(f"Unexpected per-scene count for {scene}/H{halo}")

    if sum(row["zero_core_mse_count"] for row in summaries if row["halo_each_side_pixels"] == 96) != 3240:
        raise ValueError("The archived halo-96 records do not contain 3,240 exact zero MSE entries")

    if sum(row["nonzero_core_mse_count"] for row in summaries if row["halo_each_side_pixels"] == 48) != 3000:
        raise ValueError("The archived halo-48 records do not contain the reported 3,000 nonzero entries")

    details = {
        "comparison_rows": len(rows),
        "per_scene_halo_counts": {f"{scene}/H{halo}": by_halo_scene[(scene, halo)] for scene in SCENES for halo in (48, 96)},
        "halo_96_exact_zero_rows": sum(row["zero_core_mse_count"] for row in summaries if row["halo_each_side_pixels"] == 96),
        "halo_48_nonzero_rows": sum(row["nonzero_core_mse_count"] for row in summaries if row["halo_each_side_pixels"] == 48),
        "summary_rows": len(summaries),
    }
    return summaries, details


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify archived regional OIDN halo comparison records.")
    parser.add_argument("--import-archive-root", type=Path,
        help="Optional archive root containing results/denoising_independent_pilot_79f6192b19f8.")
    args = parser.parse_args()
    imported = (
        import_archive(args.import_archive_root.expanduser().resolve())
        if args.import_archive_root
        else None
    )
    summaries, details = analyze()
    summary_path = OUT / "halo_validation_scene_summary.csv"

    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    provenance = {
        "schema": "archived_halo_validation_evidence_v1",
        "source_campaign": "denoising_independent_pilot_79f6192b19f8 quality_limit_validation",
        "source_attempts": SOURCE_ATTEMPTS,
        "source_worker": {
            "archive_relative_path": "src/research_pipeline/candidate_coverage_worker.py",
            "sha256": "3cfed0862df281583b6625f986b5dae7b3d9fea15ac22a0a35427bba625f6fae",
            "metric": "diff = regional_core.astype(float64) - full_core.astype(float64); per_pixel = mean(diff*diff, axis=RGB, float64); MSE = mean(per_pixel, float64)",
            "acceptance_tolerance": "none; archived CSV stores the unrounded computed floating-point MSE",
            "explicit_pixelwise_or_bytewise_equality_test": False,
        },
        "verification": details,
        "comparison_table": {"path": "halo_region_comparisons.csv", "rows": 6480, "bytes": COMPARISONS.stat().st_size, "sha256": sha256(COMPARISONS)},
        "summary_table": {"path": "halo_validation_scene_summary.csv", "rows": len(summaries), "bytes": summary_path.stat().st_size, "sha256": sha256(summary_path)},
    }

    if imported:
        provenance["imported_source_manifest"] = imported

    provenance_path = OUT / "validation_manifest.json"

    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "verification": details, "scene_summaries": summaries,
        "comparison_csv_sha256": sha256(COMPARISONS), "provenance": provenance_path.as_posix()
    },
        indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
