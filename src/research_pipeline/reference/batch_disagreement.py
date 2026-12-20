import csv
import json
from pathlib import Path

import numpy as np

from . import quality_sensitivity as sensitivity
from ..data.generation import read_exr_rgb
from ..denoising.native_runtime import read_pfm


def _local_source(value: str) -> Path:
    if str(value).startswith("@"):
        raise FileNotFoundError(
            "Historical source identity is provenance only; reference images are not distributed",
        )

    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (sensitivity.ROOT / candidate).resolve()

    if not resolved.is_relative_to(sensitivity.ROOT.resolve()):
        raise FileNotFoundError("Reference images are external and must be staged as explicit inputs")

    return resolved


def run() -> dict:
    OUT = sensitivity.OUT

    with (OUT / "source_manifest.csv").open(newline="", encoding="utf-8-sig") as f:
        source_rows = list(csv.DictReader(f))

    with (OUT / "saved_image_reference_sensitivity.csv").open(newline="", encoding="utf-8-sig") as f:
        scene_map = {r["dataset_id"]: r["scene_id"] for r in csv.DictReader(f)}

    grouped: dict[tuple[str, int], dict[str, dict]] = {}

    for row in source_rows:
        grouped.setdefault((str(row["dataset_id"]), int(row["frame"])), {})[str(row["role"])] = row

    out = []

    for (dataset, frame), refs in sorted(grouped.items()):
        required = {"old_A", "old_B", "old_mean", "new_A", "new_B", "new_mean"}

        if set(refs) != required:
            raise ValueError(f"Incomplete reference source set for {dataset}/f{frame}: {set(refs)}")

        new_mean_path = _local_source(refs["new_mean"]["path"]).resolve(strict=True)

        if sensitivity.sha(new_mean_path) != refs["new_mean"]["sha256"]:
            raise ValueError(f"Reference hash mismatch: {new_mean_path}")

        new_mean = read_pfm(new_mean_path).astype(np.float64)
        height, width = new_mean.shape[:2]
        arrays = {"new_mean": new_mean}

        for role, rec in refs.items():
            if role == "new_mean":
                continue

            path = _local_source(rec["path"]).resolve(strict=True)

            if sensitivity.sha(path) != rec["sha256"]:
                raise ValueError(f"Reference hash mismatch: {path}")

            value = read_pfm(path) if path.suffix.lower() == ".pfm" else read_exr_rgb(path, width, height)
            arrays[role] = value.astype(np.float64)

        shape = arrays["new_mean"].shape

        if any(x.shape != shape or not np.isfinite(x).all() for x in arrays.values()):
            raise ValueError(f"Reference batch shape/finite check failed for {dataset}/f{frame}")

        def rmse(a: str, b: str) -> float:
            return float(np.sqrt(np.mean((arrays[a] - arrays[b]) ** 2)))

        out.append({
            "dataset_id": dataset, "scene_id": scene_map[dataset],
            "frame": frame, "old_A_spp": 16, "old_B_spp": 16, "new_A_spp": 256, "new_B_spp": 256,
            "old_batch_disagreement_rmse": rmse("old_A", "old_B"),
            "new_batch_disagreement_rmse": rmse("new_A", "new_B"),
            "old_mean_vs_new_mean_rmse": rmse("old_mean", "new_mean"),
            "new_A_vs_combined_rmse": rmse("new_A", "new_mean"),
            "new_B_vs_combined_rmse": rmse("new_B", "new_mean"),
        })

    path = OUT / "reference_batch_disagreement.csv"

    sensitivity.write_csv(path, out)
    summary = {
        "status": "COMPLETE", "frames": len(out), "rows": len(out),
        "csv_path": str(path.resolve()), "csv_sha256": sensitivity.sha(path),
    }

    (OUT / "batch_disagreement_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
