import csv
import json
from pathlib import Path

import numpy as np

from ..data.generation import read_exr_rgb
from ..denoising.hdr_flip import evaluate_hdr_flip
from ..analysis.metrics import image_metrics
from ..denoising.native_runtime import read_pfm
from ..core.io import sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "runs/targeted_diagnostics/denoising_targeted_robustness_20261112"
NEW_ROOT = ROOT / "results/reference_512spp"
OUT = ROOT / "runs/reference_512spp/dependent_experiments/reference_sensitivity"


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run() -> dict:
    provenance_path = EXPERIMENT / "analysis/reference_sensitivity_provenance.json"
    provenance = read_json(provenance_path)
    frame_map_path = NEW_ROOT / "reference_frame_map.json"
    frame_map = read_json(frame_map_path)
    records = provenance["sources"]
    samples: dict[tuple[str, int], dict[str, dict]] = {}
    ref_meta: dict[tuple[str, int], dict] = {}

    for row in records:
        key = (str(row["dataset_id"]), int(row["frame"]))

        if row.get("method") in {"FullRUN", "AgeMotion", "FeaturePredictor"}:
            samples.setdefault(key, {})[str(row["method"])] = row

        if row.get("reference_provenance"):
            ref_meta[key] = json.loads(row["reference_provenance"])

    if len(samples) != 12 or any(set(v) != {"FullRUN", "AgeMotion", "FeaturePredictor"} for v in samples.values()):
        raise ValueError("Expected 12 preselected frames with all three hash-verified saved denoiser images")

    if set(samples) != set(ref_meta):
        raise ValueError("Saved sample and legacy reference provenance frame keys differ")

    metric_rows, pair_rows, source_rows = [], [], []

    for dataset_id, frame in sorted(samples):
        key = (dataset_id, frame)
        old = ref_meta[key]
        refs: dict[str, tuple[np.ndarray, int, Path, str]] = {}
        old_paths = old["path"]
        old_hashes = old["sha256"]
        old_mean_path = Path(old_paths["original_combined_actual_32spp"]).resolve(strict=True)
        old_mean_digest = old_hashes["original_combined_actual_32spp"]

        if sha(old_mean_path) != old_mean_digest:
            raise ValueError(f"Historical reference hash mismatch: {old_mean_path}")

        old_mean = read_pfm(old_mean_path)
        old_height, old_width = old_mean.shape[:2]

        for label, name, spp in (
                ("old_A", "original_A_actual_16spp", 16),
                ("old_B", "original_B_actual_16spp", 16),
                ("old_mean", "original_combined_actual_32spp", 32)
        ):
            path = Path(old_paths[name]).resolve(strict=True)
            expected = old_hashes[name]

            if sha(path) != expected:
                raise ValueError(f"Historical reference hash mismatch: {path}")

            array = (old_mean if label == "old_mean" else
                     read_pfm(path) if path.suffix.lower() == ".pfm" else
                     read_exr_rgb(path, old_width, old_height))
            refs[label] = (array, spp, path, expected)

        mapped = frame_map["datasets"][dataset_id][str(frame)]
        state_dir = NEW_ROOT / "references" / mapped["state_id"]

        for label, filename, spp in (
                ("new_A", "reference_A_256spp.pfm", 256),
                ("new_B", "reference_B_256spp.pfm", 256),
                ("new_mean", "reference_combined_512spp.pfm", 512)
        ):
            path = state_dir / filename
            expected = sha(path)
            array = read_pfm(path)
            refs[label] = (array, spp, path, expected)

        shape = next(iter(refs.values()))[0].shape

        for cond, (ref, ref_spp, path, digest) in refs.items():
            if ref.shape != shape or not np.isfinite(ref).all() or float(np.min(ref)) < 0:
                raise ValueError(f"Invalid/misaligned {cond} reference {path}")

            source_rows.append(
                {"dataset_id": dataset_id, "frame": frame, "role": cond, "path": str(path), "sha256": digest, "actual_spp": ref_spp},
            )

        methods = {}

        for method, item in samples[key].items():
            image_path = Path(item["image_path"]).resolve(strict=True)

            if sha(image_path) != item["image_sha256"]:
                raise ValueError(f"Saved denoised image hash mismatch: {image_path}")

            image = read_pfm(image_path)

            if image.shape != shape or not np.isfinite(image).all() or float(np.min(image)) < 0:
                raise ValueError(f"Invalid/misaligned saved denoiser output {image_path}")

            methods[method] = image

        flip_params = evaluate_hdr_flip(refs["new_mean"][0], refs["new_mean"][0], ppd=67.0)["parameters"]

        for condition, (reference, spp, path, digest) in refs.items():
            for method, image in methods.items():
                q = image_metrics(image, reference)
                flip = evaluate_hdr_flip(reference, image, ppd=67.0, parameters=flip_params)
                metric_rows.append({
                    "dataset_id": dataset_id, "frame": frame,
                    "scene_id": next(r["scene_id"] for r in records if r.get("dataset_id") == dataset_id),
                    "method": method, "reference_condition": condition, "reference_spp_actual": spp,
                    "rmse": q["rmse"], "mse": q["mse"], "hdr_flip_mean": flip["mean"],
                    "hdr_flip_exposure_anchor": "new_mean_512spp", "hdr_flip_ppd": 67,
                    "hdr_flip_tone_mapper": "ACES", "reference_sha256": digest,
                    "denoised_image_sha256": samples[key][method]["image_sha256"]
                })

        by_key = {(r["reference_condition"], r["method"]): r for r in metric_rows
                  if r["dataset_id"] == dataset_id and int(r["frame"]) == frame}

        for condition in refs:
            for method, baseline in (
                    ("AgeMotion", "FullRUN"), ("FeaturePredictor", "FullRUN"),
                    ("FeaturePredictor", "AgeMotion")
            ):
                a, b = by_key[(condition, method)], by_key[(condition, baseline)]
                pair_rows.append({
                    "dataset_id": dataset_id, "frame": frame,
                    "scene_id": a["scene_id"], "reference_condition": condition,
                    "method": method, "baseline": baseline,
                    "delta_rmse_method_minus_baseline": a["rmse"] - b["rmse"],
                    "delta_hdr_flip_method_minus_baseline": a["hdr_flip_mean"] - b["hdr_flip_mean"],
                    "rmse_better": a["rmse"] < b["rmse"], "hdr_flip_better": a["hdr_flip_mean"] < b["hdr_flip_mean"]
                })

    metric_path = OUT / "saved_image_reference_sensitivity.csv"
    pair_path = OUT / "paired_method_reference_sensitivity.csv"
    source_path = OUT / "source_manifest.csv"

    write_csv(metric_path, metric_rows)

    write_csv(pair_path, pair_rows)

    write_csv(source_path, source_rows)
    result = {
        "status": "COMPLETE", "sample_frames": len(samples), "saved_denoiser_images": sum(len(v) for v in samples.values()),
        "metric_rows": len(metric_rows), "pair_rows": len(pair_rows),
        "reference_conditions": ["old_A_16spp", "old_B_16spp", "old_mean_32spp", "new_A_256spp", "new_B_256spp", "new_mean_512spp"],
        "metrics": {
            p.name: {
                "sha256": sha(p),
                "rows": (
                    len(metric_rows)
                    if p == metric_path
                    else len(pair_rows)
                    if p == pair_path
                    else len(source_rows)
                ),
            }
            for p in (metric_path, pair_path, source_path)
        },
        "source_provenance_sha256": sha(provenance_path), "new_reference_frame_map_sha256": sha(frame_map_path),
    }

    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result["summary_sha256"] = sha(OUT / "summary.json")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
