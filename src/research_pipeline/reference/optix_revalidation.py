import csv
import json
from pathlib import Path

import numpy as np

from ..data.generation import read_exr_rgb
from ..denoising.hdr_flip import evaluate_hdr_flip
from ..analysis.metrics import image_metrics
from ..denoising.native_runtime import read_pfm
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
NEW = ROOT / "results/reference_512spp"
OLD = ROOT / "results/denoiser_comparison"
OUT = ROOT / "runs/reference_512spp/dependent_experiments/optix_quality_revalidation"


def _local_source(value: str) -> Path:
    if str(value).startswith("@"):
        raise FileNotFoundError(
            "Historical source identity is provenance only; the OptiX image is not distributed",
        )

    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()

    if not resolved.is_relative_to(ROOT.resolve()):
        raise FileNotFoundError("OptiX source images are external and must be staged as explicit inputs")

    return resolved


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict]:
    return _shared_read_csv(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run() -> dict:
    frame_map = json.loads((NEW / "reference_frame_map.json").read_text(encoding="utf-8"))
    table_path = OLD / "tables/optix_sequence_quality_samples.csv"
    table = read_csv(table_path)
    # The original quality export retained exactly these post-init/cut samples.
    target_frames = {32, 33, 39}
    methods = {"FullRUN", "AgeMotion_K1", "AgeMotion_K4", "AgeMotion_K8"}
    chosen = []

    for source in table:
        if (source.get("validity") != "VALIDATED_REFERENCE" or int(source["frame"]) not in target_frames
            or source.get("backend") != "OptiX" or source.get("replicate", "") not in ("", "1")):
            continue

        if source.get("policy") == "FullRUN":
            method = "FullRUN"
        elif source.get("policy") == "AgeMotion" and int(source.get("budget_regions", 0)) in (1, 4, 8):
            method = f"AgeMotion_K{int(source['budget_regions'])}"
        else:
            continue

        chosen.append({**source, "output_policy": method})

    keys = {(r["dataset_id"], int(r["frame"]), r["output_policy"]) for r in chosen}
    datasets = sorted({str(r["dataset_id"]) for r in chosen})
    expected = {(d, f, m) for d in datasets for f in target_frames for m in methods}

    if len(datasets) != 11 or keys != expected:
        raise ValueError(
            f"OptiX saved sample inventory mismatch: datasets={len(datasets)}, rows={len(keys)}, expected={len(expected)}",
        )

    rows, sources = [], []
    flip_parameters_by_frame: dict[tuple[str, int], dict] = {}

    for source in chosen:
        dataset, frame, policy = str(source["dataset_id"]), int(source["frame"]), str(source["output_policy"])
        summary_path = _local_source(source["process_summary"]).resolve(strict=True)

        if sha(summary_path) != source["process_summary_sha256"]:
            raise ValueError(f"OptiX process summary hash mismatch: {summary_path}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        attempt_dir = summary_path.parent
        stem = policy
        image_path = attempt_dir / "samples" / f"{stem}_frame{frame:04d}.pfm"

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        image_digest = sha(image_path)
        artifact = next(
            (a for a in summary.get("artifacts", []) if Path(a.get("path", "")).resolve() == image_path.resolve()),
            None,
        )

        if artifact is None or artifact.get("sha256") != image_digest:
            raise ValueError(f"OptiX image does not match its process artifact manifest: {image_path}")

        mapping = frame_map["datasets"][dataset][str(frame)]
        ref_path = Path(mapping["reference_path"]).resolve(strict=True)

        if sha(ref_path) != mapping["reference_sha256"]:
            raise ValueError(f"New reference hash mismatch: {ref_path}")

        ref = read_pfm(ref_path)
        image = read_pfm(image_path)

        if image.shape != ref.shape or not np.isfinite(image).all() or not np.isfinite(ref).all():
            raise ValueError(f"Non-finite or misaligned OptiX image/reference: {dataset}/f{frame}/{policy}")

        if float(np.min(image)) < 0 or float(np.min(ref)) < 0:
            raise ValueError(f"Negative HDR radiance in nonnegative PathTracer data: {dataset}/f{frame}/{policy}")

        q = image_metrics(image, ref)
        frame_key = (dataset, frame)

        if frame_key not in flip_parameters_by_frame:
            flip_parameters_by_frame[frame_key] = evaluate_hdr_flip(ref, ref, ppd=67.0)["parameters"]

        params = flip_parameters_by_frame[frame_key]
        flip = evaluate_hdr_flip(ref, image, ppd=67.0, parameters=params)

        # Recompute a historical row against its original reference as a check that
        # PFM loading and metric conventions reproduce the saved OptiX table.
        old_ref_path = _local_source(source["reference_path"]).resolve(strict=True)
        old_ref = (
            read_pfm(old_ref_path)
            if old_ref_path.suffix.lower() == ".pfm"
            else read_exr_rgb(old_ref_path, ref.shape[1], ref.shape[0])
        )
        old_q = image_metrics(image, old_ref)
        old_params = json.loads(source["hdr_flip_parameters_json"])
        old_flip = evaluate_hdr_flip(old_ref, image, ppd=float(old_params["ppd"]), parameters=old_params)
        checks = {
            "old_mse_abs_diff": abs(old_q["mse"] - float(source["hdr_mse"])),
            "old_rmse_abs_diff": abs(old_q["rmse"] - float(source["hdr_rmse"])),
            "old_hdr_flip_abs_diff": abs(old_flip["mean"] - float(source["hdr_flip_mean"]))
        }

        if checks["old_mse_abs_diff"] > 2e-6 * max(1.0, abs(float(source["hdr_mse"]))):
            raise ValueError(f"OptiX historical MSE replay mismatch: {dataset}/f{frame}/{policy}: {checks}")

        if checks["old_rmse_abs_diff"] > 2e-6 * max(1.0, abs(float(source["hdr_rmse"]))):
            raise ValueError(f"OptiX historical RMSE replay mismatch: {dataset}/f{frame}/{policy}: {checks}")

        if checks["old_hdr_flip_abs_diff"] > 2e-5:
            raise ValueError(f"OptiX historical HDR-FLIP replay mismatch: {dataset}/f{frame}/{policy}: {checks}")

        rows.append({
            "dataset_id": dataset, "scene_id": source["scene_id"], "sequence_id": source["sequence_id"],
            "sequence_type": source["sequence_type"], "frame": frame, "backend": "OptiX spatial AOV",
            "policy": policy, "reference_spp": 512, "hdr_mse": q["mse"], "hdr_rmse": q["rmse"],
            "hdr_flip_mean": flip["mean"], "hdr_flip_parameters_json": json.dumps(params, sort_keys=True),
            "reference_sha256": mapping["reference_sha256"],
            "denoised_image_sha256": image_digest,
            "process_summary_sha256": source["process_summary_sha256"],
            "historical_metric_check": "PASS", **checks,
            "timing_evidence": "reused original; this row is quality-only re-evaluation"
        })

    sources.append({
        "dataset_id": dataset, "frame": frame, "policy": policy,
        "reference_sha256": mapping["reference_sha256"],
        "image_sha256": image_digest,
        "process_summary_sha256": source["process_summary_sha256"]
    })

    quality_path = OUT / "optix_quality_512spp.csv"
    source_path = OUT / "source_manifest.csv"

    write_csv(quality_path, rows)

    write_csv(source_path, sources)
    result = {
        "status": "COMPLETE", "dataset_count": len(datasets), "frame_count_per_dataset": 3,
        "image_count": len(rows), "quality_path": str(quality_path.resolve()), "quality_sha256": sha(quality_path),
        "source_manifest_path": str(source_path.resolve()), "source_manifest_sha256": sha(source_path),
        "historical_metric_checks": "all PASS", "timing_rerun": False,
        "inference_rerun": False, "timing_status": "EXPLORATORY_WDDM",
        "metric_exposure_anchor": "reference-only auto parameters, computed from the common 512-SPP reference for each frame",
    }

    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result["summary_sha256"] = sha(OUT / "summary.json")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
