import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..denoising.hdr_flip import evaluate_hdr_flip
from ..denoising.native_runtime import read_exr, read_pfm


from ..core.io import sha256_file as _shared_sha

ROOT = Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _read_rgb(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()

    if suffix == ".pfm":
        image = read_pfm(path)
    elif suffix == ".exr":
        # OpenCV returns EXR channels in BGR order; the study uses linear RGB.
        image = read_exr(path)

        if image.shape[-1] < 3:
            raise ValueError(f"HDR-FLIP expects three RGB channels in {path.name}")

        image = np.ascontiguousarray(image[..., :3][..., ::-1])
    else:
        raise ValueError(f"HDR-FLIP rescore accepts PFM or EXR images, got {path.suffix}")

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB image in {path.name}, got {image.shape}")

    return np.asarray(image, dtype=np.float32)


def rescore(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    manifest_path = manifest_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    if not output_dir.is_relative_to(ROOT):
        raise ValueError("HDR-FLIP rescore output must be written inside this checkout")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty HDR-FLIP output directory: {output_dir}")

    document = json.loads(manifest_path.read_text(encoding="utf-8"))

    if document.get("schema") != "hdr_flip_rescore_manifest_v1":
        raise ValueError("Expected schema hdr_flip_rescore_manifest_v1")

    comparisons = document.get("comparisons", [])

    if not comparisons or len({str(row.get("id")) for row in comparisons}) != len(comparisons):
        raise ValueError("The rescore manifest needs unique, nonempty comparison rows")

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    mismatches = []

    for row in comparisons:
        if not row.get("id") or "expected_mean" not in row:
            raise ValueError("Each HDR-FLIP comparison needs id and expected_mean")

        reference_record, test_record = row["reference"], row["test"]
        reference_path = Path(reference_record["path"]).expanduser()
        test_path = Path(test_record["path"]).expanduser()
        reference_path = reference_path if reference_path.is_absolute() else manifest_path.parent / reference_path
        test_path = test_path if test_path.is_absolute() else manifest_path.parent / test_path
        reference_path, test_path = reference_path.resolve(), test_path.resolve()

        if _sha(reference_path) != reference_record.get("sha256"):
            raise RuntimeError(f"Reference image hash mismatch for comparison {row['id']}")

        if _sha(test_path) != test_record.get("sha256"):
            raise RuntimeError(f"Test image hash mismatch for comparison {row['id']}")

        reference = _read_rgb(reference_path)
        test = _read_rgb(test_path)
        parameters = dict(row["parameters"])
        required_parameters = {"ppd", "tonemapper", "numExposures", "startExposure", "stopExposure"}
        missing_parameters = required_parameters - parameters.keys()

        if missing_parameters:
            raise ValueError(
                f"Comparison {row['id']} must record the original HDR-FLIP parameters: "
                f"{sorted(missing_parameters)}"
            )

        ppd = float(parameters["ppd"])

        if ppd != 67.0:
            raise ValueError(f"Published HDR-FLIP uses 67 PPD; comparison {row['id']} records {ppd}")

        if parameters["tonemapper"] != "ACES":
            raise ValueError(
                f"Published HDR-FLIP uses ACES; comparison {row['id']} records {parameters['tonemapper']}",
            )

        result = evaluate_hdr_flip(reference, test, ppd=ppd, parameters=parameters)
        expected = float(row["expected_mean"])
        tolerance = float(row.get("absolute_tolerance", 1e-6))
        delta = float(result["mean"] - expected)
        matched = math.isclose(result["mean"], expected, rel_tol=0.0, abs_tol=tolerance)

        if not matched:
            mismatches.append({
                "id": row["id"], "expected": expected, "rescored": result["mean"], "delta": delta,
                "absolute_tolerance": tolerance
            })

        records.append({
            "id": row["id"], "reference_name": reference_path.name, "test_name": test_path.name,
            "reference_sha256": reference_record["sha256"], "test_sha256": test_record["sha256"],
            "shape": list(reference.shape), "expected_mean": expected, "rescored_mean": result["mean"],
            "delta": delta, "absolute_tolerance": tolerance, "matched": matched,
            "parameters": result["parameters"], "implementation": result["implementation"],
        })

    report = {
        "schema": "hdr_flip_rescore_report_v1",
        "status": "ALL_MATCH" if not mismatches else "VALUE_MISMATCH",
        "metric": "official NVIDIA HDR-FLIP 1.7",
        "comparison_count": len(records),
        "manifest_sha256": _sha(manifest_path),
        "source_paths_recorded": False,
        "results": records,
        "mismatches": mismatches,
    }

    (output_dir / "hdr_flip_rescore_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if mismatches:
        raise RuntimeError(
            f"HDR-FLIP rescoring differs from saved values; report: {output_dir / 'hdr_flip_rescore_report.json'}",
        )

    return report
