import csv
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / "runs/publication/analyses/feature_associations"
OUT = DEFAULT_OUT
LABELS = ROOT / "results/feature_predictor/tables/training_labels_twelve_scene.csv"
COEFFICIENTS = ROOT / "results/feature_predictor/tables/interpretability/loso_model_coefficients.csv"
PROVENANCE_SOURCE = ROOT / "results/feature_predictor/manifests/interpretability/loso_model_provenance.json"
FEATURES = ("age", "motion", "input_change")
VARIABLES = (*FEATURES, "gain_mse")
SCENES = (
    "Arcade", "Bunny", "ChiaroscuroStudio", "CornellBox", "DynamicOcclusion",
    "FiligreeWorkshop", "GlossyMaterials", "HFGeometry", "IrregularAtrium",
    "LayeredMesaVista", "MovingOcclusionGallery", "ReflectiveTransitHall",
)
EXPECTED_LABELS_SHA256 = "a8826042da63342e9bf2850e65f473199c61abd4d1b085399a891283d112e2b1"


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


def read_csv(path: Path) -> list[dict[str, str]]:
    return _shared_read_csv(path)


def write_csv(name: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty analysis export: {name}")

    columns = list(dict.fromkeys(key for row in rows for key in row))

    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0

    while start < len(order):
        end = start + 1

        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1

        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end

    return ranks


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None

    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else None


def matrix_rows(scope: str, group: str, rows: list[dict[str, str]]) -> list[dict]:
    data = np.asarray([[float(row[name]) for name in VARIABLES] for row in rows], dtype=np.float64)

    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite observations in {scope}/{group}")

    output = []

    for method, matrix_data in (
            ("pearson", data), (
                "spearman", np.column_stack(
                [average_ranks(data[:, index]) for index in range(data.shape[1])])
        )
    ):
        for i, left in enumerate(VARIABLES):
            for j, right in enumerate(VARIABLES):
                value = correlation(matrix_data[:, i], matrix_data[:, j])
                output.append({
                    "scope": scope, "group": group, "method": method,
                    "row_variable": left, "column_variable": right,
                    "correlation": "" if value is None else format(value, ".17g"),
                    "observation_count": len(rows),
                    "status": "UNDEFINED_CONSTANT_VARIABLE" if value is None else "DEFINED"
                })

    return output


def residualize(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    design = np.column_stack((np.ones(len(values), dtype=np.float64), controls))
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def partial_rows(scope: str, group: str, rows: list[dict[str, str]]) -> list[dict]:
    data = np.asarray([[float(row[name]) for name in VARIABLES] for row in rows], dtype=np.float64)
    rank_data = np.column_stack([average_ranks(data[:, index]) for index in range(data.shape[1])])
    output = []

    for method, matrix_data in (("partial_pearson", data), ("partial_rank", rank_data)):
        target_index = VARIABLES.index("gain_mse")

        for feature in FEATURES:
            feature_index = VARIABLES.index(feature)
            control_indices = [VARIABLES.index(name) for name in FEATURES if name != feature]
            left = residualize(matrix_data[:, feature_index], matrix_data[:, control_indices])
            right = residualize(matrix_data[:, target_index], matrix_data[:, control_indices])
            value = correlation(left, right)
            output.append({
                "scope": scope, "group": group, "method": method,
                "feature": feature, "target": "gain_mse",
                "controls": ";".join(name for name in FEATURES if name != feature),
                "correlation": "" if value is None else format(value, ".17g"),
                "observation_count": len(rows),
                "status": "UNDEFINED_CONSTANT_RESIDUAL" if value is None else "DEFINED"
            })

    return output


def vif_rows(scope: str, group: str, rows: list[dict[str, str]]) -> list[dict]:
    x = np.asarray([[float(row[name]) for name in FEATURES] for row in rows], dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite features in {scope}/{group}")

    output = []

    for index, feature in enumerate(FEATURES):
        target = x[:, index]
        controls = np.delete(x, index, axis=1)
        residual = residualize(target, controls)
        total = float(np.sum((target - target.mean()) ** 2))
        r_squared = 1.0 - float(np.sum(residual ** 2)) / total
        r_squared = min(1.0, max(0.0, r_squared))
        output.append({
            "scope": scope, "group": group, "feature": feature,
            "vif": format(1.0 / (1.0 - r_squared), ".17g"),
            "r_squared_auxiliary": format(r_squared, ".17g"),
            "observation_count": len(rows), "status": "DEFINED"
        })

    return output


def main(output_dir: Path | None = None) -> int:
    global OUT
    OUT = (output_dir or (DEFAULT_OUT / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).expanduser().resolve()

    if not OUT.is_relative_to(ROOT):
        raise ValueError("Analysis outputs must be written inside runs")

    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty analysis output directory: {OUT}")

    OUT.mkdir(parents=True, exist_ok=True)
    label_hash = sha256(LABELS)

    if label_hash != EXPECTED_LABELS_SHA256:
        raise ValueError(f"Training-label hash mismatch: {label_hash}")

    labels = read_csv(LABELS)

    if len(labels) != 21960 or {row["scene_id"] for row in labels} != set(SCENES):
        raise ValueError("Training-label cohort differs from the verified 21,960-row, 12-scene dataset")

    coefficient_rows = read_csv(COEFFICIENTS)

    if len(coefficient_rows) != 12 or {row["heldout_scene"] for row in coefficient_rows} != set(SCENES):
        raise ValueError("The archived coefficient export does not contain exactly twelve LOSO folds")

    matrix_output: list[dict] = []
    partial_output: list[dict] = []
    vif_output: list[dict] = []
    scopes: list[tuple[str, str, list[dict[str, str]]]] = [("pooled", "all_scenes", labels)]
    by_scene = {scene: [row for row in labels if row["scene_id"] == scene] for scene in SCENES}
    scopes.extend(("scene", scene, by_scene[scene]) for scene in SCENES)

    for heldout in SCENES:
        train = [row for row in labels if row["scene_id"] != heldout]
        scopes.append(("loso_training_partition", f"held_out_{heldout}", train))

    without_arcade = [row for row in labels if row["scene_id"] != "Arcade"]
    scopes.append(("pooled", "excluding_Arcade", without_arcade))

    for scope, group, rows in scopes:
        matrix_output.extend(matrix_rows(scope, group, rows))

        if scope in {"pooled", "scene"}:
            partial_output.extend(partial_rows(scope, group, rows))
        elif group == "excluding_Arcade":
            partial_output.extend(partial_rows(scope, group, rows))

        if scope in {"pooled", "loso_training_partition"} or group == "excluding_Arcade":
            vif_output.extend(vif_rows(scope, group, rows))

    context_fields = ("dataset_id", "scene_id", "sequence_id", "state_schedule", "state_sha256", "frame")
    context_groups: dict[tuple[str, ...], list[dict[str, str]]] = {}

    for row in labels:
        context_groups.setdefault(tuple(row[field] for field in context_fields), []).append(row)

    if len(context_groups) != 1035:
        raise ValueError(f"Expected 1,035 cache-state contexts, found {len(context_groups)}")

    context_rows: list[dict] = []
    context_summary: list[dict] = []

    for feature in FEATURES:
        pearson_values: list[float] = []
        spearman_values: list[float] = []
        valid = 0

        for key, group in sorted(context_groups.items()):
            x = np.asarray([float(row[feature]) for row in group], dtype=np.float64)
            y = np.asarray([float(row["gain_mse"]) for row in group], dtype=np.float64)
            p = correlation(x, y)
            s = correlation(average_ranks(x), average_ranks(y))
            reason = ";".join(name for name, vector in ((feature, x), ("gain_mse", y)) if np.ptp(vector) == 0)

            if p is not None and s is not None:
                valid += 1
                pearson_values.append(p)
                spearman_values.append(s)

            context_rows.append({
                **dict(zip(context_fields, key)), "feature": feature,
                "record_count": len(group),
                "pearson": "" if p is None else format(p, ".17g"),
                "spearman": "" if s is None else format(s, ".17g"),
                "valid": p is not None and s is not None,
                "exclusion_reason": "" if not reason else f"constant:{reason}"
            })

        for method, values in (("pearson", pearson_values), ("spearman", spearman_values)):
            vector = np.asarray(values, dtype=np.float64)
            context_summary.append({
                "feature": feature, "method": method,
                "total_contexts": len(context_groups), "valid_contexts": valid,
                "excluded_contexts": len(context_groups) - valid,
                "mean": format(float(vector.mean()), ".17g"),
                "median": format(float(np.median(vector)), ".17g"),
                "q25_linear": format(float(np.quantile(vector, .25, method="linear")), ".17g"),
                "q75_linear": format(float(np.quantile(vector, .75, method="linear")), ".17g"),
            })

    coefficient_output: list[dict] = []

    for scale in ("standardized", "original_unit"):
        for feature in FEATURES:
            column = f"coefficient_{scale}_{feature}"
            values = np.asarray([float(row[column]) for row in coefficient_rows], dtype=np.float64)
            coefficient_output.append({
                "coefficient_scale": scale, "feature": feature, "fold_count": len(values),
                "mean": format(float(values.mean()), ".17g"),
                "median": format(float(np.median(values)), ".17g"),
                "sample_sd": format(float(values.std(ddof=1)), ".17g"),
                "minimum": format(float(values.min()), ".17g"),
                "maximum": format(float(values.max()), ".17g"),
                "positive_count": int(np.sum(values > 0)),
                "negative_count": int(np.sum(values < 0)),
                "zero_count": int(np.sum(values == 0))
            })

    write_csv("loso_correlation_matrices.csv", matrix_output)

    write_csv("loso_partial_correlations.csv", partial_output)

    write_csv("loso_vif.csv", vif_output)

    write_csv("loso_within_context_correlations.csv", context_rows)

    write_csv("loso_within_context_summary.csv", context_summary)

    write_csv("loso_coefficient_summary.csv", coefficient_output)
    outputs = [
        "loso_correlation_matrices.csv", "loso_partial_correlations.csv", "loso_vif.csv",
        "loso_within_context_correlations.csv", "loso_within_context_summary.csv",
        "loso_coefficient_summary.csv"
    ]
    provenance = {
        "schema": "loso_feature_association_analysis_v1",
        "source_labels": {"path": LABELS.relative_to(ROOT).as_posix(), "rows": len(labels), "sha256": label_hash},
        "source_model_coefficients": {
            "path": COEFFICIENTS.relative_to(ROOT).as_posix(),
            "rows": len(coefficient_rows), "sha256": sha256(COEFFICIENTS)
        },
        "source_model_provenance": {
            "path": PROVENANCE_SOURCE.relative_to(ROOT).as_posix(),
            "sha256": sha256(PROVENANCE_SOURCE)
        },
        "features": list(FEATURES), "target": "gain_mse", "scene_count": len(SCENES),
        "cache_state_context_count": len(context_groups), "partial_correlation_method": (
            "Pearson correlation of least-squares residuals after removing an intercept and the other two "
            "features; rank partial correlations apply average ranks to all four variables before residualization."
        ),
        "spearman_tie_method": "average ranks; stable mergesort used for deterministic ties",
        "vif_method": "1/(1-R^2) from OLS auxiliary regression with intercept and the other two features",
        "within_context_method": (
            "one Pearson and one average-rank Spearman feature-target correlation per key (dataset_id, "
            "scene_id, sequence_id, state_schedule, state_sha256, frame); contexts with constant feature or "
            "target are excluded from summaries and retained with blank correlation and reason"
        ),
        "quantiles": "NumPy linear quantiles at 0.25 and 0.75; descriptive context summaries, no inferential intervals",
        "loso_partition": "each partition excludes the named held-out scene; source labels are otherwise retained verbatim, including repeated rows",
        "retrained_models": False,
        "outputs": {name: {
            "path": name, "rows": sum(1 for _ in (OUT / name).open("r", encoding="utf-8")) - 1,
            "sha256": sha256(OUT / name)
        } for name in outputs},
    }
    provenance_path = OUT / "loso_association_provenance.json"

    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "label_rows": len(labels),
        "contexts": len(context_groups), "within_context": context_summary,
        "coefficient_summary": coefficient_output, "outputs": provenance["outputs"]
    },
        indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reproduce LOSO feature-association diagnostics from archived labels and models.",
    )
    parser.add_argument("--output-dir", type=Path)
    raise SystemExit(main(parser.parse_args().output_dir))
