import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    plt = None
    _MATPLOTLIB_IMPORT_ERROR = str(exc)
else:
    _MATPLOTLIB_IMPORT_ERROR = None

from ..scheduling.region_selection import RidgeFeaturePredictor
from ..core.io import sha256_file as _hash_file


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs/publication/loso_interpretability_coefficients"
SCENES = (
    "Arcade",
    "Bunny",
    "CornellBox",
    "DynamicOcclusion",
    "GlossyMaterials",
    "HFGeometry",
    "ChiaroscuroStudio",
    "FiligreeWorkshop",
    "IrregularAtrium",
    "LayeredMesaVista",
    "MovingOcclusionGallery",
    "ReflectiveTransitHall",
)
FEATURES = ("age", "motion", "input_change")
TARGET = "gain_mse"
SCHEMA = "scene_expansion_12_feature_predictor_loso_v1"
PUBLIC_MODEL_ROOT = REPO_ROOT / "results/feature_predictor/models/loso"
PUBLIC_LABELS_PATH = REPO_ROOT / "results/feature_predictor/tables/"
PUBLIC_LABELS_PATH /= "training_labels_twelve_scene.csv"
PUBLIC_LABELS_MANIFEST_PATH = PUBLIC_LABELS_PATH.with_suffix(".manifest.json")
ARCHIVED_COEFFICIENTS_PATH = REPO_ROOT / "results/feature_predictor/tables/interpretability/loso_model_coefficients.csv"
ARCHIVED_PROVENANCE_PATH = REPO_ROOT / "results/feature_predictor/manifests/interpretability/loso_model_provenance.json"
SEMANTIC_LABEL_FIELDS = (
    "dataset_id",
    "scene_id",
    "sequence_id",
    "state_schedule",
    "state_sha256",
    "frame",
    "region_id",
    "age",
    "motion",
    "input_change",
    "gain_mse",
    "new_label_source_sha256",
)
OUTPUT_NAMES = (
    "loso_model_coefficients.csv",
    "loso_model_provenance.json",
    "loso_arcade_exclusion_diagnostic.csv",
    "supplementary_table_s27.tex",
    "loso_signed_normalized_coefficients.png",
)


def sha256_file(path: Path) -> str:
    return _hash_file(Path(path))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value) -> float:
    return float(value)


def model_matches_export(model: dict, row: dict[str, str]) -> bool:
    values = {
        **{f"mean_{name}": model["mean"][index] for index, name in enumerate(FEATURES)},
        **{f"std_{name}": model["scale"][index] for index, name in enumerate(FEATURES)},
        **{f"coefficient_standardized_{name}": model["coef"][index] for index, name in enumerate(FEATURES)},
        "target_intercept_model_coordinate": model["intercept"],
    }
    return all(as_float(row[key]) == float(value) for key, value in values.items())


def signed_l1(values: np.ndarray) -> np.ndarray:
    denominator = float(np.abs(values).sum())
    return values / denominator if denominator else np.zeros_like(values)


def fit_and_export(output_dir: Path | None = None, overwrite: bool = False) -> dict:
    output_dir = (output_dir or DEFAULT_OUTPUT_DIR).expanduser().resolve()

    if not output_dir.is_relative_to(REPO_ROOT):
        raise ValueError("Analysis output must remain inside this repository.")

    output_dir.mkdir(parents=True, exist_ok=True)
    expected_outputs = [output_dir / name for name in OUTPUT_NAMES]
    existing = [str(path) for path in expected_outputs if path.exists()]

    if existing and not overwrite:
        raise FileExistsError("Refusing to overwrite existing analysis artifacts: " + ", ".join(existing))

    labels_path = PUBLIC_LABELS_PATH
    labels_manifest = read_json(PUBLIC_LABELS_MANIFEST_PATH)
    distributed_labels_hash = sha256_file(labels_path)

    if labels_manifest.get("labels_csv_sha256") != distributed_labels_hash:
        raise ValueError("Training-label manifest hash does not match the distributed CSV")

    source_labels_hash = str(labels_manifest.get("source_labels_csv_sha256", ""))
    source_manifest_hash = str(labels_manifest.get("source_manifest_sha256", ""))

    if not source_labels_hash or not source_manifest_hash:
        raise ValueError("Training-label manifest lacks the original source hashes")

    if labels_manifest.get("status") != "COMPLETE_VALIDATED" or labels_manifest.get("scene_count") != 12:
        raise ValueError("The source label manifest is not a validated 12-scene label set")

    label_rows, label_fields = read_csv(labels_path)
    required_fields = set(SEMANTIC_LABEL_FIELDS)

    if not label_rows or not required_fields.issubset(label_fields):
        raise ValueError("The source labels lack required feature, target, or provenance columns")

    scene_counts = Counter(str(row["scene_id"]) for row in label_rows)

    if set(scene_counts) != set(SCENES):
        raise ValueError("Training labels do not contain the exact twelve expected scenes")

    archived_coefficients, coefficient_fields = read_csv(ARCHIVED_COEFFICIENTS_PATH)

    if "heldout_scene" not in coefficient_fields or "checkpoint_sha256" not in coefficient_fields:
        raise ValueError("Archived coefficient export lacks checkpoint provenance")

    coefficient_by_scene = {str(row["heldout_scene"]): row for row in archived_coefficients}

    if set(coefficient_by_scene) != set(SCENES):
        raise ValueError("Archived coefficient provenance does not identify all twelve folds")

    archived_provenance = read_json(ARCHIVED_PROVENANCE_PATH)

    if archived_provenance.get("validated_loso_fold_count") != 12:
        raise ValueError("Archived LOSO provenance does not validate all twelve folds")

    public_labels_equal = bool(archived_provenance.get("distributed_training_labels_semantically_equal_on_model_fields"))

    sys.path.insert(0, str(REPO_ROOT / "src"))

    inference_source = REPO_ROOT / "src/research_pipeline/scheduling/region_selection.py"
    inference_sha = sha256_file(inference_source)
    model_rows: list[dict] = []
    model_provenance: list[dict] = []
    standardized_vectors: dict[str, np.ndarray] = {}
    standardized_normalized_vectors: dict[str, np.ndarray] = {}
    raw_vectors: dict[str, np.ndarray] = {}
    raw_normalized_vectors: dict[str, np.ndarray] = {}
    max_prediction_error = 0.0
    total_prediction_rows = 0
    maximum_preprocessing_error = 0.0

    for heldout in SCENES:
        checkpoint_path = PUBLIC_MODEL_ROOT / f"model_heldout_{heldout}.json"
        checkpoint = read_json(checkpoint_path)
        checkpoint_hash = sha256_file(checkpoint_path)
        source_record = coefficient_by_scene[heldout]
        source_checkpoint_hash = str(source_record["checkpoint_sha256"])
        fold_status = str(source_record.get("fold_status", ""))

        expected_train_scenes = sorted(set(SCENES) - {heldout})
        training_scenes = list(map(str, checkpoint.get("training_scenes", [])))

        if (checkpoint.get("schema") != SCHEMA or checkpoint.get("test_scene") != heldout
            or training_scenes != expected_train_scenes):
            raise ValueError(f"Checkpoint identity or fold membership failed for {heldout}")

        if fold_status != "VALIDATED":
            raise ValueError(f"Archived coefficient provenance does not validate checkpoint {heldout}")

        if (checkpoint.get("training_labels_sha256") != source_labels_hash
            or checkpoint.get("training_labels_manifest_sha256") != source_manifest_hash):
            raise ValueError(f"Checkpoint training-label provenance differs for {heldout}")

        if checkpoint.get("feature_names") != list(FEATURES):
            raise ValueError(f"Unexpected feature ordering for {heldout}")

        model_payload = checkpoint["model"]

        if model_payload.get("feature_names") != list(FEATURES):
            raise ValueError(f"Nested model feature order differs for {heldout}")

        if as_float(checkpoint["ridge_alpha"]) != 1.0 or as_float(model_payload["alpha"]) != 1.0:
            raise ValueError(f"Unexpected ridge alpha for {heldout}")

        train_rows = [row for row in label_rows if str(row["scene_id"]) in set(training_scenes)]
        heldout_rows = [row for row in label_rows if str(row["scene_id"]) == heldout]

        if len(train_rows) != int(checkpoint["training_rows"]):
            raise ValueError(f"Training-row count differs from checkpoint for {heldout}")

        if training_scenes != sorted(set(SCENES) - {heldout}):
            raise ValueError(f"Checkpoint training scenes differ from its held-out fold for {heldout}")

        X_train = np.asarray([[as_float(row[name]) for name in FEATURES] for row in train_rows], dtype=np.float64)
        mean = np.asarray(model_payload["mean"], dtype=np.float64)
        scale = np.asarray(model_payload["scale"], dtype=np.float64)
        coefficient_standardized = np.asarray(model_payload["coef"], dtype=np.float64)
        parameters_match_export = model_matches_export(model_payload, source_record)

        if not parameters_match_export:
            raise ValueError(f"Archived checkpoint parameters differ from the coefficient export for {heldout}")

        observed_mean = X_train.mean(axis=0)
        observed_scale = X_train.std(axis=0, ddof=0)
        stats_error = float(max(np.max(np.abs(mean - observed_mean)), np.max(np.abs(scale - observed_scale))))
        maximum_preprocessing_error = max(maximum_preprocessing_error, stats_error)

        if stats_error > 1e-12:
            raise ValueError(f"Saved preprocessing statistics do not match training scenes for {heldout}")

        predictor = RidgeFeaturePredictor.from_dict(model_payload)
        X_heldout = np.asarray([[as_float(row[name]) for name in FEATURES] for row in heldout_rows], dtype=np.float64)
        inference_predictions = predictor.predict(X_heldout)
        coefficient_raw = coefficient_standardized / scale
        intercept_standardized = float(model_payload["intercept"])
        intercept_raw = intercept_standardized - float(np.dot(mean, coefficient_raw))
        exported_predictions = X_heldout @ coefficient_raw + intercept_raw
        prediction_error = float(np.max(np.abs(inference_predictions - exported_predictions)))
        max_prediction_error = max(max_prediction_error, prediction_error)
        total_prediction_rows += len(heldout_rows)

        l1_standardized = signed_l1(coefficient_standardized)
        l1_raw = signed_l1(coefficient_raw)
        standardized_vectors[heldout] = coefficient_standardized
        standardized_normalized_vectors[heldout] = l1_standardized
        raw_vectors[heldout] = coefficient_raw
        raw_normalized_vectors[heldout] = l1_raw

        record = {
            "heldout_scene": heldout,
            "checkpoint_path": checkpoint_path.relative_to(REPO_ROOT).as_posix(),
            "checkpoint_sha256": checkpoint_hash,
            "source_checkpoint_sha256": source_checkpoint_hash,
            "fold_unit_state_id": source_record.get("fold_unit_state_path", ""),
            "fold_status": fold_status,
            "fold_fingerprint": checkpoint["fold_fingerprint"],
            "repository_checkpoint_byte_identical": False,
            "repository_model_parameters_identical": parameters_match_export,
            "training_scenes": json.dumps(training_scenes, ensure_ascii=False, separators=(",", ":")),
            "training_label_count": len(train_rows),
            "heldout_label_count": len(heldout_rows),
            "source_training_labels_csv_sha256": source_labels_hash,
            "distributed_training_labels_csv_sha256": distributed_labels_hash,
            "source_training_labels_manifest_sha256": source_manifest_hash,
            "feature_names_order": json.dumps(list(FEATURES), separators=(",", ":")),
            "ridge_alpha": 1.0,
            "target_name": TARGET,
            "target_scaling": "none; raw gain_mse values",
            "target_intercept_model_coordinate": intercept_standardized,
            "target_intercept_original_feature_units": intercept_raw,
            "preprocessing_fit_scope": "training scenes only",
            "preprocessing_std_convention": "population standard deviation (ddof=0)",
            "preprocessing_stats_max_abs_error": stats_error,
            "prediction_rows_checked": len(heldout_rows),
            "max_abs_prediction_discrepancy": prediction_error,
            "trained_utc": checkpoint.get("trained_utc"),
        }

        for index, name in enumerate(FEATURES):
            record[f"mean_{name}"] = float(mean[index])
            record[f"std_{name}"] = float(scale[index])
            record[f"coefficient_standardized_{name}"] = float(coefficient_standardized[index])
            record[f"coefficient_original_unit_{name}"] = float(coefficient_raw[index])
            record[f"signed_l1_standardized_{name}"] = float(l1_standardized[index])
            record[f"signed_l1_original_unit_{name}"] = float(l1_raw[index])

        model_rows.append(record)

        model_provenance.append({
            "heldout_scene": heldout,
            "checkpoint_path": checkpoint_path.relative_to(REPO_ROOT).as_posix(),
            "checkpoint_sha256": checkpoint_hash,
            "source_checkpoint_sha256": source_checkpoint_hash,
            "fold_unit_state_id": source_record.get("fold_unit_state_path", ""),
            "fold_status": fold_status,
            "training_scenes": training_scenes,
            "training_label_count": len(train_rows),
            "heldout_label_count": len(heldout_rows),
            "fold_fingerprint": checkpoint["fold_fingerprint"],
            "source_training_labels_csv_sha256": source_labels_hash,
            "distributed_training_labels_csv_sha256": distributed_labels_hash,
            "source_training_labels_manifest_sha256": source_manifest_hash,
            "repository_checkpoint_byte_identical": False,
            "repository_model_parameters_identical": parameters_match_export,
            "ridge_alpha": 1.0,
            "feature_names": list(FEATURES),
            "saved_training_feature_mean": mean.tolist(),
            "saved_training_feature_population_std": scale.tolist(),
            "saved_standardized_coefficients": coefficient_standardized.tolist(),
            "raw_feature_unit_coefficients": coefficient_raw.tolist(),
            "intercept_standardized_feature_coordinates": intercept_standardized,
            "intercept_original_feature_units": intercept_raw,
            "target_transform": "none; target is unscaled gain_mse",
            "preprocessing_stats_max_abs_error": stats_error,
            "prediction_rows_checked": len(heldout_rows),
            "max_abs_prediction_discrepancy": prediction_error,
        })

    exclusion_rows: list[dict] = []
    exclusion_models: list[dict] = []

    for heldout in (scene for scene in SCENES if scene != "Arcade"):
        original = next(row for row in model_rows if row["heldout_scene"] == heldout)
        original_model = read_json(PUBLIC_MODEL_ROOT / f"model_heldout_{heldout}.json")["model"]
        original_std = np.asarray(original_model["coef"], dtype=np.float64)
        original_mean = np.asarray(original_model["mean"], dtype=np.float64)
        original_scale = np.asarray(original_model["scale"], dtype=np.float64)
        original_raw = original_std / original_scale
        original_raw_intercept = float(original_model["intercept"]) - float(np.dot(original_mean, original_raw))

        reduced_scenes = sorted(set(SCENES) - {"Arcade", heldout})
        reduced_rows = [row for row in label_rows if str(row["scene_id"]) in set(reduced_scenes)]
        X_reduced = np.asarray([[as_float(row[name]) for name in FEATURES] for row in reduced_rows], dtype=np.float64)
        y_reduced = np.asarray([as_float(row[TARGET]) for row in reduced_rows], dtype=np.float64)
        reduced_predictor = RidgeFeaturePredictor.fit(
            X_reduced, y_reduced, alpha=1.0, feature_names=FEATURES
        )
        reduced_std = np.asarray(reduced_predictor.coef_, dtype=np.float64)
        reduced_mean = np.asarray(reduced_predictor.mean_, dtype=np.float64)
        reduced_scale = np.asarray(reduced_predictor.scale_, dtype=np.float64)
        reduced_raw = reduced_std / reduced_scale
        reduced_raw_intercept = float(reduced_predictor.intercept_) - float(np.dot(reduced_mean, reduced_raw))
        reduced_l1_std = signed_l1(reduced_std)
        reduced_l1_raw = signed_l1(reduced_raw)
        original_l1_std = signed_l1(original_std)
        original_l1_raw = signed_l1(original_raw)

        for index, feature in enumerate(FEATURES):
            exclusion_rows.append({
                "heldout_scene": heldout,
                "feature": feature,
                "excluded_scene": "Arcade",
                "original_checkpoint_path": original["checkpoint_path"],
                "original_checkpoint_sha256": original["checkpoint_sha256"],
                "original_training_scenes": original["training_scenes"],
                "original_training_label_count": original["training_label_count"],
                "reduced_training_scenes": json.dumps(reduced_scenes, ensure_ascii=False, separators=(",", ":")),
                "reduced_training_label_count": len(reduced_rows),
                "ridge_alpha": 1.0,
                "original_mean": float(original_mean[index]),
                "original_std": float(original_scale[index]),
                "original_coefficient_standardized": float(original_std[index]),
                "original_coefficient_original_unit": float(original_raw[index]),
                "original_signed_l1_standardized": float(original_l1_std[index]),
                "original_signed_l1_original_unit": float(original_l1_raw[index]),
                "arcade_excluded_mean": float(reduced_mean[index]),
                "arcade_excluded_std": float(reduced_scale[index]),
                "arcade_excluded_coefficient_standardized": float(reduced_std[index]),
                "arcade_excluded_coefficient_original_unit": float(reduced_raw[index]),
                "arcade_excluded_signed_l1_standardized": float(reduced_l1_std[index]),
                "arcade_excluded_signed_l1_original_unit": float(reduced_l1_raw[index]),
                "delta_coefficient_standardized": float(reduced_std[index] - original_std[index]),
                "delta_coefficient_original_unit": float(reduced_raw[index] - original_raw[index]),
                "delta_signed_l1_standardized": float(reduced_l1_std[index] - original_l1_std[index]),
                "delta_signed_l1_original_unit": float(reduced_l1_raw[index] - original_l1_raw[index]),
            })

        exclusion_models.append({
            "heldout_scene": heldout,
            "excluded_scene": "Arcade",
            "training_scenes": reduced_scenes,
            "training_label_count": len(reduced_rows),
            "ridge_alpha": 1.0,
            "preprocessing_fit_scope": "reduced training scenes only",
            "feature_mean": reduced_mean.tolist(),
            "feature_population_std": reduced_scale.tolist(),
            "standardized_coefficients": reduced_std.tolist(),
            "raw_feature_unit_coefficients": reduced_raw.tolist(),
            "intercept_standardized_feature_coordinates": float(reduced_predictor.intercept_),
            "intercept_original_feature_units": reduced_raw_intercept,
        })

    coefficient_columns = [
        "heldout_scene", "checkpoint_path", "checkpoint_sha256", "source_checkpoint_sha256", "fold_unit_state_id",
        "fold_status", "fold_fingerprint", "repository_checkpoint_byte_identical",
        "repository_model_parameters_identical", "training_scenes", "training_label_count", "heldout_label_count",
        "source_training_labels_csv_sha256", "distributed_training_labels_csv_sha256",
        "source_training_labels_manifest_sha256", "feature_names_order", "ridge_alpha", "target_name", "target_scaling",
        "target_intercept_model_coordinate", "target_intercept_original_feature_units", "preprocessing_fit_scope",
        "preprocessing_std_convention", "preprocessing_stats_max_abs_error", "prediction_rows_checked",
        "max_abs_prediction_discrepancy", "trained_utc",
    ]

    for feature in FEATURES:
        coefficient_columns.extend((
            f"mean_{feature}", f"std_{feature}", f"coefficient_standardized_{feature}",
            f"coefficient_original_unit_{feature}", f"signed_l1_standardized_{feature}",
            f"signed_l1_original_unit_{feature}",
        ))

    exclusion_columns = list(exclusion_rows[0]) if exclusion_rows else []

    write_csv(output_dir / "loso_model_coefficients.csv", model_rows, coefficient_columns)

    write_csv(output_dir / "loso_arcade_exclusion_diagnostic.csv", exclusion_rows, exclusion_columns)

    summary_rows = []

    for index, feature in enumerate(FEATURES):
        std_values = np.asarray([standardized_vectors[scene][index] for scene in SCENES])
        raw_values = np.asarray([raw_vectors[scene][index] for scene in SCENES])
        norm_values = np.asarray([standardized_normalized_vectors[scene][index] for scene in SCENES])
        raw_norm_values = np.asarray([raw_normalized_vectors[scene][index] for scene in SCENES])
        sign_counts = Counter("positive" if v > 0 else "negative" if v < 0 else "zero" for v in std_values)
        summary_rows.append({
            "feature": feature,
            "standardized_mean": float(std_values.mean()),
            "standardized_sd_sample": float(std_values.std(ddof=1)),
            "standardized_min": float(std_values.min()),
            "standardized_max": float(std_values.max()),
            "positive_folds": sign_counts["positive"],
            "negative_folds": sign_counts["negative"],
            "zero_folds": sign_counts["zero"],
            "mean_abs_standardized_coefficient": float(np.abs(std_values).mean()),
            "mean_signed_l1_standardized": float(norm_values.mean()),
            "sd_signed_l1_standardized_sample": float(norm_values.std(ddof=1)),
            "raw_unit_mean": float(raw_values.mean()),
            "raw_unit_sd_sample": float(raw_values.std(ddof=1)),
            "mean_signed_l1_original_unit": float(raw_norm_values.mean()),
            "sd_signed_l1_original_unit_sample": float(raw_norm_values.std(ddof=1)),
        })

    arcade_index = SCENES.index("Arcade")
    arcade_summary = []

    for index, feature in enumerate(FEATURES):
        other_values = np.asarray([standardized_vectors[scene][index] for scene in SCENES if scene != "Arcade"])
        arcade_value = float(standardized_vectors["Arcade"][index])
        arcade_summary.append({
            "feature": feature,
            "arcade_heldout_standardized_coefficient": arcade_value,
            "other_11_mean_standardized_coefficient": float(other_values.mean()),
            "arcade_minus_other_mean": float(arcade_value - other_values.mean()),
            "other_11_min": float(other_values.min()),
            "other_11_max": float(other_values.max()),
            "arcade_heldout_signed_l1_standardized": float(standardized_normalized_vectors["Arcade"][index]),
            "other_11_mean_signed_l1_standardized": float(np.mean([
                standardized_normalized_vectors[scene][index] for scene in SCENES if scene != "Arcade"
            ])),
        })

    exclusion_summary = []

    for feature in FEATURES:
        feature_rows = [row for row in exclusion_rows if row["feature"] == feature]
        deltas_std = np.asarray([row["delta_coefficient_standardized"] for row in feature_rows], dtype=np.float64)
        deltas_raw = np.asarray([row["delta_coefficient_original_unit"] for row in feature_rows], dtype=np.float64)
        sign_flips = sum(
            np.sign(row["original_coefficient_standardized"])
            != np.sign(row["arcade_excluded_coefficient_standardized"])
            for row in feature_rows
        )
        exclusion_summary.append({
            "feature": feature,
            "folds": len(feature_rows),
            "standardized_mean_delta": float(deltas_std.mean()),
            "standardized_mean_absolute_delta": float(np.abs(deltas_std).mean()),
            "raw_unit_mean_delta": float(deltas_raw.mean()),
            "raw_unit_mean_absolute_delta": float(np.abs(deltas_raw).mean()),
            "standardized_sign_flips": int(sign_flips),
        })

    figure_path = output_dir / "loso_signed_normalized_coefficients.png"
    figure_status = {"created": False, "reason": None}

    try:
        if plt is None:
            raise ImportError(_MATPLOTLIB_IMPORT_ERROR)

        matrix = np.asarray([standardized_normalized_vectors[scene] for scene in SCENES])
        fig, ax = plt.subplots(figsize=(7.4, 6.0), constrained_layout=True)
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(FEATURES)), FEATURES)
        ax.set_yticks(range(len(SCENES)), SCENES)
        ax.set_title("Signed L1-normalized standardized coefficients")

        for row_idx in range(len(SCENES)):
            for col_idx in range(len(FEATURES)):
                value = matrix[row_idx, col_idx]
                ax.text(col_idx, row_idx, f"{value:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > 0.55 else "black")

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Coefficient / sum(abs(coefficients))")

        fig.savefig(figure_path, dpi=180)
        plt.close(fig)
        figure_status = {"created": True, "path": figure_path.name, "coefficient_space": "standardized features"}
    except ImportError as exc:
        figure_status = {"created": False, "reason": f"matplotlib unavailable: {exc}"}

    tex = build_table_tex(model_rows)

    (output_dir / "supplementary_table_s27.tex").write_text(tex, encoding="utf-8", newline="\n")
    provenance = {
        "schema": "feature_predictor_loso_interpretability_v1",
        "original_checkpoints_retrained": False,
        "original_checkpoints_modified": False,
        "rendering_or_gpu_work": False,
        "authoritative_run_id": "run_20261126_080032",
        "validated_loso_fold_count": len(model_rows),
        "checkpoint_root": PUBLIC_MODEL_ROOT.relative_to(REPO_ROOT).as_posix(),
        "source_training_labels_csv_sha256": source_labels_hash,
        "source_training_labels_manifest_sha256": source_manifest_hash,
        "source_training_labels_manifest_status": labels_manifest.get("status"),
        "source_training_label_rows": len(label_rows),
        "source_training_label_rows_by_scene": dict(sorted(scene_counts.items())),
        "distributed_training_labels_path": str(PUBLIC_LABELS_PATH.relative_to(REPO_ROOT).as_posix()),
        "distributed_training_labels_sha256": distributed_labels_hash,
        "distributed_training_labels_semantically_equal_on_model_fields": public_labels_equal,
        "semantic_label_fields_compared": list(SEMANTIC_LABEL_FIELDS),
        "inference_implementation": {
            "path": str(inference_source.relative_to(REPO_ROOT).as_posix()),
            "sha256": inference_sha,
            "class": "RidgeFeaturePredictor",
            "load_method": "from_dict",
            "prediction_method": "predict",
        },
        "coefficient_convention": {
            "feature_order": list(FEATURES),
            "stored_prediction": "((X - mean) / scale) @ coef + intercept",
            "original_unit_coefficient": "coef / scale",
            "original_unit_intercept": "intercept - dot(mean, coef / scale)",
            "signed_l1_normalization": "coefficient / sum(abs(coefficients))",
            "target": TARGET,
            "target_scaling_or_transformation": "none; raw gain_mse values",
            "feature_scale": "population standard deviation (ddof=0), fit on training scenes only",
            "regularization": "ridge alpha=1.0 in standardized-feature space",
        },
        "prediction_equivalence": {
            "verified_against": "RidgeFeaturePredictor.from_dict(...).predict(...) used by streaming workers",
            "vectors": "all label feature rows from each model's held-out scene",
            "prediction_rows_checked": total_prediction_rows,
            "max_abs_prediction_discrepancy": max_prediction_error,
            "maximum_saved_preprocessing_mean_or_std_difference": maximum_preprocessing_error,
        },
        "arcade_exclusion_diagnostic": {
            "fit_count": len(exclusion_models),
            "excluded_scenes": ["Arcade", "corresponding held-out scene"],
            "preprocessing_fit_scope": "each reduced model's training scenes only",
            "ridge_alpha": 1.0,
            "original_models_retrained": False,
            "new_models": exclusion_models,
        },
        "models": model_provenance,
        "coefficient_summary_standardized_space": summary_rows,
        "arcade_fold_comparison": arcade_summary,
        "arcade_exclusion_summary": exclusion_summary,
        "figure": figure_status,
        "outputs": [
                       "loso_model_coefficients.csv",
                       "loso_arcade_exclusion_diagnostic.csv",
                       "supplementary_table_s27.tex",
                   ] + ([figure_path.name] if figure_status.get("created") else []),
        "reproduction_command": "python src/research_pipeline/publication/loso_interpretability_coefficients.py --output-dir runs/publication/loso_interpretability_coefficients",
    }

    (output_dir / "loso_model_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    print(json.dumps({
        "output_dir": output_dir.relative_to(REPO_ROOT).as_posix(),
        "checkpoint_count": len(model_rows),
        "training_label_rows": len(label_rows),
        "arcade_exclusion_fit_count": len(exclusion_models),
        "max_abs_prediction_discrepancy": max_prediction_error,
        "maximum_preprocessing_difference": maximum_preprocessing_error,
        "public_label_semantic_match": public_labels_equal,
        "figure": figure_status,
    }, indent=2))
    return provenance


def build_table_tex(model_rows: list[dict]) -> str:
    lines = [
        "% Generated from the archived final 12-scene LOSO checkpoints.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        (
            "\\caption{Signed L1-normalized standardized coefficients of the twelve archived LOSO "
            "FeaturePredictor models. Values are computed from coefficients in training-standardized feature "
            "space; the ridge target remains unscaled gain MSE. Full-precision coefficients, original-unit "
            "transformations, and checkpoint hashes are provided in the accompanying CSV and JSON.}"
        ),
        "\\label{tab:loso-feature-predictor-coefficients}",
        "\\begin{tabular}{lrrrrrrr}",
        "\\toprule",
        r"Held-out scene & $n_{train}$ & $\tilde\beta_{age}$ & $\tilde\beta_{motion}$ & $\tilde\beta_{change}$ & $\beta_{age}$ & $\beta_{motion}$ & $\beta_{change}$ \\",
        "\\midrule",
    ]

    for row in model_rows:
        values = [
            row["heldout_scene"],
            str(row["training_label_count"]),
            f"{row['signed_l1_standardized_age']:.3f}",
            f"{row['signed_l1_standardized_motion']:.3f}",
            f"{row['signed_l1_standardized_input_change']:.3f}",
            f"{row['coefficient_original_unit_age']:.4g}",
            f"{row['coefficient_original_unit_motion']:.4g}",
            f"{row['coefficient_original_unit_input_change']:.4g}",
        ]
        lines.append(" & ".join(values) + r" \\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\vspace{2pt}",
        (
            "\\begin{minipage}{0.96\\textwidth}\\scriptsize\\emph{Note.} Standardized signed "
            "coefficients are normalized by the within-model sum of absolute standardized coefficients. "
            "The last three columns report raw-feature-unit coefficients, whose magnitudes are not directly "
            "comparable because the feature units differ. Ridge $\\alpha=1$ for every fold; feature order "
            "is age, motion, input change.\\end{minipage}"
        ),
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export interpretability summaries for the final 12-scene LOSO models.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace outputs in this analysis folder after verifying the archived sources again.",
    )
    arguments = parser.parse_args()
    fit_and_export(output_dir=arguments.output_dir, overwrite=arguments.overwrite)
