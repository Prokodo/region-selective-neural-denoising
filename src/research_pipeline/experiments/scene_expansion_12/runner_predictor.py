import csv
import json
from pathlib import Path
from ...core.io import canonical_digest, sha256_file, utc_now
from .runner import (
    CORRECTED_ORIGINAL_CAPTURE_SCENE_IDS,
    NEW_SCENE_IDS,
    ORIGINAL_SCENE_IDS,
    UNIT_SCHEMA,
    _all_manifest_rows,
    _atomic_json,
    _csv_sha256,
    _experiment_root,
    _load_documents,
    _load_yaml,
    _read_unit_state,
    _rooted,
    _transfer_frozen_path,
    _unit_key,
    _unit_paths,
    _write_csv,
    _write_unit_state,
    load_configuration,
)

# Heavy numerical libraries are imported only after this explicit stage-two
# command is selected. The fit is the existing deterministic ridge model.
import numpy as np
from ...scheduling.region_selection import RidgeFeaturePredictor, assert_scene_disjoint


def train_transfer_model(config_path: Path, labels_csv: Path) -> dict:
    """Fit the locked six-scene transfer model from the current corrected labels."""
    config, _ = load_configuration(config_path)
    labels_csv = _rooted(labels_csv)
    fp = config["feature_predictor"]
    labels_manifest_path = _rooted(fp["combined_training_labels_manifest"])
    protocol = _load_yaml(_rooted(config["predictor_label_protocol"]))
    expected_csv = _rooted(protocol["outputs"]["combined_labels"])

    if labels_csv != expected_csv or not labels_csv.is_file() or not labels_manifest_path.is_file():
        raise FileNotFoundError(
            "Transfer fitting requires the immutable assembled geomv2 label table and manifest",
        )

    labels_manifest = json.loads(labels_manifest_path.read_text(encoding="utf-8"))

    if (labels_manifest.get("schema") != "scene_expansion_12_training_labels_v1"
        or labels_manifest.get("status") != "COMPLETE_VALIDATED"
        or labels_manifest.get("labels_csv_sha256") != sha256_file(labels_csv)
        or labels_manifest.get("scene_count") != 12
        or set(labels_manifest.get("replacement_scene_ids", []))
        != set(CORRECTED_ORIGINAL_CAPTURE_SCENE_IDS)):
        raise ValueError("Transfer labels must cover all scenes and replace every corrected original-scene label")


    with labels_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    train_scenes: list[str] = sorted(ORIGINAL_SCENE_IDS)
    test_scenes: list[str] = sorted(NEW_SCENE_IDS)
    assert_scene_disjoint(train_scenes, test_scenes)
    training = [row for row in rows if str(row["scene_id"]) in set(train_scenes)]

    if {str(row["scene_id"]) for row in training} != set(train_scenes):
        raise ValueError("Corrected six-to-six transfer labels do not contain all original training scenes")

    columns = list(fp["feature_names"])

    if columns != ["age", "motion", "input_change"] or any(name not in rows[0] for name in columns + ["gain_mse"]):
        raise ValueError("Transfer labels do not match the locked FeaturePredictor feature/target contract")

    X = np.asarray([[float(row[name]) for name in columns] for row in training], dtype=float)
    y = np.asarray([float(row["gain_mse"]) for row in training], dtype=float)
    predictor = RidgeFeaturePredictor.fit(X, y, alpha=float(fp["ridge_alpha"]), feature_names=tuple(columns))
    model_path = _rooted(fp["transfer_model"])

    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite a transfer checkpoint: {model_path}")

    payload = {
        "schema": "targeted_validation_feature_predictor_v1",
        "training_scenes": train_scenes, "training_rows": len(training),
        "features": columns, "target": "gain_mse", "ridge_alpha": float(fp["ridge_alpha"]),
        "label_csv": str(labels_csv.resolve()), "label_csv_sha256": sha256_file(labels_csv),
        "label_manifest": str(labels_manifest_path.resolve()),
        "label_manifest_sha256": sha256_file(labels_manifest_path),
        "geometry_version": "geometry_v2_20261117",
        "replaced_original_scenes": sorted(CORRECTED_ORIGINAL_CAPTURE_SCENE_IDS),
        "model": predictor.to_dict(), "trained_utc": utc_now()
    }
    _atomic_json(model_path, payload)
    return {
        "status": "VALIDATED_STAGE_TWO", "model_path": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path), "training_scenes": train_scenes,
        "heldout_scenes": test_scenes, "training_rows": len(training),
        "training_labels_sha256": sha256_file(labels_csv)
    }


def prepare_loso_fold(config_path: Path, labels_csv: Path, heldout_scene: str) -> dict:
    config, _ = load_configuration(config_path)

    if not _transfer_frozen_path(config).is_file():
        raise RuntimeError("Six-to-six transfer analysis is not frozen; LOSO training is blocked")

    labels_csv = _rooted(labels_csv)
    labels_manifest_path = _rooted(config["feature_predictor"]["combined_training_labels_manifest"])
    expected_labels_path = _rooted(_load_yaml(_rooted(config["predictor_label_protocol"]))["outputs"]["combined_labels"])

    if labels_csv != expected_labels_path:
        raise ValueError(
            "12-scene LOSO must use the immutable assembled label table from the prepared label workflow",
        )

    if not labels_manifest_path.is_file():
        raise FileNotFoundError("The validated 12-scene training-label manifest is missing")

    labels_manifest = json.loads(labels_manifest_path.read_text(encoding="utf-8"))
    label_protocol = _load_yaml(_rooted(config["predictor_label_protocol"]))
    expected_replacements = sorted(map(str, label_protocol.get("replacement_scene_ids", [])))

    if (labels_manifest.get("schema") != "scene_expansion_12_training_labels_v1"
        or labels_manifest.get("status") != "COMPLETE_VALIDATED"
        or labels_manifest.get("labels_csv_sha256") != sha256_file(labels_csv)
        or labels_manifest.get("labels_csv") != str(labels_csv.resolve())
        or labels_manifest.get("scene_count") != 12
        or sorted(map(str, labels_manifest.get("replacement_scene_ids", []))) != expected_replacements):
        raise ValueError("12-scene training-label manifest is absent, incomplete, or hash-invalid")

    expected_scenes = set(ORIGINAL_SCENE_IDS) | set(NEW_SCENE_IDS)

    with labels_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    required = {"scene_id", "age", "motion", "input_change", "gain_mse"}

    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Training-label CSV lacks required columns: {sorted(required)}")

    observed = {str(row["scene_id"]) for row in rows}

    if observed != expected_scenes:
        raise ValueError("LOSO labels must include exactly all 12 declared scenes before per-fold exclusion")

    if heldout_scene not in expected_scenes:
        raise ValueError(f"Unknown held-out scene: {heldout_scene}")

    train_scenes = sorted(expected_scenes - {heldout_scene})
    train = [row for row in rows if str(row["scene_id"]) in train_scenes]

    if {str(row["scene_id"]) for row in train} != set(train_scenes):
        raise ValueError("LOSO training table is missing one or more training scenes")
    assert_scene_disjoint(train_scenes, [heldout_scene])
    X = np.asarray(
        [[float(row[name]) for name in ("age", "motion", "input_change")] for row in train],
        dtype=float,
    )
    y = np.asarray([float(row["gain_mse"]) for row in train], dtype=float)
    predictor = RidgeFeaturePredictor.fit(
        X,
        y,
        alpha=float(config["feature_predictor"]["ridge_alpha"]),
        feature_names=tuple(config["feature_predictor"]["feature_names"]),
    )
    model_root = _rooted(config["feature_predictor"]["loso_model_root"])
    model_path = model_root / f"test_{heldout_scene}.json"

    if model_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing LOSO checkpoint: {model_path}")

    unit_key = f"loso_fold__{heldout_scene}__{sha256_file(labels_csv)[:12]}"
    _, state_path = _unit_paths(config, str(config["experiments"]["twelve_scene_loso"]), unit_key)

    if state_path.exists():
        existing = _read_unit_state(state_path)

        if existing is None:
            raise ValueError(f"LOSO training checkpoint is unreadable: {state_path}")

        if existing.get("status") in {"RUNNING", "COMPLETED", "VALIDATED"}:
            raise FileExistsError(f"LOSO fit checkpoint already exists; refusing to overwrite: {state_path}")

    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "RUNNING", "unit_key": unit_key,
        "experiment_id": str(config["experiments"]["twelve_scene_loso"]), "experiment_kind": "train_loso",
        "scene_id": heldout_scene, "training_labels_sha256": sha256_file(labels_csv),
        "training_scenes": train_scenes
    })
    payload = {
        "schema": "scene_expansion_12_feature_predictor_loso_v1",
        "test_scene": heldout_scene, "training_scenes": train_scenes,
        "training_rows": len(train), "feature_names": list(config["feature_predictor"]["feature_names"]),
        "ridge_alpha": float(config["feature_predictor"]["ridge_alpha"]),
        "training_labels_csv": str(labels_csv.resolve()), "training_labels_sha256": sha256_file(labels_csv),
        "training_labels_manifest": str(labels_manifest_path.resolve()),
        "training_labels_manifest_sha256": sha256_file(labels_manifest_path),
        "model": predictor.to_dict(), "trained_utc": utc_now()
    }
    payload["fold_fingerprint"] = canonical_digest({key: payload[key] for key in (
        "test_scene", "training_scenes", "feature_names", "ridge_alpha", "training_labels_sha256",
        "training_labels_manifest_sha256", "training_rows"
    )})
    _atomic_json(model_path, payload)
    model_sha = sha256_file(model_path)
    _write_unit_state(state_path, {
        "schema": UNIT_SCHEMA, "status": "COMPLETED", "unit_key": unit_key,
        "experiment_id": str(config["experiments"]["twelve_scene_loso"]), "experiment_kind": "train_loso",
        "scene_id": heldout_scene, "training_labels_sha256": sha256_file(labels_csv),
        "model_path": str(model_path.resolve()), "model_sha256": model_sha,
        "training_scenes": train_scenes
    })

    if json.loads(model_path.read_text(encoding="utf-8")).get("fold_fingerprint") != payload["fold_fingerprint"]:
        raise ValueError("Saved LOSO model failed fold fingerprint verification")

    saved_state = _read_unit_state(state_path)

    if saved_state is None:
        raise ValueError(f"LOSO training checkpoint was not saved: {state_path}")

    saved_state["status"] = "VALIDATED"
    saved_state["validated_utc"] = utc_now()
    _write_unit_state(state_path, saved_state)
    return {
        "status": "VALIDATED_STAGE_TWO", "heldout_scene": heldout_scene,
        "training_scenes": train_scenes, "training_rows": len(train),
        "model_path": str(model_path.resolve()), "model_sha256": model_sha
    }


def analyze_transfer(config_path: Path) -> dict:
    config, _ = load_configuration(config_path)
    docs = _load_documents(config)
    new_rows = [row for row in _all_manifest_rows(docs["combined_trajectory_manifest"])
                if row.get("scene_id") in NEW_SCENE_IDS]
    configuration_ids = ("FeaturePredictor_K4_H48_HIGH", "FeaturePredictor_K4_H96_HIGH")
    experiment_id = str(config["experiments"]["six_to_six_transfer"])
    rows = []
    unit_refs = []

    for trajectory in new_rows:
        for configuration_id in configuration_ids:
            unit_key = _unit_key("quality", str(trajectory["dataset_id"]), configuration_id, 1)
            _, state_path = _unit_paths(config, experiment_id, unit_key)
            state = _read_unit_state(state_path)

            if not state or state.get("status") != "VALIDATED":
                raise RuntimeError(f"Transfer evaluation lacks a validated quality unit: {unit_key}")

            summary_path = Path(state["summary_path"])

            if sha256_file(summary_path) != state.get("summary_sha256"):
                raise ValueError(f"Transfer summary hash changed: {summary_path}")

            quality_path = Path(json.loads(summary_path.read_text(encoding="utf-8"))["quality_log"])

            with quality_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    rows.append(
                        {"scene_id": trajectory["scene_id"], "trajectory_id": trajectory["dataset_id"], "configuration_id": configuration_id, **row},
                    )

            unit_refs.append(
                {"unit_key": unit_key, "summary_sha256": sha256_file(summary_path), "quality_csv_sha256": sha256_file(quality_path)},
            )

    if len(new_rows) != 12:
        raise ValueError("Six-to-six transfer freeze requires all twelve new-scene trajectories")

    analysis_id = str(config["experiments"]["six_to_six_transfer"])
    root = _experiment_root(config) / "runner" / "checkpoints" / analysis_id
    output_csv = root / "transfer_quality_rows.csv"
    candidate_csv_sha = _csv_sha256(rows)
    freeze = {
        "schema": "scene_expansion_12_transfer_freeze_v1",
        "status": "TRANSFER_EVALUATION_FROZEN_BEFORE_LOSO",
        "model_path": str(_rooted(config["feature_predictor"]["transfer_model"])),
        "model_sha256": sha256_file(_rooted(config["feature_predictor"]["transfer_model"])),
        "test_scenes": list(NEW_SCENE_IDS), "trajectory_count": len(new_rows),
        "configuration_ids": list(configuration_ids),
        "quality_rows_csv": str(output_csv.resolve()), "quality_rows_sha256": candidate_csv_sha,
        "source_units": unit_refs,
    }
    freeze_path = _transfer_frozen_path(config)

    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text(encoding="utf-8"))

        if (any(existing.get(key) != value for key, value in freeze.items())
            or not output_csv.is_file() or sha256_file(output_csv) != existing.get("quality_rows_sha256")):
            raise ValueError("The six-to-six transfer freeze is immutable and differs from current validated units")

        freeze = {**existing, "status": "TRANSFER_EVALUATION_FROZEN_BEFORE_LOSO_REUSED"}
    else:
        if output_csv.exists():
            raise FileExistsError("Transfer quality CSV exists without its freeze marker; preserve and inspect it")

        _write_csv(output_csv, rows)

        if sha256_file(output_csv) != candidate_csv_sha:
            raise ValueError("Transfer CSV failed deterministic content verification")

        freeze["frozen_utc"] = utc_now()
        _atomic_json(freeze_path, freeze)

    return freeze
