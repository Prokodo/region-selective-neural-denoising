import csv
import json
import os
from pathlib import Path

import numpy as np

from ...core.checkpoints import phase as _phase, write_state as _write_state
from ...core.dataset_generation import _prepare_generated_dataset
from ...core.io import atomic_write_json, sha256_file, stable_json
from ...core.provenance import fingerprint as _fingerprint, utc_now
from ...core.regions import candidate_regions as _candidate_regions, region_dict as _region_dict
from ...core.reporting import report_only
from ...core.runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT
from ...core.worker_execution import launch_unit as _launch_unit
from ...data.catalog import dataset_frame_paths, load_yaml, resolve_path, validate_dataset
from ...denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ...oracle.orchestration import _launch_shared_state_oracle_dataset
from ...publication.reporting_common import collect_units as _collect_units

from ...scheduling.region_selection import RidgeFeaturePredictor, assert_scene_disjoint


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _fit_feature_predictor(
    exp_dir: Path,
    config: dict,
    training_scenes: list[str],
    test_scenes: list[str],
) -> tuple[dict | None, str, str]:

    if not training_scenes or not test_scenes:
        return None, "BLOCKED", "Separate training and test scenes are not configured."

    try:
        assert_scene_disjoint(training_scenes, test_scenes)
    except ValueError as exc:
        return None, "REJECTED_LEAKAGE", str(exc)
    predictors = config.get("predictor", {})
    feature_names = tuple(map(str, predictors.get("features", ["age", "motion", "input_change"])))
    column_names = {"age": "cache_age", "motion": "motion_magnitude_mean", "input_change": "input_change_mean"}

    if any(name not in column_names for name in feature_names):
        return None, "BLOCKED", f"Unsupported predictor feature set: {feature_names}"
    state = json.loads((exp_dir / "checkpoints" / "run_state.json").read_text(encoding="utf-8"))
    oracle_records = _collect_units(exp_dir)[2]
    train_records = [record for record in oracle_records
                     if record.get("scene_id") in set(training_scenes)
                     and record.get("reference_kind") == "independent_pathtracer_monte_carlo_mean"]

    if not train_records:
        return None, "BLOCKED", "No hash-valid independent-reference oracle labels exist for configured training scenes."
    label_rows = []
    label_hashes = {}
    observed_scenes = set()
    for record in train_records:
        path = Path(record["regions_csv"])
        label_hashes[str(path.resolve())] = sha256_file(path)
        with path.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("scene_id") not in set(training_scenes):
                    continue

                if row.get("quality_target") != "independent_pathtracer_monte_carlo_mean":
                    continue
                observed_scenes.add(row["scene_id"])
                label_rows.append({
                    "dataset_id": row["dataset_id"], "scene_id": row["scene_id"],
                    "sequence_id": row["sequence_id"], "state_schedule": row["state_schedule"],
                    "state_sha256": row["state_sha256"], "frame": int(row["frame"]),
                    "region_id": int(row["region_id"]),
                    **{name: float(row[column_names[name]]) for name in feature_names},
                    "gain_mse": float(row["gain_mse"]),
                })
    missing = sorted(set(training_scenes) - observed_scenes)
    if missing:
        return None, "BLOCKED", f"No usable scene-disjoint training labels for: {missing}"
    model_fingerprint = _fingerprint({
        "training_scenes": sorted(training_scenes), "test_scenes": sorted(test_scenes),
        "features": list(feature_names), "ridge_alpha": float(predictors.get("ridge_alpha", 1.0)),
        "label_csv_sha256": label_hashes, "label_rows": len(label_rows),
    })
    model_path = exp_dir / "checkpoints" / "feature_predictor_model.json"

    if model_path.is_file():
        try:
            existing = json.loads(model_path.read_text(encoding="utf-8"))
            if existing.get("fingerprint") == model_fingerprint:
                RidgeFeaturePredictor.from_dict(existing["model"])
                return existing, "PASS", ""
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
    X = np.asarray([[row[name] for name in feature_names] for row in label_rows], dtype=float)
    y = np.asarray([row["gain_mse"] for row in label_rows], dtype=float)
    model = RidgeFeaturePredictor.fit(
        X,
        y,
        alpha=float(predictors.get("ridge_alpha", 1.0)),
        feature_names=feature_names,
    )
    labels_path = exp_dir / "measurements" / "feature_predictor" / "training_labels.csv"
    _atomic_csv(labels_path, label_rows)
    result = {
        "schema": "research_feature_predictor_v1", "fingerprint": model_fingerprint,
        "model": model.to_dict(), "training_scenes": sorted(training_scenes),
        "test_scenes": sorted(test_scenes), "training_dataset_ids": sorted({row["dataset_id"] for row in label_rows}),
        "training_label_rows": len(label_rows), "training_label_sha256": label_hashes,
        "training_labels_csv": str(labels_path.resolve()),
        "training_labels_csv_sha256": sha256_file(labels_path),
        "target": "per-region MSE gain against independent PathTracer reference"
    }
    atomic_write_json(model_path, result)
    return result, "PASS", ""


def extend_feature_predictor(experiment_id: str, profile: str, force: bool = False) -> tuple[int, dict]:
    """Add scene-disjoint predictor evidence to a completed experiment without rerunning it."""
    exp_dir = ROOT / "results" / experiment_id
    metadata_path = exp_dir / "metadata.json"
    state_path = exp_dir / "checkpoints" / "run_state.json"

    if not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"Unknown or incomplete experiment: {experiment_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base_config = load_yaml(exp_dir / "config.yaml")
    extension_path = CONFIG_DIR / f"{profile}.yaml"
    extension_config = load_yaml(extension_path)

    if base_config.get("dataset_id") != extension_config.get("dataset_id"):
        raise ValueError("Predictor profile must use the same held-out test dataset as the experiment")

    if stable_json(base_config.get("regions")) != stable_json(extension_config.get("regions")):
        raise ValueError("Predictor extension must use the experiment's region geometry and budgets")

    if stable_json(base_config.get("oidn")) != stable_json(extension_config.get("oidn")):
        raise ValueError("Predictor extension must use the experiment's OIDN configuration")

    config = dict(base_config)
    config["predictor"] = extension_config.get("predictor", {})
    training_scenes = list(map(str, config["predictor"].get("training_scenes", [])))
    test_scenes = list(map(str, config["predictor"].get("test_scenes", [])))
    assert_scene_disjoint(training_scenes, test_scenes)

    manifest = load_yaml(DATASET_MANIFEST_PATH).get("datasets", {})
    training_entries = [(dataset_id, row) for dataset_id, row in manifest.items()
                        if row.get("scene_id") in training_scenes
                        and str(row.get("split", "")).lower() in {"train", "training"}
                        and row.get("independent_reference_available")]
    test_entries = [(dataset_id, row) for dataset_id, row in manifest.items()
                    if row.get("scene_id") in test_scenes
                    and str(row.get("split", "")).lower() in {"test", "testing"}
                    and row.get("independent_reference_available")]

    if not training_entries or not test_entries:
        raise ValueError("Manifest lacks independent-reference train or held-out test sequences")

    if not set(training_scenes).issubset({row["scene_id"] for _, row in training_entries}):
        raise ValueError("At least one configured training scene has no registered independent-reference sequence")

    if not set(test_scenes).issubset({row["scene_id"] for _, row in test_entries}):
        raise ValueError("At least one configured test scene has no registered independent-reference sequence")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    _phase(state, "feature_predictor_training_oracle", "RUNNING",
        "Collecting independent-reference oracle labels from scene-disjoint training scenes.",
        training_scenes=training_scenes, datasets=[dataset_id for dataset_id, _ in training_entries])
    _write_state(state_path, state)
    oracle_force = force
    failures = []
    reused_training_oracles = []
    existing_oracles = _collect_units(exp_dir)[2]
    sweep = load_yaml(CONFIG_DIR / "oracle" / "sweep.yaml")
    expected_frames = list(map(int, sweep["frames"]))
    expected_budgets = list(map(int, sweep["budgets"]))
    expected_states = sweep["state_schedules"]
    for train_dataset_id, entry in training_entries:
        entry, _ = _prepare_generated_dataset({"dataset_id": train_dataset_id}, entry)
        validation = validate_dataset(ROOT, entry, expected_frames)
        record = None
        info: dict = {}

        if not oracle_force:
            oracle_config_hash = sha256_file(CONFIG_DIR / "oracle" / "sweep.yaml")
            expected_common_state_count = len(expected_states) * (len(expected_frames) - 1)

            def inputs_match(candidate: dict) -> bool:
                for frame in expected_frames:
                    paths = dataset_frame_paths(ROOT, entry, frame)

                    for role, path in paths.items():
                        if role not in {"color", "albedo", "normal", "reference", "motion"}:
                            continue

                        if candidate.get("input_sha256", {}).get(
                            str(path.resolve())
                        ) != sha256_file(path):
                            return False

                return True

            record = next(
                (
                    candidate
                    for candidate in existing_oracles
                    if candidate.get("dataset_id") == train_dataset_id
                    and candidate.get("scene_id") == entry.get("scene_id")
                    and candidate.get("sequence_id") == entry.get("sequence_id")
                    and candidate.get("reference_kind")
                    == "independent_pathtracer_monte_carlo_mean"
                    and candidate.get("frames") == expected_frames
                    and candidate.get("budgets") == expected_budgets
                    and candidate.get("state_schedules") == expected_states
                    and candidate.get("oracle_config_sha256") == oracle_config_hash
                    and candidate.get("common_state_count")
                    == expected_common_state_count
                    and inputs_match(candidate)
                ),
                None,
            )

        if record and validation.get("independent_reference_available"):
            reused_training_oracles.append(train_dataset_id)
        else:
            record, info, validation = _launch_shared_state_oracle_dataset(
                exp_dir,
                state,
                config,
                train_dataset_id,
                entry,
                oracle_force,
            )

        if record is None or not validation.get("independent_reference_available"):
            failures.append({
                "dataset_id": train_dataset_id,
                "detail": info.get("blocked", info.get("attempt")),
            })

    if failures:
        _phase(
            state,
            "feature_predictor_training_oracle",
            "INCOMPLETE",
            f"Training oracle labels incomplete: {failures}",
        )
        _phase(state, "feature_predictor", "BLOCKED", "Scene-disjoint training oracle labels are incomplete.")
        _write_state(state_path, state)
        report_code, report = report_only(experiment_id)
        return 2, {
            "experiment_id": experiment_id,
            "status": "BLOCKED",
            "failures": failures,
            "report": report.get("report"),
        }
    _phase(state, "feature_predictor_training_oracle", "VALIDATED_REFERENCE",
        "All configured training trajectories have hash-valid independent-reference oracle labels.",
        training_scenes=training_scenes, datasets=[dataset_id for dataset_id, _ in training_entries])

    model, predictor_status, predictor_detail = _fit_feature_predictor(exp_dir, config, training_scenes, test_scenes)
    if not model:
        _phase(state, "feature_predictor", predictor_status, predictor_detail)
        _write_state(state_path, state)
        report_code, report = report_only(experiment_id)
        return 2, {
            "experiment_id": experiment_id,
            "status": predictor_status,
            "detail": predictor_detail,
            "report": report.get("report"),
        }

    test_oracle_records = []
    for test_dataset_id, entry in test_entries:
        entry, _ = _prepare_generated_dataset({"dataset_id": test_dataset_id}, entry)
        record, info, validation = _launch_shared_state_oracle_dataset(
            exp_dir,
            state,
            config,
            test_dataset_id,
            entry,
            oracle_force,
            model,
        )

        if record is None or not validation.get("independent_reference_available"):
            failures.append({
                "dataset_id": test_dataset_id,
                "detail": info.get("blocked", info.get("attempt")),
            })
        else:
            test_oracle_records.append(record)
    test_oracle_status = "VALIDATED_REFERENCE" if not failures else "INCOMPLETE"
    test_oracle_detail = (
        "FeaturePredictor and baselines evaluated on the same held-out cache states."
        if not failures
        else f"Held-out oracle comparison incomplete: {failures}"
    )
    _phase(
        state,
        "feature_predictor_test_oracle",
        test_oracle_status,
        test_oracle_detail,
        datasets=[row[0] for row in test_entries],
    )

    sequence_worker = ROOT / "src" / "research_pipeline" / "workers/sequence.py"
    implementation = oidn_implementation_record()
    binary_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
    seq_frames = list(map(int, config["sequence"]["frames"]))
    sequence_failures = []
    sequence_count = 0
    feature_predictor_sequence_count = 0
    baseline_extension_sequence_count = 0
    budgets = list(map(int, config["sequence"]["budget_regions"]))
    replicate_count = int(config["sequence"]["replicates_per_policy"])
    for test_dataset_id, entry in test_entries:
        validation = validate_dataset(ROOT, entry, seq_frames)
        if not validation.get("independent_reference_available"):
            sequence_failures.append({"dataset_id": test_dataset_id, "detail": "independent reference unavailable"})
            continue
        regions = _candidate_regions(config, entry)
        chosen_count = int(config["regions"]["feature_candidate_count"])

        if chosen_count == 4 and len(regions) >= 16:
            sequence_regions = [region for region in regions if region.region_id in [0, 5, 10, 15]]
        else:
            sequence_regions = regions[:chosen_count]
        policies_for_dataset = (["FeaturePredictor"] if test_dataset_id == base_config["dataset_id"]
                                else list(config["sequence"]["policies"]))
        frame_hashes = {}
        for frame in seq_frames:
            for role, path in dataset_frame_paths(ROOT, entry, frame).items():
                frame_hashes[f"{frame}:{role}"] = sha256_file(path)

        for policy in policies_for_dataset:
            for budget_index, budget in enumerate(budgets):
                if policy in ("FullRUN", "AlwaysReuse") and budget_index > 0:
                    continue

                if budget > len(sequence_regions):
                    sequence_failures.append({
                        "dataset_id": test_dataset_id,
                        "detail": (
                            f"budget {budget} exceeds {len(sequence_regions)} "
                            "candidate regions"
                        ),
                    })
                    continue

                for rep in range(1, replicate_count + 1):
                    is_predictor = policy == "FeaturePredictor"
                    if policy not in (
                            "FullRUN", "AlwaysReuse", "Random", "Age", "Motion",
                            "AgeMotion", "ClairvoyantOracle", "FeaturePredictor"
                    ):
                        sequence_failures.append({"dataset_id": test_dataset_id, "detail": f"unsupported policy {policy}"})
                        continue
                    job = {
                        "schema": "research_sequence_job_v1",
                        "oidn_implementation": implementation,
                        "binary_dir": str(binary_dir),
                        "dataset_id": test_dataset_id, "scene_id": entry["scene_id"],
                        "sequence_id": entry["sequence_id"],
                        "input_dir": str(resolve_path(ROOT, entry["input_dir"])),
                        "input_patterns": {
                            **entry["inputs"],
                            "reference": entry.get(
                                "reference_pattern", entry.get("proxy_reference")
                            ),
                        },
                        "reference_kind": entry["reference_kind"],
                        "independent_reference_available": True,
                        "motion_vector_pattern": str(resolve_path(
                            ROOT,
                            entry["motion_vector_pattern"].format(frame="{frame}"),
                        )),
                        "motion_vector_channels": entry.get("motion_vector_channels", [0, 1]),
                        "resolution": entry["resolution"], "frames": seq_frames,
                        "regions": [_region_dict(region) for region in sequence_regions],
                        "policy": policy, "budget_regions": budget, "replicate": rep,
                        "seed": int(config["seed"]) + rep - 1, "save_samples": True,
                    }
                    if is_predictor:
                        job["feature_predictor_model"] = model["model"]
                        model_path = (
                            exp_dir
                            / "checkpoints"
                            / "feature_predictor_model.json"
                        )
                        job["feature_predictor_model_sha256"] = sha256_file(model_path)
                    payload = {
                        "job": job, "extension_config": config,
                        "extension_config_sha256": sha256_file(extension_path),
                        "input_manifest_sha256": validation.get("input_manifest_sha256"),
                        "frame_input_hashes": frame_hashes,
                        "worker_sha256": sha256_file(sequence_worker),
                        "oidn_implementation_sha256": implementation["sha256"],
                        "oidn_binary_hashes": {name: sha256_file(binary_dir / name) for name in
                                               ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")}
                    }
                    unit_key = f"{test_dataset_id}_{policy}_k{budget}_rep{rep}"
                    record, info = _launch_unit(
                        exp_dir,
                        state,
                        "sequential_validation",
                        unit_key,
                        sequence_worker,
                        job,
                        payload,
                        force,
                    )

                    if record is None:
                        sequence_failures.append(
                            {
                                "dataset_id": test_dataset_id,
                                "policy": policy,
                                "budget": budget,
                                "replicate": rep,
                                "detail": info.get("attempt"),
                            }
                        )
                    else:
                        sequence_count += 1
                        if is_predictor:
                            feature_predictor_sequence_count += 1
                        else:
                            baseline_extension_sequence_count += 1

    expected_sequence_count = 0
    for test_dataset_id, _ in test_entries:
        policies = ["FeaturePredictor"] if test_dataset_id == base_config["dataset_id"] else config["sequence"]["policies"]
        for policy in policies:
            expected_sequence_count += (1 if policy in ("FullRUN", "AlwaysReuse") else len(budgets)) * replicate_count
    expected_feature_predictor_count = len(test_entries) * len(budgets) * replicate_count
    expected_baseline_extension_count = expected_sequence_count - expected_feature_predictor_count
    status = "PASS" if not failures and not sequence_failures and sequence_count == expected_sequence_count else "INCOMPLETE"
    _phase(state, "feature_predictor", status, "",
        training_scenes=training_scenes, test_scenes=test_scenes,
        training_dataset_ids=[dataset_id for dataset_id, _ in training_entries],
        test_dataset_ids=[dataset_id for dataset_id, _ in test_entries],
        model_path=str((exp_dir / "checkpoints" / "feature_predictor_model.json").resolve()),
        model_sha256=sha256_file(exp_dir / "checkpoints" / "feature_predictor_model.json"),
        training_label_rows=model.get("training_label_rows"),
        sequence_runs=feature_predictor_sequence_count,
        expected_sequence_runs=expected_feature_predictor_count,
        failures=failures + sequence_failures)
    if not failures and not sequence_failures:
        _phase(state, "feature_predictor_test_oracle", "VALIDATED_REFERENCE",
            "",
            datasets=[dataset_id for dataset_id, _ in test_entries])
        baseline = state.setdefault("phases", {}).get("baseline_policies", {})
        available_policies = {"FeaturePredictor"}
        available_policies.update({
            str(record["policy"])
            for record in _collect_units(exp_dir)[1]
            if record.get("dataset_id") in {dataset_id for dataset_id, _ in test_entries}
            and isinstance(record.get("policy"), str)
        })
        baseline["policies"] = sorted(set(baseline.get("policies", [])) | available_policies)
        baseline["detail"] = ""
        _phase(state, "held_out_sequential_policies", "VALIDATED_REFERENCE", "",
            sequence_runs=sequence_count, expected_sequence_runs=expected_sequence_count,
            feature_predictor_runs=feature_predictor_sequence_count,
            baseline_runs=baseline_extension_sequence_count,
            test_dataset_ids=[dataset_id for dataset_id, _ in test_entries])
    else:
        _phase(state, "held_out_sequential_policies", "INCOMPLETE",
            f"Held-out sequential policy units completed {sequence_count}/{expected_sequence_count}.",
            failures=sequence_failures)

    extension_record = {
        "schema": "research_feature_predictor_extension_v1",
        "status": status, "profile": profile,
        "profile_config_path": str(extension_path.resolve()),
        "profile_config_sha256": sha256_file(extension_path),
        "base_experiment_id": experiment_id,
        "training_scenes": training_scenes, "test_scenes": test_scenes,
        "training_dataset_ids": [dataset_id for dataset_id, _ in training_entries],
        "reused_hash_valid_training_oracles": reused_training_oracles,
        "test_dataset_ids": [dataset_id for dataset_id, _ in test_entries],
        "model_path": str((exp_dir / "checkpoints" / "feature_predictor_model.json").resolve()),
        "model_sha256": sha256_file(exp_dir / "checkpoints" / "feature_predictor_model.json"),
        "training_label_rows": model.get("training_label_rows"),
        "oracle_records": [record.get("metrics_csv") for record in test_oracle_records],
        "sequence_runs": sequence_count, "expected_sequence_runs": expected_sequence_count,
        "feature_predictor_sequence_runs": feature_predictor_sequence_count,
        "baseline_extension_sequence_runs": baseline_extension_sequence_count,
        "failures": failures + sequence_failures, "updated_utc": utc_now(),
    }
    atomic_write_json(exp_dir / "checkpoints" / "feature_predictor_extension.json", extension_record)
    _write_state(state_path, state)
    metadata["last_run_utc"] = utc_now()
    metadata["feature_predictor_extension"] = extension_record
    atomic_write_json(metadata_path, metadata)
    report_code, report = report_only(experiment_id)
    result = {
        "experiment_id": experiment_id, "status": status,
        "feature_predictor": state["phases"]["feature_predictor"],
        "training_dataset_ids": extension_record["training_dataset_ids"],
        "test_dataset_ids": extension_record["test_dataset_ids"],
        "model_path": extension_record["model_path"],
        "sequence_runs": f"{sequence_count}/{expected_sequence_count}",
        "report": report.get("report")
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (0 if status == "PASS" and report_code == 0 else 2), result
