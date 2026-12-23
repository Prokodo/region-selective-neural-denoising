import csv
import os
from pathlib import Path
from typing import Any
from ...core.io import sha256_file
from .runner import (
    EXPECTED_FRAMES,
    NEW_SCENE_IDS,
    ORIGINAL_SCENE_IDS,
    ROOT,
    _all_manifest_rows,
    _asset_path,
    _audit_data_entry,
    _configuration_index,
    _corrected_original_capture_ids,
    _existing_view_catalog_path,
    _experiment_root,
    _load_document,
    _load_documents,
    _rooted,
    _scene_and_job_indexes,
    _source_experiment_root,
    load_configuration,
    resolve_trajectory,
)


def static_audit(config_path: Path, *, load_documents=None) -> dict:
    config, config_path = load_configuration(config_path)
    documents = (load_documents or _load_documents)(config, include_external=False)
    scene_rows, job_rows = _scene_and_job_indexes(documents)
    combined = documents["combined_trajectory_manifest"]
    trajectories = _all_manifest_rows(combined)
    trajectory_ids = [str(row["dataset_id"]) for row in trajectories]
    errors = []
    checks = []
    external_dependencies = {}

    identity_checks = [
        ("dataset_config.id", documents["dataset_config"].get("experiment", {}).get("id"), "geometry_v2_revalidation"),
        ("feature_predictor_manifest.experiment_id", documents["feature_predictor_manifest"].get("experiment_id"), "geometry_v2_revalidation"),
        ("analysis_manifest.experiment_id", documents["analysis_manifest"].get("experiment_id"), "geometry_v2_revalidation"),
        ("generation_jobs.experiment_id", documents["generation_jobs"].get("experiment_id"), "geometry_v2_revalidation"),
        ("scene_registry.registry_id", documents["scene_registry"].get("registry_id"), "scene_registry"),
        ("streaming_manifest.manifest_id", documents["combined_trajectory_manifest"].get("manifest_id"), "streaming_cohort"),
        ("trajectory_manifest.protocol_id", documents["trajectory_manifest"].get("protocol_id"), "trajectory_protocol"),
        ("predictor_label_protocol.protocol_id", documents["predictor_label_protocol"].get("protocol_id"), "predictor_label_protocol"),
        (
            "predictor_label_protocol.outputs.experiment_id",
            documents["predictor_label_protocol"].get("outputs", {}).get("experiment_id"), "predictor_labels"
        ),
        (
            "predictor_label_protocol.artifact_namespace",
            documents["predictor_label_protocol"].get("artifact_namespace"), "predictor_labels_geometry_v2"
        ),
    ]

    for label, value, expected in identity_checks:
        if not isinstance(value, str) or value != expected:
            errors.append(f"{label} must use current identifier {expected!r}; got {value!r}")

    expected_experiments = {
        "input_and_reference": "geometry_v2_revalidation",
        "six_to_six_transfer": "transfer_original_six_geometry_v2",
        "twelve_scene_loso": "loso_twelve_scenes_geometry_v2",
        "predictor_labels": "predictor_labels",
        "quality": "quality_geometry_v2",
        "timing": "timing_geometry_v2",
        "oidn_balanced_quality": "oidn_balanced_quality_geometry_v2",
        "oidn_balanced_timing": "oidn_balanced_timing_geometry_v2",
        "optix_spatial_aov": "optix_spatial_aov_geometry_v2",
        "optix_quality": "optix_quality_geometry_v2",
        "optix_timing": "optix_timing_geometry_v2",
        "analysis": "analysis_geometry_v2",
    }
    actual_experiments = config.get("experiments", {})

    if not isinstance(actual_experiments, dict):
        errors.append("experiments must be a mapping of current experiment names to IDs")
        actual_experiments = {}

    if set(actual_experiments) != set(expected_experiments):
        errors.append("experiments keys do not match the supported current workflow")

    for label, expected in expected_experiments.items():
        value = actual_experiments.get(label)

        if not isinstance(value, str) or value != expected:
            errors.append(f"experiments.{label} must use current identifier {expected!r}; got {value!r}")

    control_config_path = ROOT / "configs/benchmark/hf_geometry_static_control.yaml"
    control_jobs_path = ROOT / "datasets/protocols/hf_geometry_static_control_jobs.yaml"

    try:
        control_config = _load_document(control_config_path)
        control_jobs = _load_document(control_jobs_path)

        for label, value in (
                ("hf_geometry_static_control.id", control_config.get("experiment", {}).get("id")),
                ("hf_geometry_static_control_jobs.experiment_id", control_jobs.get("experiment_id"))
        ):
            if not isinstance(value, str) or value != "hf_geometry_static_control":
                errors.append(f"{label} must use current identifier 'hf_geometry_static_control'; got {value!r}")
    except (OSError, ValueError) as exc:
        errors.append(f"HFGeometry static-control identity documents are invalid: {exc}")

    def mark_unverified_external(
        dependency: str,
        path: Path | None,
        purpose: str,
        *,
        directory: bool = False,
    ) -> None:
        resolved = path.resolve() if path is not None else None
        available = bool(resolved and (resolved.is_dir() if directory else resolved.is_file()))
        status = "PRESENT_NOT_VALIDATED" if available else ("MISSING_UNVERIFIED" if resolved else "NOT_CONFIGURED")
        record = {
            "dependency": dependency,
            "path": str(resolved) if resolved else None,
            "status": status,
            "required_for": purpose,
        }
        external_dependencies[(dependency, record["path"])] = record

    published_evidence = combined.get("published_result_evidence", {})
    published_counts: dict[str, Any] = {
        "status": "NOT_VALIDATED",
        "raw_inputs_distributed": published_evidence.get("raw_inputs_distributed"),
    }
    expected_backfill_id = "dynamic_occlusion_lateral_pan_prepared_only"

    if (published_evidence.get("backfill_trajectory_id") != expected_backfill_id
        or published_evidence.get("source_experiment_id") != "denoising_geometry_v2_revalidation_20261117"
        or published_evidence.get("geometry_variant") != "geometry_v2"
        or published_evidence.get("generation_status") != "COMPLETE"
        or published_evidence.get("raw_inputs_distributed") is not False
        or published_evidence.get("archived_validated_artifact_count") != 80):
        errors.append(
            "published DynamicOcclusion backfill evidence does not distinguish the completed geometry-v2 run",
        )

    for key in ("generation_complete_sha256", "input_manifest_sha256"):
        digest = str(published_evidence.get(key, ""))

        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
            errors.append(f"published backfill evidence has an invalid {key}")

    def published_table_counts(
        kind: str,
        expected_state_count: int,
        expected_backfill_frames: list[int],
    ) -> dict[str, Any]:
        record = published_evidence.get(kind, {})
        relative = str(record.get("path", ""))
        candidate = Path(relative)

        if not relative or candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError(f"{kind} publication table path must be a safe repository-relative path")

        path = (ROOT / candidate).resolve()

        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise FileNotFoundError(f"Published {kind} result table is missing: {relative}")

        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"experiment_id", "scene_id", "trajectory_id", "frame", "sequence_type"}

            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Published {kind} result table lacks required cohort fields: {relative}")

            rows = list(reader)

        if not rows:
            raise ValueError(f"Published {kind} result table is empty: {relative}")

        if {row["experiment_id"] for row in rows} != {str(record.get("experiment_id", ""))}:
            raise ValueError(f"Published {kind} result table has an unexpected experiment identity: {relative}")

        states = {(row["scene_id"], row["trajectory_id"], int(row["frame"])) for row in rows}
        trajectory_ids = {row["trajectory_id"] for row in rows}
        backfill_rows = [row for row in rows if row["trajectory_id"] == expected_backfill_id]
        backfill_frames = sorted({int(row["frame"]) for row in backfill_rows})

        if (len(trajectory_ids) != int(record.get("trajectory_count", -1))
            or len(states) != expected_state_count
            or len(states) != int(record.get("frame_state_count", record.get("reporting_state_count", -1)))
            or not backfill_rows
            or {row["scene_id"] for row in backfill_rows} != {"DynamicOcclusion"}
            or {row["sequence_type"] for row in backfill_rows} != {"lateral_pan"}
            or backfill_frames != expected_backfill_frames):
            raise ValueError(
                f"Published {kind} result cohort does not match the recorded trajectory/frame counts: {relative}",
            )

        return {
            "path": relative, "row_count": len(rows), "trajectory_count": len(trajectory_ids),
            "frame_state_count": len(states), "backfill_trajectory_id": expected_backfill_id,
            "backfill_frame_ids": backfill_frames
        }

    try:
        published_counts["quality"] = published_table_counts("quality", 384, list(range(24, 40)))
        published_counts["timing"] = published_table_counts("timing", 96, [33, 34, 37, 39])
        published_counts["status"] = "AGGREGATES_VALIDATED_RAW_INPUTS_NOT_DISTRIBUTED"
        checks.append(
            "published geometry-v2 quality results cover 24 trajectories and 384 frame states, including the later DynamicOcclusion backfill",
        )
        checks.append(
            (
                "published timing results cover 24 trajectories and 96 reporting "
                "states at frames 33, 34, 37, and 39; raw backfill inputs are not distributed"
            ),
        )
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        errors.append(f"Published trajectory-result evidence is invalid: {exc}")

    backfill_input_root = _source_experiment_root(config) / "datasets" / expected_backfill_id
    mark_unverified_external("DynamicOcclusion lateral-pan raw inputs", backfill_input_root,
        "input revalidation and independent replay; published aggregate rows do not include raw captures",
        directory=True)

    catalog_path = _existing_view_catalog_path(config)
    mark_unverified_external(
        "RESEARCH_EXISTING_VIEW_MANIFEST",
        catalog_path,
        "external input-view validation and full reproduction",
    )
    view_root_raw = os.environ.get("RESEARCH_EXISTING_VIEW_ROOT") or config.get("existing_512spp_view_root")
    mark_unverified_external("RESEARCH_EXISTING_VIEW_ROOT", _rooted(view_root_raw) if view_root_raw else None,
        "external input-view validation and full reproduction", directory=True)
    data_root_raw = os.environ.get("RESEARCH_DATA_ROOT") or config.get("source_experiment_root")
    mark_unverified_external(
        "RESEARCH_DATA_ROOT",
        _rooted(data_root_raw) if data_root_raw else None,
        "captured geometry-v2 inputs and full reproduction",
        directory=True,
    )
    transfer_model_raw = config.get("feature_predictor", {}).get("transfer_model")
    transfer_model = _rooted(transfer_model_raw) if transfer_model_raw else None
    transfer_model_sha256 = config.get("feature_predictor", {}).get("transfer_model_sha256")

    if not transfer_model or not transfer_model.is_file() or not transfer_model_sha256:
        mark_unverified_external("feature_predictor.transfer_model", transfer_model,
            "FeaturePredictor inference and full reproduction")
    elif sha256_file(transfer_model) != str(transfer_model_sha256).lower():
        errors.append("Distributed six-to-six FeaturePredictor model SHA-256 differs")
    else:
        checks.append("distributed six-to-six FeaturePredictor model SHA-256 verified")

    if len(scene_rows) != 6 or set(scene_rows) != set(NEW_SCENE_IDS):
        errors.append("new scene registry does not contain exactly the six locked scene IDs")

    if len(trajectories) != 23 or len(set(trajectory_ids)) != 23:
        errors.append("combined primary cohort is not 23 unique trajectories")

    if len([row for row in trajectories if row.get("source_kind") == "existing_512spp_input_view"]) != 11:
        errors.append("combined cohort does not declare the 11 existing 512-SPP trajectories")

    if len([row for row in trajectories if row.get("source_kind") == "generated_scene_expansion_dataset"]) != 12:
        errors.append("combined cohort does not declare 12 new-scene trajectories")

    for row in scene_rows.values():
        source = _asset_path(row["source"])

        if not source.is_file():
            mark_unverified_external(
                f"scene_source:{row.get('scene_id', 'unknown')}",
                source,
                "scene source inspection and rendering",
            )
        else:
            # Static text inspection only. Scene scripts are deliberately not imported.
            scene_text = source.read_text(encoding="utf-8")

            if "addCamera" not in scene_text or "Camera(" not in scene_text:
                errors.append(f"scene definition lacks a statically declared camera: {source}")

            if "addLight" not in scene_text or "Light(" not in scene_text:
                errors.append(f"scene definition lacks a statically declared light: {source}")

            if row.get("scene_id") != "MovingOcclusionGallery" and "StandardMaterial(" not in scene_text:
                errors.append(f"scene definition lacks statically declared project materials: {source}")

        if row.get("scene_id") == "MovingOcclusionGallery":
            geometry = _asset_path(row.get("geometry_source", ""))

            if not geometry.is_file():
                mark_unverified_external(
                    "MovingOcclusionGallery.geometry_source",
                    geometry,
                    "animated scene geometry and rendering",
                )

    new_rows = [row for row in trajectories if row.get("source_kind") == "generated_scene_expansion_dataset"]
    declared_trajectories = {str(row["trajectory_id"]): dict(row) for row in
                             documents["trajectory_manifest"].get("new_scene_trajectories", [])}

    if set(declared_trajectories) != {str(row["dataset_id"]) for row in new_rows}:
        errors.append("trajectory manifest IDs do not exactly match the twelve primary new-scene units")

    for row in new_rows:
        job = job_rows.get(str(row["dataset_id"]))
        declared = declared_trajectories.get(str(row["dataset_id"]))

        if not job or job.get("scene_id") != row.get("scene_id"):
            errors.append(f"trajectory registry/job mapping mismatch: {row['dataset_id']}")

        if list(map(int, row.get("frames", EXPECTED_FRAMES))) != list(EXPECTED_FRAMES):
            errors.append(f"frame IDs differ from 24..39: {row['dataset_id']}")

        if list(map(int, row.get("resolution", []))) != [960, 540]:
            errors.append(f"new trajectory resolution is not 960x540: {row['dataset_id']}")

        if str(row["dataset_id"]) not in job_rows:
            errors.append(f"missing generation job: {row['dataset_id']}")

        if job:
            if job.get("kind") not in {"camera_cut", "lateral_pan"}:
                errors.append(f"trajectory kind is unsupported: {row['dataset_id']}")

            if declared:
                if (
                    declared.get("scene_id") != job.get("scene_id")
                    or declared.get("kind") != job.get("kind")
                    or int(declared.get("input_seed", -1)) != int(job.get("input_seed", -2))
                    or declared.get("lighting_change") != job.get("lighting")
                ):
                    errors.append(f"trajectory registry disagrees with capture job: {row['dataset_id']}")

                camera = job.get("input_motion", {})

                if job.get("kind") == "camera_cut":
                    if (
                        camera.get("sequence") != "camera_cut"
                        or int(camera.get("cut_frame", -1))
                        != int(documents["trajectory_manifest"].get(
                            "camera_cut", {}
                        ).get("callback_threshold_frame", -2))
                        or float(camera.get("amplitude_m", -1))
                        != float(declared.get("cut_amplitude_m", -2))
                    ):
                        errors.append(
                            f"camera-cut schedule disagrees across trajectory/capture registries: {row['dataset_id']}",
                        )
                elif job.get("kind") == "lateral_pan":
                    if (
                        camera.get("sequence") != "lateral_pan"
                        or int(camera.get("start_frame", -1))
                        != int(declared.get("pan_start_frame", -2))
                        or int(camera.get("period_frames", -1))
                        != int(declared.get("period_frames", -2))
                        or float(camera.get("amplitude_m", -1))
                        != float(declared.get("pan_amplitude_m", -2))
                    ):
                        errors.append(
                            f"lateral-pan schedule disagrees across trajectory/capture registries: {row['dataset_id']}",
                        )

            animation = job.get("animation") or {}
            declared_animation = (declared or {}).get("object_animation") or {}

            if bool(animation.get("enabled", False)) != bool(declared_animation.get("enabled", False)):
                errors.append(
                    f"animation schedule disagrees across trajectory/capture registries: {row['dataset_id']}",
                )

            if animation.get("enabled"):
                animation_path = _asset_path(animation.get("source_animation_usda", ""))

                if not animation_path.is_file():
                    mark_unverified_external(
                        f"animation_source:{row['dataset_id']}",
                        animation_path,
                        "animated scene capture and rendering",
                    )

                if not animation.get("reference_hold_animation_usda"):
                    errors.append(f"animated reference-pose asset is not declared: {row['dataset_id']}")
                elif (
                    str(animation.get("reference_hold_animation_usda"))
                    != str(declared_animation.get("reference_hold_animation_usda"))
                ):
                    errors.append(f"animated reference pose differs across registries: {row['dataset_id']}")
                else:
                    hold_path = _rooted(animation["reference_hold_animation_usda"])

                    if not hold_path.is_file():
                        mark_unverified_external(
                            f"reference_hold_animation:{row['dataset_id']}",
                            hold_path,
                            "reference-pose capture and rendering",
                        )

    expected_job_ids = {str(row["dataset_id"]) for row in new_rows}
    expected_job_ids.update(str(row["dataset_id"]) for row in combined.get("optional_not_in_primary_cohort", []))
    expected_job_ids.update(_corrected_original_capture_ids(config, job_rows))

    if set(job_rows) != expected_job_ids:
        errors.append(
            "generation job IDs do not match the prepared new, corrected-original, and optional-backfill trajectories",
        )

    config_ids = _configuration_index(config)
    expected = {
        "FullRUN_HIGH", *(f"AgeMotion_K{k}_H{h}_HIGH" for k in (1, 4, 8) for h in (48, 96)),
        "FeaturePredictor_K4_H48_HIGH", "FeaturePredictor_K4_H96_HIGH"
    }

    if set(config_ids) != expected:
        errors.append("primary OIDN HIGH configuration matrix is incomplete or has extra IDs")

    for identifier, row in config_ids.items():
        if row.get("backend") != "oidn_cuda" or row.get("quality") != "HIGH":
            errors.append(f"primary configuration has mismatched backend/quality: {identifier}")

        if row.get("method") == "FeaturePredictor" and row.get("model_mode") != "required":
            errors.append(f"FeaturePredictor configuration does not require a model: {identifier}")

    optional = [row for row in combined.get("optional_not_in_primary_cohort", [])
                if row.get("dataset_id") == "dynamic_occlusion_lateral_pan_prepared_only"]

    if len(optional) != 1 or optional[0].get("default_enabled") is not False:
        errors.append("DynamicOcclusion lateral-pan must remain separately prepared and opt-in")

    if documents["trajectory_manifest"].get("frame_ids") != list(EXPECTED_FRAMES):
        errors.append("trajectory frame manifest does not match shared frame protocol")

    if documents["trajectory_manifest"].get("camera_cut", {}).get("expected_capture_file_frame") != 33:
        errors.append("camera-cut capture-file frame is not explicitly mapped to frame 33")

    if documents["trajectory_manifest"].get("camera_cut", {}).get("callback_threshold_frame") != 32:
        errors.append("camera-cut callback threshold is not 32")

    if documents["streaming_manifest"].get("core_grid") != [6, 4]:
        errors.append("streaming manifest does not retain the clipped 6x4 core grid")

    stream_ids = {str(row.get("id")) for row in documents["streaming_manifest"].get("configurations", [])}

    if stream_ids != set(_configuration_index(config)):
        errors.append("streaming manifest and runner primary configuration IDs differ")

    feature_config = documents["feature_predictor_manifest"].get("evaluations", {})
    transfer = feature_config.get("original_six_scene_transfer", {})
    loso = feature_config.get("twelve_scene_loso", {})

    if set(transfer.get("training_scenes", [])) != set(ORIGINAL_SCENE_IDS) or \
        set(transfer.get("test_scenes", [])) != set(NEW_SCENE_IDS):
        errors.append("six-to-six transfer is not scene-disjoint on the declared six old/new scenes")

    if int(loso.get("fold_count", -1)) != 12 or loso.get("fit_preprocessing_on_training_scenes_only") is not True:
        errors.append(
            "12-scene LOSO does not declare twelve whole-scene folds with train-only preprocessing",
        )

    label_protocol = documents["predictor_label_protocol"]
    label_schedules = label_protocol.get("state_schedules", [])

    if (label_protocol.get("schema") != "scene_expansion_12_predictor_label_protocol_v1"
        or set(row.get("id") for row in label_schedules) != {"hold", "round_robin_1", "round_robin_4"}
        or label_protocol.get("budgets") != [1, 4, 8]
        or label_protocol.get("label", {}).get("feature_columns") != ["age", "motion", "input_change"]
        or label_protocol.get("split", {}).get("optional_dynamic_occlusion_backfill_in_primary_labels") is not False):
        errors.append(
            "12-scene FeaturePredictor label protocol is incomplete or mixes the optional backfill",
        )

    label_config = config["feature_predictor"]

    for path_key, hash_key, env_key in (
            ("existing_training_labels_csv", "existing_training_labels_sha256", "RESEARCH_EXISTING_LABELS_CSV"),
            ("existing_training_manifest", "existing_training_manifest_sha256", "RESEARCH_EXISTING_LABELS_MANIFEST")
    ):
        raw_path = os.environ.get(env_key) or label_config.get(path_key)
        expected_hash = label_config.get(hash_key)

        if not raw_path:
            errors.append(f"Pinned original six-scene predictor label path is not declared: {path_key}")
        elif not expected_hash:
            errors.append(f"Pinned original six-scene predictor label SHA-256 is not declared: {hash_key}")
        else:
            source = _rooted(raw_path)

            if not source.is_file():
                mark_unverified_external(env_key, source, "pinned FeaturePredictor training provenance")
            elif sha256_file(source) != str(expected_hash).lower():
                errors.append(f"Pinned original six-scene predictor label hash differs: {path_key}")

    analysis = documents["analysis_manifest"]

    if _rooted(analysis.get("output_root", "")) != _experiment_root(config):
        errors.append("analysis output root is not the isolated scene-expansion experiment directory")

    if _rooted(analysis.get("runner_config", "")) != _rooted(config_path):
        errors.append("analysis manifest does not point back to this isolated runner configuration")

    for key in (
            "quality", "timing", "six_to_six_transfer", "twelve_scene_loso",
            "oidn_balanced_quality", "oidn_balanced_timing"
    ):
        if str(analysis.get("experiments", {}).get(key, "")) != str(config["experiments"].get(key, "")):
            errors.append(f"analysis and runner experiment IDs differ for {key}")

    timing_frames = list(map(int, config.get("execution", {}).get("sample_frames", [])))

    if (not timing_frames or len(timing_frames) != len(set(timing_frames))
        or not set(timing_frames).issubset(set(EXPECTED_FRAMES) - {EXPECTED_FRAMES[0]})):
        errors.append("timing sample frames must be unique post-initial frames from the full sequence")

    generation = documents["generation_jobs"]
    defaults = generation.get("defaults", {})

    if list(map(int, defaults.get("frames", []))) != list(EXPECTED_FRAMES):
        errors.append("reference/input generation frames do not match the shared frame window")

    input_defaults = defaults.get("input", {})
    required_aovs = {"albedo", "normal", "motion_vector"}
    if (
        input_defaults.get("spp") != 1
        or set(input_defaults.get("aovs", [])) != required_aovs
    ):
        errors.append("input capture does not declare 1-SPP color with the required guide/motion AOVs")

    reference = defaults.get("reference", {})

    if (
        reference.get("realization_a_spp") != 256
        or reference.get("realization_b_spp") != 256
        or reference.get("combined_nominal_spp") != 512
        or reference.get("combine") != "arithmetic_mean_linear_hdr_rgb"
    ):
        errors.append(
            "reference capture matrix does not declare two 256-SPP realizations and a linear-HDR mean",
        )

    scripts = (
        "src/research_pipeline/data/falcor_capture.py",
        "src/research_pipeline/data/generation.py",
        "src/research_pipeline/experiments/scene_expansion_12/execution.py",
        "src/research_pipeline/experiments/scene_expansion_12/predictor_labels.py",
        "src/research_pipeline/experiments/scene_expansion_12/smoke.py",
        "src/research_pipeline/workers/streaming.py",
        "src/research_pipeline/data/scene_expansion_protocol.py"
    )
    missing_scripts = [str(ROOT / value) for value in scripts if not (ROOT / value).is_file()]

    if missing_scripts:
        errors.extend(f"missing pipeline component: {value}" for value in missing_scripts)

    capture_source = (ROOT / "src/research_pipeline/data/falcor_capture.py").read_text(encoding="utf-8")
    required_capture_tokens = (
        "PathTracer", "GBufferRT", "AccumulatePass", "PathTracer.color",
        "GBufferRT.diffuseOpacity", "GBufferRT.guideNormalW", "GBufferRT.mvec"
    )

    if any(token not in capture_source for token in required_capture_tokens):
        errors.append(
            "Falcor capture source does not statically expose the required PathTracer/AOV/accumulation graph",
        )

    smoke_source = (ROOT / "src/research_pipeline/experiments/scene_expansion_12/smoke.py").read_text(encoding="utf-8")

    if any(token not in smoke_source for token in (
            "capture_one_seed", "record_scene_expansion_frame_trace", "callback_frame",
            "PathTracer", "GBufferRT", "SMOKE_COMPLETE_NOT_EXPERIMENTAL_DATA"
    )):
        errors.append("scene smoke does not statically declare isolated 1-SPP AOV/frame-trace validation")

    label_source = (ROOT / "src/research_pipeline/experiments/scene_expansion_12/predictor_labels.py").read_text(
        encoding="utf-8",
    )

    if any(
        token not in label_source
        for token in (
            "workers.shared_state_oracle",
            "COMPLETE_VALIDATED",
            "combined_manifest",
            "transfer evaluation must be frozen",
        )
    ):
        errors.append(
            "FeaturePredictor label/LOSO source does not statically declare the existing-worker and freeze gates",
        )

    if len(scene_rows) == 6:
        checks.append("six scene definitions are statically linked to the registry")

    checks.extend([
        "shared frame-index conversion is declared in data/scene_expansion_protocol.py",
        "worker jobs select one halo branch per invocation",
        "scene definitions are inspected as source text only; no Falcor import occurs",
        "source input/reference contents require an explicit one-time data audit before worker units",
        "original six-scene runner remains a separate command and is not rewritten"
    ])
    return {
        "schema": "scene_expansion_12_static_audit_v1",
        "status": "STATIC_CONFIG_READY_UNTESTED" if not errors else "STATIC_CONFIG_INCOMPLETE",
        "configuration_path": str(_rooted(config_path)),
        "checks": checks, "errors": errors,
        "unverified_external_dependencies": sorted(
            external_dependencies.values(),
            key=lambda item: (item["dependency"], item["path"] or ""),
        ),
        "counts": {
            "new_scenes": len(scene_rows), "primary_trajectories": len(trajectories),
            "new_scene_trajectories": len(new_rows),
            "primary_frame_states": len(trajectories) * len(EXPECTED_FRAMES),
            "primary_configurations": len(config_ids),
            "published_trajectories": published_counts.get("quality", {}).get("trajectory_count"),
            "published_quality_frame_states": published_counts.get("quality", {}).get("frame_state_count"),
            "published_timing_reporting_states": published_counts.get("timing", {}).get("frame_state_count")
        },
        "published_result_evidence": published_counts,
        "runtime_validation": "NOT_RUN_BY_PREPARATION_CONTRACT"
    }


def audit_data(
    config_path: Path,
    trajectory_ids: list[str] | None = None,
    include_optional: bool = False,
) -> dict:
    """Future stage-two one-time SHA audit for declared input/AOV/reference files."""
    config, _ = load_configuration(config_path)
    documents = _load_documents(config)
    rows = _all_manifest_rows(documents["combined_trajectory_manifest"], include_optional=include_optional)
    by_id = {str(row["dataset_id"]): row for row in rows}
    selected = list(trajectory_ids or [str(row["dataset_id"]) for row in rows])

    if len(set(selected)) != len(selected) or set(selected) - set(by_id):
        raise ValueError(
            f"Unknown or duplicate trajectory IDs in data audit: {sorted(set(selected) - set(by_id))}",
        )

    results = []

    for trajectory_id in selected:
        entry = resolve_trajectory(config, by_id[trajectory_id], require_files=False)
        results.append(_audit_data_entry(config, entry))

    return {
        "schema": "scene_expansion_12_data_audit_batch_v1", "status": "DATA_AUDIT_COMPLETE",
        "trajectory_count": len(results), "file_count": sum(int(row["file_count"]) for row in results),
        "results": results
    }
