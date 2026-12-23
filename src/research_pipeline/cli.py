import argparse
import datetime
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, cast


os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import yaml
import yaml as _yaml

from .denoising.backends import build_optix_native_backend
from .experiments.denoiser_comparison.optix_study import run_optix_standalone_pilot
from .experiments.scene_expansion_12 import runner
from .experiments.scene_expansion_12.runner import (
    all_manifest_rows as _all_manifest_rows,
    load_documents as _load_documents,
    load_existing_view_catalog as _load_existing_view_catalog,
    source_paths as _source_paths,
    audit_data,
    load_configuration,
    main as runner_main,
    static_audit,
    validate_unit,
)
from .publication.figures import build
from .publication.hdr_flip_rescore import rescore
from .publication.orchestration import (
    dry_run as reproduction_dry_run,
    execute_campaign,
    publication_plan,
)
from .publication.reproduction import reproduce, verify_packet
from .publication.s13_area_weighting import recompute

from .denoising.oidn_capi import resolve_oidn_binary_dir

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/benchmark/runner.yaml"

GPU_STAGES = {"scene-smoke", "reference-pilot", "capture", "quality", "timing", "timing-batch", "labels-run"}
TRAJECTORY_STAGES = {"scene-smoke", "capture", "quality", "timing", "labels-run", "audit-data"}
CONFIG_STAGES = {"quality", "timing"}
RUNNER_STAGE = {
    "plan": "plan", "audit": "audit", "status": "status", "audit-data": "audit-data",
    "scene-smoke": "scene-smoke", "reference-pilot": "reference-pilot", "capture": "capture",
    "quality": "quality", "timing": "timing", "timing-order": "prepare-timing-order",
    "timing-batch": "run-timing-batch", "labels-prepare": "predictor-labels prepare",
    "labels-run": "predictor-labels run-unit", "labels-assemble": "predictor-labels assemble",
    "train-transfer": "train-transfer", "train-loso": "train-loso",
    "analyze-transfer": "analyze-transfer", "aggregate": "aggregate", "analyze": "analyze",
}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _load_config(path: Path) -> tuple[dict[str, Any], Path]:
    return load_configuration(path)


def _trajectory_rows(
    config: dict[str, Any],
    include_optional: bool = False,
) -> list[dict[str, Any]]:
    documents = _load_documents(config)
    return _all_manifest_rows(
        documents["combined_trajectory_manifest"],
        include_optional=include_optional,
    )


def _selected_trajectories(
    args: argparse.Namespace,
    config: dict[str, Any],
    *,
    required: bool,
) -> list[dict[str, Any]]:
    rows = _trajectory_rows(config, include_optional=bool(getattr(args, "include_optional", False)))
    by_id = {str(row["dataset_id"]): row for row in rows}

    if args.all:
        selected = list(rows)
    else:
        selected = rows

        if args.scene:
            scenes = set(args.scene)
            known = {str(row["scene_id"]) for row in rows}

            if scenes - known:
                raise ValueError(f"Unknown scene ID(s): {sorted(scenes - known)}")

            selected = [row for row in selected if str(row["scene_id"]) in scenes]

        if args.trajectory:
            unknown = set(args.trajectory) - set(by_id)

            if unknown:
                raise ValueError(f"Unknown trajectory ID(s): {sorted(unknown)}")

            wanted = set(args.trajectory)
            selected = [row for row in selected if str(row["dataset_id"]) in wanted]

            if args.scene and not wanted.issubset(
                {str(row["dataset_id"]) for row in selected}
            ):
                raise ValueError("A requested trajectory does not belong to the selected scene")
        elif not args.scene and required:
            raise ValueError("Select --trajectory/--scene or explicitly pass --all")

    if required and not selected:
        raise ValueError("The selector resolves to no primary-cohort trajectories")

    return selected


def _selected_configs(args: argparse.Namespace, config: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(config.get("primary_oidn_high", []))

    if args.all_configurations:
        rows.extend(
            config.get("secondary_configurations", {})
            .get("oidn_balanced", {})
            .get("configurations", [])
        )

    if getattr(args, "include_optix", False):
        rows.extend(
            config.get("secondary_configurations", {})
            .get("optix_spatial_aov", {})
            .get("configurations", [])
        )

    by_id = {str(row["id"]): row for row in rows}

    if args.configuration:
        unknown = set(args.configuration) - set(by_id)

        if unknown:
            raise ValueError(
                f"Configuration(s) not declared by the selected manifest: {sorted(unknown)}"
            )

        selected = [by_id[key] for key in args.configuration]
    elif args.all_configurations:
        selected = rows
    else:
        raise ValueError("Select --configuration or explicitly pass --all-configurations")
    # FeaturePredictor is a distinct transfer/LOSO model. Do not silently run it
    # as a shared, non-model policy when a caller asked for a broad matrix.
    if args.model_mode in (None, "shared"):
        selected = [row for row in selected if row.get("method") != "FeaturePredictor"]
    else:
        selected = [row for row in selected if row.get("method") == "FeaturePredictor"]

    if not selected:
        raise ValueError(
            "No configuration remains after applying the requested FeaturePredictor mode"
        )

    return selected


def _runner_argv(
    args: argparse.Namespace,
    action: str,
    row: dict[str, Any] | None = None,
    configuration: dict[str, Any] | None = None,
    repetition: int | None = None,
) -> list[str]:
    argv = ["--config", str(args.config), *action.split()]

    if row is not None:
        argv += ["--trajectory-id", str(row["dataset_id"])]

    if configuration is not None:
        argv += ["--configuration-id", str(configuration["id"])]

    mode = args.model_mode

    if configuration and configuration.get("method") != "FeaturePredictor":
        mode = None

    if mode and mode != "shared":
        argv += ["--model-mode", mode]

        if mode == "loso" and row is not None:
            argv += ["--heldout-scene", str(args.heldout_scene or row["scene_id"])]

    if repetition is not None:
        argv += ["--repetition", str(repetition)]

    if getattr(args, "report_frames", None):
        for frame in args.report_frames:
            argv += ["--frame-id", str(frame)]

    action_name = action.split()[0]

    if getattr(args, "retry_failed", False) and action_name == "capture":
        raise ValueError(
            "Capture attempts are immutable; increment --attempt to preserve and retry a failed capture"
        )

    if action_name == "capture":
        attempt = int(getattr(args, "attempt", 1))

        if attempt < 1:
            raise ValueError("Capture attempt numbers must be positive")

        argv += ["--attempt", str(attempt)]

    if getattr(args, "retry_failed", False) and action_name != "capture":
        argv.append("--retry-failed")

    if getattr(args, "include_optional", False):
        argv.append("--include-optional-dynamic-occlusion-backfill")

    if action.split()[0] in {
        "capture", "scene-smoke", "reference-pilot", "quality", "timing",
        "audit-data", "validate-unit", "resolve-stale", "run-timing-batch"
    }:
        argv.append("--authorize-stage-two")

    return cast(list[str], argv)


def _dispatch_unit(args: argparse.Namespace, action: str, row: dict[str, Any] | None = None,
                   conf: dict[str, Any] | None = None, repetition: int | None = None) -> int:
    argv = _runner_argv(args, action, row, conf, repetition)

    if action == "timing-order":
        raise NotImplementedError("Use run --stage timing-order; it is a plan-only runner operation")

    return runner_main(argv)


def _run_stage(args: argparse.Namespace) -> int:

    if args.stage is None:
        raise ValueError("Select an explicit manifest stage with --stage")

    if args.stage not in RUNNER_STAGE:
        raise ValueError(f"Unknown stage: {args.stage}")

    if args.stage in GPU_STAGES and not args.execute_gpu:
        raise PermissionError(f"Stage '{args.stage}' can start GPU work; pass --execute-gpu explicitly")

    config, config_path = _load_config(args.config)
    args.config = config_path
    action = RUNNER_STAGE[args.stage]

    if args.stage in {"plan", "audit", "status", "labels-prepare", "labels-assemble", "analyze-transfer", "analyze"}:
        argv = ["--config", str(config_path), *action.split()]

        if args.stage == "analyze-transfer":
            # This is a write-producing, CPU-only analysis that freezes the
            # separately reported transfer evaluation. Keep the runner's
            # explicit stage-two guard while wiring it through the one public
            # research.py entry point.
            argv.append("--authorize-stage-two")

        if args.stage == "plan":
            if args.include_optional:
                argv.append("--include-optional-dynamic-occlusion-backfill")

            if getattr(args, "include_optix", False):
                argv.append("--include-optix")

            if args.all or args.scene or args.trajectory:
                rows = _selected_trajectories(args, config, required=False)

                if not rows:
                    raise ValueError("The requested plan selectors resolve to no trajectories")

                for row in rows:
                    argv += ["--trajectory-id", str(row["dataset_id"])]

            for configuration_id in args.configuration or []:
                argv += ["--configuration-id", str(configuration_id)]

        return runner_main(argv)

    if args.stage == "audit-data":
        rows = _selected_trajectories(args, config, required=False)

        if not args.all and not args.scene and not args.trajectory:
            rows = []  # runner interprets no IDs as all declared primary rows

        if not args.execute_gpu:
            # This hashes only saved data and never calls a renderer; authorization
            # here is for the runner's stage-two namespace, not for GPU use.
            pass

        argv = ["--config", str(config_path), "audit-data"]

        for row in rows:
            argv += ["--trajectory-id", str(row["dataset_id"])]

        if args.include_optional:
            argv.append("--include-optional-dynamic-occlusion-backfill")

        argv.append("--authorize-stage-two")
        return runner.main(argv)

    if args.stage in {"scene-smoke", "capture", "labels-run"}:
        rows = _selected_trajectories(args, config, required=True)

        if args.stage == "labels-run":
            action = "predictor-labels run-unit"

        for row in rows:
            code = _dispatch_unit(args, action, row)

            if code:
                return code

        return 0

    if args.stage in {"quality", "timing"}:
        rows = _selected_trajectories(args, config, required=True)

        if args.model_mode == "transfer":
            transfer_scenes = set(map(str, config.get("feature_predictor", {}).get("transfer_test_scenes", [])))
            rows = [row for row in rows if str(row["scene_id"]) in transfer_scenes]

            if not rows:
                raise ValueError("Transfer evaluation selected no manifest-declared held-out scenes")

        confs = _selected_configs(args, config)

        if args.stage == "timing":
            repetitions = list(args.repetition or [])

            if args.all and not repetitions:
                repetitions = list(range(1, int(config["execution"]["timing_process_repetitions"]) + 1))

            if not repetitions:
                raise ValueError("Timing requires --repetition N or --all (which uses the manifest repetition count)")

            valid_reps = int(config["execution"]["timing_process_repetitions"])

            if any(rep < 1 or rep > valid_reps for rep in repetitions):
                raise ValueError(f"Timing repetitions must be within 1..{valid_reps}")
        else:
            repetitions = [1]

        for row in rows:
            for conf in confs:
                for rep in repetitions:
                    code = _dispatch_unit(args, action, row, conf, rep if args.stage == "timing" else None)

                    if code:
                        return code

        return 0

    if args.stage in {"train-transfer", "train-loso"}:
        labels = Path(config["feature_predictor"]["combined_training_labels_csv"])

        if not labels.is_absolute():
            labels = ROOT / labels

        scenes = [args.heldout_scene] if args.heldout_scene else []

        if args.all:
            docs = runner.load_documents(config)
            scenes = [str(row["scene_id"]) for row in docs["scene_registry"].get("existing_scenes", [])]
            scenes.extend(str(row["scene_id"]) for row in docs["scene_registry"].get("new_scenes", []))

        if args.stage == "train-transfer":
            return runner_main(
                ["--config", str(config_path), "train-transfer", "--labels-csv", str(labels), "--authorize-stage-two"],
            )

        if not scenes:
            raise ValueError("train-loso requires --heldout-scene or --all")

        for scene in scenes:
            argv = [
                "--config", str(config_path), "train-loso", "--labels-csv", str(labels),
                "--heldout-scene", scene, "--authorize-stage-two"
            ]
            code = runner_main(argv)

            if code:
                return code

        return 0

    if args.stage == "aggregate":
        if not args.experiment_kind:
            raise ValueError("aggregate requires --experiment-kind quality|timing")

        argv = ["--config", str(config_path), "aggregate", "--experiment-kind", args.experiment_kind]

        if args.experiment_id:
            argv += ["--experiment-id", str(args.experiment_id)]

        argv.append("--authorize-stage-two")
        return runner_main(argv)

    if args.stage == "timing-order":
        rows = _selected_trajectories(args, config, required=True)
        confs = _selected_configs(args, config)

        if not args.repetitions:
            raise ValueError("timing-order requires --repetitions")

        argv = [
            "--config", str(config_path), "prepare-timing-order",
            "--repetitions", str(args.repetitions)
        ]

        if args.include_optional:
            argv.append("--include-optional-dynamic-occlusion-backfill")

        if getattr(args, "include_optix", False):
            argv.append("--include-optix")

        for row in rows:
            argv += ["--trajectory-id", str(row["dataset_id"])]

        for conf in confs:
            argv += ["--configuration-id", str(conf["id"])]

        if args.model_mode and args.model_mode != "shared":
            argv += ["--model-mode", args.model_mode]

        if args.report_frames:
            for frame in args.report_frames:
                argv += ["--frame-id", str(frame)]

        return runner_main(argv)

    if args.stage == "timing-batch":
        if not args.plan_path:
            raise ValueError("timing-batch requires --plan-path")

        argv = ["--config", str(config_path), "run-timing-batch", "--plan-path", str(args.plan_path), "--authorize-stage-two"]

        if args.limit:
            argv += ["--limit", str(args.limit)]

        if args.retry_failed:
            argv.append("--retry-failed")

        return runner_main(argv)

    raise ValueError(f"Stage is not wired: {args.stage}")


def _validate(args: argparse.Namespace) -> int:
    """Validate only release data and experiment inputs; never opens manuscripts."""

    if args.scope == "release":
        result = verify_packet()
    elif args.scope == "manifests":
        result = static_audit(args.config)
        result["scope"] = "manifests_and_source_links"
    elif args.scope == "unit":
        if not args.unit_key:
            raise ValueError("Unit validation requires --unit-key")

        result = validate_unit(args.config, args.unit_key, args.experiment_id)
        result["scope"] = "checkpointed_worker_unit"
    else:
        config, config_path = load_configuration(args.config)
        rows = _trajectory_rows(config, include_optional=bool(getattr(args, "include_optional", False)))
        selected = set(args.trajectory or [])

        if args.scene:
            selected.update(str(row["dataset_id"]) for row in rows if str(row["scene_id"]) in set(args.scene))

        if not selected and args.all:
            selected = {str(row["dataset_id"]) for row in rows}

        if not selected:
            raise ValueError("Input validation needs --trajectory/--scene or --all; hashing all inputs can take time")

        result = audit_data(
            config_path,
            sorted(selected),
            include_optional=bool(getattr(args, "include_optional", False)),
        )
        result["scope"] = "captured_inputs_aov_references"

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("status") in {"PASS", "STATIC_CONFIG_READY_UNTESTED", "DATA_AUDIT_COMPLETE", "VALIDATED"} else 2


def _doctor(config_path: Path) -> int:
    config, config_path = load_configuration(config_path)
    checks: list[dict[str, Any]] = []
    checks.append({
        "name": "python", "status": "PASS" if sys.version_info >= (3, 11) else "FAIL",
        "detail": sys.version.split()[0]
    })
    required = {
        "numpy": "numpy", "opencv-python": "cv2", "PyYAML": "yaml", "matplotlib": "matplotlib",
        "pandas": "pandas"
    }

    for dist, module in required.items():
        try:
            version = importlib.metadata.version(dist)
            __import__(module)
            checks.append({"name": dist, "status": "PASS", "detail": version})
        except Exception as exc:
            checks.append({
                "name": dist, "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}"
            })

    for dist, module in {"scikit-learn": "sklearn", "pytest": "pytest"}.items():
        try:
            version = importlib.metadata.version(dist)
            __import__(module)
            checks.append({"name": dist, "status": "AVAILABLE_OPTIONAL", "detail": version})
        except Exception as exc:
            checks.append(
                {"name": dist, "status": "OPTIONAL_MISSING", "detail": f"{type(exc).__name__}: {exc}"},
            )

    try:
        audit = static_audit(config_path)
        checks.append({
            "name": "scene/trajectory/runner manifests", "status": "PASS" if not audit.get("errors") else "FAIL",
            "detail": {"status": audit.get("status"), "counts": audit.get("counts"), "errors": audit.get("errors")}
        })
        unverified = audit.get("unverified_external_dependencies", [])

        if unverified:
            missing_external = [item for item in unverified
                                if item.get("status") in {"MISSING_UNVERIFIED", "NOT_CONFIGURED"}]
            checks.append({
                "name": "external experiment inputs",
                "status": "EXTERNAL_DATA_OR_MANIFEST_MISSING" if missing_external else "EXTERNAL_INPUTS_NOT_VALIDATED",
                "detail": unverified
            })
    except (OSError, ValueError, KeyError) as exc:
        # Local protocol errors remain errors; this branch is for unreadable declared inputs.
        checks.append({
            "name": "scene/trajectory/runner manifests", "status": "EXTERNAL_DATA_OR_MANIFEST_MISSING",
            "detail": f"{type(exc).__name__}: {exc}; CPU packet validation remains available"
        })

    mogwai_candidates = []

    if os.environ.get("MOGWAI_EXE"):
        mogwai_candidates.append(Path(os.environ["MOGWAI_EXE"]))

    try:
        dataset_manifest = yaml.safe_load((ROOT / "datasets/manifest.yaml").read_text(encoding="utf-8"))

        for entry in dataset_manifest.get("datasets", {}).values():
            generation = entry.get("generation", {})
            raw = generation.get("mogwai_executable")

            if raw:
                candidate = Path(raw)
                mogwai_candidates.append(candidate if candidate.is_absolute() else ROOT / candidate)
    except (OSError, yaml.YAMLError, AttributeError):
        pass

    unique_mogwai = list(dict.fromkeys(p.resolve() for p in mogwai_candidates))
    found_mogwai = next((p for p in unique_mogwai if p.is_file()), None)
    checks.append({
        "name": "Falcor/Mogwai", "status": "AVAILABLE" if found_mogwai else "REQUIRED_FOR_RENDERING_MISSING",
        "detail": str(found_mogwai) if found_mogwai else {
            "checked": [str(p) for p in unique_mogwai],
            "message": "Analysis/report regeneration can use frozen data; full capture requires the configured Mogwai executable."
        }
    })

    try:
        full = _yaml.safe_load((ROOT / "configs/base_runtime.yaml").read_text(encoding="utf-8"))
        oidn_dir = resolve_oidn_binary_dir(full["oidn"].get("binary_dir"), ROOT)
        oidn_required = ["OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll"]
        missing = [name for name in oidn_required if not (oidn_dir / name).is_file()]
        checks.append({
            "name": "OIDN 2.5.1 CUDA", "status": "AVAILABLE" if not missing else "REQUIRED_FOR_INFERENCE_MISSING",
            "detail": {"directory": str(oidn_dir), "missing": missing}
        })
    except Exception as exc:
        checks.append(
            {"name": "OIDN 2.5.1 CUDA", "status": "REQUIRED_FOR_INFERENCE_MISSING", "detail": str(exc)},
        )

    if shutil.which("nvidia-smi"):
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False)
            checks.append({
                "name": "GPU/driver diagnostic", "status": "AVAILABLE" if q.returncode == 0 else "OPTIONAL_UNAVAILABLE",
                "detail": q.stdout.strip() or q.stderr.strip()
            })
        except (OSError, subprocess.TimeoutExpired) as exc:
            checks.append(
                {"name": "GPU/driver diagnostic", "status": "OPTIONAL_UNAVAILABLE", "detail": str(exc)},
            )
    else:
        checks.append(
            {"name": "GPU/driver diagnostic", "status": "OPTIONAL_UNAVAILABLE", "detail": "nvidia-smi not found"},
        )

    checks.append(_optix_diagnostic_check(config))
    failures = [c for c in checks if c["status"] == "FAIL"]
    external_manifest_missing = any(c["status"] in {"EXTERNAL_DATA_OR_MANIFEST_MISSING", "EXTERNAL_INPUTS_NOT_VALIDATED"}
                                    for c in checks)
    render_missing = any(c["status"] == "REQUIRED_FOR_RENDERING_MISSING" for c in checks)
    inference_missing = any(c["status"] == "REQUIRED_FOR_INFERENCE_MISSING" for c in checks)

    if failures:
        readiness = "NOT_READY"
    elif render_missing or inference_missing or external_manifest_missing:
        readiness = "READY_ANALYSIS_ONLY"
    else:
        readiness = "STATIC_AND_TOOLS_AVAILABLE_RUNTIME_UNVERIFIED"

    print(json.dumps({
        "schema": "research_doctor_v2", "config": str(config_path), "status": readiness,
        "checks": checks, "runtime_rendering_executed": False
    }, indent=2, ensure_ascii=False))
    return 1 if failures else 0


def _status(config_path: Path) -> int:
    packet = verify_packet()
    manifest_path = ROOT / "results/manifest.json"
    manifest = _json(manifest_path) if manifest_path.is_file() else {}
    result = {
        "schema": "research_status_public_v1",
        "config": str(config_path),
        "cpu_packet_status": packet.get("status"),
        "packet_files_expected": packet.get("files_expected"),
        "packet_files_hash_validated": packet.get("files_hash_validated"),
        "cohort": manifest.get("cohort", {}),
        "separate_studies": manifest.get("separate_studies", {}),
        "full_gpu_reproduction": "requires explicitly supplied external data and native SDKs",
        "manuscript_accessed": False,
        "gpu_work_started": False,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if packet.get("status") == "PASS" else 2


def _report(output_dir: Path | None = None) -> int:
    """Export validated tables and rebuild derived figures in a fresh directory.

    Manuscript generation has deliberately been removed from the public CLI.
    This function writes only to an isolated ``runs/`` output directory.
    """
    target = output_dir or (ROOT / "runs/publication/exports/reproduction" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    result = reproduce(target, build_figures=True)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _round_robin(args: argparse.Namespace) -> int:
    """Dispatch the later Round-Robin extension through the central CLI.

    The packaged worker is unchanged in its scheduling/inference behavior.
    New quality or timing runs are explicit GPU operations, require a typed
    confirmation token, and keep outputs in their own experiment namespace.
    """

    if args.stage == "plan":
        print(json.dumps({
            "status": "PLAN_ONLY",
            "extension": "Round-Robin K=4, OIDN HIGH, H48",
            "quality_units": 24,
            "timing_processes": 240,
            "report_frames": [33, 34, 37, 39],
            "data_root": "runs/benchmark",
            "output_namespace": "runs/benchmark/round_robin_k4_independent",
            "gpu_work_started": False,
            "commands": {
                "prepare_quality": "python research.py round-robin --stage prepare-quality",
                "prepare_timing": "python research.py round-robin --stage prepare-timing",
                "quality": "python research.py round-robin --stage quality --execute-gpu --confirm ROUND_ROBIN_K4_QUALITY",
                "timing": "python research.py round-robin --stage timing --execute-gpu --confirm ROUND_ROBIN_K4_TIMING",
                "aggregate_analysis": "python research.py reproduce --profile publication --cpu-only"
            }
        }, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "validate":
        result = verify_packet()

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") == "PASS" else 2

    if args.stage in {"quality", "timing"} and not args.execute_gpu:
        print(json.dumps({
            "status": "DRY_RUN",
            "stage": args.stage,
            "jobs": 24 if args.stage == "quality" else 240,
            "gpu_required": True,
            "gpu_work_started": False,
            "writes_performed": False,
            "confirmation_required": "ROUND_ROBIN_K4_QUALITY" if args.stage == "quality" else "ROUND_ROBIN_K4_TIMING",
            "output_namespace": "runs/benchmark/round_robin_k4_independent",
        }, indent=2, ensure_ascii=False))
        return 0

    if args.stage == "analyze":
        argv = [sys.executable, "-m", "src.research_pipeline.scheduling.round_robin.analyze_results"]
        return int(subprocess.run(argv, cwd=ROOT, check=False).returncode)

    module_by_stage = {
        "prepare-quality": "prepare_campaign",
        "prepare-timing": "prepare_latency_plan",
        "quality": "run_quality_campaign",
        "timing": "run_timing_campaign",
    }
    module = module_by_stage[args.stage]
    argv = [sys.executable, "-m", f"src.research_pipeline.scheduling.round_robin.{module}"]

    if args.stage == "quality":
        if args.execute_gpu:
            if args.confirm != "ROUND_ROBIN_K4_QUALITY":
                raise PermissionError(
                    "Round-Robin quality execution requires --execute-gpu and --confirm ROUND_ROBIN_K4_QUALITY",
                )

            argv += ["--execute-quality", "--confirm", args.confirm]
        elif args.confirm:
            raise ValueError("--confirm has no effect without --execute-gpu")
    elif args.stage == "timing":
        if args.execute_gpu:
            if args.confirm != "ROUND_ROBIN_K4_TIMING":
                raise PermissionError(
                    "Round-Robin timing execution requires --execute-gpu and --confirm ROUND_ROBIN_K4_TIMING",
                )

            argv += ["--execute", "--confirm", args.confirm]
        elif args.confirm:
            raise ValueError("--confirm has no effect without --execute-gpu")
    elif args.execute_gpu:
        raise ValueError("Preparation stages are CPU-only and do not accept --execute-gpu")

    return int(subprocess.run(argv, cwd=ROOT, check=False).returncode)


def _print_run_dry_plan(args: argparse.Namespace) -> int:
    """Print selected stage metadata without dispatching the runner."""

    print(json.dumps({
        "status": "DRY_RUN",
        "stage": args.stage,
        "config": str(args.config),
        "scenes": args.scene or [],
        "trajectories": args.trajectory or [],
        "configurations": args.configuration or [],
        "all_trajectories": bool(args.all),
        "all_configurations": bool(args.all_configurations),
        "repetitions": args.repetition or ("manifest-defined" if args.all else []),
        "gpu_required": args.stage in GPU_STAGES,
        "gpu_work_started": False,
        "writes_performed": False,
        "frozen_results_overwritten": False,
    }, indent=2, ensure_ascii=False))
    return 0


def _optix_diagnostic_check(config: dict[str, Any]) -> dict[str, Any]:
    """Report the optional native OptiX prerequisite without requiring it for OIDN."""
    raw = config.get("runtime", {}).get("optix_native_library")
    analysis_has_optix = False
    packet_manifest = ROOT / "results/manifest.json"

    if packet_manifest.is_file():
        records = [str(row.get("path", "")) for row in _json(packet_manifest).get("files", [])]
        analysis_has_optix = (any("optix_quality" in path for path in records)
                              and any("optix_timing" in path for path in records))

    if not raw:
        return {
            "name": "OptiX", "status": "OPTIONAL_NOT_CONFIGURED",
            "detail": {
                "corrected_geometry_results_acquired": analysis_has_optix,
                "message": "OptiX runtime is optional for OIDN-only commands; current publication records remain independently validated."
            }
        }

    path = Path(raw)

    if not path.is_absolute():
        path = ROOT / path

    exists = path.is_file()
    return {
        "name": "OptiX",
        "status": "OPTIONAL_NATIVE_LIBRARY_AVAILABLE_RUNTIME_UNVERIFIED" if exists
        else "OPTIONAL_NATIVE_LIBRARY_MISSING",
        "detail": {
            "native_library": str(path),
            "exists": exists,
            "streaming_configured": True,
            "regional_overlap": "SDK-owned; separate from OIDN halo",
            "corrected_geometry_results_acquired": analysis_has_optix,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="research.py", description="Manifest-driven controls for the validated denoising study",
        epilog="This is the supported project entry point. GPU stages require --execute-gpu; --all explicitly selects the complete manifest cohort.")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="Check the Python environment; installs only with --install")
    setup.add_argument(
        "--install",
        action="store_true",
        help="Install the pinned CPU/test dependencies",
    )
    doctor = sub.add_parser("doctor", help="Check required and optional local tools without rendering")
    doctor.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub.add_parser(
        "list",
        help="List validated experiments, backends, policies, and reproduction scopes",
    )
    prepare = sub.add_parser("prepare", help="Print a no-write run plan")
    prepare.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    test = sub.add_parser("test", help="Run the CPU regression suite")
    test.add_argument("--scope", choices=("release",), default="release",
        help="CPU regression suite available in the public source package")
    optix_build = sub.add_parser(
        "build-optix",
        help="Compile the local OptiX C-ABI worker; does not execute GPU work",
    )
    optix_build.add_argument("--optix-root", type=Path,
        default=ROOT / "vendor/Falcor/external/packman/optix")
    optix_build.add_argument("--build-dir", type=Path, default=ROOT / "tmp/optix_standalone_build")
    status = sub.add_parser("status", help="Show frozen cohort, analysis, checkpoint and publication state")
    status.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run = sub.add_parser("run", help="Run a manifest-selected experiment stage; checkpoints are reused")
    _add_stage_args(run)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected stage plan without dispatching or writing",
    )
    resume = sub.add_parser("resume", help="Resume selected work through the existing validated checkpoints")
    _add_stage_args(resume)
    validate = sub.add_parser("validate", help="Validate manifests, captured data or publication integrity")
    validate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    validate.add_argument("--scope", choices=("release", "manifests", "data", "unit"), default="release",
        help="release validates the relocatable CPU data packet; other scopes validate configuration, inputs, or worker units")
    validate.add_argument("--unit-key", help="Checkpointed worker unit key for --scope unit")
    validate.add_argument("--experiment-id", help="Disambiguate a checkpointed worker namespace")
    validate.add_argument("--scene", action="append")
    validate.add_argument("--trajectory", action="append")
    validate.add_argument("--all", action="store_true")
    validate.add_argument("--include-optional", action="store_true",
        help="Include explicitly prepared optional backfills such as DynamicOcclusion lateral-pan")
    report = sub.add_parser(
        "report",
        help="Export validated tables and rebuild figures in a fresh directory; never writes manuscripts",
    )
    report.add_argument("--profile", choices=("publication",), default="publication")
    report.add_argument(
        "--output-dir",
        type=Path,
        help="New output path inside this checkout; nonempty paths are refused",
    )
    analyze = sub.add_parser("analyze", help="Validate published numerical records and export tables/figures")
    analyze.add_argument(
        "--output-dir",
        type=Path,
        help="New output path inside this checkout; nonempty paths are refused",
    )
    analyze.add_argument(
        "--no-figures",
        action="store_true",
        help="Validate the packet without rendering figures",
    )
    figures = sub.add_parser("figures", help="Generate plots from archived numerical results")
    figures.add_argument(
        "--output-dir",
        type=Path,
        help="New empty output directory inside this checkout",
    )
    s13 = sub.add_parser(
        "s13",
        help="Independently recompute Supplementary Table S13 from distributed labels and LOSO models",
    )
    s13.add_argument("--output-dir", type=Path, help="New empty output directory inside this checkout")
    flip = sub.add_parser(
        "hdr-flip-rescore",
        help="Rescore explicit historical image pairs with official HDR-FLIP 1.7",
    )
    flip.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="External image-pair manifest; no private paths are assumed",
    )
    flip.add_argument("--output-dir", type=Path, help="New empty output directory inside this checkout")
    reproduce = sub.add_parser("reproduce", help="Reproduce from saved data or print/run the manifest workflow")
    reproduce.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    reproduce.add_argument("--profile", choices=("publication",), default="publication")
    reproduction_mode = reproduce.add_mutually_exclusive_group()
    reproduction_mode.add_argument(
        "--cpu-only",
        action="store_true",
        help="Verify/export the compact numerical packet; no GPU or external data",
    )
    reproduction_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the full workflow, inputs, and blockers without writes",
    )
    reproduction_mode.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly authorize the full configured experimental workflow",
    )
    reproduce.add_argument(
        "--resume",
        action="store_true",
        help="Resume the campaign selected by --run-id after fingerprint and worker-checkpoint validation",
    )
    reproduce.add_argument(
        "--run-id",
        help="Campaign ID under runs/publication/campaigns; required with --resume",
    )
    reproduce.add_argument(
        "--output-dir",
        type=Path,
        help="New output path for CPU analysis reproduction",
    )
    rr = sub.add_parser(
        "round-robin",
        help="Prepare, validate, or explicitly execute the Round-Robin K=4 extension",
    )
    rr.add_argument("--stage", required=True,
        choices=("plan", "prepare-quality", "prepare-timing", "quality", "timing", "analyze", "validate"))
    rr.add_argument(
        "--execute-gpu",
        action="store_true",
        help="Required to start Round-Robin OIDN GPU workers",
    )
    rr.add_argument(
        "--confirm",
        default="",
        help="Required token for GPU stages: ROUND_ROBIN_K4_QUALITY or ROUND_ROBIN_K4_TIMING",
    )
    optix_pilot = sub.add_parser("optix-pilot", help="Run the hash-verified standalone OptiX numerical pilot")
    optix_pilot.add_argument(
        "--execute-gpu",
        action="store_true",
        help="Required to initialize OptiX and process the registered image inputs",
    )
    optix_pilot.add_argument(
        "--force",
        action="store_true",
        help="Retain existing attempts and run a new validation attempt",
    )
    optix_pilot.add_argument("--strict-original-hardware", action="store_true",
        help="Require the reference RTX 5060 Ti, driver 617.42, and a single visible NVIDIA GPU")
    return parser


def _add_stage_args(command: argparse.ArgumentParser) -> None:
    command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    command.add_argument("--stage", choices=tuple(RUNNER_STAGE), required=True)
    command.add_argument("--scene", action="append")
    command.add_argument("--trajectory", action="append")
    command.add_argument("--configuration", action="append")
    command.add_argument(
        "--all",
        action="store_true",
        help="Select all manifest trajectories; must be explicit",
    )
    command.add_argument("--all-configurations", action="store_true")
    command.add_argument("--repetition", action="append", type=int)
    command.add_argument("--repetitions", type=int)
    command.add_argument("--model-mode", choices=("shared", "transfer", "loso"))
    command.add_argument("--heldout-scene")
    command.add_argument("--frame-id", action="append", type=int, dest="report_frames")
    command.add_argument("--experiment-kind", choices=("quality", "timing"))
    command.add_argument("--plan-path", type=Path)
    command.add_argument("--limit", type=int)
    command.add_argument("--attempt", type=int, default=1,
        help="Capture attempt namespace; increment after a failed/incomplete attempt to preserve prior artifacts")
    command.add_argument("--retry-failed", action="store_true")
    command.add_argument("--include-optional", action="store_true")
    command.add_argument("--include-optix", action="store_true",
        help="Expose the declared OptiX C-ABI streaming configurations; never runs unless --execute-gpu is also supplied")
    command.add_argument(
        "--experiment-id",
        help="Select a separate experiment namespace for aggregation",
    )
    command.add_argument(
        "--execute-gpu",
        action="store_true",
        help="Required for capture, inference, labels and timing",
    )


def _full_reproduction_plan(config_path: Path) -> list[str]:
    protocol = publication_plan(config_path)
    return [f"{index:02d}. {phase}" for index, phase in enumerate(protocol["ordered_phases"], 1)] + [
        f"Capture trajectories: {len(protocol['capture_trajectories'])}",
        f"Predictor-label trajectories: {len(protocol['label_trajectories'])}",
        f"Streaming configurations: {len(protocol['configuration_ids'])}",
        "GPU stages remain explicit and use the existing checkpointed workers.",
        "No area-weighted streaming, new Nsight run, or manuscript generation is included.",
    ]


def _list_catalog() -> dict[str, Any]:
    return {
        "status": "CATALOG",
        "experiments": [
            {"id": "oracle512", "scope": "three-scene one-step oracle", "execution": "saved-data CPU analysis; original inference requires GPU"},
            {"id": "streaming_geometry_v2", "scope": "12 scenes, 24 trajectories, 384 frame states", "execution": "OIDN streaming; GPU required for new inference"},
            {"id": "feature_predictor_loso", "scope": "scene-held-out and six-to-six transfer", "execution": "CPU training/analysis; new inference requires GPU"},
            {"id": "optix_spatial_aov", "scope": "FullRUN and regional K=1/4/8", "execution": "local SDK/runtime and GPU required"},
            {
                "id": "round_robin_k4_extension", "scope": "24 quality trajectories and 240 timing processes",
                "execution": "validated later extension; no rerun needed for CPU reproduction"
            },
        ],
        "backends": ["OIDN HIGH", "OIDN BALANCED", "OptiX spatial-AOV"],
        "policies": ["FullRUN", "Age/Motion", "FeaturePredictor", "Round-Robin K=4"],
        "cpu_reproduction_packet": "results/manifest.json",
        "historical_cohort": "23-trajectory snapshot is separate and archival; it is not pooled with current results",
    }


def _setup_check() -> int:
    required = {
        "numpy": "numpy", "pandas": "pandas", "cv2": "opencv-python",
        "yaml": "PyYAML", "matplotlib": "matplotlib"
    }
    optional = {"pytest": "pytest", "sklearn": "scikit-learn"}
    missing = [
        dist for module, dist in required.items()
        if importlib.util.find_spec(module) is None
    ]
    result = {
        "status": "PASS" if not missing else "MISSING_DEPENDENCIES", "python": sys.version.split()[0],
        "required": {dist: importlib.util.find_spec(module) is not None for module, dist in required.items()},
        "optional": {dist: importlib.util.find_spec(module) is not None for module, dist in optional.items()},
        "install_command": f"{Path(sys.executable).name} -m pip install -r requirements-test.lock.txt",
        "automatic_install": False
    }

    print(json.dumps(result, indent=2))
    return 0 if not missing else 2


def _prepare(config_path: Path) -> int:
    config, _ = _load_config(config_path)
    plan = _full_reproduction_plan(config_path)
    source_paths = _source_paths(config)
    missing = []

    for key in (
            "dataset_config", "generation_jobs", "scene_registry", "trajectory_manifest",
            "streaming_manifest", "feature_predictor_manifest", "analysis_manifest",
            "predictor_label_protocol", "combined_trajectory_manifest", "existing_512spp_view_manifest"
    ):
        path = source_paths.get(key)

        if path is not None and not path.is_file():
            missing.append({
                "manifest": key, "path": str(path),
                "source": "external" if key == "existing_512spp_view_manifest" else "repository"
            })

    catalog_path = source_paths.get("existing_512spp_view_manifest")

    if catalog_path is not None and catalog_path.is_file():
        documents = _load_documents(config, include_external=False)
        expected_ids = {str(row["dataset_id"]) for row in
                        _all_manifest_rows(documents["combined_trajectory_manifest"], include_optional=True)
                        if row.get("source_kind") == "existing_512spp_input_view"}

        try:
            catalog, _ = _load_existing_view_catalog(config, path=catalog_path)
            missing_ids = sorted(expected_ids - set(catalog["view_manifest_sha256"]))

            if missing_ids:
                raise ValueError(f"catalog omits expected dataset IDs: {missing_ids}")
        except (OSError, ValueError, KeyError) as exc:
            missing.append({
                "manifest": "existing_512spp_view_manifest", "path": str(catalog_path),
                "source": "external", "reason": f"{type(exc).__name__}: {exc}"
            })

    print(json.dumps({
        "status": "DRY_RUN_READY" if not missing else "DRY_RUN_READY_EXTERNAL_INPUTS_MISSING",
        "gpu_work_started": False, "writes_performed": False,
        "config": str(config_path), "ordered_stages": plan,
        "missing_full_reproduction_inputs": missing
    },
        indent=2, ensure_ascii=False))
    return 0


def _test(scope: str = "release") -> int:
    target = [] if scope == "release" else ["tests"]
    completed = subprocess.run([sys.executable, "-m", "pytest", *target, "-q"], cwd=ROOT, check=False)
    return int(completed.returncode)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    central = {
        "setup", "doctor", "list", "prepare", "test", "status", "run", "resume", "validate", "report", "analyze", "figures", "s13", "hdr-flip-rescore", "reproduce", "build-optix",
        "round-robin", "optix-pilot"
    }

    if argv and argv[0] in {"-h", "--help"}:
        _parser().print_help()
        return 0

    if not argv:
        _parser().print_help()
        return 0

    if argv[0] not in central:
        _parser().error(f"unknown command {argv[0]!r}; use one of: {', '.join(sorted(central))}")

    args = _parser().parse_args(argv)

    try:
        if args.command == "setup":
            if args.install:
                completed = subprocess.run([
                    sys.executable, "-m", "pip", "install", "-r",
                    str(ROOT / "requirements-test.lock.txt")
                ], cwd=ROOT, check=False)

                if completed.returncode:
                    return int(completed.returncode)

            return _setup_check()

        if args.command == "list":
            print(json.dumps(_list_catalog(), indent=2, ensure_ascii=False))
            return 0

        if args.command == "prepare":
            return _prepare(args.config)

        if args.command == "test":
            return _test(args.scope)

        if args.command == "build-optix":
            result = build_optix_native_backend(
                optix_root=args.optix_root,
                build_dir=args.build_dir,
            )
            result["status"] = "BUILD_SUCCEEDED_RUNTIME_NOT_EXECUTED"

            print(json.dumps(result, indent=2))
            return 0

        if args.command == "doctor":
            return _doctor(args.config)

        if args.command == "status":
            return _status(args.config)

        if args.command in {"run", "resume"}:
            if args.command == "run" and args.dry_run:
                return _print_run_dry_plan(args)

            return _run_stage(args)

        if args.command == "round-robin":
            return _round_robin(args)

        if args.command == "optix-pilot":
            if not args.execute_gpu:
                print(json.dumps({
                    "status": "DRY_RUN", "gpu_work_started": False,
                    "writes_performed": False,
                    "strict_original_hardware": args.strict_original_hardware,
                    "action": "optix-standalone-pilot"
                }, indent=2))
                return 0

            code, result = run_optix_standalone_pilot(force=args.force,
                strict_original_hardware=args.strict_original_hardware)

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return code

        if args.command == "validate":
            return _validate(args)

        if args.command == "report":
            return _report(args.output_dir)

        if args.command == "analyze":
            target = args.output_dir or (ROOT / "runs/publication/exports/reproduction" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            result = reproduce(target, build_figures=not args.no_figures)

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "figures":
            target = args.output_dir or (ROOT / "runs/publication/exports/figures" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            result = build(target)

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "s13":
            target = args.output_dir or (ROOT / "runs/publication/analyses/area_weighting" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            result = recompute(target)

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "hdr-flip-rescore":
            target = args.output_dir or (ROOT / "runs/publication/validation/hdr_flip" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            result = rescore(args.manifest, target)

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        if args.command == "reproduce":
            if args.resume and not args.execute:
                raise ValueError("--resume is valid only with --execute")

            if args.resume and not args.run_id:
                raise ValueError("--resume requires the original --run-id")

            if args.cpu_only:
                target = args.output_dir or (ROOT / "runs/publication/exports/reproduction" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                result = reproduce(target, build_figures=True)

                print(json.dumps(result, indent=2, ensure_ascii=False))
                return 0

            plan = _full_reproduction_plan(args.config)

            if args.dry_run or not args.execute:
                payload = reproduction_dry_run(args.config, args.run_id)
                payload.update({
                    "profile": args.profile, "execution": "plan only; no files written and no GPU work",
                    "ordered_stages": plan
                })

                print(json.dumps(payload, indent=2, ensure_ascii=False))
                return 0

            run_id = args.run_id or ("run_" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S"))
            result = execute_campaign(args.config, run_id, resume=args.resume)
            result["profile"] = args.profile
            result["ordered_stages"] = plan

            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("status") in {"COMPLETE", "SIMULATION_COMPLETE"} else 2
    except (OSError, ValueError, RuntimeError, PermissionError, NotImplementedError) as exc:
        print(
            json.dumps({"status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}"}, indent=2),
            file=sys.stderr,
        )
        return 2

    return 2
