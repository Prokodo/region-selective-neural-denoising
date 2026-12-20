import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, cast

import yaml

from ..denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir
from ..experiments.scene_expansion_12.runner import _all_manifest_rows, _rooted, load_configuration
from ..core.io import sha256_file as _hash_file, utc_now as _shared_utc


ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = ROOT / "runs" / "publication" / "campaigns"
SCHEMA = "publication_reproduction_campaign_v1"
REPORT_FRAMES = [33, 34, 37, 39]


def sha256_file(path: Path) -> str:
    return _hash_file(Path(path))


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
    ).hexdigest()


def _utc() -> str:
    return _shared_utc()


def _campaign_source_hashes(config_path: Path) -> dict[str, str]:
    """Hash executable sources and repository protocol inputs used by a campaign."""
    paths = {config_path.resolve()}
    paths.update(path.resolve() for path in _input_paths(config_path).values())

    source_suffixes = {
        ".py", ".c", ".cc", ".cpp", ".h", ".hh", ".hpp",
        ".cu", ".cuh", ".slang"
    }
    source_root = ROOT / "src"

    if source_root.is_dir():
        paths.update(
            path.resolve()
            for path in source_root.rglob("*")
            if path.is_file()
            and (path.suffix.lower() in source_suffixes or path.name == "CMakeLists.txt")
        )

    for protocol_root in (ROOT / "configs", ROOT / "datasets"):
        if protocol_root.is_dir():
            paths.update(
                path.resolve()
                for path in protocol_root.rglob("*")
                if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json"}
            )

    paths.update(path.resolve() for path in ROOT.glob("requirements*.txt") if path.is_file())

    for path in (ROOT / "research.py", ROOT / "pyproject.toml"):
        if path.is_file():
            paths.add(path.resolve())

    return {
        (path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT)
         else str(path)): sha256_file(path)
        for path in sorted(paths, key=lambda item: item.as_posix().casefold()) if path.is_file()
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)

        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(temporary, path)


def _safe_run_root(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
        raise ValueError("run_id must contain only letters, digits, dot, underscore, or hyphen")

    base = RUNS_ROOT.resolve()
    root = (base / run_id).resolve()

    if root.parent != base:
        raise ValueError("Campaign output must be a direct child of runs/publication/campaigns")

    return root


def _resolve_repo_path(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _load_yaml(path: Path) -> dict[str, Any]:
    parsed = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")

    return parsed


def _relative_repo_path(path: Path) -> str:
    resolved = path.resolve()

    if not resolved.is_relative_to(ROOT.resolve()):
        raise ValueError(f"Campaign configuration may not refer to a config outside this checkout: {path}")

    return resolved.relative_to(ROOT.resolve()).as_posix()


def _input_paths(config_path: Path) -> dict[str, Path]:
    config = _load_yaml(config_path)
    keys = (
        "dataset_config", "generation_jobs", "scene_registry", "trajectory_manifest",
        "streaming_manifest", "feature_predictor_manifest", "analysis_manifest",
        "predictor_label_protocol", "combined_trajectory_manifest", "existing_runtime_config"
    )
    return {key: _resolve_repo_path(config[key]) for key in keys if config.get(key)}


def make_run_configuration(config_path: Path, run_root: Path) -> dict[str, Path]:
    """Create immutable run-local protocol copies, redirecting only output paths."""
    config_path = config_path.resolve()

    if not config_path.is_file() or not config_path.is_relative_to(ROOT.resolve()):
        raise FileNotFoundError(f"Runner config must be an existing file in this checkout: {config_path}")

    source_runner = _load_yaml(config_path)
    config_paths = _input_paths(config_path)
    missing = [str(path) for path in config_paths.values() if not path.is_file()]

    if missing:
        raise FileNotFoundError("Required protocol config(s) missing: " + "; ".join(missing))

    config_dir = run_root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    documents: dict[str, dict[str, Any]] = {}

    for key, source in config_paths.items():
        target = config_dir / f"{key}.yaml"
        documents[key] = _load_yaml(source)
        copied[key] = target

    run_rel = run_root.resolve().relative_to(ROOT.resolve()).as_posix()
    capture_rel = f"{run_rel}/capture"

    dataset_doc = documents["dataset_config"]
    dataset_doc.setdefault("experiment", {})["output_root"] = capture_rel

    generation_doc = documents["generation_jobs"]
    renderer = generation_doc.setdefault("renderer", {})
    renderer["output_root"] = f"{capture_rel}/datasets"
    renderer["manifest_output"] = f"{capture_rel}/render_units.json"

    for job in generation_doc.get("jobs", []):
        trajectory = str(job.get("trajectory_id", ""))

        if not trajectory:
            raise ValueError("Generation job lacks trajectory_id; cannot safely isolate its output")

        job["output_root_override"] = f"{capture_rel}/{trajectory}"

    runtime_doc = documents["existing_runtime_config"]
    runtime_doc.setdefault("oidn", {})["binary_dir"] = os.environ.get(
        "RESEARCH_OIDN_BIN", runtime_doc["oidn"].get("binary_dir"))

    if os.environ.get("RESEARCH_OPTIX_DLL"):
        source_runner.setdefault("runtime", {})["optix_native_library"] = os.environ["RESEARCH_OPTIX_DLL"]

    label_doc = documents["predictor_label_protocol"]
    label_doc.setdefault("outputs", {})["experiment_id"] = source_runner["experiments"]["predictor_labels"]
    label_doc["artifact_namespace"] = run_root.name
    label_doc["outputs"]["jobs"] = f"{run_rel}/runner/predictor_labels/jobs_{run_root.name}"
    label_doc["outputs"]["units"] = f"{run_rel}/runner/predictor_labels/units_{run_root.name}"
    label_doc["outputs"]["combined_labels"] = f"{run_rel}/training_labels/training_labels.csv"
    label_doc["outputs"]["combined_manifest"] = f"{run_rel}/training_labels/training_labels.manifest.json"

    fp = source_runner.setdefault("feature_predictor", {})
    fp["transfer_model"] = f"{run_rel}/predictors/six_to_six_transfer/feature_predictor.json"
    fp["loso_model_root"] = f"{run_rel}/predictors/twelve_scene_loso"
    fp["loso_training_labels_root"] = f"{run_rel}/training_labels"
    fp["combined_training_labels_csv"] = label_doc["outputs"]["combined_labels"]
    fp["combined_training_labels_manifest"] = label_doc["outputs"]["combined_manifest"]

    source_runner["output_root"] = run_rel
    source_runner.setdefault("runtime", {})["runtime_smoke_root"] = f"{run_rel}/runtime_smoke"
    source_runner["existing_runtime_config"] = _relative_repo_path(copied["existing_runtime_config"])

    for key, variable in (
            ("existing_512spp_view_root", "RESEARCH_EXISTING_VIEW_ROOT"),
            ("existing_512spp_view_manifest", "RESEARCH_EXISTING_VIEW_MANIFEST")
    ):
        if os.environ.get(variable):
            source_runner[key] = os.environ[variable]

    for key, variable in (
            ("existing_training_labels_csv", "RESEARCH_EXISTING_LABELS_CSV"),
            ("existing_training_manifest", "RESEARCH_EXISTING_LABELS_MANIFEST")
    ):
        if os.environ.get(variable):
            fp[key] = os.environ[variable]

    for key in (
            "dataset_config", "generation_jobs", "scene_registry", "trajectory_manifest",
            "streaming_manifest", "feature_predictor_manifest", "analysis_manifest",
            "predictor_label_protocol", "combined_trajectory_manifest"
    ):
        source_runner[key] = _relative_repo_path(copied[key])

    analysis = documents["analysis_manifest"]
    analysis["output_root"] = run_rel
    analysis["runner_config"] = _relative_repo_path(config_dir / "runner.yaml")

    for key, value in source_runner.get("experiments", {}).items():
        if key in analysis.setdefault("experiments", {}):
            analysis["experiments"][key] = value

    documents["existing_runtime_config"]["oidn"]["binary_dir"] = runtime_doc["oidn"]["binary_dir"]

    for key, document in documents.items():
        copied[key].parent.mkdir(parents=True, exist_ok=True)

        copied[key].write_text(
            yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    runner_target = config_dir / "runner.yaml"

    runner_target.write_text(
        yaml.safe_dump(source_runner, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    copied["runner"] = runner_target
    return copied


def publication_plan(config_path: Path) -> dict[str, Any]:
    """Describe the existing worker stages and expected work without writing."""

    config, resolved = load_configuration(config_path)
    combined = _load_yaml(_rooted(config["combined_trajectory_manifest"]))
    rows = _all_manifest_rows(combined, include_optional=True)
    capture_rows = [row for row in rows if row.get("corrected_capture_override") is True
                    or row.get("source_kind") == "generated_scene_expansion_dataset"
                    or row.get("source_kind") == "prepared_original_backfill"]
    label_doc = _load_yaml(_rooted(config["predictor_label_protocol"]))
    label_ids = [str(value) for value in label_doc.get("trajectory_ids", [])]

    if not label_ids:
        raise ValueError(
            "Label protocol has no explicit trajectory_ids; refusing an ambiguous all-trajectory label run",
        )

    unknown_labels = set(label_ids) - {str(row["dataset_id"]) for row in rows}

    if unknown_labels:
        raise ValueError(
            f"Label protocol names trajectories absent from the combined cohort: {sorted(unknown_labels)}",
        )

    configs = list(config.get("primary_oidn_high", []))
    secondary = config.get("secondary_configurations", {})
    configs += secondary.get("oidn_balanced", {}).get("configurations", [])
    configs += secondary.get("optix_spatial_aov", {}).get("configurations", [])
    config_ids = [str(row["id"]) for row in configs]
    transfer_ids = [str(row["id"]) for row in configs if row.get("method") == "FeaturePredictor"]

    if not transfer_ids:
        raise ValueError("Publication matrix does not declare FeaturePredictor configurations")

    experiment_ids = dict(config.get("experiments", {}))
    return {
        "schema": "publication_reproduction_plan_v1",
        "source_config": str(resolved),
        "cohort": {"scenes": 12, "trajectories": len(rows), "frames_per_trajectory": 16},
        "capture_trajectories": [str(row["dataset_id"]) for row in capture_rows],
        "label_trajectories": label_ids,
        "configuration_ids": config_ids,
        "feature_predictor_configuration_ids": transfer_ids,
        "timing_repetitions": int(config["execution"]["timing_process_repetitions"]),
        "timing_report_frames": REPORT_FRAMES,
        "experiment_ids": experiment_ids,
        "ordered_phases": [
            "packet-and-environment-preflight", "cpu-tests-before", "prepare-isolated-run-config",
            "capture-missing-corrected-inputs-and-references", "validate-all-captured-inputs",
            "prepare-and-run-existing-predictor-label-workers", "assemble-labels",
            "train-and-freeze-existing-transfer-and-LOSO-models", "OIDN-quality-units",
            "OptiX-quality-units", "prepare-block-randomized-timing-orders",
            "sequential-timing-batches", "Round-Robin-quality-and-timing",
            "aggregate-and-analyze-existing-runner-checkpoints", "CPU-packet-export",
            "validate-results-and-cpu-tests-after"
        ],
        "gpu_required_phases": ["capture", "labels-run", "quality", "timing-batch", "Round-Robin quality/timing"],
        "never_included": [
            "area-weighted streaming campaign", "new scenes outside the declared cohort",
            "new Nsight profiling", "article or Word generation"
        ],
    }


def environment_fingerprint(
    config_path: Path,
    env: dict[str, str] | None = None,
    *,
    include_gpu_probe: bool = False,
) -> dict[str, Any]:
    env = env or os.environ
    hashes = _campaign_source_hashes(config_path)
    runner_source = _load_yaml(config_path)
    manifest_raw = env.get("RESEARCH_EXISTING_VIEW_MANIFEST") or runner_source.get("existing_512spp_view_manifest")
    manifest_path = _resolve_repo_path(manifest_raw) if manifest_raw else None
    view_root_raw = env.get("RESEARCH_EXISTING_VIEW_ROOT") or runner_source.get("existing_512spp_view_root")
    view_root_path = _resolve_repo_path(view_root_raw) if view_root_raw else None
    roots = {key: str(Path(env[key]).expanduser().resolve()) if env.get(key) else None for key in (
        "RESEARCH_DATA_ROOT", "RESEARCH_EXISTING_LABELS_CSV", "RESEARCH_EXISTING_LABELS_MANIFEST", "FALCOR_MEDIA_ROOT",
        "FALCOR_BIN", "MOGWAI_EXE", "RESEARCH_SCENE_ASSET_ROOT", "RESEARCH_OIDN_BIN",
        "RESEARCH_CUDART_DLL", "RESEARCH_OPTIX_DLL", "RESEARCH_EXISTING_512_QUALITY_CSV"
    )}
    pinned_inputs: dict[str, str] = {}
    feature_predictor = runner_source.get("feature_predictor", {})

    for path_key, variable in (
            ("existing_training_labels_csv", "RESEARCH_EXISTING_LABELS_CSV"),
            ("existing_training_manifest", "RESEARCH_EXISTING_LABELS_MANIFEST")
    ):
        raw = env.get(variable) or feature_predictor.get(path_key)
        path = _resolve_repo_path(raw) if raw else None

        if not env.get(variable) and raw:
            roots[variable] = str(raw)

        if path and path.is_file():
            pinned_inputs[variable] = sha256_file(path)

    roots["RESEARCH_EXISTING_VIEW_ROOT"] = str(view_root_path) if view_root_path else None
    roots["RESEARCH_EXISTING_VIEW_MANIFEST"] = str(manifest_path) if manifest_path else None

    for key in (
            "RESEARCH_CUDART_DLL", "RESEARCH_OPTIX_DLL", "MOGWAI_EXE",
            "RESEARCH_EXISTING_512_QUALITY_CSV"
    ):
        raw = env.get(key)
        path = Path(raw).expanduser().resolve() if raw else None

        if path and path.is_file():
            pinned_inputs[key] = sha256_file(path)

    if manifest_path and manifest_path.is_file():
        pinned_inputs["RESEARCH_EXISTING_VIEW_MANIFEST"] = sha256_file(manifest_path)

    runtime_source_path = _resolve_repo_path(runner_source["existing_runtime_config"])
    runtime_source = _load_yaml(runtime_source_path)

    try:
        oidn_dir = resolve_oidn_binary_dir(runtime_source["oidn"].get("binary_dir"), ROOT, env)
    except RuntimeError:
        oidn_dir = None

    if oidn_dir and oidn_dir.is_dir():
        for filename in ("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll"):
            binary = oidn_dir / filename

            if binary.is_file():
                pinned_inputs[f"RESEARCH_OIDN_BIN/{filename}"] = sha256_file(binary)

    implementation = oidn_implementation_record()
    pinned_inputs["oidn_implementation"] = implementation["sha256"]
    optix_binary = env.get("RESEARCH_OPTIX_DLL") or runner_source.get("runtime", {}).get("optix_native_library")

    if optix_binary:
        optix_path = Path(optix_binary).expanduser()

        if not optix_path.is_absolute():
            optix_path = _resolve_repo_path(optix_path)

        if optix_path.is_file():
            pinned_inputs["configured_optix_native_library"] = sha256_file(optix_path)

    falcor_dir = Path(env["FALCOR_BIN"]).expanduser() if env.get("FALCOR_BIN") else None

    if falcor_dir and falcor_dir.is_dir() and (falcor_dir / "Mogwai.exe").is_file():
        pinned_inputs["FALCOR_BIN/Mogwai.exe"] = sha256_file(falcor_dir / "Mogwai.exe")

    external_manifests: dict[str, str] = {}
    data_root = Path(env["RESEARCH_DATA_ROOT"]).expanduser() if env.get("RESEARCH_DATA_ROOT") else None

    if data_root and data_root.is_dir():
        for path in sorted(
            list(data_root.glob("datasets/*/input_manifest.json")) + list(data_root.glob("datasets/*/generation_complete.json")),
        ):
            external_manifests[str(path.resolve())] = sha256_file(path)

    view_root = Path(env["RESEARCH_EXISTING_VIEW_ROOT"]).expanduser() if env.get("RESEARCH_EXISTING_VIEW_ROOT") else None

    if view_root and view_root.is_dir():
        for path in sorted(view_root.glob("*/view_manifest.json")):
            external_manifests[str(path.resolve())] = sha256_file(path)

    asset_root = Path(env["RESEARCH_SCENE_ASSET_ROOT"]).expanduser() if env.get("RESEARCH_SCENE_ASSET_ROOT") else None

    if asset_root and asset_root.is_dir():
        try:
            from ..experiments.scene_expansion_12.runner import load_configuration
            config, _ = load_configuration(config_path)
            registry = _load_yaml(_resolve_repo_path(config["scene_registry"]))

            for scene in registry.get("new_scenes", []):
                relative = str(scene.get("source", "")).replace("\\", "/")
                path = (asset_root / relative).resolve()

                if path.is_file():
                    external_manifests[str(path)] = sha256_file(path)
        except (OSError, KeyError, ValueError, yaml.YAMLError):
            # Dependency preflight will provide the actionable diagnostic.
            pass

    package_versions = {}

    for package in ("numpy", "pandas", "opencv-python", "PyYAML", "matplotlib", "scikit-learn"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None

    gpu_probe: dict[str, Any] = {"status": "NOT_REQUESTED"}

    if include_gpu_probe:
        executable = shutil.which("nvidia-smi")

        if executable:
            try:
                result = subprocess.run([
                    executable, "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"
                ], capture_output=True, text=True, timeout=15, check=False)
                gpu_probe = {
                    "status": "PASS" if result.returncode == 0 else "QUERY_FAILED",
                    "returncode": result.returncode, "devices": result.stdout.strip(),
                    "stderr": result.stderr.strip()[:1000]
                }
            except (OSError, subprocess.TimeoutExpired) as exc:
                gpu_probe = {"status": "QUERY_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        else:
            gpu_probe = {"status": "NVIDIA_SMI_MISSING"}

    payload = {
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "packages": package_versions,
        "gpu_environment_probe": gpu_probe, "source": hashes, "roots": roots,
        "pinned_inputs": pinned_inputs, "external_manifests": external_manifests
    }
    return {**payload, "fingerprint": canonical_hash(payload)}


def check_execution_dependencies(
    config_path: Path,
    env: dict[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[dict[str, str]]:
    """Return fail-closed dependencies for a full execution."""
    env = env or os.environ
    missing: list[dict[str, str]] = []
    runner_source = _load_yaml(config_path)
    data_root = env.get("RESEARCH_DATA_ROOT")

    if (not data_root or not (Path(data_root).expanduser() / "datasets").is_dir()
        or not (Path(data_root).expanduser() / "runner").is_dir()):
        missing.append(
            {"dependency": "RESEARCH_DATA_ROOT", "reason": "set to the frozen geometry-v2 root containing datasets/"},
        )

    view_root_raw = env.get("RESEARCH_EXISTING_VIEW_ROOT") or runner_source.get("existing_512spp_view_root")
    view_root_path = _resolve_repo_path(view_root_raw) if view_root_raw else None

    if not view_root_path or not view_root_path.is_dir():
        missing.append(
            {"dependency": "RESEARCH_EXISTING_VIEW_ROOT", "reason": "provide the view_manifest.json data root"},
        )

    catalog_raw = env.get("RESEARCH_EXISTING_VIEW_MANIFEST") or runner_source.get("existing_512spp_view_manifest")
    catalog_path = _resolve_repo_path(catalog_raw) if catalog_raw else None

    if not catalog_path or not catalog_path.is_file():
        missing.append(
            {"dependency": "RESEARCH_EXISTING_VIEW_MANIFEST", "reason": "provide the input-view cohort manifest"},
        )
    else:
        try:
            from ..experiments.scene_expansion_12.runner import (
                _all_manifest_rows,
                _load_documents,
                _load_existing_view_catalog,
            )
            catalog, _ = _load_existing_view_catalog(runner_source, path=catalog_path)
            documents = _load_documents(runner_source, include_external=False)
            expected_ids = {str(row["dataset_id"]) for row in
                            _all_manifest_rows(documents["combined_trajectory_manifest"], include_optional=True)
                            if row.get("source_kind") == "existing_512spp_input_view"}
            missing_ids = sorted(expected_ids - set(catalog["view_manifest_sha256"]))

            if missing_ids:
                missing.append(
                    {"dependency": "RESEARCH_EXISTING_VIEW_MANIFEST", "reason": f"catalog omits expected dataset IDs: {missing_ids}"},
                )
        except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
            missing.append(
                {"dependency": "RESEARCH_EXISTING_VIEW_MANIFEST", "reason": f"catalog or local cohort is invalid: {type(exc).__name__}: {exc}"},
            )

    feature_predictor = runner_source.get("feature_predictor", {})

    for path_key, hash_key, variable, description in (
            (
                    "existing_training_labels_csv", "existing_training_labels_sha256", "RESEARCH_EXISTING_LABELS_CSV",
                    "pinned original six-scene labels CSV"
            ),
            (
                    "existing_training_manifest", "existing_training_manifest_sha256", "RESEARCH_EXISTING_LABELS_MANIFEST",
                    "pinned original six-scene labels manifest"
            ),
    ):
        value = env.get(variable) or feature_predictor.get(path_key)
        path = _resolve_repo_path(value) if value else None
        expected_hash = str(feature_predictor.get(hash_key, "")).lower()

        if not path or not path.is_file():
            missing.append({"dependency": variable, "reason": f"provide the {description}"})
        elif not expected_hash or sha256_file(path) != expected_hash:
            missing.append({"dependency": variable, "reason": f"{description} is not hash-validated"})

    quality_csv = env.get("RESEARCH_EXISTING_512_QUALITY_CSV")

    if not quality_csv or not Path(quality_csv).expanduser().is_file():
        missing.append({
            "dependency": "RESEARCH_EXISTING_512_QUALITY_CSV",
            "reason": "provide the pinned original six-scene 512-SPP quality CSV",
        })

    if not which("nvidia-smi"):
        missing.append(
            {"dependency": "NVIDIA driver", "reason": "nvidia-smi was not found; no GPU stage may start"},
        )

    runtime_path = _resolve_repo_path(runner_source["existing_runtime_config"])
    runtime_doc = _load_yaml(runtime_path)

    try:
        binary = resolve_oidn_binary_dir(runtime_doc["oidn"].get("binary_dir"), ROOT, env)
        required = [binary / "OpenImageDenoise.dll", binary / "OpenImageDenoise_device_cuda.dll"]

        if any(not path.is_file() for path in required):
            missing.append(
                {"dependency": "OIDN CUDA runtime", "reason": "set RESEARCH_OIDN_BIN to a directory containing both required DLLs"},
            )
    except RuntimeError as exc:
        missing.append({"dependency": "OIDN CUDA runtime", "reason": str(exc)})

    if not (env.get("RESEARCH_CUDART_DLL") and Path(env["RESEARCH_CUDART_DLL"]).is_file()) and not which("nvcc"):
        missing.append(
            {"dependency": "CUDA runtime", "reason": "set RESEARCH_CUDART_DLL or expose nvcc and its cudart DLL"},
        )

    if not env.get("MOGWAI_EXE") or not Path(env["MOGWAI_EXE"]).is_file():
        if not env.get("FALCOR_BIN") or not (Path(env["FALCOR_BIN"]).expanduser() / "Mogwai.exe").is_file():
            missing.append({"dependency": "Falcor/Mogwai", "reason": "set MOGWAI_EXE or FALCOR_BIN"})

    if not env.get("RESEARCH_OPTIX_DLL") or not Path(env["RESEARCH_OPTIX_DLL"]).is_file():
        missing.append(
            {"dependency": "OptiX native backend", "reason": "set RESEARCH_OPTIX_DLL to the built C-ABI library for the declared OptiX stages"},
        )

    scene_root = Path(env.get("RESEARCH_SCENE_ASSET_ROOT", ROOT)).expanduser()

    try:
        from ..experiments.scene_expansion_12.runner import _load_documents, load_configuration
        config, _ = load_configuration(config_path)
        registry = _load_yaml(_resolve_repo_path(config["scene_registry"]))

        for scene in registry.get("new_scenes", []):
            rel = str(scene.get("source", ""))

            if not (_resolve_repo_path(rel).is_file() or (scene_root / rel).is_file()):
                missing.append(
                    {"dependency": "scene assets", "reason": f"missing {rel}; set RESEARCH_SCENE_ASSET_ROOT"},
                )
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        missing.append(
            {"dependency": "scene asset manifest", "reason": f"could not check declared assets: {type(exc).__name__}: {exc}"},
        )

    for module in ("numpy", "cv2", "pandas", "yaml", "matplotlib", "sklearn"):
        try:
            __import__(module)
        except Exception as exc:
            missing.append(
                {"dependency": f"Python module {module}", "reason": f"missing/import failed: {type(exc).__name__}: {exc}"},
            )

    if sys.version_info < (3, 11):
        missing.append({"dependency": "Python", "reason": "Python 3.11 or newer is required"})

    return missing


def _build_steps(plan: dict[str, Any], run_config: Path, run_root: Path) -> list[dict[str, Any]]:
    cfg = str(run_config)
    rows = plan["capture_trajectories"]
    label_ids = plan["label_trajectories"]
    steps: list[dict[str, Any]] = [
        {"id": "pre-release-validation", "argv": ["validate", "--scope", "release"]},
        {"id": "cpu-tests-before", "argv": ["test"]},
        {"id": "static-runner-plan", "argv": ["run", "--config", cfg, "--stage", "plan", "--all", "--include-optional", "--include-optix"]},
    ]

    for trajectory in rows:
        optional = trajectory == "extension_dynamic_occlusion_lateral_pan"
        argv = ["run", "--config", cfg, "--stage", "capture", "--trajectory", trajectory, "--execute-gpu"]

        if optional:
            argv.append("--include-optional")

        steps.append({"id": f"capture-{trajectory}", "argv": argv})

    steps.append(
        {"id": "audit-input-data", "argv": ["run", "--config", cfg, "--stage", "audit-data", "--all", "--include-optional"]},
    )
    steps.append(
        {"id": "prepare-predictor-label-jobs", "argv": ["run", "--config", cfg, "--stage", "labels-prepare"]},
    )

    for trajectory in label_ids:
        steps.append(
            {"id": f"predictor-label-{trajectory}", "argv": ["run", "--config", cfg, "--stage", "labels-run", "--trajectory", trajectory, "--execute-gpu"]},
        )

    steps.extend([
        {"id": "assemble-predictor-labels", "argv": ["run", "--config", cfg, "--stage", "labels-assemble"]},
        {"id": "fit-six-to-six-transfer", "argv": ["run", "--config", cfg, "--stage", "train-transfer", "--execute-gpu"]},
        {"id": "freeze-transfer-analysis", "argv": ["run", "--config", cfg, "--stage", "analyze-transfer"]},
        {"id": "fit-twelve-scene-loso", "argv": ["run", "--config", cfg, "--stage", "train-loso", "--all"]},
        {
            'id': 'quality-shared-oidn-optix',
            'argv': [
                'run', '--config', cfg, '--stage', 'quality', '--all', '--include-optional',
                '--all-configurations', '--include-optix', '--model-mode', 'shared', '--execute-gpu',
            ],
        },
        {
            'id': 'quality-feature-transfer',
            'argv': [
                'run', '--config', cfg, '--stage', 'quality', '--all', '--include-optional',
                '--all-configurations', '--model-mode', 'transfer', '--execute-gpu',
            ],
        },
        {
            'id': 'quality-feature-loso',
            'argv': [
                'run', '--config', cfg, '--stage', 'quality', '--all', '--include-optional',
                '--all-configurations', '--model-mode', 'loso', '--execute-gpu',
            ],
        },
    ])

    for mode, option_flags in (("shared", ["--include-optix"]), ("transfer", []), ("loso", [])):
        conf_ids = plan["configuration_ids"] if mode == "shared" else plan["feature_predictor_configuration_ids"]
        steps.append({
            "id": f"prepare-timing-order-{mode}", "kind": "timing-order", "config": cfg,
            "mode": mode, "configuration_ids": conf_ids, "option_flags": option_flags
        })
        steps.append(
            {"id": f"run-timing-batch-{mode}", "kind": "timing-batch", "config": cfg, "plan_from": f"prepare-timing-order-{mode}"},
        )

    experiments = plan["experiment_ids"]
    quality_keys = {"quality", "six_to_six_transfer", "twelve_scene_loso", "oidn_balanced_quality", "optix_quality"}
    timing_keys = {"timing", "six_to_six_transfer", "twelve_scene_loso", "oidn_balanced_timing", "optix_timing"}

    for experiment_id in sorted(set(str(v) for k, v in experiments.items() if k in quality_keys)):
        steps.append({
            "id": (
                'aggregate-quality-'
                f'{experiment_id}'
            ), "argv": ["run", "--config", cfg, "--stage", "aggregate", "--experiment-kind", "quality", "--experiment-id", experiment_id]
        })

    for experiment_id in sorted(set(str(v) for k, v in experiments.items() if k in timing_keys)):
        steps.append({
            "id": (
                'aggregate-timing-'
                f'{experiment_id}'
            ), "argv": ["run", "--config", cfg, "--stage", "aggregate", "--experiment-kind", "timing", "--experiment-id", experiment_id]
        })

    steps.extend([
        {"id": "analyze-streaming", "argv": ["run", "--config", cfg, "--stage", "analyze"]},
        {"id": "round-robin-prepare-quality", "kind": "round-robin", "stage": "prepare-quality"},
        {"id": "round-robin-quality", "kind": "round-robin", "stage": "quality"},
        {"id": "round-robin-prepare-timing", "kind": "round-robin", "stage": "prepare-timing"},
        {"id": "round-robin-timing", "kind": "round-robin", "stage": "timing"},
        {"id": "round-robin-analysis", "kind": "round-robin", "stage": "analyze"},
        {"id": "cpu-release-export", "argv": ["report", "--profile", "publication", "--output-dir", str(run_root / "publication_exports")]},
        {"id": "validate-output-packet", "argv": ["validate", "--scope", "release"]},
        {"id": "cpu-tests-after", "argv": ["test"]},
    ])
    return steps


def _is_gpu_step(step: dict[str, Any]) -> bool:
    """Classify work by the dispatched worker, not by an authorization flag.

    Some CPU-only runner operations accept ``--execute-gpu`` as the existing
    stage-two write-authorization token (for example the sklearn transfer fit).
    That token alone must not make resume rerun completed CPU work or label it
    as a GPU experiment.
    """
    step_id = str(step.get("id", ""))

    if step.get("kind") == "timing-batch":
        return True

    if step.get("kind") == "round-robin":
        return step.get("stage") in {"quality", "timing"}

    return step_id.startswith(("capture-", "predictor-label-", "quality-", "run-timing-batch-"))


def _gpu_activity_summary(
    steps: list[dict[str, Any]],
    *,
    simulated: bool = False,
) -> dict[str, Any]:
    """Separate GPU-stage attempts, failures, and validated completion."""
    gpu_steps = [row for row in steps if row.get("gpu_stage") is True]
    attempted = any(row.get("status") in {"RUNNING", "FAILED", "VALIDATED", "SIMULATED_VALIDATED"} for row in gpu_steps)
    completed = any(row.get("status") == "VALIDATED" for row in gpu_steps)
    failed = any(row.get("status") == "FAILED" for row in gpu_steps)

    if simulated:
        started: bool | None = False
        activity_status = "SIMULATED"
    elif failed and completed:
        started = True
        activity_status = "FAILED_STAGE_UNCONFIRMED_AFTER_VALIDATED_STAGE"
    elif failed:
        started = None
        activity_status = "FAILED_STAGE_UNCONFIRMED"
    elif completed:
        started = True
        activity_status = "STAGE_VALIDATED"
    elif attempted:
        started = None
        activity_status = "ATTEMPTED_UNCONFIRMED"
    else:
        started = False
        activity_status = "NOT_STARTED"

    return {
        "gpu_stage_attempted": attempted, "gpu_work_started": started,
        "gpu_stage_validated": completed, "gpu_activity_status": activity_status
    }


def _invoke_step(
    step: dict[str, Any],
    env: dict[str, str],
    runner: Callable | None = None,
) -> dict[str, Any]:
    if runner is not None:
        return runner(step, env)

    if step.get("kind") == "timing-order":
        from ..experiments.scene_expansion_12.runner import (
            prepare_timing_order,
            _all_manifest_rows,
            _load_documents,
            load_configuration,
        )
        config, _ = load_configuration(Path(step["config"]))
        rows = _all_manifest_rows(_load_documents(config)["combined_trajectory_manifest"], include_optional=True)
        selected_ids = [str(row["dataset_id"]) for row in rows]
        result = prepare_timing_order(Path(step["config"]), selected_ids,
            list(step["configuration_ids"]), int(config["execution"]["timing_process_repetitions"]),
            step["mode"], REPORT_FRAMES,
            include_optional_backfill=True, include_optix="--include-optix" in step.get("option_flags", []))
        return {"returncode": 0, "stdout": json.dumps(result), "stderr": "", "result": result}

    if step.get("kind") == "timing-batch":
        # This dispatches the existing checkpointed worker batch, never a new implementation.
        plan_result = step.get("prepared_plan")

        if not plan_result:
            raise RuntimeError("Timing batch has no preceding prepared plan result")

        argv = [
            sys.executable, str(ROOT / "research.py"), "run", "--config", step["config"],
            "--stage", "timing-batch", "--plan-path", plan_result["plan_path"], "--execute-gpu"
        ]
    elif step.get("kind") == "round-robin":
        stage = step["stage"]

        if stage == "analyze":
            argv = [sys.executable, "-m", "src.research_pipeline.scheduling.round_robin.analyze_results"]
        elif stage in {"quality", "timing"}:
            token = "ROUND_ROBIN_K4_QUALITY" if stage == "quality" else "ROUND_ROBIN_K4_TIMING"
            argv = [
                sys.executable, str(ROOT / "research.py"), "round-robin", "--stage", stage,
                "--execute-gpu", "--confirm", token
            ]
        else:
            argv = [sys.executable, str(ROOT / "research.py"), "round-robin", "--stage", stage]
    else:
        argv = [sys.executable, str(ROOT / "research.py"), *step["argv"]]

    argv = cast(list[str], argv)
    completed = subprocess.run(argv, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    return {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr, "command": argv}


def _save_step_log(run_root: Path, step_id: str, result: dict[str, Any]) -> Path:
    path = run_root / "logs" / f"{step_id}.json"
    _write_json(path, {
        "step_id": step_id, "returncode": result.get("returncode"),
        "command": result.get("command"), "stdout": result.get("stdout", ""),
        "stderr": result.get("stderr", ""), "finished_utc": _utc()
    })
    return path


def execute_campaign(
    config_path: Path,
    run_id: str,
    *,
    resume: bool = False,
    executor: Callable | None = None,
    dependency_checker: Callable | None = None,
) -> dict[str, Any]:
    """Execute planned steps with a resume ledger; the CLI requires explicit --execute."""
    config_path = config_path.resolve()
    run_root = _safe_run_root(run_id)
    plan = publication_plan(config_path)
    checker = dependency_checker or check_execution_dependencies
    missing = checker(config_path)

    if missing:
        return {
            "status": "BLOCKED_BEFORE_EXECUTION", "run_id": run_id,
            "run_root": str(run_root), "gpu_work_started": False,
            "writes_performed": False, "missing_dependencies": missing,
            "plan": plan
        }

    fingerprint = environment_fingerprint(config_path, include_gpu_probe=executor is None)

    state_path = run_root / "manifests" / "campaign_state.json"

    if resume:
        if not run_root.is_dir() or not state_path.is_file():
            raise FileNotFoundError("--resume requires an existing campaign run_id and campaign_state.json")

        state = json.loads(state_path.read_text(encoding="utf-8"))

        if state.get("schema") != SCHEMA or state.get("fingerprint", {}).get("fingerprint") != fingerprint["fingerprint"]:
            raise ValueError("Resume refused: source/configuration/environment fingerprint changed")

        if state.get("run_root_resolved") != str(run_root.resolve()):
            raise ValueError("Resume refused: campaign output root changed")
    else:
        if run_root.exists() and any(run_root.iterdir()):
            raise FileExistsError(f"Refusing to overwrite an existing campaign directory: {run_root}")

        run_root.mkdir(parents=True, exist_ok=True)

        for directory in (
                "config", "manifests", "quality", "timing", "training", "oracle",
                "analysis", "tables", "figures", "supplementary", "logs", "validation"
        ):
            (run_root / directory).mkdir(parents=True, exist_ok=True)

        copied = make_run_configuration(config_path, run_root)
        state = {
            "schema": SCHEMA, "run_id": run_id, "run_root_resolved": str(run_root.resolve()),
            "status": "RUNNING", "started_utc": _utc(), "fingerprint": fingerprint,
            "plan": plan, "run_config": str(copied["runner"]), "steps": [],
            "gpu_stages_authorized_by": "explicit reproduce --execute",
            "frozen_publication_outputs_modified": False
        }
        _write_json(state_path, state)

    state = cast(dict[str, Any], state)
    runner_config = Path(state["run_config"])
    runtime_env = dict(os.environ)
    runtime_env["RESEARCH_ROUND_ROBIN_OUTPUT_ROOT"] = str(run_root / "round_robin")
    runtime_env["RESEARCH_SCENE_EXPANSION_CHECKPOINT_ROOT"] = str(run_root / "runner" / "checkpoints")
    steps = _build_steps(plan, runner_config, run_root)
    completed_statuses = {"VALIDATED", "SIMULATED_VALIDATED"}
    completed_ids = {row["id"] for row in state.get("steps", []) if row.get("status") in completed_statuses}
    results_by_id = {row["id"]: row.get("result", {}) for row in state.get("steps", [])}
    state["status"] = "RUNNING"
    state["resumed_utc"] = _utc() if resume else None
    _write_json(state_path, state)

    for step in steps:
        step_id = step["id"]
        gpu_step = _is_gpu_step(step)

        if step_id in completed_ids:
            previous = next(row for row in state["steps"] if row["id"] == step_id)
            log_path = Path(previous.get("log_path", ""))

            if not log_path.is_file() or sha256_file(log_path) != previous.get("log_sha256"):
                raise ValueError(f"Resume refused: completed step log changed or is missing: {step_id}")
            # Re-enter only checkpointed worker stages. Their existing unit
            # validators compare input/runtime hashes and return REUSED_VALIDATED
            # without rerunning inference. CPU, aggregate, and report steps are
            # skipped because the run fingerprint and immutable step log match.
            if not (resume and gpu_step):
                continue

        step_for_execution = dict(step)

        if step.get("kind") == "timing-batch":
            plan_step = results_by_id.get(step["plan_from"], {})

            if plan_step.get("returncode") != 0:
                raise RuntimeError(f"Timing plan step did not complete: {step['plan_from']}")

            prepared = plan_step.get("result")

            if not prepared and plan_step.get("stdout"):
                prepared = json.loads(plan_step["stdout"])

            step_for_execution["prepared_plan"] = prepared

        if step.get("kind") == "timing-order":
            step_for_execution["config"] = str(runner_config)

        step_record = {
            "id": step_id, "status": "RUNNING", "started_utc": _utc(),
            "fingerprint": canonical_hash({"campaign": fingerprint["fingerprint"], "step": step})
        }
        step_record["gpu_stage"] = bool(gpu_step)

        if gpu_step:
            state["simulated_gpu_steps_scheduled" if executor is not None else "gpu_stage_attempted"] = True

        existing = [row for row in state["steps"] if row["id"] != step_id]
        state["steps"] = existing + [step_record]
        _write_json(state_path, state)

        try:
            result = _invoke_step(step_for_execution, runtime_env, executor)

            if int(result.get("returncode", 1)) != 0:
                raise RuntimeError(
                    f"Step {step_id} returned {result.get('returncode')}: {result.get('stderr', '')[-2000:]}",
                )

            if step.get("kind") == "timing-order" and not result.get("result"):
                result["result"] = json.loads(result.get("stdout", "{}"))

            log_path = _save_step_log(run_root, step_id, result)
            simulation = executor is not None
            step_record.update({
                "status": "SIMULATED_VALIDATED" if simulation else "VALIDATED", "finished_utc": _utc(),
                "log_path": str(log_path.resolve()), "log_sha256": sha256_file(log_path),
                "result": result
            })
            state["steps"] = [row for row in state["steps"] if row["id"] != step_id] + [step_record]
            results_by_id[step_id] = result
            completed_ids.add(step_id)
            _write_json(state_path, state)
        except Exception as exc:
            step_record.update(
                {"status": "FAILED", "finished_utc": _utc(), "error": f"{type(exc).__name__}: {exc}"},
            )
            state["steps"] = [row for row in state["steps"] if row["id"] != step_id] + [step_record]
            state["status"] = "FAILED"
            state["failed_step"] = step_id
            _write_json(state_path, state)
            return {
                "status": "FAILED", "run_id": run_id, "failed_step": step_id,
                "error": step_record["error"], "run_root": str(run_root),
                **_gpu_activity_summary(state["steps"], simulated=executor is not None)
            }

    simulated = executor is not None
    state["status"] = "SIMULATION_COMPLETE" if simulated else "COMPLETE"
    state["finished_utc"] = _utc()
    _write_json(state_path, state)
    return {
        "status": "SIMULATION_COMPLETE" if simulated else "COMPLETE", "run_id": run_id, "run_root": str(run_root),
        "steps_completed": len(steps), **_gpu_activity_summary(state["steps"], simulated=simulated),
        "simulated_executor": simulated,
        "frozen_publication_outputs_modified": False
    }


def dry_run(config_path: Path, run_id: str | None = None) -> dict[str, Any]:
    plan = publication_plan(config_path)
    missing = check_execution_dependencies(config_path)
    return {
        "status": "DRY_RUN_READY" if not missing else "DRY_RUN_READY_EXTERNAL_DEPENDENCIES_MISSING",
        "run_id": run_id, "run_root": str(_safe_run_root(run_id)) if run_id else str(RUNS_ROOT / "<new-run-id>"),
        "gpu_work_started": False, "writes_performed": False,
        "ordered_plan": plan, "dependencies": missing,
        "resume": "Use --resume --execute with the same --run-id; source, config, environment and worker checkpoint hashes must validate.",
        "disk_estimate": "Raw capture/inference assets dominate and cannot be estimated without the external dataset manifest; worker outputs are run-scoped."
    }
