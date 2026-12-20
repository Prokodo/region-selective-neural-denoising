import importlib.metadata
import json
import os
import shutil
import sys


# Enable OpenEXR support before importing modules that may load OpenCV.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from ..data.catalog import load_yaml, resolve_path, validate_dataset
from ..denoising.native_runtime import nvidia_snapshot
from ..denoising.oidn_capi import resolve_oidn_binary_dir
from .io import sha256_file
from .runtime import CONFIG_DIR, DATASET_MANIFEST_PATH, ROOT


def doctor(profile: str = "pilot") -> tuple[int, dict]:
    config_path = CONFIG_DIR / f"{profile}.yaml"
    if not config_path.is_file() or not DATASET_MANIFEST_PATH.is_file():
        result = {
            "status": "FAIL",
            "errors": [f"Missing config or dataset manifest for profile {profile}"],
        }

        print(json.dumps(result, indent=2))
        return 1, result

    config = load_yaml(config_path)
    dataset_manifest = load_yaml(DATASET_MANIFEST_PATH)
    dataset = dataset_manifest["datasets"][config["dataset_id"]]
    checks: list[dict[str, str | dict]] = [
        {
            "name": "python",
            "status": "PASS" if sys.version_info >= (3, 11) else "FAIL",
            "detail": sys.version.split()[0],
        }
    ]

    for package in ("numpy", "cv2", "yaml", "matplotlib"):
        try:
            imported = __import__(package)
            ver = getattr(imported, "__version__", "available")
            checks.append({
                "name": f"python:{package}",
                "status": "PASS",
                "detail": str(ver),
            })
        except Exception as exc:
            checks.append({
                "name": f"python:{package}",
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
            })

    try:
        gpu = nvidia_snapshot()
        ok = gpu["query_returncode"] == 0 and bool(gpu.get("gpu_rows"))
        checks.append({
            "name": "nvidia-smi",
            "status": "PASS" if ok else "FAIL",
            "detail": gpu,
        })
    except Exception as exc:
        checks.append({
            "name": "nvidia-smi",
            "status": "FAIL",
            "detail": f"{type(exc).__name__}: {exc}",
        })

    try:
        bin_dir = resolve_oidn_binary_dir(config["oidn"].get("binary_dir"), ROOT)
        required = ["OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll"]
        missing = [name for name in required if not (bin_dir / name).is_file()]
        checks.append({
            "name": "OIDN CUDA runtime",
            "status": "PASS" if not missing else "FAIL",
            "detail": {
                "directory": str(bin_dir),
                "missing": missing,
                "sha256": {
                    name: sha256_file(bin_dir / name)
                    for name in required
                    if (bin_dir / name).is_file()
                },
            },
        })
    except Exception as exc:
        checks.append(
            {"name": "OIDN CUDA runtime", "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"},
        )

    frames = sorted({int(config["gpu_profile"]["frame"]), *map(int, config["sequence"]["frames"])})
    try:
        data = validate_dataset(ROOT, dataset, frames)
        checks.append({
            "name": "dataset inputs",
            "status": "PASS",
            "detail": {
                "frames": frames,
                "scene": data["scene_id"],
                "independent_reference": data["independent_reference_available"],
                "reference_kind": data["reference_kind"],
            },
        })
    except Exception as exc:
        generation = dataset.get("generation")
        if generation and not resolve_path(ROOT, dataset["input_manifest"]).is_file():
            scene_capture = (
                resolve_path(ROOT, generation["source_capture_dir"])
                if generation.get("source_capture_dir") else None
            )

            input_spec = generation.get("input_capture", {})
            scene_path = (
                resolve_path(ROOT, input_spec.get("scene_path", input_spec.get("scene", ".")))
                if input_spec else None
            )

            checks.append({
                "name": "dataset inputs",
                "status": "NOT_GENERATED",
                "detail": {
                    "reason": f"{type(exc).__name__}: {exc}",
                    "generation_source_available": scene_capture.is_dir() if scene_capture else bool(scene_path and scene_path.is_file()),
                    "source_capture_dir": str(scene_capture) if scene_capture else None,
                    "input_scene_path": str(scene_path) if scene_path else None,
                    "configured_reference_spp": 2 * int(generation["samples_per_pixel_per_seed"]),
                },
            })
        else:
            checks.append({
                "name": "dataset inputs",
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
            })

    checks.append({
        "name": "LaTeX toolchain",
        "status": "PASS" if shutil.which("latex") or shutil.which("pdflatex") else "OPTIONAL_MISSING",
        "detail": (shutil.which("latex") or shutil.which("pdflatex") or "No LaTeX executable found; Markdown/LaTeX source will still be generated."),
    })

    reference_detail: str | dict

    if dataset.get("independent_reference_available") and resolve_path(ROOT, dataset["input_manifest"]).is_file():
        reference_status = "PASS"
        reference_detail = f"Registered independent reference: {dataset['reference_kind']}"
    elif dataset.get("generation"):
        generation = dataset["generation"]
        renderer_ok = resolve_path(ROOT, generation["mogwai_executable"]).is_file()
        if generation.get("source_capture_dir"):
            source_ok = resolve_path(ROOT, generation["source_capture_dir"]).is_dir()
            source_path = str(resolve_path(ROOT, generation["source_capture_dir"]))
        else:
            input_spec = generation.get("input_capture", {})
            scene_value = input_spec.get("scene_path", input_spec.get("scene"))
            scene_path = resolve_path(ROOT, scene_value) if scene_value else ROOT / "__missing_scene__"
            source_ok = scene_path.is_file()
            source_path = str(scene_path)

        reference_status = "READY_TO_GENERATE" if renderer_ok and source_ok else "BLOCKED"
        reference_detail = {
            "renderer_available": renderer_ok,
            "source_capture_available": source_ok,
            "reference_spp": int(generation["samples_per_pixel_per_seed"]) * 2,
            "source": source_path,
        }
    else:
        reference_status = "BLOCKED"
        reference_detail = "Only same-frame Full OIDN proxy outputs are registered; no independent reference generation is configured."

    checks.append({
        "name": "independent quality reference",
        "status": reference_status,
        "detail": reference_detail,
    })

    failures = [c for c in checks if c["status"] == "FAIL"]
    predictor = config.get("predictor", {})
    validation_requirements = config.get("publication_requirements", {})

    validation_issues: list[str] = []
    if validation_requirements.get("independent_reference_required") and not dataset.get("independent_reference_available"):
        validation_issues.append("independent quality reference is unavailable")

    test_scenes = set(map(str, predictor.get("test_scenes", [])))
    required_test_scenes = int(validation_requirements.get("minimum_independent_test_scenes", 0))

    if len(test_scenes) < required_test_scenes:
        validation_issues.append(
            f"{len(test_scenes)} configured held-out test scene(s); {required_test_scenes} required",
        )

    train_scenes = set(map(str, predictor.get("training_scenes", [])))
    if validation_requirements.get("predictor_required") and (not train_scenes or not test_scenes):
        validation_issues.append("scene-disjoint FeaturePredictor training/test data are not configured")

    if train_scenes & test_scenes:
        validation_issues.append(
            f"FeaturePredictor train/test scene leakage: {sorted(train_scenes & test_scenes)}",
        )

    warnings = ["GPU process snapshots cannot prove device exclusivity on WDDM."]
    if validation_issues:
        warnings.extend(validation_issues)

    result = {
        "schema": "research_doctor_v1",
        "profile": profile,
        "status": (
            "READY_WITH_PENDING_GENERATION"
            if not failures and any(c["status"] == "NOT_GENERATED" for c in checks)
            else "READY_WITH_METHOD_LIMITS"
            if not failures
            else "NOT_READY"
        ),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "packages": _versions(),
        "checks": checks,
        "publication_readiness": "READY" if not validation_issues else "BLOCKED",
        "publication_gaps": validation_issues,
        "warnings": warnings,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return (1 if failures else 0), result


def _versions() -> dict[str, str | None]:
    names = ["numpy", "opencv-python", "PyYAML", "matplotlib", "scikit-learn"]
    installed: dict[str, str | None] = {}

    for name in names:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None

    return installed
