import importlib.metadata
from pathlib import Path

import numpy as np


FLIP_VERSION = "1.7"
ROOT = Path(__file__).resolve().parents[3]


def _load_official_flip():
    try:
        version = importlib.metadata.version("flip-evaluator")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "Official NVIDIA HDR-FLIP is not installed. Install flip-evaluator==1.7 "
            "in this Python environment (see docs/DEPENDENCIES.md)."
        ) from exc

    if version != FLIP_VERSION:
        raise RuntimeError(f"Expected official flip-evaluator {FLIP_VERSION}, found {version}")

    try:
        from flip_evaluator import flip_python_api
    except ImportError as exc:
        raise RuntimeError(
            "flip-evaluator metadata is present but its official Python API could not be imported"
        ) from exc

    return flip_python_api


def evaluate_hdr_flip(
    reference: np.ndarray,
    test: np.ndarray,
    *,
    ppd: float = 67.0,
    parameters: dict | None = None,
) -> dict:
    """Evaluate official NVIDIA HDR-FLIP v1.7 on aligned linear-RGB HDR arrays.

    Automatic exposure parameters are derived from the reference by the official
    implementation. Since every method call receives the same reference and
    fixed PPD/tone mapper, the resulting exposure settings are identical within
    a frame's comparison group.
    """
    reference = np.asarray(reference, dtype=np.float32)
    test = np.asarray(test, dtype=np.float32)

    if (
        reference.ndim != 3
        or test.ndim != 3
        or reference.shape[-1] != 3
        or test.shape[-1] != 3
    ):
        raise ValueError("HDR-FLIP requires HxWx3 RGB arrays")

    if reference.shape != test.shape:
        raise ValueError(f"HDR-FLIP image dimensions differ: {reference.shape} vs {test.shape}")

    if not np.isfinite(reference).all() or not np.isfinite(test).all():
        raise ValueError("HDR-FLIP input contains non-finite values")

    if float(reference.min()) < 0.0 or float(test.min()) < 0.0:
        raise ValueError(
            "Official HDR-FLIP inputs must be nonnegative; implicit clipping is forbidden"
        )

    if not np.isfinite(ppd) or ppd <= 0:
        raise ValueError("ppd must be a finite positive number")

    metric_parameters = (
        {"ppd": float(ppd), "tonemapper": "ACES"}
        if parameters is None
        else dict(parameters)
    )

    if "ppd" in metric_parameters and float(metric_parameters["ppd"]) != float(ppd):
        raise ValueError("HDR-FLIP parameter ppd must match the requested viewing condition")

    metric_parameters.setdefault("ppd", float(ppd))

    if metric_parameters.get("tonemapper", "ACES") != "ACES":
        raise ValueError("The published HDR-FLIP workflow uses the ACES tone mapper")

    metric_parameters["tonemapper"] = "ACES"

    if "numExposures" in metric_parameters:
        # The official pybind wrapper expects an integer here. Its returned
        # parameter dictionary may expose this value as a floating scalar.
        metric_parameters["numExposures"] = int(metric_parameters["numExposures"])

    api = _load_official_flip()
    error_map, mean_error, parameters = api.evaluate(
        reference,
        test,
        "HDR",
        applyMagma=False,
        parameters=metric_parameters,
    )
    error_map = np.asarray(error_map, dtype=np.float32)

    if error_map.shape not in (
            reference.shape[:2],
            (*reference.shape[:2], 1),
    ):
        raise ValueError(f"Unexpected HDR-FLIP error-map shape: {error_map.shape}")

    if not np.isfinite(error_map).all() or not np.isfinite(mean_error):
        raise ValueError("Official HDR-FLIP returned non-finite values")

    return {
        "mean": float(mean_error),
        "error_map": error_map,
        "parameters": {
            key: (
                float(value)
                if isinstance(value, (int, float, np.number))
                else value
            )
            for key, value in parameters.items()
        },
        "implementation": "NVlabs/flip Python API; flip-evaluator==1.7",
        "dynamic_range": "HDR",
        "input_color_space": "linear RGB",
        "tone_mapper": "ACES",
        "ppd": float(ppd),
    }
