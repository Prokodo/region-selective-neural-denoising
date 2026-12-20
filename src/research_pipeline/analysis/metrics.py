import numpy as np


def image_metrics(image: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    if image.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {image.shape} vs {reference.shape}")

    if not np.isfinite(image).all() or not np.isfinite(reference).all():
        raise ValueError("Image metrics require finite input and reference values")

    diff = np.asarray(image, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    mse = float(np.mean(diff * diff))
    abs_diff = np.abs(diff)
    return {
        "mae": float(np.mean(abs_diff)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "max_abs": float(np.max(abs_diff)),
    }


def squared_error_map(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if image.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {image.shape} vs {reference.shape}")

    diff = np.asarray(image, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return np.mean(diff * diff, axis=-1)


def region_mse(image: np.ndarray, reference: np.ndarray, rect) -> float | int:
    return image_metrics(
        image[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
        reference[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
    )["mse"]


def regional_gain(
    reuse_image: np.ndarray,
    run_image: np.ndarray,
    reference: np.ndarray,
    rect,
) -> float | int:
    """Positive values favor RUN. Keep reference-based evaluation separate from policy features."""
    return region_mse(reuse_image, reference, rect) - region_mse(run_image, reference, rect)
