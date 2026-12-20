def summarize_cost_levels(
    active_core_pixels: int,
    processed_input_pixels: int,
    frame_pixels: int,
    full_frame_ms: float | int,
    measured_batch_ms: float | int,
) -> dict[str, float | int]:
    return {
        "ideal_pixel_proportional_ms": ideal_pixel_cost(active_core_pixels, frame_pixels, full_frame_ms),
        "context_area_proportional_ms": context_area_cost(processed_input_pixels, frame_pixels, full_frame_ms),
        "measured_batch_ms": measured_batch_ms,
    }


def context_area_cost(
    input_pixels: int,
    frame_pixels: int,
    full_frame_ms: float | int,
) -> float | int:
    if min(input_pixels, frame_pixels) < 0 or frame_pixels == 0:
        raise ValueError("invalid pixel counts")

    return full_frame_ms * input_pixels / frame_pixels


def ideal_pixel_cost(
    active_core_pixels: int,
    frame_pixels: int,
    full_frame_ms: float | int,
) -> float | int:
    if min(active_core_pixels, frame_pixels) < 0 or frame_pixels == 0:
        raise ValueError("invalid pixel counts")

    return full_frame_ms * active_core_pixels / frame_pixels
