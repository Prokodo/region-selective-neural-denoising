import math


def lighting_intensity_multiplier(frame: int, schedule: dict | None) -> float:
    """Return a deterministic, causal environment-light scale for a captured frame."""
    schedule = schedule or {"sequence": "static"}
    sequence = str(schedule.get("sequence", "static"))
    if sequence == "static":
        return 1.0

    if sequence != "step":
        raise ValueError(f"Unsupported lighting-change sequence: {sequence}")

    start_frame = int(schedule["start_frame"])
    after_multiplier = float(schedule["after_multiplier"])
    if start_frame < 0 or not math.isfinite(after_multiplier) or after_multiplier <= 0:
        raise ValueError("Lighting step requires a nonnegative start_frame and positive finite multiplier")

    return after_multiplier if int(frame) >= start_frame else 1.0
