def fixed_cardinality_oracle(
    gains: dict[int, float | int],
    budget: int,
    weights: dict[int, float | int] | None = None,
) -> list[int]:
    """Exact one-step oracle for fixed-cost regions and a fixed update count."""

    if budget < 0 or budget > len(gains):
        raise ValueError("budget exceeds available regions")

    if any(not isinstance(v, (int, float)) for v in gains.values()):
        raise ValueError("gain values must be numeric")

    if weights is not None:
        if set(weights) != set(gains):
            raise ValueError("weights must be provided for exactly the candidate region IDs")

        if any(not isinstance(v, (int, float)) or float(v) <= 0 for v in weights.values()):
            raise ValueError("weights must be positive numeric values")

    return sorted(
        gains,
        key=lambda i: (
            -float(gains[i]) * (1.0 if weights is None else float(weights[i])),
            int(i),
        ),
    )[:budget]
