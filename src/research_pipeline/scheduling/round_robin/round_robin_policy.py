from dataclasses import dataclass
from typing import Iterable

from ..region_selection import RegionObservation


@dataclass
class RoundRobinCursor:
    """Cursor advances only for real sequence decisions, never for warm-up."""
    core_ids: tuple[int, ...]
    budget: int = 4
    cursor: int = 0

    def __post_init__(self) -> None:
        self.core_ids = tuple(sorted(map(int, self.core_ids)))

        if len(set(self.core_ids)) != len(self.core_ids):
            raise ValueError("core IDs must be unique")

        if self.core_ids != tuple(range(len(self.core_ids))):
            raise ValueError("Round-Robin requires the complete zero-based output-core grid")

        if self.budget != 4:
            raise ValueError("This experiment is locked to K=4")

        if self.budget > len(self.core_ids):
            raise ValueError("K exceeds the available core count")

        self.cursor %= len(self.core_ids)

    def choose(self, *, advance: bool = True) -> list[int]:
        n = len(self.core_ids)
        picked = [self.core_ids[(self.cursor + offset) % n] for offset in range(self.budget)]

        if len(set(picked)) != self.budget:
            raise AssertionError("Round-Robin selection did not produce four distinct cores")

        if advance:
            self.cursor = (self.cursor + self.budget) % n

        return picked


def rr_select_regions(
    policy: str,
    observations: list[RegionObservation],
    budget: int,
    rng: object,
    predictor: object | None = None,
    *,
    cursor: RoundRobinCursor,
) -> list[int]:
    """Selector signature compatible with streaming_worker.select_regions.

    It deliberately ignores all feature values, the predictor, the RNG, references,
    and future frames. The scheduler state contains only the deterministic core cursor.
    """
    _ = rng, predictor

    if policy != "RoundRobinK4" or budget != 4:
        raise ValueError("Only the locked RoundRobinK4 policy is supported")

    observed = tuple(sorted(int(row.region_id) for row in observations))

    if observed != cursor.core_ids:
        raise ValueError("Observed core set differs from the configured complete grid")

    return cursor.choose()


def expected_sequence(
    core_count: int,
    frames: Iterable[int],
    start_frame: int = 25,
) -> dict[int, list[int]]:
    """CPU reference schedule; the camera cut has no scheduler effect."""
    cursor = RoundRobinCursor(tuple(range(core_count)))
    result: dict[int, list[int]] = {}

    for frame in frames:
        if frame < start_frame:
            continue

        result[int(frame)] = cursor.choose()

    return result
