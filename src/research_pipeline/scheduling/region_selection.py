from dataclasses import dataclass
from typing import cast

import numpy as np


@dataclass(frozen=True)
class RegionObservation:
    region_id: int
    age: float | int
    motion: float | int
    input_change: float | int = 0.0


def _rank01(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1 or float(np.ptp(values)) == 0:
        return np.zeros_like(values, dtype=float)

    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return order.astype(float) / (len(values) - 1)


def select_regions(
    policy: str,
    observations: list[RegionObservation],
    budget: int,
    rng: np.random.Generator,
    predictor: "RidgeFeaturePredictor | None" = None,
    details_out: list[dict] | None = None,
) -> list[int]:
    """Select a fixed budget using the named policy and current observations.

    Composite heuristic policies rank-normalize their inputs before summing them;
    ties are resolved by region ID. Random selection uses the supplied generator,
    while detailed score rows are emitted only for ``AgeMotionChange``.
    """
    if budget < 0 or budget > len(observations):
        raise ValueError("budget must be between zero and the number of candidate regions")

    if budget == 0:
        return []

    ids = np.asarray([o.region_id for o in observations], dtype=int)
    ages = np.asarray([o.age for o in observations], dtype=float)
    motion = np.asarray([o.motion for o in observations], dtype=float)
    changes = np.asarray([o.input_change for o in observations], dtype=float)

    if not np.isfinite(ages).all() or not np.isfinite(motion).all() or not np.isfinite(changes).all():
        raise ValueError("scheduler inputs must be finite")

    age_rank = motion_rank = change_rank = None

    if policy == "Random":
        chosen = rng.choice(ids, size=budget, replace=False)
        return sorted(map(int, chosen))

    if policy == "Age":
        scores = ages
    elif policy == "Motion":
        scores = motion
    elif policy == "AgeMotion":
        scores = _rank01(ages) + _rank01(motion)
    elif policy == "AgeMotionChange":
        age_rank = _rank01(ages)
        motion_rank = _rank01(motion)
        change_rank = _rank01(changes)
        scores = age_rank + motion_rank + change_rank
    elif policy == "FeaturePredictor":
        if predictor is None:
            raise ValueError("FeaturePredictor needs a fitted predictor")

        available = {"age": ages, "motion": motion, "input_change": changes}

        try:
            x = np.column_stack([available[name] for name in predictor.feature_names])
        except KeyError as exc:
            raise ValueError(f"unsupported predictor feature: {exc.args[0]}") from exc

        scores = np.asarray(predictor.predict(x), dtype=float)

        if scores.shape != ids.shape or not np.isfinite(scores).all():
            raise ValueError("predictor returned invalid scores")
    else:
        raise ValueError(f"Unknown realizable policy: {policy}")

    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    selected = [int(ids[i]) for i in order[:budget]]

    if details_out is not None:
        if policy != "AgeMotionChange":
            raise ValueError("Selection details are available only for AgeMotionChange")

        selection_rank = {candidate_index: rank + 1 for rank, candidate_index in enumerate(order)}
        selected_ids = set(selected)
        details_out.extend(
            {
                "region_id": int(ids[i]), "age": float(ages[i]), "motion": float(motion[i]),
                "input_change": float(changes[i]),
                "age_rank01": float(cast(np.ndarray, age_rank)[i]), "motion_rank01": float(cast(np.ndarray, motion_rank)[i]),
                "input_change_rank01": float(cast(np.ndarray, change_rank)[i]), "score": float(scores[i]),
                "selection_rank": int(selection_rank[i]), "selected": int(ids[i]) in selected_ids,
            }
            for i in range(len(ids))
        )

    return selected


@dataclass
class RidgeFeaturePredictor:
    mean_: np.ndarray
    scale_: np.ndarray
    coef_: np.ndarray
    intercept_: float | int
    alpha: float | int
    feature_names: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
            "coef": self.coef_.tolist(), "intercept": float(self.intercept_),
            "alpha": float(self.alpha), "feature_names": list(self.feature_names),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RidgeFeaturePredictor":
        return cls(
            np.asarray(payload["mean"], dtype=float), np.asarray(payload["scale"], dtype=float),
            np.asarray(payload["coef"], dtype=float), float(payload["intercept"]),
            float(payload["alpha"]), tuple(map(str, payload["feature_names"])),
        )

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, alpha: float | int = 1.0, feature_names: tuple[str, ...] = ("age", "motion", "input_change")) -> "RidgeFeaturePredictor":
        """Fit ridge regression after per-feature standardization.

        Constant columns use unit scale so inference keeps the same feature shape;
        ``alpha`` controls the L2 penalty and the fitted intercept is the target mean.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.ndim != 2 or x.shape[0] != y.size or x.shape[1] != len(feature_names):
            raise ValueError("training dimensions do not match")

        if x.shape[0] < x.shape[1] + 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("insufficient or nonfinite training examples")

        if alpha < 0:
            raise ValueError("alpha must be nonnegative")

        mean = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        z = (x - mean) / scale
        y_mean = float(y.mean())
        coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y_mean))

        return cls(mean, scale, coef, y_mean, alpha, feature_names)

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)

        if x.ndim != 2 or x.shape[1] != self.mean_.size:
            raise ValueError("prediction feature dimensions do not match training")

        return ((x - self.mean_) / self.scale_) @ self.coef_ + self.intercept_


def assert_scene_disjoint(train_scene_ids: list[str], test_scene_ids: list[str]) -> None:
    overlap = set(train_scene_ids) & set(test_scene_ids)

    if overlap:
        raise ValueError(f"train/test scene leakage: {sorted(overlap)}")
