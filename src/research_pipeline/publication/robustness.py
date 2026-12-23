import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PACKET = ROOT / "results"
from .paths import resolve_packet_path
from ..core.io import sha256_file


ANALYSIS_MANIFEST = resolve_packet_path("streaming/manifests/analysis_manifest.json", packet_root=PACKET)
PAIRED_DIFFERENCES = resolve_packet_path("streaming/tables/paired_trajectory_differences.csv", packet_root=PACKET)
PAIRED_EFFECTS = resolve_packet_path("streaming/tables/paired_effects_cluster_bootstrap.csv", packet_root=PACKET)
REGION_COVERAGE = resolve_packet_path("streaming/tables/coverage/updated_region_coverage.csv", packet_root=PACKET)
OUT = ROOT / "runs/benchmark/analysis/robustness"
SEED = 20261118
BOOTSTRAPS = 20_000
QUALITY_FRAMES = set(range(24, 40))
TIMING_FRAMES = {33, 34, 37, 39}

INPUTS = {
    "quality_high": resolve_packet_path("streaming/tables/high_quality_frame_rows.csv", packet_root=PACKET),
    "quality_loso": resolve_packet_path("streaming/tables/loso_quality_frame_rows.csv", packet_root=PACKET),
    "timing_high": resolve_packet_path("streaming/tables/high_timing_frame_rows.csv", packet_root=PACKET),
    "timing_loso": resolve_packet_path("streaming/tables/loso_timing_frame_rows.csv", packet_root=PACKET),
}
EXPECTED_INPUT_HASHES = {
    "quality_high": "aa818fe299421290630771aed0289f9b41ba964bf276fdf609d738837c9147b5",
    "quality_loso": "17efe7492002e4a71c99fe497d47a56404652b84bc430f73cd4ff45471e72469",
    "timing_high": "8e0622991dcf6a0ac4fa5155549e720ab22c64ac8eb463d173ab363d6b13aff7",
    "timing_loso": "0e5136b14b6b81bf6ad41adef03bb370124322db6dff99e1828cdadf4db11904",
}



def _assert_finite(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    for col in cols:
        numeric = np.asarray(pd.to_numeric(df[col], errors="coerce"), dtype=float)

        if not np.isfinite(numeric).all():
            raise ValueError(f"Non-finite values in {name}.{col}")


def _load_inputs() -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    manifest_path = ANALYSIS_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("status") != "COMPLETE":
        raise ValueError("Locked analysis manifest is not COMPLETE")

    if (manifest.get("scene_count"), manifest.get("trajectory_count"), manifest.get("trajectory_frame_states")) != (12, 24, 384):
        raise ValueError("Locked manifest does not describe the expected 12/24/384 cohort")

    if manifest.get("bootstrap_replicates") != BOOTSTRAPS or manifest.get("bootstrap_seed") != SEED:
        raise ValueError("Bootstrap settings differ from the frozen plan")

    hashes: dict[str, str] = {"analysis_manifest": sha256_file(manifest_path)}
    frames: dict[str, pd.DataFrame] = {}

    for key, path in INPUTS.items():
        actual = sha256_file(path)
        expected = EXPECTED_INPUT_HASHES[key]

        if actual != expected or manifest["input_aggregate_sha256"].get(key) != expected:
            raise ValueError(f"Source hash mismatch for {key}: {actual} != {expected}")

        frames[key] = pd.read_csv(path)
        hashes[key] = actual

    paired_path = PAIRED_DIFFERENCES
    paired_hash = sha256_file(paired_path)

    if paired_hash != manifest["outputs"].get("streaming/tables/paired_trajectory_differences.csv"):
        raise ValueError("Locked paired trajectory output hash mismatch")

    hashes["locked_paired_trajectory_differences"] = paired_hash
    effects_path = PAIRED_EFFECTS
    effects_hash = sha256_file(effects_path)
    expected_effects_hash = manifest["outputs"].get("streaming/tables/paired_effects_cluster_bootstrap.csv")

    if effects_hash != expected_effects_hash:
        raise ValueError("Locked paired-effects/bootstrap output hash mismatch")

    hashes["locked_paired_effects_cluster_bootstrap"] = effects_hash
    return frames, hashes


def _select_quality(df: pd.DataFrame, configuration: str) -> pd.DataFrame:
    out = df.loc[df.configuration_id.eq(configuration)].copy()

    if out.empty:
        raise ValueError(f"Missing quality configuration {configuration}")

    out["frame"] = pd.to_numeric(out.frame, errors="raise").astype(int)
    out = out.loc[out.frame.isin(QUALITY_FRAMES)]
    keys = ["scene_id", "trajectory_id", "frame"]

    if out.duplicated(keys).any():
        raise ValueError(f"Duplicate quality pairing key for {configuration}")

    _assert_finite(out, ["rmse", "hdr_flip_mean"], configuration)
    return out[keys + ["rmse", "hdr_flip_mean"]]


def _quality_pairs(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    high = frames["quality_high"]
    loso = frames["quality_loso"]
    full = _select_quality(high, "FullRUN_HIGH").rename(
        columns={"rmse": "full_rmse", "hdr_flip_mean": "full_flip"},
    )
    age = _select_quality(high, "AgeMotion_K4_H48_HIGH").rename(
        columns={"rmse": "age_rmse", "hdr_flip_mean": "age_flip"},
    )
    fp = _select_quality(loso, "FeaturePredictor_K4_H48_HIGH").rename(
        columns={"rmse": "fp_rmse", "hdr_flip_mean": "fp_flip"},
    )
    out = full.merge(age, on=["scene_id", "trajectory_id", "frame"], validate="one_to_one")
    out = out.merge(fp, on=["scene_id", "trajectory_id", "frame"], validate="one_to_one")

    if len(out) != 384 or out.trajectory_id.nunique() != 24 or out.scene_id.nunique() != 12:
        raise ValueError(f"Incomplete quality frame pairing: {len(out)} rows")

    per_traj_frames = out.groupby(["scene_id", "trajectory_id"], observed=True).frame.agg(["count", "min", "max"])

    if not (per_traj_frames["count"].eq(16) & per_traj_frames["min"].eq(24) & per_traj_frames["max"].eq(39)).all():
        raise ValueError("A quality trajectory does not contain exactly frames 24-39")

    if (out[["full_rmse", "full_flip"]] <= 0).any().any():
        raise ValueError("FullRUN normalization denominator must be positive")

    return out


def _timing_summary(df: pd.DataFrame, configuration: str, label: str) -> pd.DataFrame:
    x = df.loc[df.configuration_id.eq(configuration)].copy()

    if x.empty:
        raise ValueError(f"Missing timing configuration {configuration}")

    x["frame"] = pd.to_numeric(x.frame, errors="raise").astype(int)
    x["process_repetition"] = pd.to_numeric(x.process_repetition, errors="raise").astype(int)
    x = x.loc[x.frame.isin(TIMING_FRAMES)]
    keys = ["scene_id", "trajectory_id", "process_repetition", "frame"]

    if x.duplicated(keys).any():
        raise ValueError(f"Duplicate timing row for {configuration}")

    _assert_finite(x, ["pipeline_latency_ms"], configuration)
    nframes = x.groupby(["scene_id", "trajectory_id", "process_repetition"], observed=True).frame.nunique()

    if not nframes.eq(4).all():
        raise ValueError(f"Timing repetition missing one of frames {sorted(TIMING_FRAMES)} in {configuration}")

    by_process = x.groupby(["scene_id", "trajectory_id", "process_repetition"], observed=True).pipeline_latency_ms.median().rename(
        "process_median_ms",
    ).reset_index()
    nproc = by_process.groupby(["scene_id", "trajectory_id"], observed=True).process_repetition.nunique()

    if not nproc.eq(10).all():
        raise ValueError(f"Expected 10 process repetitions in {configuration}")

    by_traj = by_process.groupby(["scene_id", "trajectory_id"], observed=True).process_median_ms.median().rename(
        label,
    ).reset_index()
    return by_traj


def _build_trajectory_table(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = _quality_pairs(frames)
    means = q.groupby(["scene_id", "trajectory_id"], observed=True).agg(
        full_rmse=("full_rmse", "mean"), age_rmse=("age_rmse", "mean"), fp_rmse=("fp_rmse", "mean"),
        full_hdr_flip=("full_flip", "mean"), age_hdr_flip=("age_flip", "mean"), fp_hdr_flip=("fp_flip", "mean")
    ).reset_index()

    for met in ("rmse", "hdr_flip"):
        means[f"age_{met}_norm"] = means[f"age_{met}"] / means[f"full_{met}"]
        means[f"fp_{met}_norm"] = means[f"fp_{met}"] / means[f"full_{met}"]
        means[f"delta_{met}_norm_fp_minus_age"] = means[f"fp_{met}_norm"] - means[f"age_{met}_norm"]

        if (means[[f"age_{met}_norm", f"fp_{met}_norm"]] <= 0).any().any():
            raise ValueError(f"Nonpositive normalized {met} value; log ratio undefined")

        means[f"logratio_{met}_norm_fp_over_age"] = np.log(means[f"fp_{met}_norm"] / means[f"age_{met}_norm"])
        means[f"delta_{met}_absolute_fp_minus_age"] = means[f"fp_{met}"] - means[f"age_{met}"]

    age_t = _timing_summary(frames["timing_high"], "AgeMotion_K4_H48_HIGH", "age_latency_ms")
    fp_t = _timing_summary(frames["timing_loso"], "FeaturePredictor_K4_H48_HIGH", "fp_latency_ms")
    t = age_t.merge(fp_t, on=["scene_id", "trajectory_id"], validate="one_to_one")

    if len(t) != 24:
        raise ValueError(f"Expected 24 paired timing trajectories, got {len(t)}")

    means = means.merge(t, on=["scene_id", "trajectory_id"], validate="one_to_one")
    means["delta_latency_ms_fp_minus_age"] = means.fp_latency_ms - means.age_latency_ms
    means["latency_ratio_fp_over_age"] = means.fp_latency_ms / means.age_latency_ms
    means["logratio_latency_fp_over_age"] = np.log(means.latency_ratio_fp_over_age)
    return means, q


def _scene_table(traj: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in traj.columns if c not in ("scene_id", "trajectory_id")]
    counts = traj.groupby("scene_id", observed=True).trajectory_id.nunique()

    if not counts.eq(2).all() or len(counts) != 12:
        raise ValueError("Each scene must contribute exactly two trajectories")

    return traj.groupby("scene_id", observed=True)[cols].mean().reset_index()


def _bootstrap(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    n = len(values)
    draws = rng.integers(0, n, size=(BOOTSTRAPS, n))
    means = values[draws].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def _sign_flip(values: np.ndarray) -> dict[str, float | int | None]:
    n = len(values)

    if n not in (11, 12):
        raise ValueError(f"Sign-flip test requires n=11 or 12, got {n}")

    observed = float(values.mean())
    codes = np.arange(1 << n, dtype=np.uint32)[:, None]
    shifts = np.arange(n, dtype=np.uint32)[None, :]
    signs = 1.0 - 2.0 * ((codes >> shifts) & 1).astype(np.float64)
    permuted = (signs * values[None, :]).mean(axis=1)
    exceed = int(np.count_nonzero(np.abs(permuted) >= abs(observed) - 1e-15))
    return {
        "n_scenes": n, "statistic_mean_difference": observed, "permutations": 1 << n,
        "tail_count_including_ties": exceed, "p_two_sided_exact": exceed / (1 << n),
        "nonzero_scene_differences": int(np.count_nonzero(values)),
        "minimum_two_sided_p_if_all_nonzero": (2 / (1 << n)) if np.count_nonzero(values) == n else None
    }


def _summarize(scene: pd.DataFrame, traj: pd.DataFrame, metric: str, pop_name: str) -> dict:
    values = scene[metric].to_numpy(dtype=float)
    lo, hi = _bootstrap(values)
    selected = traj.loc[traj.scene_id.isin(scene.scene_id), metric].to_numpy(dtype=float)
    return {
        "population": pop_name, "metric": metric, "n_scenes": len(values),
        "n_trajectories": int(traj.loc[traj.scene_id.isin(scene.scene_id), "trajectory_id"].nunique()),
        "scene_macro_mean": float(values.mean()), "scene_median": float(np.median(values)),
        "scene_bootstrap_95_low": lo, "scene_bootstrap_95_high": hi,
        "scene_wins_fp_lower": int(np.sum(values < 0)), "scene_regressions_fp_higher": int(np.sum(values > 0)),
        "scene_ties": int(np.sum(values == 0)),
        "trajectory_wins_fp_lower": int(np.sum(selected < 0)), "trajectory_regressions_fp_higher": int(np.sum(selected > 0)),
        "trajectory_ties": int(np.sum(selected == 0)),
        "paired_cohen_dz_scene_level": float(values.mean() / np.std(values, ddof=1)) if np.std(values, ddof=1) else None,
    }


def _arcade_shares(scene: pd.DataFrame) -> list[dict]:
    rows = []

    for metric, age_col, fp_col, delta_col in [
        ("HDR RMSE", "age_rmse", "fp_rmse", "delta_rmse_absolute_fp_minus_age"),
        ("HDR-FLIP", "age_hdr_flip", "fp_hdr_flip", "delta_hdr_flip_absolute_fp_minus_age"),
        ("Pipeline latency (ms)", "age_latency_ms", "fp_latency_ms", "delta_latency_ms_fp_minus_age"),
        ("Normalized HDR RMSE", "age_rmse_norm", "fp_rmse_norm", "delta_rmse_norm_fp_minus_age"),
        ("Normalized HDR-FLIP", "age_hdr_flip_norm", "fp_hdr_flip_norm", "delta_hdr_flip_norm_fp_minus_age"),
    ]:
        vals = scene[delta_col].to_numpy(dtype=float)
        arcade = float(scene.loc[scene.scene_id.eq("Arcade"), delta_col].iloc[0])
        total, abs_total = float(vals.sum()), float(np.abs(vals).sum())
        arcade_row = scene.loc[scene.scene_id.eq("Arcade")].iloc[0]
        rows.append({
            "metric": metric, "arcade_scene_delta_fp_minus_age": arcade,
            "all_scene_signed_delta_sum": total,
            "arcade_signed_share_of_net_percent": 100 * arcade / total if total != 0 else None,
            "arcade_absolute_share_of_absolute_deltas_percent": 100 * abs(arcade) / abs_total if abs_total else None,
            "arcade_share_of_sum_scene_macro_age_means_percent": 100 * arcade_row[age_col] / scene[age_col].sum(),
            "arcade_share_of_sum_scene_macro_fp_means_percent": 100 * arcade_row[fp_col] / scene[fp_col].sum(),
            "sum_of_scene_macro_age_means": float(scene[age_col].sum()),
            "sum_of_scene_macro_fp_means": float(scene[fp_col].sum()),
        })

    return rows


def _coverage(qframes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cov_path = REGION_COVERAGE
    manifest = json.loads(ANALYSIS_MANIFEST.read_text(encoding="utf-8"))
    expected_hash = manifest["outputs"].get(
        "results\\extensions\\final_scientific_analysis_20261118\\updated_region_coverage.csv",
    )

    if sha256_file(cov_path) != expected_hash:
        raise ValueError("Locked updated_region_coverage.csv hash mismatch")

    cov = pd.read_csv(cov_path)
    cov = cov.loc[cov.configuration_id.isin(["AgeMotion_K4_H48_HIGH", "FeaturePredictor_K4_H48_HIGH"])].copy()
    root = PACKET / "streaming/tables/actions"
    wanted = set(cov.action_log_sha256.dropna().astype(str))
    hash_to_path: dict[str, Path] = {}

    for p in root.glob("*.csv"):
        h = sha256_file(p)

        if h in wanted:
            hash_to_path[h] = p

    if wanted - set(hash_to_path):
        raise ValueError(f"Missing action logs for {len(wanted - set(hash_to_path))} coverage hashes")

    per_frame = []

    for row in cov.itertuples(index=False):
        action_digest = str(row.action_log_sha256)
        path = hash_to_path[action_digest]

        if sha256_file(path) != action_digest:
            raise ValueError("Action log changed during verification")

        action = pd.read_csv(path).sort_values("frame")

        if set(action.frame.astype(int)) != set(range(25, 40)):
            raise ValueError(f"Action log does not contain decision frames 25-39: {path}")

        ref_values = set(action.reference_used_for_policy.astype(str).str.lower())

        if ref_values - {"false", "0", ""}:
            raise ValueError(f"Reference-informed action log unexpectedly found: {path}")

        union: set[int] = set()

        for ar in action.itertuples(index=False):
            ids = {int(x) for x in str(getattr(ar, "selected_region_ids")).split(";") if x != ""}
            frame = getattr(ar, "frame")

            if len(ids) != int(getattr(ar, "budget_regions")):
                raise ValueError(f"Expected K unique refreshed IDs: {path}, frame {frame}")

            union |= ids
            per_frame.append({
                "scene_id": str(row.scene_id), "trajectory_id": str(row.trajectory_id),
                "sequence_type": str(row.sequence_type), "policy": str(row.configuration_id),
                "frame": int(str(frame)), "selected_core_count": len(ids),
                "cumulative_unique_refreshed_cores": len(union),
                "core_count": int(str(row.core_count)),
                "cumulative_selected_core_fraction": len(union) / int(str(row.core_count)),
                "action_log_sha256": action_digest,
            })

        if len(union) != int(str(row.unique_regions_full_sequence)):
            raise ValueError(f"Unique refreshed core count disagrees with coverage aggregate: {path}")

    out = pd.DataFrame(per_frame)
    q = qframes[["scene_id", "trajectory_id", "frame", "age_rmse", "fp_rmse"]]
    out = out.merge(q, on=["scene_id", "trajectory_id", "frame"], how="left", validate="many_to_one")

    if out[["age_rmse", "fp_rmse"]].isna().any().any():
        raise ValueError("Coverage sequence could not be joined to the quality frame rows")

    out["policy_rmse"] = np.where(out.policy.eq("AgeMotion_K4_H48_HIGH"), out.age_rmse, out.fp_rmse)
    # Average the two trajectories within each scene first, then macro-average scenes.
    by_scene_frame = out.groupby(["scene_id", "sequence_type", "policy", "frame"], observed=True).agg(
        scene_mean_cumulative_selected_core_fraction=("cumulative_selected_core_fraction", "mean"),
        scene_mean_policy_rmse=("policy_rmse", "mean"),
    ).reset_index()
    timeline = by_scene_frame.groupby(["sequence_type", "policy", "frame"], observed=True).agg(
        scenes_n=("scene_id", "nunique"),
        scene_macro_cumulative_selected_core_fraction=("scene_mean_cumulative_selected_core_fraction", "mean"),
        scene_median_cumulative_selected_core_fraction=("scene_mean_cumulative_selected_core_fraction", "median"),
        scene_macro_mean_policy_rmse=("scene_mean_policy_rmse", "mean"),
        scene_median_policy_rmse=("scene_mean_policy_rmse", "median"),
    ).reset_index()
    cov_values = cov.full_sequence_cache_coverage_fraction.astype(float).to_numpy()
    unique_values = np.unique(np.round(cov_values, 12))
    strata = []

    for (policy, sequence_type, core_count), group in cov.groupby(["configuration_id", "sequence_type", "core_count"], observed=True):
        values = group.full_sequence_cache_coverage_fraction.astype(float).to_numpy()
        unique = np.unique(np.round(values, 12))
        strata.append({
            "configuration_id": str(policy), "sequence_type": str(sequence_type),
            "core_count": int(str(core_count)),
            "n_trajectories": int(len(values)), "unique_values": int(len(unique)),
            "min": float(values.min()), "max": float(values.max()), "range": float(values.max() - values.min()),
            "mean": float(values.mean()), "median": float(np.median(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "near_constant_under_frozen_rule": bool(len(unique) < 4 or values.max() - values.min() < .05),
        })

    stats = {
        "coverage_rows": int(len(cov)), "matched_action_logs": len(hash_to_path),
        "unique_coverage_values": int(len(unique_values)), "coverage_min": float(cov_values.min()),
        "coverage_max": float(cov_values.max()), "coverage_range": float(cov_values.max() - cov_values.min()),
        "coverage_sample_sd": float(np.std(cov_values, ddof=1)),
        "near_constant_under_frozen_rule": bool(len(unique_values) < 4 or (cov_values.max() - cov_values.min()) < .05),
        'by_policy': (
            cov.groupby('configuration_id').full_sequence_cache_coverage_fraction.agg(
                ['count', 'mean', 'median', 'min', 'max', 'std'],
            ).reset_index()
            .to_dict(orient='records')
        ),
        "by_policy_sequence_type_core_count": strata,
    }
    return out, timeline, stats


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    frames, hashes = _load_inputs()
    traj, qframes = _build_trajectory_table(frames)
    scene = _scene_table(traj)
    saved = pd.read_csv(PAIRED_DIFFERENCES)
    saved_hi = saved.loc[saved.cohort.eq("12-scene LOSO HIGH")].copy()
    check = traj.merge(
        saved_hi,
        on=["scene_id", "trajectory_id"],
        validate="one_to_one",
        suffixes=("_raw", "_saved"),
    )
    pair_checks = {
        "trajectory_count_raw": int(len(traj)),
        "max_abs_rmse_delta_vs_locked_paired_csv": float(np.max(np.abs(check.delta_rmse_absolute_fp_minus_age - check.delta_rmse_fp_minus_age))),
        "max_abs_hdr_flip_delta_vs_locked_paired_csv": float(
            np.max(np.abs(check.delta_hdr_flip_absolute_fp_minus_age - check.delta_hdr_flip_fp_minus_age)),
        ),
        "max_abs_age_latency_vs_locked_paired_csv": float(np.max(np.abs(check.age_latency_ms_raw - check.age_latency_ms_saved))),
        "max_abs_fp_latency_vs_locked_paired_csv": float(np.max(np.abs(check.fp_latency_ms_raw - check.fp_latency_ms_saved))),
    }

    if max(v for k, v in pair_checks.items() if k.startswith("max_abs_")) > 1e-8:
        raise ValueError(f"Raw reconstruction differs from locked paired summary: {pair_checks}")

    metric_fields = [
        ("Normalized HDR RMSE difference", "delta_rmse_norm_fp_minus_age", "logratio_rmse_norm_fp_over_age"),
        ("Normalized HDR-FLIP difference", "delta_hdr_flip_norm_fp_minus_age", "logratio_hdr_flip_norm_fp_over_age"),
        ("Absolute HDR RMSE difference", "delta_rmse_absolute_fp_minus_age", None),
        ("Absolute HDR-FLIP difference", "delta_hdr_flip_absolute_fp_minus_age", None),
        ("Pipeline latency difference (ms)", "delta_latency_ms_fp_minus_age", "logratio_latency_fp_over_age"),
    ]
    summary_rows = []

    for pop, subset in [("12 scenes", scene), ("11 scenes; Arcade excluded", scene.loc[~scene.scene_id.eq("Arcade")])]:
        tsub = traj.loc[traj.scene_id.isin(subset.scene_id)]

        for label, col, logcol in metric_fields:
            row = _summarize(subset, tsub, col, pop)
            row["endpoint"] = label

            if logcol:
                row["scene_macro_mean_log_ratio"] = float(np.asarray(subset[logcol], dtype=float).mean())
                row["geometric_mean_ratio_fp_over_age"] = float(np.exp(subset[logcol].mean()))
                row["scene_median_log_ratio"] = float(np.median(subset[logcol]))
            else:
                row["scene_macro_mean_log_ratio"] = None
                row["geometric_mean_ratio_fp_over_age"] = None
                row["scene_median_log_ratio"] = None

            row["sign_flip"] = _sign_flip(subset[col].to_numpy(dtype=float)) if label.startswith("Normalized") else None
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary["bootstrap_source"] = "new frozen retrospective sensitivity; seed 20261118"

    # The article's primary 12-scene absolute-effects intervals remain the locked
    # original analysis. Preserve those exact intervals; only the Arcade-excluded
    # absolute sensitivity and normalized sensitivity use this new frozen RNG stream.
    locked_effects = pd.read_csv(PAIRED_EFFECTS)
    locked = locked_effects.loc[locked_effects.cohort.eq("12-scene LOSO HIGH")]
    locked_metric_map = {
        "Absolute HDR RMSE difference": "HDR RMSE",
        "Absolute HDR-FLIP difference": "HDR-FLIP",
        "Pipeline latency difference (ms)": "Pipeline latency (ms)",
    }

    for endpoint, locked_metric in locked_metric_map.items():
        source_row = locked.loc[locked.metric.eq(locked_metric)].iloc[0]
        idx = summary.index[
            summary.population.eq("12 scenes") & summary.endpoint.eq(endpoint)
            ][0]
        summary.loc[idx, "scene_bootstrap_95_low"] = float(source_row.cluster_bootstrap_95_low)
        summary.loc[idx, "scene_bootstrap_95_high"] = float(source_row.cluster_bootstrap_95_high)
        summary.loc[idx, "scene_macro_mean"] = float(source_row.fp_minus_age_mean)
        summary.loc[idx, "paired_cohen_dz_scene_level"] = float(source_row.paired_standardized_dz)
        summary.loc[idx, "bootstrap_source"] = "locked 2026-11-18 primary analysis"

    arcade = _arcade_shares(scene)
    arcade_sensitivity = {}

    for label, col in [
        ("normalized_HDR_RMSE", "delta_rmse_norm_fp_minus_age"),
        ("normalized_HDR_FLIP", "delta_hdr_flip_norm_fp_minus_age"),
        ("absolute_HDR_RMSE", "delta_rmse_absolute_fp_minus_age"),
        ("absolute_HDR_FLIP", "delta_hdr_flip_absolute_fp_minus_age"),
        ("latency_ms", "delta_latency_ms_fp_minus_age"),
    ]:
        full = float(scene[col].mean())
        no_arc = float(scene.loc[~scene.scene_id.eq("Arcade"), col].mean())
        arcade_sensitivity[label] = {
            "12_scene_macro_mean": full, "11_scene_macro_mean_excluding_arcade": no_arc,
            "full_minus_no_arcade": full - no_arc,
            "arcade_scene_value": float(scene.loc[scene.scene_id.eq("Arcade"), col].iloc[0]),
        }

    coverage_rows, coverage_timeline, coverage_stats = _coverage(qframes)
    source_info = {
        "seed": SEED, "bootstrap_replicates": BOOTSTRAPS, "input_sha256": hashes,
        "raw_quality_rows_paired": int(len(qframes)), "scene_count": int(qframes.scene_id.nunique()),
        "trajectory_count": int(qframes.trajectory_id.nunique()), "frames_per_quality_trajectory": 16,
        "timing_process_repetitions_per_trajectory_method": 10, "timing_frames_per_process": 4,
        "raw_vs_locked_pair_checks": pair_checks,
    }
    manifest = {"status": "COMPLETE", "analysis": source_info, "coverage": coverage_stats, "deviations": []}

    (OUT / "robustness_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    traj.to_csv(OUT / "trajectory_normalized_pairs.csv", index=False, float_format="%.12g")

    scene.to_csv(OUT / "scene_normalized_pairs.csv", index=False, float_format="%.12g")
    summary.to_json(OUT / "robustness_summary.json", orient="records", indent=2, force_ascii=False)

    pd.DataFrame(arcade).to_csv(
        OUT / "arcade_contribution_accounting.csv",
        index=False,
        float_format="%.12g",
    )

    coverage_rows.to_csv(OUT / "coverage_by_decision_frame.csv", index=False, float_format="%.12g")

    coverage_timeline.to_csv(
        OUT / "coverage_quality_by_decision_frame.csv",
        index=False,
        float_format="%.12g",
    )
    return {
        "manifest": manifest, "summary": summary, "scene": scene, "trajectory": traj,
        "arcade": arcade, "arcade_sensitivity": arcade_sensitivity, "coverage_rows": coverage_rows,
        "coverage_timeline": coverage_timeline
    }


if __name__ == "__main__":
    result = run()

    print(json.dumps({
        "status": "COMPLETE", "summary_rows": len(result["summary"]),
        "raw_vs_locked_checks": result["manifest"]["analysis"]["raw_vs_locked_pair_checks"],
        "coverage": result["manifest"]["coverage"]
    }, indent=2, ensure_ascii=True))
