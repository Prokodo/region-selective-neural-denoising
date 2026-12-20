import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from ...core.io import sha256_file as _hash_file

try:
    # noinspection PyPackageRequirements
    import pymupdf
except ImportError as exc:
    pymupdf = None
    _PYMUPDF_IMPORT_ERROR = exc
else:
    _PYMUPDF_IMPORT_ERROR = None


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    )
).resolve()
MANIFEST = OUT / "manifests/experiment_manifest.json"
QUALITY_STATE = OUT / "manifests/quality_run_state.json"
LATENCY_MANIFEST = OUT / "manifests/latency_job_manifest.json"


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    if pymupdf is None:
        raise RuntimeError(
            "Round-Robin PDF report export requires optional PyMuPDF; numeric analysis does not."
        ) from _PYMUPDF_IMPORT_ERROR

    manifest = load_json(MANIFEST)
    run_state = load_json(QUALITY_STATE)

    if (
        run_state.get("status") != "COMPLETE"
        or run_state.get("jobs_validated") != 24
        or run_state.get("jobs_failed") != 0
    ):
        raise ValueError("Quality checkpoint state is not 24/24 complete")

    if len(manifest.get("jobs", [])) != 24:
        raise ValueError("Campaign manifest does not have 24 trajectories")

    # Verify every frozen source and every current output by digest.
    for rec in manifest["jobs"]:
        for method, source in rec["source_jobs"].items():
            for key in ("job_path", "quality_path", "summary_path"):
                p = Path(source[key])

                if not p.is_file() or sha(p) != source[f"{key.split('_')[0]}_sha256"]:
                    # job_path -> job_sha256; quality_path -> quality_sha256; summary_path -> summary_sha256
                    raise ValueError(f"Frozen {method} source integrity failed: {p}")

        rr = next(
            x for x in run_state["jobs"] if x["trajectory_id"] == rec["trajectory_id"]
        )

        if rr.get("status") != "VALIDATED":
            raise ValueError(f"Round-Robin worker is not validated: {rec['trajectory_id']}")

    latency = load_json(LATENCY_MANIFEST)

    if (
        latency.get("status") != "PREPARED_NOT_EXECUTED"
        or latency.get("job_count") != 240
    ):
        raise ValueError("Latency plan must contain 240 prepared jobs and remain unexecuted")

    timing_outputs = [
        Path(row["planned_output_dir"])
        for row in latency["jobs"]
        if Path(row["planned_output_dir"]).exists()
    ]

    if timing_outputs:
        raise ValueError(
            f"Timing output directories exist; expected zero executed timing jobs: {timing_outputs[:3]}"
        )

    for row in latency["jobs"]:
        job_path = Path(row["job_path"])

        if not job_path.is_file() or sha(job_path) != row["job_sha256"]:
            raise ValueError(f"Prepared timing job changed or missing: {job_path}")

        job = load_json(job_path)

        if job.get("policy") != "RoundRobinK4" or job.get("budget_regions") != 4:
            raise ValueError(f"Timing job policy mismatch: {job_path}")

        if (
            job.get("report_frames") != [33, 34, 37, 39]
            or job.get("compute_quality_metrics") is not False
        ):
            raise ValueError(f"Timing job protocol mismatch: {job_path}")

    figure = OUT / "round_robin_figures.pdf"
    pdf = cast(Any, pymupdf).open(figure)
    figure_pages = len(pdf)
    pdf.close()

    if figure_pages != 3:
        raise ValueError(f"Expected 3-page figure PDF, got {figure_pages}")

    render_files = sorted((OUT / "validation").glob("round_robin_figures_page_*.png"))

    if len(render_files) != figure_pages:
        raise ValueError("Every figure page must have a rendered visual-review image")

    # Record tool/runtime and derived artifact hashes after creating all results.
    runtime_sources = {}

    for rel in (
        "src/research_pipeline/workers/streaming.py",
        "src/research_pipeline/scheduling/region_selection.py",
        "src/research_pipeline/data/geometry.py",
        "src/research_pipeline/denoising/cache.py",
        "src/research_pipeline/workers/gpu_cost.py",
        "src/research_pipeline/denoising/hdr_flip.py",
        "src/research_pipeline/analysis/metrics.py",
        "src/research_pipeline/denoising/native_runtime.py",
    ):
        runtime_sources[rel] = sha(ROOT / rel)

    outputs = [
        OUT / "round_robin_figures.pdf",
        OUT / "quality/round_robin_per_frame.csv",
        OUT / "quality/round_robin_quality_results.csv",
        OUT / "quality/round_robin_scene_comparison.csv",
        OUT / "quality/round_robin_paired_comparisons.csv",
        OUT / "quality/round_robin_coverage.csv",
        OUT / "quality/round_robin_coverage_summary.csv",
        OUT / "quality/round_robin_recovery.csv",
        OUT / "quality/round_robin_recovery_summary.csv",
    ]
    output_hashes = {str(p.resolve()): sha(p) for p in outputs}
    manifest["final_validation"] = {
        "status": "PASS",
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "public_artifacts_only": True,
        "quality_units_validated": 24,
        "timing_units_prepared_not_executed": 240,
        "analysis_bootstrap_replicates": 20_000,
        "analysis_bootstrap_seed": 20261118,
        "runtime_source_hashes": runtime_sources,
        "derived_output_hashes": output_hashes,
    }
    manifest["status"] = "QUALITY_COMPLETE_LATENCY_NOT_RUN"
    manifest["latency_plan_manifest_sha256"] = sha(LATENCY_MANIFEST)

    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "FINAL_REPORTS_COMPLETE",
                "public_artifacts_only": True,
                "quality_units": 24,
                "latency_jobs_prepared": 240,
                "figure_pages": figure_pages,
                "experiment_manifest_sha256": sha(MANIFEST),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
