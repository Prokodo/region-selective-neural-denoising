from pathlib import Path

from ..experiments.diagnostics.gpu_cost_reporting import build_gpu_cost_validation_report
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..core.io import atomic_write_json, sha256_file
from .reporting_common import _read_json
from .reporting_error_decomposition import _build_denoiser_error_decomposition_report
from .reporting_narrative import _make_report
from .reporting_quality_limits import _build_quality_limit_validation_report
from .reporting_tables import _build_tables


def generate_reports(
    exp_dir: Path,
    config: dict,
    metadata: dict,
    dataset_validation: dict,
    phase_status: dict,
) -> dict:
    plt.close("all")
    data = _build_tables(exp_dir, config, metadata, dataset_validation, phase_status)
    report = _make_report(exp_dir, config, metadata, dataset_validation, phase_status, data)

    if phase_status.get("quality_limit_validation"):
        quality_report = _build_quality_limit_validation_report(exp_dir, phase_status)
        report["quality_limit_validation"] = quality_report
        reports_dir = exp_dir / "reports"
        summary_path = reports_dir / "results_summary.json"
        summary = _read_json(summary_path) if summary_path.is_file() else {}
        summary["quality_limit_validation"] = {
            key: quality_report.get(key) for key in
            ("status", "valid_trajectory_count", "scenes", "history_comparison")}

        atomic_write_json(summary_path, summary)
        manifest_path = reports_dir / "experiment_manifest.json"

        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            outputs = manifest.setdefault("output_sha256", {})

            for path in quality_report["outputs"]:
                file_path = Path(path)
                outputs[str(file_path.relative_to(exp_dir))] = sha256_file(file_path)

            for path in (summary_path, reports_dir / "quality_limit_validation_summary.json"):
                if path.is_file():
                    outputs[str(path.relative_to(exp_dir))] = sha256_file(path)

            atomic_write_json(manifest_path, manifest)

    if phase_status.get("denoiser_error_decomposition"):
        decomposition_report = _build_denoiser_error_decomposition_report(exp_dir, phase_status)
        report["denoiser_error_decomposition"] = decomposition_report
        reports_dir = exp_dir / "reports"
        summary_path = reports_dir / "results_summary.json"
        summary = _read_json(summary_path) if summary_path.is_file() else {}
        summary["denoiser_error_decomposition"] = {
            key: decomposition_report.get(key) for key in ("status", "valid_trajectory_count")}

        atomic_write_json(summary_path, summary)
        manifest_path = reports_dir / "experiment_manifest.json"

        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            outputs = manifest.setdefault("output_sha256", {})

            for path in decomposition_report["outputs"]:
                file_path = Path(path)
                outputs[str(file_path.relative_to(exp_dir))] = sha256_file(file_path)

            for path in (summary_path, reports_dir / "denoiser_error_decomposition_summary.json"):
                if path.is_file():
                    outputs[str(path.relative_to(exp_dir))] = sha256_file(path)

            atomic_write_json(manifest_path, manifest)

    if phase_status.get("gpu_cost_validation"):
        gpu_report = build_gpu_cost_validation_report(exp_dir, phase_status)
        report["gpu_cost_validation"] = gpu_report
        reports_dir = exp_dir / "reports"
        summary_path = reports_dir / "results_summary.json"
        summary = _read_json(summary_path) if summary_path.is_file() else {}
        summary["gpu_cost_validation"] = {
            key: gpu_report.get(key) for key in
            ("status", "valid_process_units", "planned_process_units")}

        atomic_write_json(summary_path, summary)
        manifest_path = reports_dir / "experiment_manifest.json"

        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            outputs = manifest.setdefault("output_sha256", {})

            for path in gpu_report.get("outputs", []):
                file_path = Path(path)

                if file_path.is_file():
                    outputs[str(file_path.relative_to(exp_dir))] = sha256_file(file_path)

            for path in (summary_path, reports_dir / "gpu_cost_validation_summary.json"):
                if path.is_file():
                    outputs[str(path.relative_to(exp_dir))] = sha256_file(path)

            atomic_write_json(manifest_path, manifest)

    return report
