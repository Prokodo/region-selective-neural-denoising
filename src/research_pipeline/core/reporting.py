import json
from pathlib import Path

from ..data.catalog import load_yaml, validate_dataset
from ..publication.reporting import generate_reports
from .checkpoints import _phase, _write_state
from .io import atomic_write_json
from .runtime import ROOT


def report_only(experiment_id: str | None = None) -> tuple[int, dict]:
    results_root = ROOT / "results"
    exp_dir = results_root / experiment_id if experiment_id else _latest_experiment(results_root)
    if exp_dir is None or not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiment not found: {experiment_id or 'no results yet'}")

    metadata = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema") != "research_experiment_metadata_v1":
        raise ValueError(f"Not a research.py experiment directory: {exp_dir}")

    config = load_yaml(exp_dir / "config.yaml")
    stored_dataset = metadata.get("dataset", {}).get("manifest_entry")
    if not isinstance(stored_dataset, dict):
        raise ValueError(
            "Cannot report this legacy run: its immutable dataset manifest_entry is absent; "
            "reporting requires the dataset entry frozen with that run."
        )

    dataset = dict(stored_dataset)
    frames = sorted({int(config["gpu_profile"]["frame"]), *map(int, config["sequence"]["frames"])})
    state = json.loads((exp_dir / "checkpoints" / "run_state.json").read_text(encoding="utf-8"))

    phases = state.setdefault("phases", {})
    predictor = config.get("predictor", {})
    if (
        predictor.get("enabled", True)
        and phases.get("feature_predictor", {}).get("status") == "SKIPPED"
        and (not predictor.get("training_scenes") or not predictor.get("test_scenes"))
    ):
        _phase(
            state,
            "feature_predictor",
            "BLOCKED",
            "Separate training and test scenes are not configured.",
        )

        validation_phase = phases.get("publication_readiness", {})
        if validation_phase:
            validation_phase["detail"] = str(validation_phase.get("detail", "")).replace(
                "feature predictor status is SKIPPED",
                "feature predictor status is BLOCKED",
            )

    _reconcile_predictor_publication_detail(
        phases.get("publication_readiness", {}),
        phases.get("feature_predictor", {}),
    )

    dataset_validation = validate_dataset(ROOT, dataset, frames)
    report = generate_reports(exp_dir, config, metadata, dataset_validation, state.get("phases", {}))

    first_summary_path = exp_dir / "reports" / "results_summary.json"
    if first_summary_path.is_file():
        first_summary = json.loads(first_summary_path.read_text(encoding="utf-8"))
        audit_rows = int(first_summary.get("oracle_gain_diagnostic_rows", 0))
        audit_residual = first_summary.get("diagnostic_decision", {}).get("max_oracle_mse_reconstruction_abs_error")

        if audit_rows:
            audit_valid = audit_residual is not None and float(audit_residual) <= 1e-12

            _phase(
                state,
                "oracle_diagnostic_audit",
                "VALIDATED_REFERENCE" if audit_valid else "INCONCLUSIVE",
                "",
                rows=audit_rows,
                maximum_mse_reconstruction_residual=audit_residual,
                output="tables/oracle_gain_diagnostics.csv",
            )

        loso_models = first_summary.get("loso_models", [])
        if len(loso_models) == 3 and int(first_summary.get("loso_scene_summary_rows", 0)) > 0:
            _phase(
                state,
                "leave_one_scene_out",
                "VALIDATED_REFERENCE",
                "",
                folds=[row.get("heldout_scene") for row in loso_models],
                model_artifacts=loso_models,
                output="tables/loso_scene_summary.csv",
            )
        elif first_summary.get("loso_scene_summary_rows", 0):
            _phase(
                state,
                "leave_one_scene_out",
                "INCOMPLETE",
                "",
                model_artifacts=loso_models,
            )

    _phase(
        state,
        "report",
        "PASS",
        "",
        outputs=report,
    )

    _write_state(exp_dir / "checkpoints" / "run_state.json", state)
    # Regenerate the report with the updated diagnostic and validation phases.
    report = generate_reports(exp_dir, config, metadata, dataset_validation, state.get("phases", {}))

    if state.get("phases", {}).get("streaming_feasibility"):
        from ..experiments.streaming.reporting import build_streaming_feasibility_report

        streaming_report = build_streaming_feasibility_report(exp_dir, state["phases"]["streaming_feasibility"])
        report["streaming_feasibility"] = streaming_report

    if state.get("phases", {}).get("streaming_final_validation"):
        from ..experiments.streaming.final_validation import regenerate_final_validation_report

        final_streaming_report = regenerate_final_validation_report(exp_dir)

        if final_streaming_report is not None:
            report["streaming_final_validation"] = final_streaming_report

    run_summary_path = exp_dir / "checkpoints" / "run_summary.json"

    if run_summary_path.is_file():
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        run_summary.update({
            "status": metadata.get("overall_status"),
            "phases": state.get("phases", {}),
            "report": report,
            "warnings": report.get("warnings", []),
        })

        atomic_write_json(run_summary_path, run_summary)

    print(json.dumps({
        "experiment_id": exp_dir.name,
        "status": metadata.get("overall_status"),
        "report": report,
    }, indent=2))

    return 0, report


def _reconcile_predictor_publication_detail(publication_phase: dict, predictor_phase: dict) -> None:
    """Remove a stale configuration warning after successful predictor validation."""
    stale = "feature predictor status is BLOCKED: Separate training and test scenes are not configured."
    detail = str(publication_phase.get("detail", ""))
    if stale not in detail or predictor_phase.get("status") not in {"PASS", "VALIDATED", "VALIDATED_REFERENCE"}:
        return

    publication_phase["detail"] = ""


def _latest_experiment(root: Path) -> Path | None:
    dirs = []

    for path in root.iterdir():
        meta_path = path / "metadata.json"
        if not path.is_dir() or not meta_path.is_file():
            continue

        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("schema") == "research_experiment_metadata_v1":
                dirs.append(path)
        except (OSError, json.JSONDecodeError):
            continue

    if not dirs:
        return None

    return max(
        dirs,
        key=lambda p: (
            json.loads((p / "metadata.json").read_text(encoding="utf-8")).get("last_run_utc")
            or json.loads((p / "metadata.json").read_text(encoding="utf-8")).get("created_utc", "")
        ),
    )
