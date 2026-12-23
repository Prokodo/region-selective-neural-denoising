import json
from pathlib import Path
from ...core.io import sha256_file, write_json
from .targeted import (
    EXPERIMENT_ID,
    OLD_EXPERIMENT,
    OUT,
    ROOT,
    _load_locked,
)
from .targeted_analysis import (
    _heldout_analysis,
    _original_reference_arrays,
    _verified_stream_sample,
)


def _number(value, digits: int = 6) -> str:
    return "missing" if value is None else f"{float(value):.{digits}g}"


def report() -> dict:
    analysis_path = OUT / "analysis" / "analysis_summary.json"

    if analysis_path.is_file():
        summary = json.loads(analysis_path.read_text(encoding="utf-8"))
        manifest_path = OUT / "metadata" / "analysis_artifact_manifest.json"

        if not manifest_path.is_file():
            raise FileNotFoundError("Analysis artifact manifest is missing")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        failures = []

        for item in manifest.get("files", []):
            path = Path(item["path"])

            if not path.is_file() or sha256_file(path) != item["sha256"]:
                failures.append(str(path))

        if failures:
            raise ValueError(f"Targeted report artifact hash validation failed: {failures}")

        return {
            "status": summary.get("status", "UNKNOWN"),
            "analysis_summary": str(analysis_path.resolve()),
            "manifest": str(manifest_path.resolve()),
            "validated_artifact_count": len(manifest.get("files", [])),
            "heldout_status": summary.get("heldout_status"),
        }

    protocol, lock, _ = _load_locked()
    heldout = _heldout_analysis(protocol)
    return {
        "status": "PARTIALLY_COMPLETE" if heldout.get("status") != "NOT_RUN" else "BLOCKED_NO_ANALYSIS_DATA",
        "heldout_status": heldout.get("status")
    }


def audit_existing_data() -> dict:
    """Hash-audit the prespecified source images and record what could be reused."""
    protocol, lock, _ = _load_locked()
    frame_audits = []

    for unit in protocol["phase2"]["frames"]:
        manifest_path = Path(unit["input_manifest"]).resolve(strict=True)

        if sha256_file(manifest_path) != unit["input_manifest_sha256"]:
            raise ValueError(f"Input manifest hash mismatch: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        frame = manifest["frames"][str(unit["frame"])]
        inputs = {}

        for name in ("color", "albedo", "normal"):
            record = frame["outputs"][name]
            path = Path(record["path"]).resolve(strict=True)

            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"Input {name} hash mismatch: {path}")

            inputs[name] = {"path": str(path), "sha256": record["sha256"]}

        original_refs, original_provenance = _original_reference_arrays(unit)

        old_reference_seeds = unit["old_reference_seeds"]
        if len(old_reference_seeds) != 2 or old_reference_seeds[0] == old_reference_seeds[1]:
            raise ValueError(
                f"Original reference seed IDs are not distinct for {unit['dataset_id']} frame {unit['frame']}",
            )

        methods = {}

        for method in ("FullRUN", "AgeMotion", "FeaturePredictor"):
            methods[method] = _verified_stream_sample(unit["dataset_id"], method, int(unit["frame"]))

        frame_audits.append({
            "dataset_id": unit["dataset_id"],
            "scene_id": unit["scene_id"],
            "sequence_id": unit["sequence_id"],
            "frame": int(unit["frame"]),
            "resolution": unit["resolution"],
            "input_manifest_path": str(manifest_path),
            "input_manifest_sha256": sha256_file(manifest_path),
            "one_spp_inputs": inputs,
            "reference_actual_spp": original_provenance["actual_spp"],
            "reference_batches": original_provenance["original_reference_batches"],
            "original_mean_path": original_provenance["path"]["original_combined_actual_32spp"],
            "original_mean_sha256": original_provenance["sha256"]["original_combined_actual_32spp"],
            "original_mean_max_reconstruction_error": (
                original_provenance["original_combined_mean_max_abs_reconstruction_error"]
            ),
            "denoiser_outputs": methods,
        })

    oracle_dir = OLD_EXPERIMENT / "measurements" / "denoiser_error_decomposition"
    oracle_files: list[Path] = sorted(oracle_dir.glob("**/*frame33_matched_regional48_oracle_k8.npz"))
    oracle_audits = [
        {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in oracle_files
    ]
    input_manifest = {
        "schema": "targeted_validation_existing_data_audit_v1",
        "experiment_id": EXPERIMENT_ID,
        "design_fingerprint": lock["design_fingerprint"],
        "prespecified_frame_count": len(frame_audits),
        "hash_verified_inputs": {
            name: sum(name in row["one_spp_inputs"] for row in frame_audits)
            for name in ("color", "albedo", "normal")
        },
        "hash_verified_denoiser_outputs": {
            name: sum(name in row["denoiser_outputs"] for row in frame_audits)
            for name in ("FullRUN", "AgeMotion", "FeaturePredictor")
        },
        "actual_old_reference_spp_per_batch": 16,
        "actual_old_combined_reference_spp": 32,
        "requested_old_spp_per_batch": 64,
        "old_reference_seed_pairs_distinct": all(
            len(
                {
                    row["reference_batches"][0]["fixed_seed"],
                    row["reference_batches"][1]["fixed_seed"],
                }
            )
            == 2
            for row in frame_audits
        ),
        "oracle_npz_count": len(oracle_audits),
        "oracle_npz_files": oracle_audits,
        'phase2_new_valid_reference_exr_count': (
            sum(1 for path in (OUT / 'datasets' / 'reference_robustness').glob('**/images/*.exr'))
            if (OUT / 'datasets' / 'reference_robustness').exists()
            else 0
        ),
        "phase2_new_denoiser_inference_count": 0,
        'phase3_streaming_worker_count': (
            len(
                json.loads((OUT / 'checkpoints' / 'heldout_streaming_run.json').read_text(encoding='utf-8')).get(
                    'completed_or_reused',
                    [],
                ),
            )
            if (OUT / 'checkpoints' / 'heldout_streaming_run.json').is_file()
            else 0
        ),
        "original_data_modified": False,
        "selected_frames": frame_audits,
    }
    audit_path = OUT / "analysis" / "existing_data_audit.json"
    write_json(audit_path, input_manifest)
    out_exr_count = (
        sum(1 for path in (OUT / "datasets").glob("**/images/*.exr"))
        if (OUT / "datasets").exists()
        else 0
    )
    return {
        "status": "AUDIT_COMPLETE_RENDERER_BLOCKED", "frame_count": len(frame_audits),
        "new_exr_count": out_exr_count, "oracle_npz_count": len(oracle_audits),
        "data_json": str(audit_path.resolve())
    }


def package() -> dict:
    """Write a local, non-public supplement and a hash manifest for the bounded attempt."""
    audit_existing_data()
    supplement = OUT / "supplement" / f"targeted_validation_{EXPERIMENT_ID}"
    supplement.mkdir(parents=True, exist_ok=True)
    included = [
        path
        for path in OUT.rglob("*")
        if path.is_file()
        and not path.name.startswith("SHA256SUMS")
        and path.name != "package_manifest.json"
    ]
    included = sorted({path.resolve() for path in included if path.is_file()}, key=lambda path: str(path).lower())
    manifest_rows = [
        {
            "path": str(path.relative_to(ROOT).as_posix()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in included
    ]
    manifest = {
        "schema": "targeted_validation_package_manifest_v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "PARTIAL_BLOCKED_BY_RENDERER",
        "files": manifest_rows,
        "source_data_manifest": str((OUT / "analysis" / "existing_data_audit.json").relative_to(ROOT).as_posix()),
    }
    manifest_path = OUT / "metadata" / "package_manifest.json"
    write_json(manifest_path, manifest)
    sums_path = OUT / f"SHA256SUMS_targeted_validation_{EXPERIMENT_ID}.txt"
    sums_lines = [f"{row['sha256']}  {row['path']}" for row in manifest_rows]
    sums_lines.append(f"{sha256_file(manifest_path)}  {manifest_path.relative_to(ROOT).as_posix()}")

    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")
    return {
        "status": "PACKAGE_CREATED_PARTIAL",
        "manifest": str(manifest_path.resolve()),
        "sha256sums": str(sums_path.resolve()),
        "file_count": len(manifest_rows)
    }
