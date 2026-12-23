import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from ...core.io import utc_now


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "configs/benchmark/runner.yaml"
NEW_TRAJECTORIES = (
    "irregular_atrium_cut", "irregular_atrium_pan",
    "reflective_transit_cut", "reflective_transit_pan",
    "filigree_workshop_cut", "filigree_workshop_pan",
    "layered_mesa_cut", "layered_mesa_pan",
    "chiaroscuro_studio_cut", "chiaroscuro_studio_pan",
    "moving_gallery_cut", "moving_gallery_pan",
)



def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")

    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def run(config_path: Path, python_exe: Path | None = None) -> dict:
    config_path = config_path.resolve(strict=True)
    python_exe = python_exe or Path(sys.executable)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = (ROOT / config["output_root"]).resolve()
    experiment_ids = config["experiments"]
    quality_experiment = str(experiment_ids["quality"])
    transfer_experiment = str(experiment_ids["six_to_six_transfer"])
    checkpoint_root = output_root / "runner/checkpoints"
    batch_root = output_root / "runner/batches/quality_primary_12_new_trajectories"
    batch_root.mkdir(parents=True, exist_ok=True)
    status_path = batch_root / "batch_status.json"
    batch: dict[str, Any] = {
        "schema": "scene_expansion_12_quality_batch_v1",
        "started_utc": utc_now(), "config_path": str(config_path),
        "trajectories": list(NEW_TRAJECTORIES), "results": []
    }
    _atomic_json(status_path, batch)

    for trajectory_id in NEW_TRAJECTORIES:
        for setting in config["primary_oidn_high"]:
            configuration_id = str(setting["id"])
            is_predictor = setting["method"] == "FeaturePredictor"
            model_mode = "transfer" if is_predictor else None
            experiment_id = transfer_experiment if is_predictor else quality_experiment
            safe = lambda value: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
            unit_key = f"{safe(trajectory_id)}__{safe(configuration_id)}__rep001"
            state_path = checkpoint_root / experiment_id / "units" / unit_key / "unit_state.json"
            row: dict[str, Any] = {
                "trajectory_id": trajectory_id, "configuration_id": configuration_id,
                "model_mode": model_mode, "unit_key": unit_key, "status": "PENDING"
            }

            if state_path.is_file():
                prior = json.loads(state_path.read_text(encoding="utf-8"))

                if prior.get("status") == "VALIDATED":
                    row.update({"status": "REUSED_VALIDATED", "checkpoint": str(state_path)})
                    batch["results"].append(row)
                    _atomic_json(status_path, batch)

                    print(f"REUSE {unit_key}", flush=True)
                    continue

                if prior.get("status") == "COMPLETED":
                    validate_cmd = [
                        str(python_exe), "research.py", "validate",
                        "--config", str(config_path), "--scope", "unit", "--unit-key", unit_key,
                        "--experiment-id", experiment_id
                    ]
                    validate_log = batch_root / f"{unit_key}.validate.log"

                    with validate_log.open("w", encoding="utf-8") as out:
                        validated = subprocess.run(
                            validate_cmd,
                            cwd=ROOT,
                            stdout=out,
                            stderr=subprocess.STDOUT,
                            check=False,
                        )

                    if validated.returncode != 0:
                        row.update(
                            {
                                "status": "FAILED_VALIDATION",
                                "returncode": validated.returncode,
                                "log": str(validate_log),
                            },
                        )
                        batch["results"].append(row)
                        batch["finished_utc"] = utc_now()
                        _atomic_json(status_path, batch)
                        return batch

                    row.update({"status": "VALIDATED_EXISTING_COMPLETED", "checkpoint": str(state_path)})
                    batch["results"].append(row)
                    _atomic_json(status_path, batch)
                    continue

                if prior.get("status") in {"FAILED", "RUNNING"}:
                    row.update({"status": f"BLOCKED_BY_PRIOR_{prior.get('status')}", "checkpoint": str(state_path)})
                    batch["results"].append(row)
                    batch["finished_utc"] = utc_now()
                    _atomic_json(status_path, batch)
                    return batch

            command = [
                str(python_exe), "research.py", "run", "--config", str(config_path),
                "--stage", "quality", "--trajectory", trajectory_id,
                "--configuration", configuration_id, "--execute-gpu"
            ]

            if model_mode:
                command += ["--model-mode", model_mode]

            run_log = batch_root / f"{unit_key}.run.log"

            print(f"RUN {unit_key}", flush=True)

            with run_log.open("w", encoding="utf-8") as out:
                completed = subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=False)

            if completed.returncode != 0:
                row.update({"status": "FAILED_EXECUTION", "returncode": completed.returncode, "log": str(run_log)})
                batch["results"].append(row)
                batch["finished_utc"] = utc_now()
                _atomic_json(status_path, batch)
                return batch

            validate_cmd = [
                str(python_exe), "research.py", "validate",
                "--config", str(config_path), "--scope", "unit", "--unit-key", unit_key,
                "--experiment-id", experiment_id
            ]
            validate_log = batch_root / f"{unit_key}.validate.log"

            with validate_log.open("w", encoding="utf-8") as out:
                validated = subprocess.run(validate_cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, check=False)

            if validated.returncode != 0:
                row.update({
                    "status": "FAILED_VALIDATION",
                    "returncode": validated.returncode,
                    "run_log": str(run_log),
                    "validate_log": str(validate_log),
                })
                batch["results"].append(row)
                batch["finished_utc"] = utc_now()
                _atomic_json(status_path, batch)
                return batch

            row.update({
                "status": "VALIDATED",
                "run_log": str(run_log),
                "validate_log": str(validate_log),
                "checkpoint": str(state_path),
            })
            batch["results"].append(row)
            _atomic_json(status_path, batch)

    batch["finished_utc"] = utc_now()
    batch["status"] = "QUALITY_MATRIX_COMPLETE"
    validated_statuses = {
        "VALIDATED",
        "REUSED_VALIDATED",
        "VALIDATED_EXISTING_COMPLETED",
    }
    batch["validated_unit_count"] = sum(
        item["status"] in validated_statuses for item in batch["results"]
    )
    _atomic_json(status_path, batch)
    return batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--authorize-stage-two", action="store_true")
    args = parser.parse_args(argv)

    if not args.authorize_stage_two:
        raise PermissionError("Explicit stage-two authorization is required for quality inference")

    result = run(args.config, args.python)

    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "QUALITY_MATRIX_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
