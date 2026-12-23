import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


from ...core.io import utc_now

from .runner import (
    _all_manifest_rows,
    _experiment_root,
    _load_documents,
    _unit_paths,
    load_configuration,
)


ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "configs/benchmark/runner.yaml"
CONFIG_IDS = ("FeaturePredictor_K4_H48_HIGH", "FeaturePredictor_K4_H96_HIGH")



def _write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())

    temporary.replace(path)


def run(config_path: Path = CONFIG, python_exe: Path | None = None) -> dict:
    config_path = config_path.resolve(strict=True)
    python_exe = python_exe or Path(sys.executable)

    config, _ = load_configuration(config_path)

    transfer_lock = (
        _experiment_root(config)
        / "runner"
        / "checkpoints"
        / str(config["experiments"]["six_to_six_transfer"])
        / "transfer_evaluation_frozen.json"
    )
    if not transfer_lock.is_file():
        raise RuntimeError("Freeze six-to-six transfer quality before LOSO inference")

    documents = _load_documents(config)
    rows = _all_manifest_rows(documents["combined_trajectory_manifest"])
    scene_ids = (
        set(config["feature_predictor"]["transfer_training_scenes"])
        | set(config["feature_predictor"]["transfer_test_scenes"])
    )
    trajectories = [row for row in rows if row.get("scene_id") in scene_ids]

    if len(trajectories) != 23 or {row["scene_id"] for row in trajectories} != scene_ids:
        raise ValueError("Expected 23 validated primary trajectories spanning exactly twelve scenes")

    experiment_id = str(config["experiments"]["twelve_scene_loso"])
    output_root = _experiment_root(config) / "runner" / "batches" / "quality_loso_12_scenes"
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "batch_status.json"
    batch = {
        "schema": "scene_expansion_12_loso_quality_batch_v1", "started_utc": utc_now(),
        "config_path": str(config_path), "trajectory_count": len(trajectories),
        "configuration_ids": list(CONFIG_IDS), "results": []
    }
    _write_status(status_path, batch)

    for trajectory in sorted(trajectories, key=lambda row: str(row["dataset_id"])):
        trajectory_id, scene_id = str(trajectory["dataset_id"]), str(trajectory["scene_id"])

        for configuration_id in CONFIG_IDS:
            safe = lambda value: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
            unit_key = f"{safe(trajectory_id)}__{safe(configuration_id)}__rep001"
            _, state_path = _unit_paths(config, experiment_id, unit_key)
            record = {
                "trajectory_id": trajectory_id, "scene_id": scene_id,
                "configuration_id": configuration_id, "model_mode": "loso",
                "heldout_scene": scene_id, "unit_key": unit_key, "status": "PENDING"
            }

            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))

                if state.get("status") == "VALIDATED":
                    record.update({"status": "REUSED_VALIDATED", "checkpoint": str(state_path)})
                    batch["results"].append(record)
                    _write_status(status_path, batch)
                    continue

                if state.get("status") in {"FAILED", "RUNNING"}:
                    record.update({
                        "status": f"BLOCKED_BY_PRIOR_{state.get('status')}",
                        "checkpoint": str(state_path),
                    })
                    batch["results"].append(record)
                    batch["finished_utc"] = utc_now()
                    _write_status(status_path, batch)
                    return batch

            for action in ("quality", "validate-unit"):
                if action == "quality":
                    command = [
                        str(python_exe), "research.py", "run",
                        "--config", str(config_path), "--stage", "quality",
                        "--trajectory", trajectory_id, "--configuration", configuration_id,
                        "--model-mode", "loso", "--heldout-scene", scene_id, "--execute-gpu"
                    ]
                else:
                    command = [
                        str(python_exe), "research.py", "validate",
                        "--config", str(config_path), "--scope", "unit",
                        "--unit-key", unit_key, "--experiment-id", experiment_id
                    ]

                suffix = "run" if action == "quality" else "validate"
                log_path = output_root / f"{unit_key}.{suffix}.log"

                print(f"{action.upper()} {unit_key}", flush=True)

                with log_path.open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )

                if completed.returncode != 0:
                    record.update({
                        "status": f"FAILED_{action.upper()}",
                        "returncode": completed.returncode,
                        "log": str(log_path),
                    })
                    batch["results"].append(record)
                    batch["finished_utc"] = utc_now()
                    _write_status(status_path, batch)
                    return batch

                record[f"{suffix}_log"] = str(log_path)

            record.update({"status": "VALIDATED", "checkpoint": str(state_path)})
            batch["results"].append(record)
            _write_status(status_path, batch)

    batch["finished_utc"] = utc_now()
    batch["status"] = "QUALITY_LOSO_COMPLETE"
    batch["validated_unit_count"] = sum(
        row["status"] in {"VALIDATED", "REUSED_VALIDATED"}
        for row in batch["results"]
    )
    _write_status(status_path, batch)
    return batch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--authorize-stage-two", action="store_true")
    args = parser.parse_args(argv)

    if not args.authorize_stage_two:
        raise PermissionError("Explicit stage-two authorization is required for LOSO quality inference")

    result = run(args.config, args.python)

    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "QUALITY_LOSO_COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
