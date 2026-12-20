import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ...core.io import sha256_file as _shared_sha
from .runner import load_configuration, validate_unit


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def validate_batch(config_path: Path, experiment_id: str, expected_units: int) -> dict:
    config, _ = load_configuration(config_path)

    if experiment_id not in set(map(str, config["experiments"].values())):
        raise ValueError(f"Experiment ID is not declared in the isolated runner config: {experiment_id}")

    root = Path(config["output_root"])

    if not root.is_absolute():
        root = Path(__file__).resolve().parents[4] / root

    state_root = root / "runner" / "checkpoints" / experiment_id / "units"

    if not state_root.is_dir():
        raise FileNotFoundError(f"No checkpointed units under {state_root}")

    states = []

    for path in sorted(state_root.glob("*/unit_state.json")):
        state = json.loads(path.read_text(encoding="utf-8"))

        if state.get("experiment_id") == experiment_id and state.get("experiment_kind") == "timing":
            states.append((path, state))

    if len(states) != expected_units:
        raise ValueError(f"Expected {expected_units} timing units, found {len(states)}")

    running = [state["unit_key"] for _, state in states if state.get("status") == "RUNNING"]
    failed = [state["unit_key"] for _, state in states if state.get("status") == "FAILED"]
    invalid = [state.get("unit_key", str(path)) for path, state in states
               if state.get("status") not in {"COMPLETED", "VALIDATED"}]

    if running or failed or invalid:
        raise RuntimeError(
            f"Cannot validate incomplete batch: running={running}, failed={failed}, invalid={invalid}",
        )

    newly_validated = []
    already_validated = []

    for _, state in states:
        if state["status"] == "VALIDATED":
            already_validated.append(state["unit_key"])
            continue

        result = validate_unit(config_path, state["unit_key"], experiment_id)

        if result.get("status") != "VALIDATED":
            raise RuntimeError(f"Worker validation failed for {state['unit_key']}: {result}")

        newly_validated.append(state["unit_key"])

    final_states = []

    for path, _ in states:
        state = json.loads(path.read_text(encoding="utf-8"))
        final_states.append({
            "unit_key": state["unit_key"], "status": state["status"],
            "summary_sha256": state.get("summary_sha256"),
            "unit_fingerprint": state.get("unit_fingerprint")
        })

    manifest = {
        "schema": "scene_expansion_12_batch_validation_v1",
        "status": "VALIDATED" if all(item["status"] == "VALIDATED" for item in final_states) else "PARTIAL",
        "experiment_id": experiment_id,
        "experiment_kind": "timing",
        "expected_unit_count": expected_units,
        "validated_unit_count": sum(item["status"] == "VALIDATED" for item in final_states),
        "newly_validated_unit_count": len(newly_validated),
        "previously_validated_unit_count": len(already_validated),
        "validated_utc": datetime.now(timezone.utc).isoformat(),
        "units": final_states,
    }
    validation_dir = root / "runner" / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    output = validation_dir / f"{experiment_id}_timing_validation.json"

    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))

        if existing.get("status") == "VALIDATED" and existing.get("units") == final_states:
            return {
                "status": "VALIDATED", "manifest": str(output.resolve()),
                "manifest_sha256": _sha(output), "reused_manifest": True,
                "validated_unit_count": len(final_states)
            }

    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "status": manifest["status"], "manifest": str(output.resolve()),
        "manifest_sha256": _sha(output), "reused_manifest": False,
        "validated_unit_count": manifest["validated_unit_count"],
        "newly_validated_unit_count": len(newly_validated)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--expected-units", type=int, required=True)
    args = parser.parse_args()
    result = validate_batch(args.config.resolve(), args.experiment_id, args.expected_units)

    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "VALIDATED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
