import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ..core.io import read_csv_dicts as _shared_read_csv, sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/reference_512spp/dependent_revalidation_512spp"
STATE = OUT / "checkpoints/dependent_revalidation_state.json"
LOCK = OUT / "dependent_revalidation_lock.json"
TABLES = OUT / "tables"


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    return _shared_read_csv(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in rows for k in row))

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    lock = read_json(LOCK)
    state = read_json(STATE)
    stage = state.get("stages", {}).get("quality_replays", {})

    if stage.get("status") != "COMPLETE" or stage.get("completed_quality_units") != 120:
        raise SystemExit("Refusing aggregation: all 120 quality-only replay units must be complete")

    fp = lock["design_fingerprint"]
    frame_rows: list[dict] = []
    action_rows: list[dict] = []
    source_rows: list[dict] = []

    for unit_id, unit in sorted(state["units"].items()):
        if not unit_id.startswith("stream:"):
            continue

        if unit.get("status") != "COMPLETE" or unit.get("result", {}).get("status") != "COMPLETE":
            raise SystemExit(f"Incomplete unit: {unit_id}")

        result = unit["result"]
        qpath, apath = Path(result["quality_log"]), Path(result["action_log"])

        for path, label, target in ((qpath, "quality", frame_rows), (apath, "actions", action_rows)):
            if not path.is_file():
                raise FileNotFoundError(path)

            source_rows.append({"unit_id": unit_id, "kind": label, "sha256": sha(path)})

            for row in read_csv(path):
                row.update({
                    "dataset_id": unit["dataset_id"],
                    "quality_mode": unit["quality_mode"],
                    "reference_design_fingerprint": fp,
                    "reference_spp": 512,
                    "quality_replay_only": "true" if label == "quality" else "",
                    "timing_validity": "EXCLUDED_FROM_TIMING" if label == "quality" else "",
                    "source_unit_id": unit_id,
                })

                if label == "quality" and row.get("halo_each_side_pixels") == "all":
                    row["halo_each_side_pixels"] = "all"

                target.append(row)

    groups: dict[tuple, list[dict]] = defaultdict(list)

    for row in frame_rows:
        key = tuple(row.get(k, "") for k in ("dataset_id", "scene_id", "sequence_id", "quality_mode", "policy", "budget_regions", "halo_each_side_pixels"))
        groups[key].append(row)

    trajectory_rows = []

    for key, rows in sorted(groups.items()):
        rmse = [float(r["rmse"]) for r in rows if r.get("rmse") not in (None, "")]
        flip = [float(r["hdr_flip_mean"]) for r in rows if r.get("hdr_flip_mean") not in (None, "")]
        trajectory_rows.append({
            "dataset_id": key[0], "scene_id": key[1], "sequence_id": key[2],
            "quality_mode": key[3], "policy": key[4], "budget_regions": key[5],
            "halo_each_side_pixels": key[6], "frame_count": len(rows),
            "mean_frame_rmse": float(np.mean(rmse)) if rmse else "",
            "mean_frame_hdr_flip": float(np.mean(flip)) if flip else "",
            "reference_spp": 512, "reference_design_fingerprint": fp,
        })

    paths = {
        "quality_frames_512spp.csv": frame_rows,
        "actions_512spp.csv": action_rows,
        "quality_trajectory_summary_512spp.csv": trajectory_rows,
        "aggregation_sources_512spp.csv": source_rows,
    }
    output_meta = {}

    for name, rows in paths.items():
        path = TABLES / name

        write_csv(path, rows)
        output_meta[name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "rows": len(rows),
            "sha256": sha(path),
        }

    result = {
        "status": "COMPLETE", "method": "saved quality/action logs only; no timing accepted",
        "reference_design_fingerprint": fp, "completed_quality_units": 120,
        "quality_frame_rows": len(frame_rows), "action_rows": len(action_rows),
        "trajectory_config_rows": len(trajectory_rows), "outputs": output_meta,
    }

    (OUT / "aggregation_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
