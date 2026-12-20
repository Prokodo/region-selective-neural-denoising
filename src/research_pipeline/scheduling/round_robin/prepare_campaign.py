import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from ...core.io import sha256_file as _hash_file


ROOT = Path(__file__).resolve().parents[4]
OUT = Path(
    os.environ.get(
        "RESEARCH_ROUND_ROBIN_OUTPUT_ROOT",
        str(ROOT / "runs/benchmark/round_robin_k4_independent"),
    ),
).resolve()
UNITS = Path(
    os.environ.get(
        "RESEARCH_SCENE_EXPANSION_CHECKPOINT_ROOT",
        str(ROOT / "runs/benchmark/runner/checkpoints"),
    ),
).resolve()
EXPERIMENT = "loso_twelve_scenes_geometry_v2"
QUALITY = "quality_geometry_v2"
CONFIGS = {"FeaturePredictor": "FeaturePredictor_K4_H48_HIGH", "AgeMotion": "AgeMotion_K4_H48_HIGH", "FullRUN": "FullRUN_HIGH"}
FRAMES = list(range(24, 40))


def sha(path: Path) -> str:
    return _hash_file(Path(path))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def state_records(root: Path) -> list[tuple[Path, dict]]:
    result = []

    for state_path in root.glob("*/unit_state.json"):
        if state_path.parent.name.endswith("__timing"):
            continue

        state = read_json(state_path)
        result.append((state_path.parent, state))

    return result


def find_unit(index: list[tuple[Path, dict]], trajectory: str, config: str) -> tuple[Path, dict]:
    hits = [(p, s) for p, s in index if s.get("trajectory_id") == trajectory
            and s.get("configuration_id") == config and int(s.get("repetition", -1)) == 1]

    if len(hits) != 1:
        raise ValueError(f"Expected exactly one validated unit for {trajectory}/{config}, got {len(hits)}")

    path, state = hits[0]

    if state.get("status") != "VALIDATED":
        raise ValueError(f"Source unit is not validated: {path} status={state.get('status')}")

    attempts = state.get("attempts", [])

    if not attempts:
        raise ValueError(f"Source unit has no worker attempt: {path}")

    attempt = Path(attempts[-1]["directory"])
    job_path = attempt / "worker_job.json"
    summary = attempt / "summary.json"
    quality_csv = attempt / "streaming_quality.csv"

    if not all(p.is_file() for p in (job_path, summary, quality_csv)):
        raise FileNotFoundError(f"Incomplete validated source attempt: {attempt}")

    if state.get("summary_sha256") and sha(summary) != state["summary_sha256"]:
        raise ValueError(f"Source summary hash differs from validated checkpoint: {summary}")

    return path, {
        "state": state, "attempt": attempt, "job_path": job_path,
        "job": read_json(job_path), "summary": read_json(summary), "quality_csv": quality_csv,
    }


def check_quality_csv(path: Path, expected_frames: set[int]) -> None:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    frames = {int(row["frame"]) for row in rows if row.get("frame") not in (None, "")}

    if frames != expected_frames or len(rows) != len(expected_frames):
        raise ValueError(f"Source quality rows do not cover exactly frames 24-39: {path}, {sorted(frames)}")

    if any(not row.get("rmse") or not row.get("hdr_flip_mean") for row in rows):
        raise ValueError(f"Source quality CSV lacks RMSE/HDR-FLIP values: {path}")


def verify_source_configs(source_jobs: dict[str, dict]) -> None:
    jobs = {name: item["job"] for name, item in source_jobs.items()}
    am = jobs["AgeMotion"]
    required = {
        "quality_name": "HIGH", "quality": 6, "budget_regions": 4,
        "active_halos": [48], "lifecycle": "persistent_slots",
        "implementation_variant": "persistent_shape_slot_reuse_v1", "frames": FRAMES,
        "resolution": am["resolution"], "input_dir": am["input_dir"],
        "input_patterns": am["input_patterns"],
        "reference_pattern": am["reference_pattern"],
    }

    if am.get("policy") != "AgeMotion" or am.get("analysis_only_quality") is not True:
        raise ValueError("AgeMotion source template is not the expected quality worker")

    for key, expected in required.items():
        if am.get(key) != expected:
            raise ValueError(f"Unexpected source job field {key}: {am.get(key)!r} != {expected!r}")

    for name, job in jobs.items():
        if list(map(int, job.get("frames", []))) != FRAMES:
            raise ValueError(f"Frame mismatch in {name} job")

        for key in (
            "scene_id", "sequence_id", "sequence_type", "resolution", "input_dir",
            "input_patterns", "reference_pattern", "input_source_manifest_sha256",
            "reference_source_manifest_sha256", "motion_vector_pattern", "motion_vector_channels",
            "regions_by_halo", "binary_dir", "oidn_implementation", "cudart_path",
            "quality", "quality_name", "lifecycle", "implementation_variant",
        ):
            if job.get(key) != am.get(key):
                raise ValueError(f"Matched source jobs disagree for {key}: AgeMotion vs {name}")

        if job.get("active_halos") != [48]:
            raise ValueError(f"{name} source does not use only OIDN H48")

    if jobs["FullRUN"].get("policy") != "FullRUN":
        raise ValueError("FullRUN source job has incorrect policy")

    if jobs["FeaturePredictor"].get("policy") != "FeaturePredictor":
        raise ValueError("FeaturePredictor source job has incorrect policy")


def check_inputs(job: dict) -> list[dict]:
    root = Path(job["input_dir"])
    motion_pattern = job["motion_vector_pattern"]
    files = []

    for frame in FRAMES:
        for kind in ("color", "albedo", "normal"):
            path = root / job["input_patterns"][kind].format(frame=frame)

            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing input {kind} frame {frame}: {path}")

            files.append({
                "path": str(path.resolve()), "kind": kind,
                "frame": frame, "bytes": path.stat().st_size,
            })

        ref = root / job["reference_pattern"].format(frame=frame)

        if not ref.is_file() or ref.stat().st_size == 0:
            raise FileNotFoundError(f"Missing reference frame {frame}: {ref}")

        files.append({
            "path": str(ref.resolve()), "kind": "reference",
            "frame": frame, "bytes": ref.stat().st_size,
        })
        motion = Path(motion_pattern.format(frame=frame))

        if not motion.is_file() or motion.stat().st_size == 0:
            raise FileNotFoundError(f"Missing motion AOV frame {frame}: {motion}")

        files.append({
            "path": str(motion.resolve()), "kind": "motion",
            "frame": frame, "bytes": motion.stat().st_size,
        })

    return files


def clipped_area(job: dict) -> tuple[int, int]:
    w, h = map(int, job["resolution"])
    regions = job["regions_by_halo"]["48"]
    n = len(regions)

    if n != (60 if job["scene_id"] == "Arcade" else 24):
        raise ValueError(f"Unexpected core count {n} for {job['scene_id']}")

    ids = [int(r["region_id"]) for r in regions]

    if ids != list(range(n)):
        raise ValueError(f"Core IDs are not complete and ascending for {job['scene_id']}")

    area = 0
    rows: dict[int, list[tuple[int, int]]] = {row: [] for row in range(h)}

    for r in regions:
        x, y, rw, rh = map(int, r["core_rect"])

        if x < 0 or y < 0 or x + rw > w or y + rh > h or rw <= 0 or rh <= 0:
            raise ValueError(f"Invalid clipped core rect: {r}")

        for yy in range(y, y + rh):
            rows[yy].append((x, x + rw))

        area += rw * rh

    if area != w * h:
        raise ValueError(f"Core grid area {area} does not tile image area {w * h}")

    for yy, intervals in rows.items():
        intervals.sort()
        cursor = 0

        for left, right in intervals:
            if left != cursor:
                raise ValueError(
                    f"Core grid overlap or gap on image row {yy}: expected x={cursor}, got {left}"
                )

            cursor = right

        if cursor != w:
            raise ValueError(
                f"Core grid does not cover image row {yy}: ended at x={cursor}, width={w}"
            )

    return n, area


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    config_dir = OUT / "config/jobs"
    config_dir.mkdir(parents=True, exist_ok=True)
    quality_dir = OUT / "quality"
    quality_dir.mkdir(parents=True, exist_ok=True)
    indices = {
        "FeaturePredictor": state_records(UNITS / EXPERIMENT / "units"),
        "AgeMotion": state_records(UNITS / QUALITY / "units"),
        "FullRUN": state_records(UNITS / QUALITY / "units"),
    }
    fp_states = [s for _, s in indices["FeaturePredictor"]
                 if s.get("configuration_id") == CONFIGS["FeaturePredictor"]
                 and int(s.get("repetition", -1)) == 1]

    if len(fp_states) != 24 or len({s.get("trajectory_id") for s in fp_states}) != 24:
        raise ValueError(f"Expected 24 unique validated FeaturePredictor trajectories, found {len(fp_states)}")

    trajectories = sorted(s["trajectory_id"] for s in fp_states)
    expected_scenes = {
        "Arcade", "Bunny", "ChiaroscuroStudio", "CornellBox", "DynamicOcclusion",
        "FiligreeWorkshop", "GlossyMaterials", "HFGeometry", "IrregularAtrium",
        "LayeredMesaVista", "MovingOcclusionGallery", "ReflectiveTransitHall",
    }
    scenes = {s["scene_id"] for s in fp_states}

    if scenes != expected_scenes:
        raise ValueError(f"Unexpected scene set: {sorted(scenes)}")

    expected_frames = set(FRAMES)
    jobs_manifest = []
    input_records = []

    for trajectory in trajectories:
        sources = {}

        for method, index in indices.items():
            _, source = find_unit(index, trajectory, CONFIGS[method])
            check_quality_csv(source["quality_csv"], expected_frames)
            sources[method] = source

        verify_source_configs(sources)
        am_job = sources["AgeMotion"]["job"]
        count, image_area = clipped_area(am_job)
        input_records.extend(check_inputs(am_job))
        job = dict(am_job)
        job.update({
            "policy": "RoundRobinK4", "budget_regions": 4, "budgets_regions": [4],
            "predictor_model": None, "predictor_model_sha256": None,
            "out_dir": str((quality_dir / trajectory / "attempt_001").resolve()),
            "report_frames": FRAMES, "sample_frames": FRAMES,
            "analysis_only_quality": True, "compute_quality_metrics": True,
            "compute_hdr_flip": True,
        })
        protocol = {
            "policy": "RoundRobinK4",
            "budget": 4,
            "core_ids": list(range(count)),
            "start_frame": 25,
            "camera_cut_frame": 33,
            "camera_cut_cursor_reset": False,
            "warmup_does_not_advance_cursor": True,
        }
        unit_sha = hashlib.sha256(
            json.dumps(
                {"source_job_sha256": sha(sources["AgeMotion"]["job_path"]), "protocol": protocol},
                sort_keys=True,
            ).encode(),
        ).hexdigest()
        job["unit_fingerprint"] = unit_sha
        job["design_fingerprint"] = hashlib.sha256(
            json.dumps(protocol, sort_keys=True).encode()
        ).hexdigest()
        path = config_dir / f"{trajectory}.json"

        if path.exists():
            raise FileExistsError(f"Refusing to overwrite prepared config {path}")

        path.write_text(json.dumps(job, indent=2), encoding="utf-8")

        if not Path(job["out_dir"]).resolve().is_relative_to(OUT.resolve()):
            raise ValueError(f"Output path escapes isolated workspace: {job['out_dir']}")

        if Path(job["out_dir"]).exists() and any(Path(job["out_dir"]).iterdir()):
            raise FileExistsError(f"Output directory is not empty: {job['out_dir']}")

        jobs_manifest.append({
            "trajectory_id": trajectory, "scene_id": job["scene_id"],
            "sequence_type": job["sequence_type"], "resolution": job["resolution"],
            "core_count": count, "image_pixel_count": image_area,
            "source_jobs": {
                name: {
                    "unit_key": source["state"]["unit_key"],
                    "unit_state": str((UNITS / (EXPERIMENT if name == "FeaturePredictor" else QUALITY) / "units" / source["state"]["unit_key"] / "unit_state.json").resolve()),
                    "unit_status": source["state"]["status"], "job_path": str(source["job_path"].resolve()),
                    "job_sha256": sha(source["job_path"]), "quality_path": str(source["quality_csv"].resolve()),
                    "quality_sha256": sha(source["quality_csv"]),
                    "summary_path": str((source["attempt"] / "summary.json").resolve()),
                    "summary_sha256": sha(source["attempt"] / "summary.json"),
                }
                for name, source in sources.items()
            },
            "job_path": str(path.resolve()), "job_sha256": sha(path),
            "output_dir": job["out_dir"], "input_manifest_sha256": job["input_source_manifest_sha256"],
            "reference_manifest_sha256": job["reference_source_manifest_sha256"],
            "model_sha256": sources["FeaturePredictor"]["state"].get("model_sha256"),
            "regions": job["regions_by_halo"]["48"],
        })

    protocol = {
        "schema": "round_robin_k4_independent_experiment_v1",
        "status": "CPU_PREFLIGHT_PREPARED_GPU_NOT_STARTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": {
            "scene_count": len(scenes), "trajectory_count": len(trajectories),
            "frames": FRAMES, "sequence_frame_count": len(FRAMES),
        },
        "method": {
            "policy": "RoundRobinK4", "K": 4, "ordering": "ascending core ID, cyclic",
            "cursor_initial": 0, "cursor_continuous_across_camera_cut": True,
            "camera_cut_frame": 33, "initial_cache": "frame 24 FullRUN",
            "first_regional_update": 25, "denoiser": "OIDN CUDA", "quality_mode": "HIGH",
            "oidn_quality_value": 6, "halo_px": 48, "reprojection": False,
            "references_used_for_policy": False, "future_frames_used_for_policy": False,
        },
        "source_roots": {
            "fp": str((UNITS / EXPERIMENT / "units").resolve()),
            "age_motion_and_fullrun": str((UNITS / QUALITY / "units").resolve())
        },
        "trajectory_count": len(jobs_manifest),
        "jobs": jobs_manifest,
        "input_file_inventory_count": len(input_records),
        "input_files": input_records,
    }
    manifest_path = OUT / "manifests/experiment_manifest.json"

    manifest_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": protocol["status"], "scenes": len(scenes),
        "trajectories": len(trajectories), "frames_per_trajectory": len(FRAMES),
        "source_input_files": len(input_records), "manifest": str(manifest_path),
        "manifest_sha256": sha(manifest_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
