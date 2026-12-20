import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from ...core.io import sha256_file as _shared_sha
from ...workers.dispatch import worker_entrypoint


ROOT = Path(__file__).resolve().parents[4]
EXP_ID = "denoising_controlled_cross_backend_timing_20261114"
OUT = ROOT / "runs" / "backend_timing" / EXP_ID
OPTIX_DLL = ROOT / "tmp" / "optix_standalone" / "research_optix_backend.dll"
TARGETS = (
    "arcade_camera_cut_independent_128spp",
    "extension_glossy_materials_camera_cut",
    "extension_hf_geometry_lateral_pan",
)
REPS = tuple(range(1, 11))
METHODS = (("FullRUN", None), ("AgeMotion", 1), ("AgeMotion", 4), ("AgeMotion", 8))
ORDER_SEED = 2026111401


def _recorded_process_root(identity: str) -> Path:
    """Resolve a canonical process root within the current checkout."""
    path = Path(identity)
    if "\\" in identity or path.is_absolute() or ".." in path.parts or identity.startswith("@"):
        raise ValueError(f"Unsafe process root in timing order: {identity}")

    root = (ROOT / path).resolve()

    if not root.is_relative_to(ROOT):
        raise ValueError(f"Timing process root escapes the repository: {identity}")

    return root


def _job_path(order: dict, unit: dict) -> Path:
    unit_key = str(unit.get("unit_key", ""))
    if not unit_key or Path(unit_key).name != unit_key or unit_key in {".", ".."}:
        raise ValueError(f"Invalid timing unit_key: {unit_key!r}")

    return _recorded_process_root(order["process_root"]) / unit_key / "job.json"


def _summary_path(order: dict, unit: dict) -> Path:
    return _job_path(order, unit).with_name("summary.json")


def _relative_to_root(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def _sha(path: Path) -> str:
    return _shared_sha(Path(path))


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _oidn_template(dataset_id: str, source_root: Path) -> dict:
    matches = list(
        (source_root / "measurements" / "streaming").glob(
            f"{dataset_id}__HIGH__AgeMotion_k1__rep1/attempt_*/job.json",
        ),
    )
    valid = []

    for path in matches:
        summary = path.parent / "summary.json"

        if summary.is_file() and _json(summary).get("status") == "COMPLETE":
            valid.append(path)

    if not valid:
        raise FileNotFoundError(f"No completed OIDN source job for {dataset_id}; found {len(matches)} attempts")

    return _json(sorted(valid, key=lambda p: p.parent.name)[-1])


def _optix_template(dataset_id: str, source_root: Path) -> dict:
    matches = list((source_root / "processes").glob(f"{dataset_id}__rep1/attempt_*/job.json"))

    valid = []
    for path in matches:
        summary = path.parent / "summary.json"

        if summary.is_file() and _json(summary).get("status") == "COMPLETE":
            valid.append(path)

    if not valid:
        raise FileNotFoundError(f"No completed OptiX source job for {dataset_id}; found {len(matches)} attempts")

    return _json(sorted(valid, key=lambda p: p.parent.name)[-1])


def _build_job_specs(oidn_source_root: Path, optix_source_root: Path) -> tuple[list[dict], dict]:
    worker_files = {
        "oidn": ROOT / "src" / "research_pipeline" / "workers/streaming.py",
        "optix": ROOT / "src" / "research_pipeline" / "workers/optix_cross.py",
    }

    for p in worker_files.values():
        if not p.is_file():
            raise FileNotFoundError(p)

    if not OPTIX_DLL.is_file():
        raise FileNotFoundError(f"Pinned validated OptiX backend is unavailable: {OPTIX_DLL}")

    inventory = []
    raw: list[dict] = []
    for dataset_id in TARGETS:
        oidn = _oidn_template(dataset_id, oidn_source_root)
        optix = _optix_template(dataset_id, optix_source_root)
        if oidn["input_source_manifest_sha256"] != oidn["reference_source_manifest_sha256"]:
            raise ValueError(f"OIDN source manifest fingerprints disagree for {dataset_id}")

        optix_manifest = Path(optix["input_manifest"])
        if not optix_manifest.is_file() or _sha(optix_manifest) != optix["input_manifest_sha256"]:
            raise ValueError(f"OptiX manifest hash failed for {dataset_id}")

        manifest = _json(optix_manifest)
        frames = list(map(int, optix["frames"]))
        if frames != list(range(24, 40)) or oidn["frames"] != frames:
            raise ValueError(f"Frame cohort differs from locked 24–39 sequence for {dataset_id}")

        if oidn["quality_name"] != "HIGH" or int(oidn["quality"]) != 6:
            raise ValueError(f"OIDN source job is not OIDN HIGH for {dataset_id}")

        if int(optix["region_overlap_pixels"]) != 128:
            raise ValueError("OptiX SDK overlap differs from validated pinned backend")

        oidn_artifacts = []
        for frame in frames:
            for channel, pattern in oidn["input_patterns"].items():
                path = Path(oidn["input_dir"]) / pattern.format(frame=frame)
                if not path.is_file():
                    raise FileNotFoundError(path)

                oidn_artifacts.append(
                    {"frame": frame, "kind": channel, "path": str(path.resolve()), "sha256": _sha(path)},
                )

            motion_path = Path(oidn["motion_vector_pattern"].format(frame=frame))
            reference_path = Path(oidn["input_dir"]) / oidn["reference_pattern"].format(frame=frame)
            for kind, path in (("motion", motion_path), ("source_reference_for_worker_diagnostic_only", reference_path)):
                if not path.is_file():
                    raise FileNotFoundError(path)

                oidn_artifacts.append(
                    {"frame": frame, "kind": kind, "path": str(path.resolve()), "sha256": _sha(path)},
                )

        inventory.append({
            "dataset_id": dataset_id, "scene_id": optix["scene_id"],
            "sequence_id": optix["sequence_id"], "sequence_type": optix["sequence_type"],
            "resolution": optix["resolution"], "frames": frames,
            "input_manifest": str(optix_manifest.resolve()),
            "input_manifest_sha256": _sha(optix_manifest),
            "input_reference_spp": manifest.get("reference_spp", "source manifest metadata"),
            "oidn_job_source": str((Path(oidn["out_dir"]) / "job.json").resolve()),
            "oidn_job_source_sha256": _sha(Path(oidn["out_dir"]) / "job.json"),
            "oidn_source_inputs_sha256": oidn_artifacts,
            "oidn_source_manifest_sha256": oidn["input_source_manifest_sha256"]
        })

        for rep in REPS:
            # OIDN is one independently launched process per operating point.
            for policy, k in METHODS:
                job = dict(oidn)
                job.update({
                    "experiment_id": EXP_ID, "replicate": rep,
                    "policy": policy, "budget_regions": k,
                    "budgets_regions": [1, 4, 8],
                    "regions_by_halo": {"48": oidn["regions_by_halo"]["48"]},
                    "lifecycle": "persistent_slots",
                    "implementation_variant": "persistent_shape_slot_reuse_v1",
                    "quality_name": "HIGH", "quality": 6,
                    "compute_hdr_flip": False, "sample_frames": [33],
                    "warmup_groups": 1, "analysis_only_quality": True,
                    "seed": 2026111400 + rep,
                    "measurement_order_seed": ORDER_SEED + rep * 31,
                    "unit_key": f"OIDN__{dataset_id}__{policy}{'' if k is None else f'_K{k}'}__rep{rep:02d}"
                })
                job["out_dir"] = _relative_to_root(OUT / "processes" / job["unit_key"])
                raw.append({
                    "backend": "OIDN", "dataset_id": dataset_id, "replicate": rep,
                    "configuration": policy if k is None else f"{policy}_K{k}",
                    "unit_key": job["unit_key"],
                    "worker_module": "src.research_pipeline.workers.streaming", "job": job,
                    "worker_sha256": _sha(worker_files["oidn"]),
                    "input_manifest_sha256": job["input_source_manifest_sha256"],
                    "native_binary_sha256": _sha(Path(job["binary_dir"]) / "OpenImageDenoise.dll")
                    if (Path(job["binary_dir"]) / "OpenImageDenoise.dll").is_file() else None,
                    "runtime_sha256": _sha(Path(job["cudart_path"])) if Path(job["cudart_path"]).is_file() else None
                })

            # OptiX process replays all four policies with separately initialized caches.
            job = dict(optix)
            job.update({
                "experiment_id": EXP_ID, "replicate": rep,
                "measurement_order_seed": ORDER_SEED + 7919 * rep,
                "shared_library": _relative_to_root(OPTIX_DLL),
                "unit_key": f"OptiX__{dataset_id}__rep{rep:02d}"
            })
            job["out_dir"] = _relative_to_root(OUT / "processes" / job["unit_key"])
            raw.append({
                "backend": "OptiX", "dataset_id": dataset_id, "replicate": rep,
                "configuration": "FullRUN_and_AgeMotion_K1_K4_K8",
                "unit_key": job["unit_key"],
                "worker_module": "src.research_pipeline.workers.optix_cross", "job": job,
                "worker_sha256": _sha(worker_files["optix"]),
                "input_manifest_sha256": job["input_manifest_sha256"],
                "native_binary_sha256": _sha(OPTIX_DLL),
                "runtime_sha256": None
            })

    payload = {
        "schema": "controlled_backend_timing_protocol_v1", "experiment_id": EXP_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "controller_source_sha256": _sha(Path(__file__)),
        "gpu": "NVIDIA GeForce RTX 5060 Ti", "timing_validity": "EXPLORATORY_WDDM",
        "scenes": sorted({row["scene_id"] for row in inventory}),
        "trajectory_count": len(inventory), "frames_per_trajectory": 16,
        "process_repetitions": 10,
        "methods": ["FullRUN", "Age/Motion K=1", "Age/Motion K=4", "Age/Motion K=8"],
        "oidn": {
            "version": "2.5.1 CUDA", "quality": "HIGH", "halo_each_side_px": 48,
            "process_unit": "one process per trajectory, replicate and operating point",
            "native_worker_sha256": _sha(worker_files["oidn"])
        },
        "optix": {
            "model": "spatial AOV", "overlap_px": 128,
            "process_unit": "one process per trajectory and replicate; four policies replayed in randomized frame-wise order",
            "shared_library": _relative_to_root(OPTIX_DLL), "shared_library_sha256": _sha(OPTIX_DLL),
            "native_worker_sha256": _sha(worker_files["optix"])
        },
        "process_order_seed": ORDER_SEED,
        "inventory": inventory
    }
    design_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload["design_fingerprint"] = design_hash
    rng = random.Random(ORDER_SEED)
    rng.shuffle(raw)

    for index, row in enumerate(raw, 1):
        job = row["job"]
        job["design_fingerprint"] = design_hash
        base = dict(job)
        base.pop("out_dir", None)
        row["unit_fingerprint"] = hashlib.sha256(json.dumps(
            {
                "job": base, "worker_sha256": row["worker_sha256"],
                "input_manifest_sha256": row["input_manifest_sha256"],
                "native_binary_sha256": row["native_binary_sha256"],
                "runtime_sha256": row["runtime_sha256"]
            }, sort_keys=True,
            separators=(",", ":"), default=str
        ).encode()).hexdigest()
        job["unit_fingerprint"] = row["unit_fingerprint"]
        row["order_index"] = index

    return raw, payload


def prepare(oidn_source_root: Path, optix_source_root: Path) -> dict:
    oidn_source_root = oidn_source_root.expanduser().resolve(strict=True)
    optix_source_root = optix_source_root.expanduser().resolve(strict=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT / "protocol_lock.json"
    order_path = OUT / "run_order.json"

    if lock_path.exists() or order_path.exists():
        if not lock_path.exists() or not order_path.exists():
            raise RuntimeError("Incomplete timing protocol lock exists; inspect it rather than replacing it")

        locked = _json(lock_path)
        order = _json(order_path)
        if locked.get("design_fingerprint") != order.get("design_fingerprint"):
            raise RuntimeError("Protocol and run order fingerprints disagree")

        if order.get("schema") != "controlled_backend_timing_order_v2":
            raise RuntimeError("Legacy timing order cannot be resumed; use a new run directory")

        if locked.get("controller_source_sha256") != _sha(Path(__file__)):
            state_path = OUT / "run_state.json"
            process_root = _recorded_process_root(order["process_root"])
            has_prepared_or_run_artifacts = process_root.exists() and any(process_root.rglob("*"))

            if state_path.exists() or has_prepared_or_run_artifacts:
                raise RuntimeError(
                    "Controller changed after timing started; preserve the original protocol and use a new experiment ID",
                )

            units, protocol = _build_job_specs(oidn_source_root, optix_source_root)
            protocol["protocol_sha256_before_hash_field"] = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

            for row in units:
                job = row["job"]
                job_path = OUT / "processes" / row["unit_key"] / "job.json"
                _write_json(job_path, job)
                row["job_sha256"] = _sha(job_path)
                row.pop("job")

            order = {
                "schema": "controlled_backend_timing_order_v2", "experiment_id": EXP_ID,
                "design_fingerprint": protocol["design_fingerprint"], "units": units,
                "process_root": _relative_to_root(OUT / "processes")
            }
            _write_json(lock_path, protocol)
            _write_json(order_path, order)
            return {
                "status": "PREPARED", "design_fingerprint": protocol["design_fingerprint"],
                "process_units": len(units), "oidn_process_units": sum(u["backend"] == "OIDN" for u in units),
                "optix_process_units": sum(u["backend"] == "OptiX" for u in units),
                "relocked_before_measurement": True
            }

        return {
            "status": "LOCKED", "design_fingerprint": locked["design_fingerprint"],
            "process_units": len(order["units"]), "reused_lock": True
        }

    units, protocol = _build_job_specs(oidn_source_root, optix_source_root)
    protocol["protocol_sha256_before_hash_field"] = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _write_json(lock_path, protocol)

    for row in units:
        job = row["job"]
        job_path = OUT / "processes" / row["unit_key"] / "job.json"
        _write_json(job_path, job)
        row["job_sha256"] = _sha(job_path)
        row.pop("job")

    order = {
        "schema": "controlled_backend_timing_order_v2", "experiment_id": EXP_ID,
        "design_fingerprint": protocol["design_fingerprint"], "units": units,
        "process_root": _relative_to_root(OUT / "processes")
    }
    _write_json(order_path, order)
    return {
        "status": "PREPARED", "design_fingerprint": protocol["design_fingerprint"],
        "process_units": len(units), "oidn_process_units": sum(u["backend"] == "OIDN" for u in units),
        "optix_process_units": sum(u["backend"] == "OptiX" for u in units),
        "order_path": str(order_path.resolve()), "lock_path": str(lock_path.resolve())
    }


def _unit_valid(row: dict, summary_path: Path) -> bool:
    if not summary_path.is_file() or not row.get("summary_sha256") or _sha(summary_path) != row["summary_sha256"]:
        return False

    try:
        summary = _json(summary_path)
    except (OSError, ValueError):
        return False

    if summary.get("status") != "COMPLETE" or summary.get("unit_fingerprint") != row["unit_fingerprint"]:
        return False
    # Workers currently serialize artifact inventories in two forms: OIDN
    # writes a path->digest mapping, while the native OptiX worker writes a
    # list of {path, sha256} records. Validate both forms so status is based
    # on the same content-integrity check for both backends.
    artifacts = summary.get("artifact_sha256", summary.get("artifacts", {}))
    if isinstance(artifacts, dict):
        artifact_items = artifacts.items()
    elif isinstance(artifacts, list):
        artifact_items = ((item.get("path"), item.get("sha256")) for item in artifacts)
    else:
        return False

    for path, digest in artifact_items:
        if not path or not digest:
            return False

        p = Path(path)

        if not p.is_file() or _sha(p) != digest:
            return False

    return True


def _detail_csv_fields(row: dict) -> list[str]:
    """Exclude private checkpoint paths from public process tables."""
    return [name for name in row if name != "summary_path"]


def run() -> dict:
    order_path = OUT / "run_order.json"
    if not order_path.is_file():
        raise RuntimeError("Run `research.py controlled-backend-timing prepare` first")

    order = _json(order_path)
    if order.get("schema") != "controlled_backend_timing_order_v2":
        raise ValueError("Unsupported timing order schema; create a new run instead of resuming legacy state")

    lock = _json(OUT / "protocol_lock.json")
    if order["design_fingerprint"] != lock["design_fingerprint"]:
        raise RuntimeError("Protocol lock changed after preparation")

    state_path = OUT / "run_state.json"
    state = _json(state_path) if state_path.is_file() else {"schema": "controlled_timing_run_state_v2", "units": {}}
    if state.get("schema") != "controlled_timing_run_state_v2":
        raise ValueError("Unsupported timing state schema; refusing to resume legacy state")

    env = os.environ.copy()
    env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    failures = []
    for index, unit in enumerate(order["units"], 1):
        key = unit["unit_key"]
        job_path = _job_path(order, unit)
        summary_path = _summary_path(order, unit)
        existing = state["units"].get(key, {})

        if existing.get("unit_fingerprint") == unit["unit_fingerprint"] and _unit_valid(existing, summary_path):
            continue

        if not job_path.is_file() or _sha(job_path) != unit["job_sha256"]:
            raise RuntimeError(f"Prepared job hash mismatch: {job_path}")

        out_value = Path(_json(job_path)["out_dir"])
        out = out_value if out_value.is_absolute() else ROOT / out_value
        out.mkdir(parents=True, exist_ok=True)
        stdout_path, stderr_path = out / "worker.stdout.log", out / "worker.stderr.log"
        command = [sys.executable, "-m", worker_entrypoint(unit["worker_module"]), "--job", str(job_path)]
        start = datetime.now(timezone.utc).isoformat()

        try:
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=env,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=1800,
                    check=False,
                    creationflags=flags,
                )

            code = int(proc.returncode)
            failure = None if code == 0 else f"worker exit code {code}"
        except subprocess.TimeoutExpired:
            code, failure = None, "worker timeout after 1800 seconds"

        summary_path = out / "summary.json"
        summary = _json(summary_path) if summary_path.is_file() else None
        record = {
            "unit_key": _json(job_path).get("unit_key"), "backend": unit["backend"],
            "unit_fingerprint": unit["unit_fingerprint"], "job_sha256": unit["job_sha256"],
            "summary_sha256": _sha(summary_path) if summary_path.is_file() else None,
            "returncode": code, "failure": failure,
            "status": "COMPLETE" if code == 0 and summary and summary.get("status") == "COMPLETE" else "FAILED",
            "started_utc": start, "finished_utc": datetime.now(timezone.utc).isoformat()
        }
        state["units"][key] = record
        state["progress"] = {
            "completed_order_index": index, "total": len(order["units"]),
            "current": record["unit_key"], "successful": sum(x.get("status") == "COMPLETE" for x in state["units"].values()),
            "updated_utc": datetime.now(timezone.utc).isoformat()
        }
        _write_json(state_path, state)

        if record["status"] != "COMPLETE":
            failures.append(
                {"unit_key": record["unit_key"], "failure": failure, "worker_error": (summary or {}).get("error")},
            )
            # Bounded policy: stop after the first invalid unit and retain diagnostics.
            break

    complete = sum(x.get("status") == "COMPLETE" for x in state["units"].values())
    state["status"] = "COMPLETE" if complete == len(order["units"]) else ("FAILED" if failures else "IN_PROGRESS")
    _write_json(state_path, state)
    return {
        "status": state["status"], "completed_units": complete,
        "expected_units": len(order["units"]), "failures": failures,
        "progress": state.get("progress")
    }


def aggregate() -> dict:
    order = _json(OUT / "run_order.json")
    state = _json(OUT / "run_state.json")
    if order.get("schema") != "controlled_backend_timing_order_v2":
        raise ValueError("Unsupported timing order schema; refusing to aggregate legacy run records")

    if state.get("schema") != "controlled_timing_run_state_v2":
        raise ValueError("Unsupported timing state schema; refusing legacy state")

    if order["design_fingerprint"] != _json(OUT / "protocol_lock.json")["design_fingerprint"]:
        raise RuntimeError("Protocol fingerprint mismatch")

    rows = []

    for unit in order["units"]:
        record = state["units"].get(unit["unit_key"])
        summary_path = _summary_path(order, unit)

        if not record or record.get("status") != "COMPLETE" or not _unit_valid(record, summary_path):
            continue

        job_path = _job_path(order, unit)
        job = _json(job_path)
        out_value = Path(job["out_dir"])
        out = out_value if out_value.is_absolute() else ROOT / out_value
        path = out / "streaming_timings.csv"

        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            samples = list(csv.DictReader(stream))

        if unit["backend"] == "OIDN":
            selected = [r for r in samples if r.get("halo_each_side_pixels") in ("48", "48.0") or r.get("policy") == "FullRUN"]
            config = "FullRUN" if job["policy"] == "FullRUN" else f"AgeMotion_K{job['budget_regions']}"

            if len(selected) != 15:
                raise ValueError(f"OIDN process {unit['unit_key']} has {len(selected)} timing rows, expected 15")

            vals = [float(r["pipeline_latency_ms"]) for r in selected]
            row_common = {
                "backend": "OIDN", "dataset_id": unit["dataset_id"], "replicate": unit["replicate"],
                "configuration": config, "timing_validity": "EXPLORATORY_WDDM",
                "frame_count": len(vals), "other_gpu_pids_observed": ";".join(sorted({r.get("other_gpu_pids_observed", "") for r in selected}))
            }
        else:
            if len(samples) != 60:
                raise ValueError(f"OptiX process {unit['unit_key']} has {len(samples)} rows, expected 60")

            labels = [("FullRUN", None), ("AgeMotion_K1", 1), ("AgeMotion_K4", 4), ("AgeMotion_K8", 8)]

            for config, k in labels:
                selected = [r for r in samples if ((r["policy"] == "FullRUN") if k is None else
                                                   (r["policy"] == "AgeMotion" and int(r["budget_regions"]) == k))]

                if len(selected) != 15:
                    raise ValueError(f"OptiX process {unit['unit_key']} {config} has {len(selected)} rows")

                vals = [float(r["pipeline_latency_ms"]) for r in selected]
                row_common = {
                    "backend": "OptiX", "dataset_id": unit["dataset_id"], "replicate": unit["replicate"],
                    "configuration": config, "timing_validity": "EXPLORATORY_WDDM",
                    "frame_count": len(vals), "other_gpu_pids_observed": ";".join(sorted({r.get("other_gpu_pids_observed", "") for r in selected}))
                }
                rows.append({
                    **row_common, "frame_median_latency_ms": median(vals),
                    "frame_p10_latency_ms": sorted(vals)[max(0, int(0.1 * (len(vals) - 1)))],
                    "frame_p90_latency_ms": sorted(vals)[int(0.9 * (len(vals) - 1))],
                    "summary_sha256": record["summary_sha256"],
                    "unit_fingerprint": unit["unit_fingerprint"]
                })

            continue

        rows.append({
            **row_common, "frame_median_latency_ms": median(vals),
            "frame_p10_latency_ms": sorted(vals)[max(0, int(0.1 * (len(vals) - 1)))],
            "frame_p90_latency_ms": sorted(vals)[int(0.9 * (len(vals) - 1))],
            "summary_sha256": record["summary_sha256"],
            "unit_fingerprint": unit["unit_fingerprint"]
        })

    detail_path = OUT / "tables" / "process_level_timing.csv"
    detail_path.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        with detail_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=_detail_csv_fields(rows[0]), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    by_config = {}

    for row in rows:
        key = (row["backend"], row["dataset_id"], row["configuration"])
        by_config.setdefault(key, []).append(row)

    aggregate_rows = []

    for (backend, dataset_id, config), group in sorted(by_config.items()):
        vals = [float(r["frame_median_latency_ms"]) for r in group]
        aggregate_rows.append({
            "backend": backend, "dataset_id": dataset_id, "configuration": config,
            "valid_process_repetitions": len(vals), "median_process_frame_median_ms": median(vals),
            "process_p10_ms": sorted(vals)[max(0, int(0.1 * (len(vals) - 1)))],
            "process_p90_ms": sorted(vals)[int(0.9 * (len(vals) - 1))],
            "mean_process_frame_median_ms": sum(vals) / len(vals) if vals else None,
            "timing_validity": "EXPLORATORY_WDDM"
        })

    aggregate_path = OUT / "tables" / "trajectory_timing_summary.csv"

    if aggregate_rows:
        with aggregate_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0]))
            writer.writeheader()
            writer.writerows(aggregate_rows)

    # Comparable speedup estimands; OptiX is within-process paired, OIDN remains independent-process.
    speed_rows = []

    for dataset_id in TARGETS:
        for backend in ("OIDN", "OptiX"):
            subset = [r for r in rows if r["backend"] == backend and r["dataset_id"] == dataset_id]
            full = {int(r["replicate"]): float(r["frame_median_latency_ms"])
                    for r in subset if r["configuration"] == "FullRUN"}

            for config in ("AgeMotion_K1", "AgeMotion_K4", "AgeMotion_K8"):
                reg = {int(r["replicate"]): float(r["frame_median_latency_ms"])
                       for r in subset if r["configuration"] == config}
                common = sorted(set(full) & set(reg))

                if backend == "OptiX":
                    ratios = [full[i] / reg[i] for i in common]
                    pairing = "within same process replicate; both policies replayed in same process"
                else:
                    # Replicate labels are only alignment keys across independent process samples; not paired observations.
                    if not full or not reg:
                        continue

                    full_med = median(full.values())
                    reg_med = median(reg.values())
                    ratios = [full_med / reg_med]
                    pairing = "ratio of independent configuration process medians; repetition IDs are not treated as pairing"

                speed_rows.append({
                    "backend": backend, "dataset_id": dataset_id, "regional_configuration": config,
                    "speedup_fullrun_over_regional": median(ratios), "valid_ratio_count": len(ratios),
                    "estimand": pairing, "timing_validity": "EXPLORATORY_WDDM"
                })

    speed_path = OUT / "tables" / "speedup_summary.csv"

    with speed_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(speed_rows[0]) if speed_rows else [])

        if speed_rows:
            writer.writeheader()
            writer.writerows(speed_rows)

    report = {
        "schema": "controlled_backend_timing_aggregate_v1",
        "experiment_id": EXP_ID, "design_fingerprint": order["design_fingerprint"],
        "process_level_rows": len(rows), "trajectory_summary_rows": len(aggregate_rows),
        "valid_units": sum(u.get("status") == "COMPLETE" for u in state["units"].values()),
        "expected_units": len(order["units"]), "timing_validity": "EXPLORATORY_WDDM",
        "tables": [_relative_to_root(detail_path), _relative_to_root(aggregate_path), _relative_to_root(speed_path)],
        "process_level_csv_sha256": _sha(detail_path) if detail_path.exists() else None,
        "trajectory_summary_sha256": _sha(aggregate_path) if aggregate_path.exists() else None,
        "speedup_csv_sha256": _sha(speed_path)
    }
    _write_json(OUT / "aggregate_manifest.json", report)
    return report


def status() -> dict:
    state_path = OUT / "run_state.json"
    order_path = OUT / "run_order.json"
    if not order_path.exists():
        return {"status": "NOT_PREPARED", "experiment_id": EXP_ID}

    order = _json(order_path)
    if order.get("schema") != "controlled_backend_timing_order_v2":
        raise ValueError("Unsupported timing order schema; refusing legacy state")

    state = _json(state_path) if state_path.exists() else {"units": {}, "status": "PREPARED"}
    if state_path.exists() and state.get("schema") != "controlled_timing_run_state_v2":
        raise ValueError("Unsupported timing state schema; refusing legacy state")

    valid = sum(
        _unit_valid(
            state.get("units", {}).get(unit["unit_key"], {}),
            _summary_path(order, unit),
        )
        for unit in order.get("units", [])
    )
    return {
        "status": state.get("status", "PREPARED"), "experiment_id": EXP_ID,
        "valid_units": valid, "expected_units": len(order["units"]),
        "design_fingerprint": order["design_fingerprint"], "progress": state.get("progress")
    }
