import argparse
import json
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "configs/benchmark/dataset.yaml"
JOBS = ROOT / "datasets/protocols/generation_jobs.yaml"
STREAMING_CONFIG = ROOT / "configs/benchmark/streaming.yaml"
ANALYSIS_CONFIG = ROOT / "configs/benchmark/analysis.yaml"
OUTPUT = ROOT / "runs/benchmark/render_units.json"
from ...data.scene_expansion_protocol import (
    capture_file_to_animation_time_code, capture_file_to_callback_frame, frame_state,
)

import numpy as np
from ...data.catalog import parse_pfm_header, read_exr, validate_pfm
from ...data.generation import read_exr_raw
from ...core.io import sha256_file



def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_plan(config_path: Path = CONFIG, jobs_path: Path = JOBS) -> dict[str, Any]:
    config_path, jobs_path = config_path.resolve(strict=True), jobs_path.resolve(strict=True)
    config, job_spec = _load(config_path), _load(jobs_path)
    streaming_config, analysis_config = _load(STREAMING_CONFIG), _load(ANALYSIS_CONFIG)
    scene_registry_path = ROOT / config["dataset"]["scene_registry"]
    trajectory_path = ROOT / config["dataset"]["trajectory_manifest"]
    registry, trajectory_manifest = _load(scene_registry_path), _load(trajectory_path)
    scene_by_id = {str(row["scene_id"]): row for row in registry["new_scenes"]}

    if len(scene_by_id) != len(registry["new_scenes"]) or len(scene_by_id) != 6:
        raise ValueError("The scene registry must contain six unique new scene identities")

    existing_scene_ids = {str(row["scene_id"]) for row in registry.get("existing_scenes", [])}
    trajectory_by_id = {str(row["trajectory_id"]): row for row in trajectory_manifest["new_scene_trajectories"]}

    if len(trajectory_by_id) != len(trajectory_manifest["new_scene_trajectories"]):
        raise ValueError("Duplicate trajectory IDs in the prepared trajectory manifest")

    frame_ids = list(map(int, job_spec["defaults"]["frames"]))

    if frame_ids != list(range(24, 40)) or frame_ids != list(map(int, trajectory_manifest["frame_ids"])):
        raise ValueError("The prepared extension must use the declared contiguous frame window 24 through 39")

    resolution = list(map(int, job_spec["renderer"]["resolution_default"]))

    if resolution != [960, 540] or list(map(int, streaming_config["resolution"])) != resolution:
        raise ValueError("The new-scene capture and streaming resolutions must both be 960x540")

    core = list(map(int, streaming_config["core_geometry_px"]))
    grid = [
        (resolution[0] + core[0] - 1) // core[0],
        (resolution[1] + core[1] - 1) // core[1]
    ]

    if core != [160, 160] or grid != [6, 4]:
        raise ValueError("The declared core geometry no longer gives a 6x4 clipped-edge grid")

    expected_configuration_ids = {
        "FullRUN_HIGH",
        "AgeMotion_K1_H48_HIGH", "AgeMotion_K1_H96_HIGH",
        "AgeMotion_K4_H48_HIGH", "AgeMotion_K4_H96_HIGH",
        "AgeMotion_K8_H48_HIGH", "AgeMotion_K8_H96_HIGH",
        "FeaturePredictor_K4_H48_HIGH", "FeaturePredictor_K4_H96_HIGH",
    }
    configuration_ids = [str(row["id"]) for row in streaming_config["configurations"]]

    if (
        len(configuration_ids) != len(set(configuration_ids))
        or set(configuration_ids) != expected_configuration_ids
    ):
        raise ValueError("The declared primary streaming matrix is incomplete, duplicated, or changed")

    if int(streaming_config["process_repetitions"]) != 10:
        raise ValueError("The prepared timing plan must retain ten process repetitions")

    rows: list[dict[str, Any]] = []
    seen_units: set[str] = set()
    seen_trajectory_ids: set[str] = set()
    seen_input_seeds: set[int] = set()
    output_root = str(job_spec["renderer"]["output_root"]).replace("\\", "/")

    for job in job_spec["jobs"]:
        trajectory_id, scene_id = str(job["trajectory_id"]), str(job["scene_id"])

        if trajectory_id in seen_trajectory_ids:
            raise ValueError(f"Duplicate trajectory_id: {trajectory_id}")

        seen_trajectory_ids.add(trajectory_id)
        input_seed = int(job["input_seed"])

        if input_seed in seen_input_seeds:
            raise ValueError(f"Duplicate input seed in prepared trajectory jobs: {input_seed}")

        seen_input_seeds.add(input_seed)

        if scene_id in scene_by_id and str(job["scene_path"]) != str(scene_by_id[scene_id]["source"]):
            raise ValueError(f"Scene path mismatch for {scene_id}")

        if scene_id not in scene_by_id and job.get("status") != "optional_authorized_backfill_only":
            if scene_id in existing_scene_ids:
                # This plan contains generated-scene units; existing-scene inputs are registered separately.
                continue

            raise ValueError(f"Unregistered scene in generation jobs: {scene_id}")

        if scene_id in scene_by_id:
            declared = trajectory_by_id.get(trajectory_id)

            if not isinstance(declared, dict):
                raise ValueError(f"Trajectory is missing from the frozen registry: {trajectory_id}")

            if str(declared["scene_id"]) != scene_id or str(declared["kind"]) != str(job["kind"]):
                raise ValueError(f"Trajectory registry identity/kind mismatch: {trajectory_id}")

            if int(declared["input_seed"]) != input_seed or declared["lighting_change"] != job["lighting"]:
                raise ValueError(f"Trajectory seed/lighting mismatch: {trajectory_id}")

            if job["kind"] == "camera_cut":
                camera = job["input_motion"]

                if (
                    camera.get("sequence") != "camera_cut"
                    or int(camera.get("cut_frame", -1))
                    != int(trajectory_manifest["camera_cut"]["callback_threshold_frame"])
                    or float(camera.get("amplitude_m", -1))
                    != float(declared["cut_amplitude_m"])
                ):
                    raise ValueError(f"Camera-cut schedule mismatch: {trajectory_id}")
            elif job["kind"] == "lateral_pan":
                camera = job["input_motion"]

                if (camera.get("sequence") != "lateral_pan"
                    or int(camera.get("start_frame", -1)) != int(declared["pan_start_frame"])
                    or int(camera.get("period_frames", -1)) != int(declared["period_frames"])
                    or float(camera.get("amplitude_m", -1)) != float(declared["pan_amplitude_m"])):
                    raise ValueError(f"Lateral-pan schedule mismatch: {trajectory_id}")

            declared_animation = declared.get("object_animation") or {}
            job_animation = job.get("animation") or {}

            if bool(declared_animation.get("enabled", False)) != bool(job_animation.get("enabled", False)):
                raise ValueError(f"Object-animation enablement mismatch: {trajectory_id}")

            if declared_animation.get("enabled") and (
                str(declared_animation.get("source_animation_usda"))
                != str(job_animation.get("source_animation_usda"))):
                raise ValueError(f"Object-animation source asset mismatch: {trajectory_id}")

        animation = job.get("animation")
        path_base = f"{output_root}/{trajectory_id}"

        for pose_index, frame_value in enumerate(frame_ids):
            frame = int(frame_value)
            unit_id = f"{scene_id}/{trajectory_id}/frame_{frame:04d}"

            if unit_id in seen_units:
                raise ValueError(f"Duplicate render unit: {unit_id}")

            seen_units.add(unit_id)
            # IDs below are intended PathTracer frameCount positions. The
            # capture validator must confirm actual runtime seed behavior.
            if animation and animation.get("enabled"):
                runtime_span, warmup = 34, 2
                seed_start = pose_index * runtime_span + warmup
            else:
                runtime_span, warmup = 32, 0
                seed_start = pose_index * runtime_span

            first_capture_frame = pose_index * runtime_span + warmup + 16
            second_capture_frame = pose_index * runtime_span + warmup + 32

            if animation and animation.get("enabled"):
                reference_capture_a = (
                    f"{path_base}/reference_capture/pose_runs/frame_{frame:04d}/capture/images/"
                    f"targeted_{trajectory_id}_frame{frame:04d}.AccumulatePass.output."
                    f"{first_capture_frame}.exr"
                )
                reference_capture_b = (
                    f"{path_base}/reference_capture/pose_runs/frame_{frame:04d}/capture/images/"
                    f"targeted_{trajectory_id}_frame{frame:04d}.AccumulatePass.output."
                    f"{second_capture_frame}.exr"
                )
            else:
                reference_capture_a = (
                    f"{path_base}/reference_capture/images/targeted_{trajectory_id}.AccumulatePass.output."
                    f"{first_capture_frame}.exr"
                )
                reference_capture_b = (
                    f"{path_base}/reference_capture/images/targeted_{trajectory_id}.AccumulatePass.output."
                    f"{second_capture_frame}.exr"
                )

            state_identity = frame_state(scene_id, trajectory_id, frame)
            rows.append({
                "unit_id": unit_id,
                "frame_state_id": state_identity["frame_state_id"],
                "callback_frame": state_identity["callback_frame"],
                "experiment_id": config["experiment"]["id"],
                "scene_id": scene_id,
                "trajectory_id": trajectory_id,
                "trajectory_kind": job["kind"],
                "frame_id": frame,
                "pose_index": pose_index,
                "resolution": [960, 540],
                "camera": {
                    "schedule": job["input_motion"],
                    "schedule_frame": capture_file_to_callback_frame(frame),
                    "capture_file_frame": frame,
                },
                "lighting": {
                    "schedule": job["lighting"],
                    "schedule_frame": capture_file_to_callback_frame(frame),
                    "capture_file_frame": frame,
                },
                "geometry": {
                    "asset": job["scene_path"], "animation": animation,
                    "scene_state_frame": (
                        capture_file_to_animation_time_code(frame)
                        if animation
                        else None
                    ),
                },
                "input": {
                    "spp": 1, "seed": input_seed,
                    "raw_capture_exr": {
                        "color": (
                            f"{path_base}/source_input/seed_{job['input_seed']}/images/"
                            f"input_{trajectory_id}_{job['input_seed']}.PathTracer.color.{frame}.exr"
                        ),
                        "albedo": (
                            f"{path_base}/source_input/seed_{job['input_seed']}/images/"
                            f"input_{trajectory_id}_{job['input_seed']}.GBufferRT.diffuseOpacity.{frame}.exr"
                        ),
                        "normal": (
                            f"{path_base}/source_input/seed_{job['input_seed']}/images/"
                            f"input_{trajectory_id}_{job['input_seed']}.GBufferRT.guideNormalW.{frame}.exr"
                        ),
                        "motion": (
                            f"{path_base}/source_input/seed_{job['input_seed']}/images/"
                            f"input_{trajectory_id}_{job['input_seed']}.GBufferRT.mvec.{frame}.exr"
                        ),
                    },
                    "normalized_pfm": {
                        "color": f"{path_base}/inputs/frame{frame:04d}_color.pfm",
                        "albedo": f"{path_base}/inputs/frame{frame:04d}_albedo.pfm",
                        "normal": f"{path_base}/inputs/frame{frame:04d}_normal.pfm"
                    }
                },
                "reference": {
                    "realization_a": {
                        "spp": 256, "pass_count": 16, "spp_per_pass": 16,
                        "pathtracer_framecount_range": [seed_start, seed_start + 15],
                        "captured_runtime_frame": first_capture_frame,
                        "raw_capture_exr": reference_capture_a,
                        "normalized_pfm": f"{path_base}/references/reference_A_256spp/frame{frame:04d}.pfm"
                    },
                    "realization_b": {
                        "spp": 256, "pass_count": 16, "spp_per_pass": 16,
                        "pathtracer_framecount_range": [seed_start + 16, seed_start + 31],
                        "captured_runtime_frame": second_capture_frame,
                        "raw_capture_exr": reference_capture_b,
                        "normalized_pfm": f"{path_base}/references/reference_B_256spp/frame{frame:04d}.pfm"
                    },
                    "combined": {
                        "nominal_spp": 512, "operation": "arithmetic_mean_linear_hdr_rgb",
                        "path": f"{path_base}/inputs/frame{frame:04d}_reference.pfm"
                    },
                },
                "status": "PLANNED_NOT_RENDERED",
            })

    trajectory_ids_manifest = {str(item["trajectory_id"]) for item in trajectory_manifest["new_scene_trajectories"]}
    planned_new_ids = {str(job["trajectory_id"]) for job in job_spec["jobs"] if job["scene_id"] in scene_by_id}

    if trajectory_ids_manifest != planned_new_ids:
        raise ValueError("Generation job set does not match the declared twelve new trajectories")

    optional_ids = {str(job["trajectory_id"]) for job in job_spec["jobs"]
                    if job.get("status") == "optional_authorized_backfill_only"}
    missing_trajectory = trajectory_manifest["missing_original_trajectory"]
    expected_optional = str(missing_trajectory["trajectory_id"])

    if optional_ids != {expected_optional}:
        raise ValueError("Optional DynamicOcclusion backfill declaration is inconsistent")

    optional_job = next(job for job in job_spec["jobs"] if job.get("status") == "optional_authorized_backfill_only")
    prior_motion = missing_trajectory["camera_motion"]

    if (str(optional_job["scene_id"]) != str(missing_trajectory["scene_id"])
        or int(optional_job["input_seed"]) != int(missing_trajectory["input_seed"])
        or float(optional_job["input_motion"].get("amplitude_m", -1)) != float(prior_motion["amplitude_m"])
        or int(optional_job["input_motion"].get("period_frames", -1)) != int(prior_motion["period_frames"])
        or optional_job["lighting"] != missing_trajectory["lighting_change"]):
        raise ValueError("Prepared DynamicOcclusion backfill differs from its preserved prior design")

    return {
        "schema": "scene_expansion_12_render_units_v1",
        "experiment_id": config["experiment"]["id"],
        "dataset_root": output_root,
        "status": "PLAN_ONLY_NOT_EXECUTED",
        "source_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in
                          (
                              config_path, jobs_path, scene_registry_path, trajectory_path,
                              STREAMING_CONFIG, ANALYSIS_CONFIG
                          )},
        "counts": {
            "new_scenes": len(scene_by_id), "new_trajectories": len(planned_new_ids),
            "new_frame_units": len(planned_new_ids) * len(frame_ids),
            "optional_dynamic_occlusion_backfill_trajectories": len(optional_ids),
            "optional_frame_units": len(optional_ids) * len(frame_ids),
            "render_unit_count_including_optional": len(rows),
            "reference_realization_images": 2 * len(rows),
            "combined_reference_images": len(rows),
            "reference_16spp_pass_count": 32 * len(rows),
            "input_color_and_guide_outputs": 4 * len(rows),
            "primary_inference_configurations": len(configuration_ids),
            "timing_process_repetitions": int(streaming_config["process_repetitions"])
        },
        "primary_configuration_ids": configuration_ids,
        "analysis_protocol": analysis_config,
        "frame_ids": frame_ids,
        "units": rows,
    }


def audit_plan(plan_path: Path) -> dict[str, Any]:

    def pfm_values(path: Path) -> np.ndarray:
        width, height, dtype, offset = parse_pfm_header(path)
        return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(height, width, 3))[::-1].copy()

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    checked_dataset_manifests: set[str] = set()
    dataset_root = str(plan.get("dataset_root", "runs/benchmark/datasets"))
    output_root = (ROOT / dataset_root).resolve()

    if not output_root.is_relative_to((ROOT / "runs").resolve()):
        raise ValueError(f"Render plan dataset output escaped runs/: {output_root}")

    expected_frames = list(map(int, plan["frame_ids"]))

    for unit in plan["units"]:
        for role, spec in (
                ("input_raw", unit["input"]["raw_capture_exr"]),
                ("input_normalized", unit["input"]["normalized_pfm"]),
                ("reference_a_raw", {"image": unit["reference"]["realization_a"]["raw_capture_exr"]}),
                ("reference_b_raw", {"image": unit["reference"]["realization_b"]["raw_capture_exr"]}),
                ("reference_a", {"image": unit["reference"]["realization_a"]["normalized_pfm"]}),
                ("reference_b", {"image": unit["reference"]["realization_b"]["normalized_pfm"]}),
                ("reference_combined", {"image": unit["reference"]["combined"]["path"]})
        ):
            values = spec.values() if isinstance(spec, dict) else (spec,)

            for value in values:
                path = ROOT / str(value)
                checked += 1

                if not path.is_file():
                    missing.append(str(path.relative_to(ROOT)))

        dataset_id = str(unit["trajectory_id"])

        if dataset_id in checked_dataset_manifests:
            continue

        checked_dataset_manifests.add(dataset_id)
        dataset_dir = output_root / dataset_id
        manifest_path, complete_path = dataset_dir / "input_manifest.json", dataset_dir / "generation_complete.json"

        for required in (manifest_path, complete_path):
            checked += 1

            if not required.is_file():
                missing.append(str(required.relative_to(ROOT)))

        if not manifest_path.is_file() or not complete_path.is_file():
            continue

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            complete = json.loads(complete_path.read_text(encoding="utf-8"))

            if (complete.get("status") != "COMPLETE"
                or complete.get("input_manifest_sha256") != sha256_file(manifest_path)
                or manifest.get("dataset_id") != dataset_id
                or manifest.get("resolution") != [960, 540]
                or sorted(map(int, manifest.get("frames", {}).keys())) != expected_frames):
                mismatched.append(f"dataset manifest/completion metadata: {dataset_id}")

            provenance = manifest.get("reference_provenance", {})

            if provenance.get("aov_alignment_verified") is not True:
                mismatched.append(f"albedo/normal guide alignment was not recorded as verified: {dataset_id}")

            alignment = provenance.get("aov_alignment_records", [])
            observed_alignment_keys = {(int(row.get("frame", -1)), str(row.get("aov")), str(row.get("batch")))
                                       for row in alignment}
            expected_alignment_keys = {(frame, role, batch) for frame in expected_frames
                                       for role in ("albedo", "normal") for batch in ("batch_a", "batch_b")}

            if observed_alignment_keys != expected_alignment_keys or len(alignment) != len(expected_alignment_keys):
                mismatched.append(f"incomplete or duplicate guide-alignment records: {dataset_id}")

            for artifact, digest in complete.get("artifact_sha256", {}).items():
                path = Path(artifact)
                checked += 1

                if not path.is_file():
                    missing.append(str(path))
                elif sha256_file(path) != digest:
                    mismatched.append(str(path))

            for frame_value in expected_frames:
                frame = int(frame_value)
                record = manifest["frames"][str(frame)]

                for role in ("color", "albedo", "normal", "reference"):
                    output = record["outputs"][role]
                    path = Path(output["path"])
                    info = validate_pfm(path, 960, 540)

                    if info["sha256"] != output["sha256"]:
                        mismatched.append(f"PFM hash: {path}")

                ref_a_path = dataset_dir / "references/reference_A_256spp" / f"frame{frame:04d}.pfm"
                ref_b_path = dataset_dir / "references/reference_B_256spp" / f"frame{frame:04d}.pfm"
                combined_path = Path(record["outputs"]["reference"]["path"])

                for path in (ref_a_path, ref_b_path):
                    checked += 1

                    if not path.is_file():
                        missing.append(str(path.relative_to(ROOT)))
                    else:
                        validate_pfm(path, 960, 540)

                if ref_a_path.is_file() and ref_b_path.is_file() and combined_path.is_file():
                    a, b, combined = pfm_values(ref_a_path), pfm_values(ref_b_path), pfm_values(combined_path)
                    expected_mean = ((a.astype(np.float64) + b.astype(np.float64)) * 0.5).astype(np.float32)

                    if not np.array_equal(expected_mean, combined):
                        mismatched.append(f"linear reference mean mismatch: {dataset_id}/f{frame}")

                motion = record["motion_vector"]
                motion_path = Path(motion["path"])

                if not motion_path.is_file() or sha256_file(motion_path) != motion["sha256"]:
                    mismatched.append(f"motion vector: {motion_path}")
                else:
                    motion_array = read_exr(motion_path)

                    if motion_array.shape[:2] != (540, 960) or not np.isfinite(motion_array).all():
                        mismatched.append(f"motion vector shape/finite: {motion_path}")

                for role, path_text in record.get("source_file_paths", {}).items():
                    if role not in {"color", "albedo", "normal", "motion"}:
                        mismatched.append(f"unexpected source AOV role: {dataset_id}/f{frame}/{role}")
                        continue

                    source_path = Path(path_text)

                    if source_path.is_file():
                        source_array = read_exr_raw(source_path, 960, 540)

                        if not np.isfinite(source_array).all():
                            mismatched.append(f"non-finite source AOV: {dataset_id}/f{frame}/{role}")

                if set(record.get("source_file_paths", {})) != {"color", "albedo", "normal", "motion"}:
                    mismatched.append(f"source AOV inventory is incomplete: {dataset_id}/f{frame}")

            for row in alignment:
                frame, role, batch = int(row["frame"]), str(row["aov"]), str(row["batch"])
                guide_path = Path(row["reference_guide_path"])
                record = manifest["frames"][str(frame)]
                source_path = Path(record["source_file_paths"][role])

                if (not guide_path.is_file() or sha256_file(guide_path) != row.get("reference_guide_sha256")
                    or sha256_file(source_path) != row.get("input_sha256")):
                    mismatched.append(f"guide alignment source hash: {dataset_id}/f{frame}/{role}/{batch}")
                elif not np.array_equal(read_exr_raw(source_path, 960, 540), read_exr_raw(guide_path, 960, 540)):
                    mismatched.append(f"guide pixel alignment: {dataset_id}/f{frame}/{role}/{batch}")

                ref_record = record["reference"]
                samples_a = set(map(int, ref_record["sample_ranges"]["batch_a"]))
                samples_b = set(map(int, ref_record["sample_ranges"]["batch_b"]))

                if (len(samples_a) != 16 or len(samples_b) != 16 or samples_a & samples_b
                    or int(ref_record["samples_per_pixel"]) != 512):
                    mismatched.append(f"reference SPP/sample ranges: {dataset_id}/f{frame}")

                camera = manifest["reference_provenance"].get("camera_motion", {})
                lighting = manifest["reference_provenance"].get("lighting_change", {})

                if not camera or not lighting:
                    mismatched.append(f"camera/lighting provenance absent: {dataset_id}/f{frame}")

                for role, path_text in record.get("source_file_paths", {}).items():
                    source_path = Path(path_text)
                    checked += 1

                    if not source_path.is_file() or sha256_file(source_path) != record["source_files_sha256"].get(role):
                        mismatched.append(f"source AOV provenance: {dataset_id}/f{frame}/{role}")

                checked += 1
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            mismatched.append(f"dataset audit exception {dataset_id}: {type(exc).__name__}: {exc}")

    status = "COMPLETE" if not missing and not mismatched else "INCOMPLETE_OR_INVALID"
    return {
        "schema": "scene_expansion_12_artifact_audit_v1", "status": status,
        "plan_sha256": sha256_file(plan_path), "files_checked": checked, "missing": missing,
        "hash_mismatches": mismatched
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan_cmd = sub.add_parser("write-plan")
    plan_cmd.add_argument("--output", type=Path, default=OUTPUT)
    audit_cmd = sub.add_parser("audit")
    audit_cmd.add_argument("--plan", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    if args.action == "write-plan":
        result = build_plan()
        args.output.parent.mkdir(parents=True, exist_ok=True)

        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print(
            json.dumps(
                {"status": result["status"], "counts": result["counts"], "output": str(args.output)},
                indent=2,
            ),
        )
        return 0

    result = audit_plan(args.plan.resolve(strict=True))

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
