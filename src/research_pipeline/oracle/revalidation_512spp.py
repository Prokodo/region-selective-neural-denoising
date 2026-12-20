import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..denoising.oidn_capi import oidn_implementation_record, resolve_oidn_binary_dir

from ..publication.paths import resolve_packet_path


ROOT = Path(__file__).resolve().parents[3]
EXP_ID = "oracle_revalidation_512spp_20261114"
OUT = ROOT / "runs/reference_512spp" / EXP_ID
REFEXP = ROOT / "results/reference_512spp"
MAP_PATH = OUT / "original_cache_state_reference_coverage.csv"
ROLE_IDS = {"combined": "reference_combined_512spp", "a": "reference_A_256spp", "b": "reference_B_256spp"}
QUALITY_TEMPLATE_ROOT = ROOT / "results/oracle/manifests/quality_limit_validation"


def digest(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def stable_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
    ).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        if not rows:
            f.write("")
            return

        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def reference_variants(
    dataset_id: str,
    frames: list[int],
    frame_map: dict,
    reference_root: Path,
) -> list[dict]:
    variants = [
        (ROLE_IDS["combined"], "combined_pathtracer_average", 512, "combined"),
        (ROLE_IDS["a"], "pathtracer_batch_A", 256, "a"),
        (ROLE_IDS["b"], "pathtracer_batch_B", 256, "b"),
    ]
    result = []

    for variant_id, kind, spp, field in variants:
        frows = {}

        for frame in frames:
            item = frame_map["datasets"][dataset_id][str(frame)]
            name = {
                "combined": "reference_combined_512spp.pfm",
                "a": "reference_A_256spp.pfm", "b": "reference_B_256spp.pfm"
            }[field]
            path = reference_root / item["state_id"] / name

            if not path.is_file():
                raise FileNotFoundError(path)

            actual_hash = digest(path)
            expected_hash = item["reference_sha256"] if field == "combined" else None

            if expected_hash and actual_hash != expected_hash:
                raise ValueError(f"Combined reference hash mismatch: {path}")

            frows[str(frame)] = {"path": str(path.resolve()), "sha256": actual_hash}

        result.append(
            {"id": variant_id, "kind": kind, "format": "pfm", "samples_per_pixel": spp, "frames": frows},
        )

    return result


def source_templates() -> dict[str, Path]:
    expected = {
        "arcade_camera_cut_independent_128spp", "arcade_lateral_pan_independent_128spp",
        "bunny_camera_cut_independent_128spp", "bunny_lateral_pan_independent_128spp",
        "cornell_box_camera_cut_independent_128spp", "cornell_box_lateral_pan_independent_128spp",
    }

    result = {}

    for dataset_id in sorted(expected):
        relative = f"oracle/manifests/quality_limit_validation/{dataset_id}"
        job_path = resolve_packet_path(f"{relative}/job.json")
        summary_path = resolve_packet_path(f"{relative}/summary.json")
        job = load_json(job_path)
        summary = load_json(summary_path)

        if (job.get("dataset_id") != dataset_id or summary.get("dataset_id") != dataset_id
            or summary.get("status") != "COMPLETE"):
            raise RuntimeError(f"Invalid distributed quality-limit template: {dataset_id}")

        result[dataset_id] = job_path

    return result


def prepare(reference_root: Path, input_root: Path, motion_vector_pattern: str) -> dict:
    templates = source_templates()
    OUT.mkdir(parents=True, exist_ok=True)
    reference_root = reference_root.expanduser().resolve(strict=True)
    input_root = input_root.expanduser().resolve(strict=True)
    coverage = read_rows(MAP_PATH)

    if len(coverage) != 270 or any(r["reference_files_present_and_verified"] != "True" for r in coverage):
        raise RuntimeError("Original 270-state-to-512-SPP reference coverage is incomplete")

    for row in coverage:
        for path_key, hash_key in (
                ("reference_combined_path", "reference_combined_actual_sha256"),
                ("reference_a_path", "reference_a_sha256"),
                ("reference_b_path", "reference_b_sha256"),
        ):
            path = Path(row[path_key]).resolve(strict=True)

            if not path.is_relative_to(reference_root):
                raise ValueError(f"Coverage map references a file outside the supplied reference root: {path}")

            if digest(path) != row[hash_key]:
                raise ValueError(f"Coverage map reference hash changed: {path}")

    frame_map = load_json(REFEXP / "manifests/reference_frame_map.json")
    worker = ROOT / "src/research_pipeline/workers/candidate_coverage.py"
    worker_sha = digest(worker)
    job_paths = []

    for dataset_id, template_path in sorted(templates.items()):
        template = load_json(template_path)
        job = dict(template)
        job["input_dir"] = str((input_root / dataset_id / "inputs").resolve())
        job["motion_vector_pattern"] = str(Path(motion_vector_pattern).expanduser())
        job.pop("existing_runner", None)
        job["oidn_implementation"] = oidn_implementation_record()
        job["binary_dir"] = str(resolve_oidn_binary_dir(None, ROOT))
        job["reference_variants"] = reference_variants(
            dataset_id, list(map(int, job["frames"])), frame_map, reference_root
        )
        job["reference_roles"] = ROLE_IDS
        job["reference_kind"] = "two 256-SPP batches, combined 512 nominal SPP"
        job["mode"] = "quality_limit_validation"
        job["design_fingerprint"] = stable_hash({
            "experiment_id": EXP_ID,
            "source_dataset": dataset_id,
            "source_job_sha256": digest(template_path),
            "reference_frame_map_sha256": digest(REFEXP / "manifests/reference_frame_map.json"),
            "worker_sha256": worker_sha,
            "reference_roles": ROLE_IDS,
            "candidate_sets_by_halo": job["candidate_sets_by_halo"],
            "policy": "original source methods, unchanged model checkpoint; all quality outcomes scored against 512/256 references",
        })
        job_dir = OUT / "quality_grid" / dataset_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job["out_dir"] = str((job_dir / "outputs").resolve())
        job["out_path"] = str((job_dir / "summary.json").resolve())
        job_path = job_dir / "job.json"

        job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        job_paths.append({
            "dataset_id": dataset_id, "job_path": str(job_path.resolve()),
            "job_sha256": digest(job_path), "source_job_path": str(template_path.resolve()),
            "source_job_sha256": digest(template_path), "out_path": job["out_path"]
        })

    plan = {
        "schema": "oracle512_grid_plan_v1", "experiment_id": EXP_ID,
        "external_inputs": {
            "reference_root": str(reference_root),
            "input_root": str(input_root),
            "motion_vector_pattern": str(Path(motion_vector_pattern).expanduser()),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_experiment_id": "denoising_independent_pilot_79f6192b19f8",
        "reference_experiment_id": "denoising_reference_revalidation_20261113",
        "source_cache_state_records": 270, "source_matched_selection_rows": 58320,
        "reference_coverage_rows": 270, "reference_coverage_gaps": 0,
        "unique_dataset_frame_input_states": 90, "unique_reference_camera_views_used": 51,
        "regional_oidn_outputs_to_compute": 6480,
        "fullrun_oidn_frame_outputs_to_compute": 90,
        "reference_images_rebuilt": 0,
        "reference_variants": {"reference_combined_512spp": 512, "reference_A_256spp": 256, "reference_B_256spp": 256},
        "grid_dimensions": {"cache_state": 270, "reference": 3, "candidate_set": 3, "K": 3, "selection_source": 8},
        "matched_row_total": 58320,
        "originals_mutated": False, "timing_rerun": False,
        "worker_sha256": worker_sha,
        "jobs": job_paths,
        "status": "PREPARED",
    }
    plan_path = OUT / "oracle512_grid_plan.json"
    plan["plan_sha256"] = stable_hash(plan)

    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


def valid_completed_job(job_path: Path) -> tuple[bool, str]:
    job = load_json(job_path)
    summary_path = Path(job["out_path"])

    if not summary_path.is_file():
        return False, "no summary"

    summary = load_json(summary_path)

    if summary.get("status") != "COMPLETE" or summary.get("design_fingerprint") != job["design_fingerprint"]:
        return False, "summary status/fingerprint mismatch"

    if summary.get("cache_state_hashes_valid") is not True:
        return False, "cache reconstruction was not validated"

    for path_s, expected in summary.get("artifact_sha256", {}).items():
        path = Path(path_s)

        if not path.is_file() or digest(path) != expected:
            return False, f"artifact hash mismatch: {path}"

    required = {
        "quality_limit_state_metrics.csv", "quality_limit_region_metrics.csv",
        "quality_limit_halo_region_comparison.csv", "quality_limit_reference_integrity.csv"
    }
    names = {Path(p).name for p in summary.get("saved_outputs", [])}

    if not required.issubset(names):
        return False, "required output CSV missing"

    return True, "COMPLETE_HASH_VALIDATED"


def run(reference_root: Path | None = None, input_root: Path | None = None,
        motion_vector_pattern: str | None = None) -> dict:
    plan_path = OUT / "oracle512_grid_plan.json"

    if plan_path.is_file():
        plan = load_json(plan_path)

        if not isinstance(plan.get("external_inputs"), dict):
            raise RuntimeError(
                "Historical oracle checkpoint lacks explicit external-input identities; start a new experiment ID",
            )
    else:
        if reference_root is None or input_root is None or motion_vector_pattern is None:
            raise ValueError("Preparing a new grid requires explicit reference, input, and motion-vector paths")

        plan = prepare(reference_root, input_root, motion_vector_pattern)

    worker = ROOT / "src/research_pipeline/workers/candidate_coverage.py"
    state_path = OUT / "run_state.json"
    state = load_json(state_path) if state_path.is_file() else {"experiment_id": EXP_ID, "jobs": {}}
    failures = []

    for record in plan["jobs"]:
        dataset_id = record["dataset_id"]
        job_path = Path(record["job_path"])

        if digest(job_path) != record["job_sha256"]:
            raise RuntimeError(f"Prepared job changed after lock: {job_path}")

        valid, reason = valid_completed_job(job_path)

        if valid:
            state["jobs"][dataset_id] = {"status": "COMPLETE", "validation": reason, "summary_path": load_json(job_path)["out_path"]}

            state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            continue

        job = load_json(job_path)
        job_dir = job_path.parent
        started = {
            "dataset_id": dataset_id, "started_utc": datetime.now(timezone.utc).isoformat(),
            "job_sha256": digest(job_path), "previous_checkpoint_status": reason
        }

        (job_dir / "started.json").write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8")
        outputs_dir = Path(job["out_dir"])
        outputs_dir.mkdir(parents=True, exist_ok=True)
        stdout_path, stderr_path = job_dir / "stdout.log", job_dir / "stderr.log"

        with stdout_path.open("w", encoding="utf-8") as out, stderr_path.open("w", encoding="utf-8") as err:
            proc = subprocess.run(
                [sys.executable, str(worker), "--job", str(job_path)],
                cwd=ROOT,
                stdout=out,
                stderr=err,
                check=False,
            )

        valid, validation = valid_completed_job(job_path)
        finished = {
            **started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_code": proc.returncode, "status": "COMPLETE" if proc.returncode == 0 and valid else "FAILED",
            "validation": validation, "stdout_sha256": digest(stdout_path),
            "stderr_sha256": digest(stderr_path)
        }

        (job_dir / "finished.json").write_text(json.dumps(finished, indent=2) + "\n", encoding="utf-8")
        state["jobs"][dataset_id] = finished

        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

        if proc.returncode != 0 or not valid:
            failures.append(finished)
            break

    state["status"] = "PARTIAL" if failures else (
        "COMPLETE" if len([x for x in state["jobs"].values() if x.get("status") == "COMPLETE"]) == 6 else "INCOMPLETE")
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    state["failures"] = failures

    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def parse_ids(value: str) -> list[int]:
    return sorted(int(x) for x in str(value or "").replace(",", ";").split(";") if x.strip())


def mse_after(
    base_mse: float,
    regions: dict[int, dict],
    selected: list[int],
    target_field: str,
    total_pixels: int,
) -> float:
    total = base_mse

    for rid in selected:
        row = regions[rid]
        target = 0.0 if target_field == "perfect" else float(row[target_field])
        total += int(row["area"]) * (target - float(row["reuse_region_MSE"])) / total_pixels

    tolerance = 1e-10 * max(1.0, abs(base_mse))

    if total < -tolerance:
        raise ValueError(f"Composite global MSE is negative: {total}")

    return max(0.0, total)


def target_field(target: str) -> str:
    return {"FullRUNPatch": "fullrun_region_MSE", "RegionalOIDN48": "run_region_MSE"}.get(
        target,
        "run_region_MSE",
    )


def aggregate() -> dict:
    state_paths, region_paths, halo_paths = [], [], []

    for job_record in load_json(OUT / "oracle512_grid_plan.json")["jobs"]:
        job = load_json(Path(job_record["job_path"]))
        valid, reason = valid_completed_job(Path(job_record["job_path"]))

        if not valid:
            raise RuntimeError(f"Cannot aggregate incomplete/invalid job {job_record['dataset_id']}: {reason}")

        summary = load_json(Path(job["out_path"]))
        paths = {Path(p).name: Path(p) for p in summary["saved_outputs"]}
        state_paths.append((job, paths["quality_limit_state_metrics.csv"]))
        region_paths.append((job, paths["quality_limit_region_metrics.csv"]))
        halo_paths.append((job, paths["quality_limit_halo_region_comparison.csv"]))

    matched_out = OUT / "tables/full_grid_matched_actions_512spp.csv"
    cross_out = OUT / "tables/cross_reference_oracle_512spp.csv"
    fpmodel_dir = OUT / "models/legacy_policy_fixed"
    fpmodel_dir.mkdir(parents=True, exist_ok=True)
    output_rows = []
    cross_rows = []
    per_trajectory = []
    all_identity_residuals = []
    total_state_contexts = 0
    source_rows_expected = 58320

    for job, state_path in state_paths:
        ds, scene, seq = job["dataset_id"], job["scene_id"], job["sequence_id"]
        width, height = map(int, job["resolution"])
        pixels = width * height
        # Read only this sequence's regional and policy metrics to bound memory.
        region_csv = next(p for j, p in region_paths if j["dataset_id"] == ds)
        state_rows = read_rows(state_path)
        region_rows = read_rows(region_csv)
        state_lookup = {}

        for row in state_rows:
            if row["policy"] in {"Random", "AlwaysReuse"}:
                continue

            key = (
                row["state_schedule"], row["state_sha256"], int(row["frame"]),
                row["reference_variant"], row["halo_each_side_pixels"], row["coverage_set"],
                int(row["budget_regions"]), row["policy"]
            )

            if key in state_lookup:
                raise RuntimeError(f"Duplicate state-metric key: {key}")

            state_lookup[key] = row

        region_lookup: dict[tuple, dict[int, dict]] = defaultdict(dict)

        for row in region_rows:
            key = (
                row["state_schedule"], row["state_sha256"], int(row["frame"]),
                row["reference_variant"], row["halo_each_side_pixels"], row["coverage_set"]
            )
            region_id = int(row["region_id"])
            region_lookup[key][region_id] = {**row, "area": int(row["core_width"]) * int(row["core_height"])}

        frames = sorted({int(r["frame"]) for r in state_rows})
        refs = sorted({r["reference_variant"] for r in state_rows})
        schedules = sorted({r["state_schedule"] for r in state_rows})
        sets = sorted({r["coverage_set"] for r in state_rows})
        budgets = sorted({int(r["budget_regions"]) for r in state_rows})

        if (
            set(refs) != set(ROLE_IDS.values())
            or len(frames) != 15
            or len(schedules) != 3
            or len(sets) != 3
            or set(budgets) != {1, 4, 8}
        ):
            raise RuntimeError(
                f"Unexpected quality grid dimensions for {ds}: {refs}, {len(frames)}, {schedules}, {sets}, {budgets}",
            )

        frame_schedule_hash = {}

        for row in state_rows:
            key = (row["state_schedule"], int(row["frame"]))
            value = row["state_sha256"]

            if key in frame_schedule_hash and frame_schedule_hash[key] != value:
                raise RuntimeError(f"Conflicting cache hash for {ds}/{key}")

            frame_schedule_hash[key] = value

        expected_contexts = len(frames) * len(refs) * len(schedules) * len(sets) * len(budgets)
        total_state_contexts += expected_contexts
        sequence_rows = 0

        for schedule in schedules:
            for frame in frames:
                for ref in refs:
                    for coverage in sets:
                        for budget in budgets:
                            state_hash = frame_schedule_hash[(schedule, frame)]
                            key48 = (
                                schedule, state_hash,
                                frame, ref, "48", coverage
                            )
                            key96 = (*key48[:4], "96", coverage)
                            regions48 = region_lookup.get(key48, {})
                            regions96 = region_lookup.get(key96, {})

                            if not regions48 or set(regions48) != set(regions96):
                                raise RuntimeError(f"Region core coverage mismatch for {ds}/{schedule}/{frame}/{ref}/{coverage}")

                            if any(regions48[r]["area"] != regions96[r]["area"] for r in regions48):
                                raise RuntimeError("Halo variants changed output core areas")
                            # Confirm direct FullRUN core errors independently of halo-specific outputs.
                            if any(row.get("fullrun_region_MSE") in (None, "") for row in regions48.values()):
                                raise RuntimeError("Direct FullRUN core metric is missing")

                            base_key = (schedule, key48[1], frame, ref, "48", coverage, budget, "AgeMotion")
                            base = state_lookup.get(base_key)

                            if base is None:
                                raise RuntimeError(f"Missing AgeMotion anchor {base_key}")

                            reuse = float(base["E_REUSE_MSE"])
                            fullrun = float(base["E_FULLRUN_MSE"])

                            def oracle(
                                target: str,
                                source_regions: dict[int, dict],
                                field: str,
                            ) -> list[int]:
                                gain = {}

                                for rid, r in source_regions.items():
                                    target_mse = 0.0 if target == "PerfectRepair" else float(r[field])
                                    gain[rid] = (float(r["reuse_region_MSE"]) - target_mse) * int(r["area"]) / pixels

                                return [rid for rid in sorted(gain, key=lambda x: (-gain[x], x))
                                        if gain[rid] > 0.0][:budget]

                            selections = {
                                "PerfectRepairOracle": oracle("PerfectRepair", regions48, "reuse_region_MSE"),
                                "FullRUNPatchOracle": oracle("FullRUNPatch", regions48, "fullrun_region_MSE"),
                                "RegionalOIDN48Oracle": oracle("RegionalOIDN48", regions48, "run_region_MSE"),
                                "RegionalOIDN96Oracle": oracle("RegionalOIDN96", regions96, "run_region_MSE"),
                            }
                            policy_halo_matches = {}

                            for policy in ("Age", "Motion", "AgeMotion", "FeaturePredictor"):
                                row48 = state_lookup.get((schedule, key48[1], frame, ref, "48", coverage, budget, policy))
                                row96 = state_lookup.get((schedule, key48[1], frame, ref, "96", coverage, budget, policy))

                                if row48 is None or row96 is None:
                                    raise RuntimeError(f"Missing online policy selection {policy}/{ds}/{schedule}/{frame}")

                                selections[policy] = parse_ids(row48["selected_region_ids"])
                                policy_halo_matches[policy] = set(selections[policy]) == set(parse_ids(row96["selected_region_ids"]))

                            evaluated_by_source = {}

                            for source, selected in selections.items():
                                if len(selected) != len(set(selected)) or not set(selected).issubset(regions48):
                                    raise RuntimeError(f"Invalid source selection {source}: {selected}")

                                e_perfect = mse_after(reuse, regions48, selected, "perfect", pixels)
                                e_fullpatch = mse_after(reuse, regions48, selected, "fullrun_region_MSE", pixels)
                                e_reg48 = mse_after(reuse, regions48, selected, "run_region_MSE", pixels)
                                e_reg96 = mse_after(reuse, regions96, selected, "run_region_MSE", pixels)
                                dd = e_fullpatch - e_perfect
                                dr48 = e_reg48 - e_fullpatch
                                dr96 = e_reg96 - e_fullpatch
                                dt48, dt96 = e_reg48 - e_perfect, e_reg96 - e_perfect
                                identity48 = abs(dt48 - dd - dr48)
                                identity96 = abs(dt96 - dd - dr96)
                                all_identity_residuals.extend((identity48, identity96))

                                if max(identity48, identity96) > 1e-9 * max(1.0, abs(reuse)):
                                    raise RuntimeError(f"Fixed-action decomposition failed: {source}/{key48}")

                                regional_oracle_error = mse_after(reuse, regions48, selections["RegionalOIDN48Oracle"], "run_region_MSE", pixels)
                                record = {
                                    "dataset_id": ds, "scene_id": scene, "sequence_id": seq,
                                    "state_schedule": schedule, "state_sha256": key48[1], "frame": frame,
                                    "reference_variant": ref, "reference_nominal_spp":
                                        512 if ref == ROLE_IDS["combined"] else 256,
                                    "coverage_set": coverage, "budget_regions": budget,
                                    "selection_source": source,
                                    "selected_region_ids": ";".join(map(str, selected)),
                                    "selected_region_count": len(selected),
                                    "candidate_region_count": len(regions48),
                                    "selected_output_pixels": sum(int(regions48[r]["area"]) for r in selected),
                                    "validity": "VALIDATED_REFERENCE",
                                    "policy_selection_same_at_both_halos": policy_halo_matches.get(source, "NA_ORACLE_RESELECTED"),
                                    "E_REUSE_MSE": reuse, "E_FULLRUN_MSE": fullrun,
                                    "E_PERFECT_MSE": e_perfect, "E_FULLPATCH_MSE": e_fullpatch,
                                    "E_REGIONAL_48_MSE": e_reg48, "E_REGIONAL_96_MSE": e_reg96,
                                    "D_DENOISER": dd, "D_REGIONAL_48": dr48, "D_REGIONAL_96": dr96,
                                    "D_TOTAL_48": dt48, "D_TOTAL_96": dt96,
                                    "D_REGIONAL_48_MINUS_96": e_reg48 - e_reg96,
                                    "identity_residual_48": identity48,
                                    "identity_residual_96": identity96,
                                    "oracle_gain_48_MSE": reuse - regional_oracle_error,
                                    "policy_gain_48_MSE": reuse - e_reg48,
                                    "policy_regret_vs_512_oracle_48_MSE": e_reg48 - regional_oracle_error,
                                    "fullrun_policy_gain_MSE": reuse - e_fullpatch,
                                }
                                evaluated_by_source[source] = record

                            # Emit the eight source actions exactly once per factorial cell.
                            for source in selections:
                                output_rows.append(evaluated_by_source[source])

                            sequence_rows += len(selections)

                            # Cross-reference regional-oracle transfer A->B and B->A.
                            # Run once per action budget/coverage/cache state, from the combined-ref outer cell.
                            if ref == ROLE_IDS["combined"]:
                                for src_ref, eval_ref in (
                                        (ROLE_IDS["a"], ROLE_IDS["b"]),
                                        (ROLE_IDS["b"], ROLE_IDS["a"])
                                ):
                                    src_key = (schedule, state_hash, frame, src_ref, "48", coverage)
                                    eval_key = (schedule, state_hash, frame, eval_ref, "48", coverage)
                                    src_regions = region_lookup[src_key]
                                    eval_regions = region_lookup[eval_key]
                                    local_eval_base = state_lookup[(
                                        schedule, state_hash, frame, eval_ref,
                                        "48", coverage, budget, "AgeMotion"
                                    )]
                                    src_action = oracle("RegionalOIDN48", src_regions, "run_region_MSE")
                                    eval_local_action = oracle("RegionalOIDN48", eval_regions, "run_region_MSE")
                                    eval_reuse = float(local_eval_base["E_REUSE_MSE"])
                                    transferred = mse_after(eval_reuse, eval_regions, src_action, "run_region_MSE", pixels)
                                    local_optimum = mse_after(eval_reuse, eval_regions, eval_local_action, "run_region_MSE", pixels)
                                    union = set(src_action) | set(eval_local_action)
                                    cross_rows.append({
                                        "dataset_id": ds, "scene_id": scene, "sequence_id": seq,
                                        "state_schedule": schedule, "state_sha256": state_hash, "frame": frame,
                                        "coverage_set": coverage, "budget_regions": budget,
                                        "selection_reference": src_ref, "evaluation_reference": eval_ref,
                                        "selected_region_ids": ";".join(map(str, src_action)),
                                        "evaluation_REUSE_MSE": eval_reuse,
                                        "transferred_regional_MSE": transferred,
                                        "evaluation_reference_local_oracle_MSE": local_optimum,
                                        "selection_regret_MSE": transferred - local_optimum,
                                        "gain_fraction_of_evaluation_REUSE":
                                            (eval_reuse - transferred) / eval_reuse if eval_reuse else None,
                                        "local_oracle_gain_fraction_of_evaluation_REUSE":
                                            (eval_reuse - local_optimum) / eval_reuse if eval_reuse else None,
                                        "selection_jaccard_vs_eval_local_oracle":
                                            (
                                                len(set(src_action) & set(eval_local_action)) / len(union)
                                            ) if union else 1.0,
                                    })
        # per sequence assert exact cell count: 15 frames x3 schedules x3 refs x3 sets x3 K x8 methods
        expected_seq_rows = 15 * 3 * 3 * 3 * 3 * 8

        if sequence_rows != expected_seq_rows:
            raise RuntimeError(f"{ds} matched rows {sequence_rows}, expected {expected_seq_rows}")
        # Preserve output checkpoint between trajectories.
        write_rows(matched_out, output_rows)
        write_rows(cross_out, cross_rows)
        per_trajectory.append({
            "dataset_id": ds, "scene_id": scene, "sequence_id": seq,
            "matched_rows": sequence_rows, "regional_metric_rows": len(region_rows),
            "state_metric_rows": len(state_rows),
            "max_fixed_action_identity_residual": max(all_identity_residuals, default=0.0)
        })

    if len(output_rows) != source_rows_expected:
        raise RuntimeError(f"Regenerated full grid has {len(output_rows)} rows, expected {source_rows_expected}")

    summary = {
        "schema": "oracle512_grid_aggregate_v1", "experiment_id": EXP_ID,
        "status": "COMPLETE", "matched_rows": len(output_rows),
        "cross_reference_rows": len(cross_rows),
        "unique_source_cache_states": 270, "unique_image_input_frames": 90,
        "unique_reference_camera_views_used": 51,
        "source_experiment_rows": source_rows_expected,
        "per_trajectory": per_trajectory,
        "max_fixed_action_identity_residual": max(all_identity_residuals, default=0.0),
        "matched_csv_sha256": digest(matched_out), "cross_reference_csv_sha256": digest(cross_out),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    (OUT / "oracle512_grid_aggregate.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "aggregate"])
    parser.add_argument("--reference-root", type=Path,
        help="External directory containing the reference PFM files, grouped by state ID.")
    parser.add_argument("--input-root", type=Path,
        help="External directory containing <dataset_id>/inputs for each source trajectory.")
    parser.add_argument("--motion-vector-pattern",
        help="Explicit EXR path pattern containing {frame} for motion vectors.")
    args = parser.parse_args()

    if args.command == "prepare":
        if args.reference_root is None or args.input_root is None or args.motion_vector_pattern is None:
            parser.error("prepare requires --reference-root, --input-root, and --motion-vector-pattern")

        print(
            json.dumps(prepare(args.reference_root, args.input_root, args.motion_vector_pattern), indent=2),
        )
    elif args.command == "run":
        print(json.dumps(run(args.reference_root, args.input_root, args.motion_vector_pattern), indent=2))
    else:
        print(json.dumps(aggregate(), indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
