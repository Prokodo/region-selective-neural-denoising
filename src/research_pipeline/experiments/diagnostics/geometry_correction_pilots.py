import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from ...data.generation import capture_one_seed
from ...core.io import atomic_write_json, sha256_file


VARIANTS = {
    "DynamicOcclusion": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 0.16, "cut_frame": 32},
            {"sequence": "step", "start_frame": 32, "after_multiplier": 2.0}
        ),
        "pan": (
            {"sequence": "lateral_pan", "amplitude_m": 0.16, "period_frames": 80},
            {"sequence": "step", "start_frame": 32, "after_multiplier": 2.0}
        ),
    },
    "GlossyMaterials": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 0.12, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {"sequence": "lateral_pan", "amplitude_m": 0.08, "period_frames": 80},
            {"sequence": "static"},
        ),
    },
    "HFGeometry": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 0.12, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {"sequence": "lateral_pan", "amplitude_m": 0.08, "period_frames": 80},
            {"sequence": "static"},
        ),
    },
    "IrregularAtrium": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 1.35, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {
                "sequence": "lateral_pan",
                "amplitude_m": 0.38,
                "start_frame": 24,
                "period_frames": 80,
            },
            {"sequence": "static"},
        ),
    },
    "ReflectiveTransitHall": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 1.45, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {
                "sequence": "lateral_pan",
                "amplitude_m": 0.42,
                "start_frame": 24,
                "period_frames": 80,
            },
            {"sequence": "static"},
        ),
    },
    "FiligreeWorkshop": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 1.1, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {
                "sequence": "lateral_pan",
                "amplitude_m": 0.32,
                "start_frame": 24,
                "period_frames": 80,
            },
            {"sequence": "static"},
        ),
    },
    "LayeredMesaVista": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 2.2, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {
                "sequence": "lateral_pan",
                "amplitude_m": 0.62,
                "start_frame": 24,
                "period_frames": 80,
            },
            {"sequence": "static"},
        ),
    },
    "ChiaroscuroStudio": {
        "cut": (
            {"sequence": "camera_cut", "amplitude_m": 1.3, "cut_frame": 32},
            {"sequence": "static"},
        ),
        "pan": (
            {
                "sequence": "lateral_pan",
                "amplitude_m": 0.36,
                "start_frame": 24,
                "period_frames": 80,
            },
            {"sequence": "static"},
        ),
    },
}
VARIANT_SCENE_FILES = {
    "DynamicOcclusion": "dynamic_occlusion.pyscene",
    "GlossyMaterials": "glossy_materials.pyscene",
    "HFGeometry": "hf_geometry.pyscene",
    "IrregularAtrium": "irregular_atrium.pyscene",
    "ReflectiveTransitHall": "reflective_transit_hall.pyscene",
    "FiligreeWorkshop": "filigree_workshop.pyscene",
    "LayeredMesaVista": "layered_mesa_vista.pyscene",
    "ChiaroscuroStudio": "chiaroscuro_studio.pyscene",
}


def main() -> None:
    root = ROOT / "runs/scene_expansion_12/geometry_correction/pilots/attempt_002"
    root.mkdir(parents=True, exist_ok=True)
    mogwai = ROOT / "vendor/Falcor/build/windows-vs2022/bin/Release/Mogwai.exe"
    runtime = mogwai.parent
    native_script = ROOT / "src/research_pipeline/data/falcor_capture.py"

    if not mogwai.is_file() or not native_script.is_file():
        raise FileNotFoundError("Existing Falcor Release runtime/capture script not found")

    manifest_path = root / "geometry_v2_runtime_pilot_manifest.json"

    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite a previous pilot manifest: {manifest_path}")

    rows: list[dict] = []

    for index, (scene_id, trajectories) in enumerate(VARIANTS.items()):
        scene_path = ROOT / "datasets/scenes" / VARIANT_SCENE_FILES[scene_id]

        if not scene_path.is_file():
            raise FileNotFoundError(scene_path)

        for seq_index, (sequence_id, (camera_motion, lighting_change)) in enumerate(trajectories.items()):
            dataset_id = f"{scene_id.lower()}_geometry_v2_{sequence_id}_input_pilot_attempt002"
            output_dir = root / dataset_id
            job = {
                "dataset_id": dataset_id,
                "run_id": f"{dataset_id}_f33_f39_1spp",
                "output_dir": str(output_dir),
                "samples_per_pixel_per_seed": 1,
                "mogwai_executable": str(mogwai),
                "record_scene_expansion_frame_trace": True,
                "allow_noncontiguous_frames": True,
                "native_timeout_seconds": 900,
            }
            source_capture = {
                "camera_motion": camera_motion,
                "lighting_change": lighting_change,
                "clock": {"framerate_hz": 60, "time_scale": 1.0},
                "scene_animation_enabled": False,
                "scene_animation_usda": None,
                "reference_animation_usda": None,
            }
            seed = 20261116 + index * 10 + seq_index
            record = {
                "scene_id": scene_id,
                "scene_variant": "geometry_v2_candidate",
                "scene_path": str(scene_path.relative_to(ROOT).as_posix()),
                "scene_sha256": sha256_file(scene_path),
                "trajectory_id": sequence_id,
                "frames": [33, 39],
                "resolution": [960, 540],
                "seed": seed,
                "spp": 1,
                "is_study_data": False,
                "camera_motion": camera_motion,
                "lighting_change": lighting_change,
            }

            try:
                result = capture_one_seed(
                    job,
                    seed,
                    True,
                    source_capture,
                    scene_path,
                    runtime,
                    native_script,
                    [33, 39],
                    960,
                    540,
                    capture_role="denoiser_input",
                    capture_group="two_frame_geometry_pilot_1spp_not_study_data",
                    optix_capture=False,
                )
                record.update({"status": "CAPTURED_DIAGNOSTIC_ONLY", "capture": result})
            except Exception as exc:
                record.update({
                    "status": "FAILED_DIAGNOSTIC",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "output_dir": str(output_dir.resolve()),
                })

            rows.append(record)

            atomic_write_json(
                manifest_path,
                {
                    "schema": "geometry_v2_runtime_pilot_manifest_v1",
                    "experiment_id": "scene_geometry_correction_20261116",
                    "purpose": (
                        "Two-frame 16-SPP visual/AOV and trajectory pilot only; "
                        "not study data."
                    ),
                    "records": rows,
                },
            )

            if record["status"] != "CAPTURED_DIAGNOSTIC_ONLY":
                # A native/device failure should be diagnosed before another
                # scene is launched; do not cascade retries through the GPU.
                return


if __name__ == "__main__":
    main()
