import json
import math
import os
import sys
from pathlib import Path
from typing import Any, cast

from falcor import *


CFG_PATH = Path(os.environ["REGION_RESEARCH_FALCOR_CONFIG"]).resolve(strict=True)
CFG = json.loads(CFG_PATH.read_text(encoding="utf-8"))

m: Any = globals()["m"]
m.ui = bool(CFG.get("show_ui", False))
ROOT = Path(CFG["project_root"]).resolve(strict=True)
os.environ.setdefault("REGION_RESEARCH_PROJECT_ROOT", str(ROOT))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research_pipeline.data.scene_schedules import lighting_intensity_multiplier
from src.research_pipeline.data.scene_expansion_protocol import (
    callback_to_capture_file_frame,
    capture_file_to_callback_frame,
)
from ..core.io import sha256_file as _hash_file


RUN_ID = str(CFG["run_id"])
OUT = Path(CFG["output_dir"]).resolve()
RUN_DIR = Path(CFG["run_dir"]).resolve()
SCENE = Path(CFG["scene_path"]).resolve(strict=True)


def sha256(path: Path) -> str:
    return _hash_file(Path(path))


OUT.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)
frames = [int(value) for value in CFG["capture_frames"]]
allow_noncontiguous_frames = bool(CFG.get("allow_noncontiguous_frames", False))
accumulated_reference = cast(dict[str, Any] | None, CFG.get("accumulated_reference"))

scene_animation_asset = None
scene_animation_asset_sha256 = None
clock_cfg = CFG.get("clock", {}) or {}
scene_animation_enabled = bool(CFG.get("scene_animation_enabled", False))
animated_pose_freeze = bool(accumulated_reference and accumulated_reference.get("animated_pose_freeze"))
scene_animation_asset_value = (os.environ.get("REGION_RESEARCH_SCENE_ANIMATION_USDA") or CFG.get("scene_animation_usda"))

if scene_animation_asset_value:
    scene_animation_asset = Path(scene_animation_asset_value)

    if not scene_animation_asset.is_absolute():
        scene_animation_asset = ROOT / scene_animation_asset

    scene_animation_asset = scene_animation_asset.resolve(strict=True)
    scene_animation_asset_sha256 = sha256(scene_animation_asset)

if scene_animation_enabled and scene_animation_asset is None:
    raise ValueError("Animated scene captures must identify the imported USD animation asset for provenance")

frame_count_seed_capture = bool(CFG.get("capture_pathtracer_frame_count_seeds", False))
record_scene_expansion_frame_trace = bool(CFG.get("record_scene_expansion_frame_trace", False))
expected_callback_frames = (
    {capture_file_to_callback_frame(frame): frame for frame in frames}
    if record_scene_expansion_frame_trace
    else {}
)
callback_frame_trace: list[dict] = []
callback_trace_path = RUN_DIR / "scene_expansion_frame_trace.json"


def record_callback_frame(callback_frame: int, scene=None) -> None:
    if not record_scene_expansion_frame_trace or callback_frame not in expected_callback_frames:
        return

    record = cast(dict[str, Any], {
        "callback_frame": int(callback_frame),
        "capture_file_frame": callback_to_capture_file_frame(callback_frame),
    })

    if scene is not None:
        camera = scene.camera
        record["camera_position"] = [
            float(camera.position.x),
            float(camera.position.y),
            float(camera.position.z),
        ]
        record["camera_target"] = [
            float(camera.target.x),
            float(camera.target.y),
            float(camera.target.z),
        ]
        record["scene_animated"] = bool(scene.animated)
        record["animation_count"] = len(scene.animations)

    callback_frame_trace.append(record)
    tmp = callback_trace_path.with_suffix(".json.tmp")
    trace = json.dumps(
        {"schema": "scene_expansion_callback_trace_v1", "records": callback_frame_trace},
        sort_keys=True,
    )

    tmp.write_text(trace + "\n", encoding="utf-8")
    tmp.replace(callback_trace_path)


if not frames or frames != sorted(set(frames)):
    raise ValueError("capture_frames must be nonempty, unique, and ordered")

if not allow_noncontiguous_frames and frames != list(range(frames[0], frames[-1] + 1)):
    raise ValueError("capture_frames must be contiguous unless explicitly enabled")

if min(frames) < 2 and not (frame_count_seed_capture and bool(CFG.get("allow_initial_frame_capture", False))):
    raise ValueError("capture_frames must include at least two warm-up frames")

capture_role = str(CFG.get("capture_role", "independent_reference"))
optix_capture = bool(CFG.get("optix_capture", False))

if capture_role not in {"denoiser_input", "independent_reference"}:
    raise ValueError(f"Unsupported capture_role: {capture_role}")

if optix_capture and capture_role != "denoiser_input":
    raise ValueError("OptiX diagnostic output is permitted only alongside a 1-SPP denoiser input capture")

if capture_role == "independent_reference" and int(CFG["samples_per_pixel"]) < 2:
    raise ValueError("independent references require samples_per_pixel > 1")

if capture_role == "denoiser_input" and int(CFG["samples_per_pixel"]) != 1:
    raise ValueError("denoiser_input captures must use exactly one sample per pixel")

if accumulated_reference:
    if capture_role != "independent_reference":
        raise ValueError("Accumulated reference capture is valid only for independent-reference data")

    batch_frames = int(accumulated_reference["frames_per_batch"])
    frames_per_pose = int(accumulated_reference["frames_per_pose"])
    pose_frames = [int(value) for value in accumulated_reference["pose_frames"]]
    if batch_frames < 1 or frames_per_pose != batch_frames * 2 or not pose_frames:
        raise ValueError("Accumulated reference requires two equal batches per nonempty pose list")

    if animated_pose_freeze:
        warmup_frames = int(accumulated_reference["animated_pose_freeze"].get("warmup_frames", 2))
        if warmup_frames < 2 or batch_frames != 16:
            raise ValueError(
                "Animated reference pose freezing requires at least two settle frames and "
                "16-spp batches of 16 frames"
            )

        runtime_span = warmup_frames + 2 * batch_frames
        expected_capture_frames = [
            pose_index * runtime_span + warmup_frames + batch_frames
            for pose_index in range(len(pose_frames))
        ] + [
            pose_index * runtime_span + warmup_frames + 2 * batch_frames
            for pose_index in range(len(pose_frames))
        ]
    else:
        expected_capture_frames = [
            pose_index * frames_per_pose + batch_frames
            for pose_index in range(len(pose_frames))
        ] + [
            pose_index * frames_per_pose + frames_per_pose
            for pose_index in range(len(pose_frames))
        ]

    expected_capture_frames.sort()
    if frames != expected_capture_frames:
        raise ValueError("capture_frames do not match the two accumulated outputs per pose")

    if int(CFG["samples_per_pixel"]) != 16:
        raise ValueError("Accumulated PathTracer batches must use the supported maximum of 16 spp per frame")

if frame_count_seed_capture:
    if accumulated_reference or capture_role != "independent_reference":
        raise ValueError("Frame-count seed capture is a raw independent-reference mode without AccumulatePass")

    if int(CFG["samples_per_pixel"]) != 16 or CFG.get("frame_spp_schedule"):
        raise ValueError("Frame-count seed capture requires a fixed 16-spp PathTracer pass")

    if not bool(CFG.get("allow_initial_frame_capture", False)):
        raise ValueError("Frame-count seed capture must explicitly opt in to capturing frame zero")

m.loadScene(str(SCENE))
if m.scene is None:
    raise RuntimeError(f"Falcor could not load scene: {SCENE}")

scene = m.scene
if clock_cfg:
    framerate = int(clock_cfg.get("framerate_hz", 0))
    if framerate <= 0:
        raise ValueError("clock.framerate_hz must be a positive integer when provided")

    time_scale = float(clock_cfg.get("time_scale", 1.0))
    if not math.isfinite(time_scale) or time_scale <= 0:
        raise ValueError("clock.time_scale must be positive and finite")

    m.clock.framerate = framerate
    m.clock.timeScale = time_scale

if scene_animation_enabled:
    if not scene.animations:
        raise ValueError("scene_animation_enabled was requested but the loaded scene has no imported animations")

    scene.animated = True

if animated_pose_freeze:
    if not scene_animation_enabled:
        raise ValueError("animated_pose_freeze requires scene_animation_enabled")

    if not clock_cfg:
        raise ValueError("animated_pose_freeze requires a deterministic fixed-rate clock")

    if scene_animation_asset is None:
        raise ValueError("animated_pose_freeze requires the resolved reference-only USD animation asset")

graph = RenderGraph("IndependentHighSPPReference")
gbuffer = createPass("GBufferRT", {"samplePattern": "Halton", "sampleCount": 1, "useAlphaTest": True})
frame_spp_schedule = {
    int(key): int(value) for key, value in CFG.get("frame_spp_schedule", {}).items()
}

if any(frame not in frames or spp < 1 for frame, spp in frame_spp_schedule.items()):
    raise ValueError("frame_spp_schedule must contain positive SPP values only for captured frames")

if capture_role == "independent_reference" and any(spp > 16 for spp in frame_spp_schedule.values()):
    raise ValueError(
        "Falcor PathTracer supports at most 16 spp per frame; use accumulated 16-spp passes for higher SPP",
    )

if (
    capture_role == "independent_reference"
    and not accumulated_reference
    and not frame_count_seed_capture
    and int(CFG["samples_per_pixel"]) > 16
):
    raise ValueError(
        "Falcor PathTracer supports at most 16 spp per frame; use accumulated 16-spp passes for higher SPP",
    )

path_tracer_properties = {
    # Frames skipped by frameCapture are still rendered while the timeline
    # advances.  Use a one-sample warm-up and raise SPP only on selected frames.
    "samplesPerPixel": (
        16
        if accumulated_reference else (1 if frame_spp_schedule else int(CFG["samples_per_pixel"]))
    ),
    "tracePassMode": "MinimalPayload",
}

if not accumulated_reference and not frame_count_seed_capture:
    path_tracer_properties["fixedSeed"] = int(CFG["fixed_seed"])

path_tracer = createPass("PathTracer", path_tracer_properties)

if accumulated_reference or frame_count_seed_capture:
    # Use Falcor's monotonically increasing per-frame RNG seed.  The fixed
    # seed option would repeat the same 16 spp block in every frame.
    path_tracer.useFixedSeed = False

graph.addPass(gbuffer, "GBufferRT")
graph.addPass(path_tracer, "PathTracer")
if accumulated_reference:
    accumulator_initially_enabled = not animated_pose_freeze
    accumulator = createPass(
        "AccumulatePass",
        {
            "enabled": accumulator_initially_enabled,
            "autoReset": True,
            "precisionMode": "SingleCompensated",
            "maxFrameCount": int(accumulated_reference["frames_per_batch"]),
            "overflowMode": "Reset",
        },
    )
    graph.addPass(accumulator, "AccumulatePass")

if optix_capture:
    optix_denoiser = createPass(
        "OptixDenoiser",
        {"enabled": True, "model": "HDR", "blend": 0.0, "denoiseAlpha": False},
    )
    graph.addPass(optix_denoiser, "OptixDenoiser")

graph.addEdge("GBufferRT.vbuffer", "PathTracer.vbuffer")
graph.addEdge("GBufferRT.viewW", "PathTracer.viewW")
graph.addEdge("GBufferRT.mvec", "PathTracer.mvec")

if accumulated_reference:
    graph.addEdge("PathTracer.color", "AccumulatePass.input")
    graph.markOutput("AccumulatePass.output")
else:
    graph.markOutput("PathTracer.color")

if optix_capture:
    graph.addEdge("PathTracer.color", "OptixDenoiser.color")
    graph.addEdge("GBufferRT.diffuseOpacity", "OptixDenoiser.albedo")
    graph.addEdge("GBufferRT.guideNormalW", "OptixDenoiser.normal")

if bool(CFG.get("capture_guides", True)):
    for output in ("diffuseOpacity", "guideNormalW", "mvec"):
        graph.markOutput(f"GBufferRT.{output}")

if optix_capture:
    graph.markOutput("OptixDenoiser.output")

m.addGraph(graph)
m.setActiveGraph(graph)

if m.activeGraph is None or m.activeGraph.name != graph.name:
    raise RuntimeError("High-SPP reference graph did not become active")

m.frameCapture.outputDir = str(OUT)
m.frameCapture.baseFilename = str(CFG["capture_prefix"])
m.frameCapture.ui = False
m.frameCapture.captureAllOutputs = False
m.frameCapture.addFrames(graph, frames)

motion = cast(dict[str, Any], CFG.get("camera_motion", {"sequence": "static"}))
sequence = motion.get("sequence", "static")
lighting = cast(dict[str, Any], CFG.get("lighting_change", {"sequence": "static"}))
lighting_sequence = str(lighting.get("sequence", "static"))

if sequence not in {"static", "lateral_pan", "orbit", "camera_cut"}:
    raise ValueError(f"Unsupported camera motion sequence: {sequence}")

if lighting_sequence not in {"static", "step"}:
    raise ValueError(f"Unsupported lighting-change sequence: {lighting_sequence}")

base_environment_intensity = None

if lighting_sequence != "static":
    if scene.envMap is None:
        raise ValueError("The configured lighting change requires a scene environment map")

    base_environment_intensity = float(scene.envMap.intensity)
    lighting_intensity_multiplier(0, lighting)

if accumulated_reference:
    pose_state = cast(dict[str, Any], {"runtime_frame": 0, "base_position": None, "base_target": None})

    def update_accumulated_pose(scene, _time):
        runtime_frame = pose_state["runtime_frame"]
        pose_state["runtime_frame"] += 1
        record_callback_frame(runtime_frame)

        if animated_pose_freeze:
            freeze_cfg = accumulated_reference["animated_pose_freeze"]
            warmup_frames = int(freeze_cfg.get("warmup_frames", 2))
            runtime_span = warmup_frames + 2 * int(accumulated_reference["frames_per_batch"])
            group = runtime_frame // runtime_span
            phase = runtime_frame % runtime_span

            if group >= len(pose_frames):
                return

            if phase == 0:
                # A reference-only USD animation holds the target geometry state
                # over this runtime span. Keep USD animation evaluation active
                # during accumulation; disabling scene animation can revert an
                # animated transform to its authored default pose. The hold
                # animation prevents geometric motion while the pose accumulates.
                scene.animated = True
                graph.updatePass("AccumulatePass", {"enabled": False})
            elif phase == warmup_frames:
                graph.updatePass("AccumulatePass", {"enabled": True})

            if phase != 0:
                return
        else:
            group = runtime_frame // int(accumulated_reference["frames_per_pose"])
            if group >= len(pose_frames) or runtime_frame % int(accumulated_reference["frames_per_pose"]) != 0:
                return

        camera = scene.camera

        if pose_state["base_position"] is None:
            pose_state["base_position"] = (
                float(camera.position.x),
                float(camera.position.y),
                float(camera.position.z),
            )
            pose_state["base_target"] = (
                float(camera.target.x),
                float(camera.target.y),
                float(camera.target.z),
            )

        px, py, pz = pose_state["base_position"]
        tx, ty, tz = pose_state["base_target"]
        target_frame = pose_frames[group]
        amplitude = float(motion.get("amplitude_m", 0.08))

        if sequence == "lateral_pan":
            start_frame = int(motion.get("start_frame", 0))
            pan_phase = max(0, target_frame - start_frame)
            offset = (
                0.0
                if target_frame < start_frame
                else amplitude
                     * math.sin(
                    2.0
                    * math.pi
                    * pan_phase
                    / max(2, int(motion.get("period_frames", 80)))
                )
            )
            px += offset
            tx += offset
        elif sequence == "orbit":
            angle = amplitude * math.sin(
                2.0 * math.pi * target_frame / max(2, int(motion.get("period_frames", 80)))
            )
            rx, rz = px - tx, pz - tz
            px, pz = (
                tx + math.cos(angle) * rx + math.sin(angle) * rz,
                tz - math.sin(angle) * rx + math.cos(angle) * rz,
            )
        elif sequence == "camera_cut" and target_frame >= int(motion.get("cut_frame", 32)):
            px += amplitude
            tx += amplitude

        camera.position = float3(px, py, pz)
        camera.target = float3(tx, ty, tz)

        if lighting_sequence != "static":
            scale = lighting_intensity_multiplier(target_frame, lighting)
            scene.envMap.intensity = base_environment_intensity * scale


    m.sceneUpdateCallback = update_accumulated_pose
elif sequence != "static" or lighting_sequence != "static" or frame_spp_schedule:
    state = cast(dict[str, Any], {"frame": 0, "position": None, "target": None})

    def update_scene(scene, _time):
        frame = state["frame"]
        state["frame"] += 1

        if frame_spp_schedule:
            graph.updatePass(
                "PathTracer",
                {"samplesPerPixel": int(frame_spp_schedule.get(frame, 1))},
            )

        if sequence != "static":
            camera = scene.camera

            if state["position"] is None:
                state["position"] = (
                    float(camera.position.x),
                    float(camera.position.y),
                    float(camera.position.z),
                )
                state["target"] = (
                    float(camera.target.x),
                    float(camera.target.y),
                    float(camera.target.z),
                )

            px, py, pz = state["position"]
            tx, ty, tz = state["target"]
            amplitude = float(motion.get("amplitude_m", 0.08))

            if sequence == "lateral_pan":
                start_frame = int(motion.get("start_frame", 0))
                pan_phase = max(0, frame - start_frame)
                offset = (
                    0.0
                    if frame < start_frame
                    else amplitude
                         * math.sin(
                        2.0
                        * math.pi
                        * pan_phase
                        / max(2, int(motion.get("period_frames", 80)))
                    )
                )
            elif sequence == "orbit":
                angle = amplitude * math.sin(
                    2.0 * math.pi * frame / max(2, int(motion.get("period_frames", 80)))
                )
                rx, rz = px - tx, pz - tz
                px, pz = (
                    tx + math.cos(angle) * rx + math.sin(angle) * rz,
                    tz - math.sin(angle) * rx + math.cos(angle) * rz,
                )
                offset = None
            else:
                offset = amplitude if frame >= int(motion.get("cut_frame", 32)) else 0.0

            if offset is not None:
                px += offset
                tx += offset

            camera.position = float3(px, py, pz)
            camera.target = float3(tx, ty, tz)

        if lighting_sequence != "static":
            scale = lighting_intensity_multiplier(frame, lighting)
            scene.envMap.intensity = base_environment_intensity * scale

        # Capture the state after camera/light schedules have been applied.
        record_callback_frame(frame, scene)


    m.sceneUpdateCallback = update_scene

m.clock.exitFrame = max(frames) + int(CFG.get("drain_frames", 2))
captured_outputs = ["AccumulatePass.output"] if accumulated_reference else ["PathTracer.color"]

if CFG.get("capture_guides", True):
    captured_outputs.extend(["GBufferRT.diffuseOpacity", "GBufferRT.guideNormalW", "GBufferRT.mvec"])

if optix_capture:
    captured_outputs.append("OptixDenoiser.output")

if frame_count_seed_capture:
    pathtracer_seed_policy = "PathTracer.frameCount (non-fixed), one pass per captured frame"
elif accumulated_reference:
    pathtracer_seed_policy = "PathTracer.frameCount (non-fixed)"
else:
    pathtracer_seed_policy = "fixedSeed"

started = {
    "schema": "falcor_denoising_capture_started_v2",
    "capture_role": capture_role,
    "run_id": RUN_ID,
    "scene_path": str(SCENE),
    "scene_sha256": sha256(SCENE),
    "script_path": Path(__file__).resolve().relative_to(ROOT).as_posix(),
    "script_sha256": sha256(Path(__file__).resolve()),
    "config_path": str(CFG_PATH),
    "config_sha256": sha256(CFG_PATH),
    "capture_frames": frames,
    "allow_noncontiguous_frames": allow_noncontiguous_frames,
    "frame_spp_schedule": {str(frame): spp for frame, spp in frame_spp_schedule.items()},
    "capture_prefix": CFG["capture_prefix"],
    "output_dir": str(OUT),
    "resolution": [int(CFG["width"]), int(CFG["height"])],
    "samples_per_pixel": int(CFG["samples_per_pixel"]),
    "accumulated_reference": accumulated_reference,
    "clock": clock_cfg,
    "scene_animation_enabled": scene_animation_enabled,
    "animated_pose_freeze": animated_pose_freeze,
    "scene_animation_usda": str(scene_animation_asset) if scene_animation_asset else None,
    "scene_animation_usda_sha256": scene_animation_asset_sha256,
    "pathtracer_seed_policy": pathtracer_seed_policy,
    "fixed_seed": int(CFG["fixed_seed"]),
    "camera_motion": motion,
    "lighting_change": lighting,
    "denoiser_in_graph": optix_capture,
    "denoiser": "NVIDIA OptiX HDR spatial model; full-frame diagnostic" if optix_capture else None,
    "captured_outputs": captured_outputs,
}

(RUN_DIR / "capture_started.json").write_text(
    json.dumps(started, indent=2) + "\n",
    encoding="utf-8",
)

print("INDEPENDENT_REFERENCE_CAPTURE_STARTED " + json.dumps(started, sort_keys=True))
