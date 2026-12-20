import hashlib
import json
from typing import Any


SCHEMA = "scene_expansion_12_protocol_v1"
HALOS = (48, 96)
CORE_SIZE = (160, 160)
RESOLUTION = (960, 540)
REGION_BUDGETS = (1, 4, 8)
CAPTURE_FILE_FRAME_OFFSET = 1
FRAME_IDS = tuple(range(24, 40))
CALLBACK_FRAMES = tuple(frame - CAPTURE_FILE_FRAME_OFFSET for frame in FRAME_IDS)


def capture_file_to_callback_frame(capture_file_frame: int) -> int:
    frame = int(capture_file_frame)

    if frame < CAPTURE_FILE_FRAME_OFFSET:
        raise ValueError("Capture-file frame IDs are one-based positive integers")

    return frame - CAPTURE_FILE_FRAME_OFFSET


def callback_to_capture_file_frame(callback_frame: int) -> int:
    frame = int(callback_frame)

    if frame < 0:
        raise ValueError("Falcor callback frame IDs must be nonnegative")

    return frame + CAPTURE_FILE_FRAME_OFFSET


def capture_file_to_animation_time_code(capture_file_frame: int) -> int:
    """Map a saved frame ID to the USD animation timeCode used for its pose.

    Observed Falcor behavior: animated USD uses the saved frame ID, while
    camera and lighting callbacks use the preceding zero-based frame. Keep
    these clocks separate to preserve AOV/reference alignment.
    """
    frame = int(capture_file_frame)

    if frame < CAPTURE_FILE_FRAME_OFFSET:
        raise ValueError("Capture-file frame IDs are one-based positive integers")

    return frame


def frame_state(scene_id: str, trajectory_id: str, capture_file_frame: int) -> dict[str, Any]:
    frame = int(capture_file_frame)
    callback = capture_file_to_callback_frame(frame)
    return {
        "scene_id": str(scene_id),
        "trajectory_id": str(trajectory_id),
        "capture_file_frame": frame,
        "callback_frame": callback,
        "frame_state_id": f"{scene_id}/{trajectory_id}/frame_{frame:04d}",
    }


def canonical_state_fingerprint(state: dict[str, Any]) -> str:
    """Fingerprint the complete rendered state; missing fields are not wildcards."""
    required = {
        "scene_id", "trajectory_id", "capture_file_frame", "callback_frame",
        "scene_asset_sha256", "camera_state", "lighting_state", "geometry_state",
        "resolution", "clock", "renderer_config",
    }
    missing = sorted(required - set(state))

    if missing:
        raise ValueError(f"Reference state fingerprint is missing fields: {missing}")

    encoded = json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assert_capture_callback_mapping(
    records: list[dict[str, Any]],
    capture_frames: list[int],
) -> None:
    """Validate observed Falcor callback coverage before checkpointing a capture."""
    seen = {int(row["callback_frame"]) for row in records}
    expected = {capture_file_to_callback_frame(frame) for frame in capture_frames}

    missing = sorted(expected - seen)

    if missing:
        raise ValueError(f"Falcor callback trace lacks expected frames: {missing}")

    declared_pairs = {(int(row["capture_file_frame"]), int(row["callback_frame"])) for row in records}
    required_pairs = {(frame, capture_file_to_callback_frame(frame)) for frame in capture_frames}

    if not required_pairs.issubset(declared_pairs):
        raise ValueError("Observed callback trace does not support the declared capture-frame mapping")
