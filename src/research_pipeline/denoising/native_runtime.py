import csv
import os
import subprocess
from pathlib import Path

import numpy as np


os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2


def read_exr(path: Path) -> np.ndarray:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"OpenCV could not decode EXR: {path}")

    if image.ndim != 3 or image.shape[2] < 2:
        raise ValueError(f"Expected at least two EXR channels: {path}, shape={image.shape}")

    image = np.asarray(image, dtype=np.float32)

    if not np.isfinite(image).all():
        raise ValueError(f"EXR contains nonfinite pixels: {path}")

    return image


def read_pfm(path: Path) -> np.ndarray:
    """Read finite RGB PFM images at their declared dimensions."""

    with Path(path).open("rb") as stream:
        magic = stream.readline().strip()

        if magic != b"PF":
            raise ValueError(f"Expected RGB PFM, got {magic!r}: {path}")

        dims = stream.readline().decode("ascii").split()

        if len(dims) != 2:
            raise ValueError(f"Malformed PFM dimensions: {path}")

        width, height = map(int, dims)
        scale = float(stream.readline().decode("ascii").strip())

        if width <= 0 or height <= 0 or not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Invalid PFM header: {path}")

        payload = stream.read()

    expected = width * height * 3 * 4

    if len(payload) != expected:
        raise ValueError(
            f"PFM payload size mismatch at {path}: expected {expected}, got {len(payload)}"
        )

    dtype = "<f4" if scale < 0 else ">f4"
    image = (
        np.frombuffer(payload, dtype=dtype)
        .reshape(height, width, 3)[::-1]
        .astype(np.float32, copy=True)
    )

    if not np.isfinite(image).all():
        raise ValueError(f"PFM contains nonfinite values: {path}")

    return image


def nvidia_snapshot() -> dict:
    exe = "nvidia-smi"
    query = subprocess.run(
        [
            exe,
            "--query-gpu=name,driver_version,pstate,utilization.gpu,temperature.gpu,clocks.gr,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    apps = subprocess.run(
        [
            exe,
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return {
        "query_returncode": query.returncode,
        "gpu_rows": [
            row.strip() for row in query.stdout.splitlines() if row.strip()
        ],
        "gpu_error": query.stderr.strip() or None,
        "process_returncode": apps.returncode,
        "gpu_process_rows": [
            row.strip() for row in apps.stdout.splitlines() if row.strip()
        ],
        "process_error": apps.stderr.strip() or None,
    }


def classify_environment(before: dict, after: dict, own_pid: int) -> dict:
    """Classify observed GPU process and telemetry changes across a measured run.

    The result distinguishes visible external process IDs from telemetry-only
    changes. Absence of other observed PIDs is explicitly not proof that the GPU
    was exclusive to this process.
    """
    pids: set[int] = set()

    for snapshot in (before, after):
        for row in snapshot.get("gpu_process_rows", []):
            first = row.split(",", 1)[0].strip()

            try:
                pids.add(int(first))
            except ValueError:
                continue

    external = sorted(pid for pid in pids if pid != own_pid)
    before_rows = list(csv.reader(before.get("gpu_rows", [])))
    after_rows = list(csv.reader(after.get("gpu_rows", [])))
    telemetry_changed = []

    if before_rows and after_rows and before_rows[0] and after_rows[0]:
        field_names = [
            "gpu_name",
            "driver_version",
            "performance_state",
            "utilization_percent",
            "temperature_c",
            "graphics_clock_mhz",
            "power_w",
            "memory_used_mb",
        ]

        for index, name in enumerate(field_names):
            if index >= min(len(before_rows[0]), len(after_rows[0])):
                continue

            if before_rows[0][index].strip() != after_rows[0][index].strip():
                telemetry_changed.append(name)

    if before.get("query_returncode") != 0 or after.get("query_returncode") != 0:
        classification = "UNATTRIBUTED_TELEMETRY_UNAVAILABLE"

    elif external:
        classification = "UNATTRIBUTED_GPU_CONTEXTS_PRESENT"

    elif telemetry_changed:
        classification = "EXPLORATORY_GPU_TELEMETRY_CHANGED"

    else:
        classification = "NO_EXTERNAL_COMPUTE_PIDS_OBSERVED_NOT_EXCLUSIVITY_PROOF"

    return {
        "classification": classification,
        "own_pid": own_pid,
        "other_gpu_pids_observed": external,
        "telemetry_fields_changed": telemetry_changed,
    }
