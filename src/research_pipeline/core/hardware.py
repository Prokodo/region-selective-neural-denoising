import csv
import hashlib
import io
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence


def parse_nvidia_smi_inventory(output: str) -> list[dict[str, str]]:
    seen_uuids: set[str] = set()
    seen_indices: set[int] = set()
    devices: list[dict[str, str]] = []
    for row in csv.reader(io.StringIO(output)):
        if not row or not any(field.strip() for field in row):
            continue

        if len(row) != 4:
            raise ValueError(f"Expected four nvidia-smi GPU identity fields, got {len(row)}")

        index_text, uuid, name, driver = (field.strip() for field in row)
        try:
            index = int(index_text)
        except ValueError as exc:
            raise ValueError(f"Invalid nvidia-smi GPU index: {index_text!r}") from exc

        if index < 0 or not uuid or not name or not driver:
            raise ValueError("GPU identity rows require a nonnegative index, UUID, model, and driver version")

        if index in seen_indices or uuid in seen_uuids:
            raise ValueError("nvidia-smi returned duplicate GPU indices or UUIDs")

        seen_uuids.add(uuid)
        seen_indices.add(index)
        devices.append({"index": str(index), "uuid": uuid, "name": name, "driver_version": driver})

    return sorted(devices, key=lambda device: int(device["index"]))


def probe_nvidia_devices(
    *, executable: str = "nvidia-smi",
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, str]]:
    """Read visible NVIDIA GPU identities; this does not benchmark or initialize CUDA."""
    result = run(
        [executable, "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15, check=False,
    )

    if result.returncode != 0:
        raise RuntimeError("nvidia-smi GPU identity query failed: " + (result.stderr or "").strip())

    devices = parse_nvidia_smi_inventory(result.stdout)
    if not devices:
        raise RuntimeError("nvidia-smi reported no available NVIDIA GPUs")

    return devices


def validate_gpu_policy(policy: Mapping[str, object], devices: Sequence[Mapping[str, str]]) -> dict:
    """Apply a declared compatibility or strict GPU identity policy.

    Compatible mode accepts any discovered device. Strict mode requires the
    configured name and optional driver, and can reject additional visible GPUs;
    it validates inventory only and does not initialize or benchmark the device.
    """
    mode = str(policy.get("device_policy", "compatible_any"))
    if mode not in {"compatible_any", "strict_identity"}:
        raise ValueError(f"Unsupported GPU device policy: {mode}")

    normalized = [dict(device) for device in devices]
    if not normalized:
        raise RuntimeError("No NVIDIA GPU identity was supplied")

    if mode == "compatible_any":
        return {
            "status": "ACCEPTED_COMPATIBLE_DEVICE", "device_policy": mode,
            "reference_device": policy.get("reference_device"), "devices": normalized
        }

    expected_name = str(policy.get("expected_device", "")).strip()
    expected_driver = str(policy.get("expected_driver", "")).strip()
    if not expected_name:
        raise ValueError("strict_identity requires expected_device")

    matches = [
        device for device in normalized
        if str(device.get("name", "")).strip().casefold() == expected_name.casefold()
           and (not expected_driver or str(device.get("driver_version", "")).strip() == expected_driver)
    ]

    if not matches:
        expected = expected_name + (f" with driver {expected_driver}" if expected_driver else "")
        observed = ", ".join(f"{device.get('name', 'unknown')} (driver {device.get('driver_version', 'unknown')})" for device in normalized)
        raise RuntimeError(f"Strict GPU replay requires {expected}; detected {observed}")

    if bool(policy.get("forbid_other_gpus", False)) and len(normalized) != 1:
        raise RuntimeError("Strict GPU replay forbids additional visible NVIDIA devices")

    return {
        "status": "STRICT_DEVICE_MATCH", "device_policy": mode,
        "expected_device": expected_name, "expected_driver": expected_driver or None,
        "devices": normalized
    }


def gpu_inventory_fingerprint(devices: Sequence[Mapping[str, str]]) -> str:
    payload = sorted(
        ({key: str(device.get(key, "")) for key in ("index", "uuid", "name", "driver_version")} for device in devices),
        key=lambda device: (device["index"], device["uuid"]),
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def gpu_execution_fingerprint(
    devices: Sequence[Mapping[str, str]],
    *,
    cuda_visible_devices: str | None,
    selected_device_ordinal: int,
) -> str:
    """Fingerprint both installed GPUs and the CUDA selection used by a run."""
    mask = str(cuda_visible_devices).strip() if cuda_visible_devices is not None else ""
    payload = {
        "gpu_inventory_fingerprint": gpu_inventory_fingerprint(devices),
        "cuda_visible_devices": mask or None,
        "selected_device_ordinal": int(selected_device_ordinal),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
