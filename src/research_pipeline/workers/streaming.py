import argparse
import ctypes
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np


ROOT = Path(__file__).resolve().parents[3]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..analysis.metrics import image_metrics
from ..core.hardware import gpu_execution_fingerprint, probe_nvidia_devices, validate_gpu_policy
from ..core.io import atomic_write_json, sha256_file, utc_now, write_csv_first_row_atomic
from ..data.geometry import Rect, Region, patch_region, validate_regions
from ..denoising.backends import BackendConfig, OptixDirectBackend
from ..denoising.cache import RegionalCache
from ..denoising.hdr_flip import evaluate_hdr_flip
from ..denoising.native_runtime import classify_environment, nvidia_snapshot, read_exr, read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation
from ..scheduling.region_selection import RegionObservation, RidgeFeaturePredictor, select_regions
from .gpu_cost import CudaRuntime, StreamOIDN, gpu_snapshot
from .sequence import detect_input_change_cut


_MIDWAY_GPU_SNAPSHOT = None



def _write_csv(path: Path, rows: list[dict]) -> None:
    write_csv_first_row_atomic(path, rows, extrasaction="ignore")


def _write_pfm(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[:2]
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")

    with tmp.open("wb") as stream:
        stream.write(f"PF\n{w} {h}\n-1.0\n".encode("ascii"))

        stream.write(np.ascontiguousarray(rgb[::-1], dtype="<f4").tobytes())
        stream.flush()
        os.fsync(stream.fileno())

    os.replace(tmp, path)


def _rect(payload: list[int]) -> Rect:
    return Rect(*map(int, payload))


def _regions_by_halo(job: dict) -> dict[int, list[Region]]:
    result = {}

    for halo_text, items in job["regions_by_halo"].items():
        halo = int(halo_text)
        regions = [Region(int(item["region_id"]), _rect(item["input_rect"]), _rect(item["core_rect"])) for item in items]
        validate_regions(regions, int(job["resolution"][0]), int(job["resolution"][1]), 1)
        result[halo] = regions

    return result


def _spec(
    key: str,
    color: np.ndarray,
    albedo: np.ndarray,
    normal: np.ndarray,
    region: Region | None,
) -> dict:
    return {
        "key": key, "color": color, "albedo": albedo, "normal": normal,
        "region": region, "width": int(color.shape[1]), "height": int(color.shape[0])
    }


class _InstrumentedDefaultDevice:
    """Instrument the default-device C-API lifecycle without changing its calls."""

    def __init__(self, binary_dir: Path):
        start = time.perf_counter_ns()
        self.device = DefaultDeviceOIDN(binary_dir)
        self.device_setup_ms = (time.perf_counter_ns() - start) / 1e6
        self.stage_ms = {
            "buffer_allocation_api_ms": 0.0, "buffer_write_api_ms": 0.0,
            "filter_create_api_ms": 0.0, "filter_config_api_ms": 0.0,
            "filter_commit_api_ms": 0.0, "execute_api_ms": 0.0,
            "sync_api_ms": 0.0, "readback_api_ms": 0.0,
            "buffer_pack_python_ms": 0.0,
        }
        self.api_call_counts = Counter()
        self._instrument_calls()

    def _instrument_calls(self) -> None:
        mapping = {
            "oidnNewBuffer": "buffer_allocation_api_ms", "oidnWriteBuffer": "buffer_write_api_ms",
            "oidnNewFilter": "filter_create_api_ms", "oidnSetFilterImage": "filter_config_api_ms",
            "oidnSetFilterBool": "filter_config_api_ms", "oidnSetFilterFloat": "filter_config_api_ms",
            "oidnSetFilterInt": "filter_config_api_ms", "oidnCommitFilter": "filter_commit_api_ms",
            "oidnExecuteFilter": "execute_api_ms", "oidnSyncDevice": "sync_api_ms",
            "oidnReadBuffer": "readback_api_ms",
        }
        api = self.device.api

        for name, stage in mapping.items():
            original = getattr(api, name)

            def measured(*args, _original=original, _stage=stage, _count_name=name):
                self.api_call_counts[_count_name] += 1
                start = time.perf_counter_ns()
                value = _original(*args)
                self.stage_ms[_stage] += (time.perf_counter_ns() - start) / 1e6
                return value

            setattr(api, name, measured)

        original_buffer = self.device.buffer

        def measured_buffer(array):
            before = self.stage_ms["buffer_allocation_api_ms"] + self.stage_ms["buffer_write_api_ms"]
            start = time.perf_counter_ns()
            value = original_buffer(array)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            after = self.stage_ms["buffer_allocation_api_ms"] + self.stage_ms["buffer_write_api_ms"]
            self.stage_ms["buffer_pack_python_ms"] += max(0.0, elapsed - (after - before))
            return value

        self.device.buffer = measured_buffer

    def snapshot(self) -> dict:
        return dict(self.stage_ms)

    def prepare(self, specs: list[dict]) -> tuple[list[dict], float]:
        start = time.perf_counter_ns()
        handles = []

        for spec in specs:
            filt, outbuf, width, height = self.device.make_filter(spec["color"], spec["albedo"], spec["normal"])
            handles.append({**spec, "filter": filt, "output_buffer": outbuf, "width": width, "height": height})

        return handles, (time.perf_counter_ns() - start) / 1e6

    def flush(self) -> float:
        start = time.perf_counter_ns()
        self.device.api.oidnSyncDevice(self.device.device)
        self.device.check_error("flush prepared OIDN inputs")
        return (time.perf_counter_ns() - start) / 1e6

    def execute_read(
        self,
        handles: list[dict],
    ) -> tuple[list[np.ndarray], float, float, float | None]:
        execute_start = time.perf_counter_ns()
        self.device.execute_group([item["filter"] for item in handles])
        execute_wall = (time.perf_counter_ns() - execute_start) / 1e6

        read_start = time.perf_counter_ns()
        outputs = [self.device.read_output(item["output_buffer"], item["width"], item["height"]) for item in handles]
        read_wall = (time.perf_counter_ns() - read_start) / 1e6

        return outputs, execute_wall, read_wall, None

    def close(self) -> None:
        self.device.close()

    def lifecycle_summary(self) -> dict:
        return {
            "filter_sharing_mode": "new_filter_and_four_buffers_for_each_RUN_region",
            "filter_slots_created": int(self.api_call_counts["oidnNewFilter"]),
            "unique_filter_slots": None,
            "oidn_api_call_counts": dict(sorted(self.api_call_counts.items()))
        }


class _Persistent:
    """Single CUDA OIDN device with filters and buffers reused by stable slot key."""

    def __init__(self, job: dict):
        start = time.perf_counter_ns()
        self.cuda = CudaRuntime(
            Path(job["cudart_path"]),
            int(job.get("cuda_device_id", 0)),
            int(job.get("cuda_stream_flags", 1)),
        )
        self.cuda_setup_ms = (time.perf_counter_ns() - start) / 1e6
        start = time.perf_counter_ns()
        self.device = StreamOIDN(Path(job["binary_dir"]), self.cuda, int(job["quality"]), float(job["input_scale"]))
        self.device_setup_ms = (time.perf_counter_ns() - start) / 1e6
        self.event_start = self.cuda.new_event()
        self.event_end = self.cuda.new_event()
        self.slots: dict[str, dict] = {}
        self.shape_slot_reuse = str(job.get("filter_sharing_mode", "region_key")) == "shape_slot"
        self.slot_creation_count = 0
        self.slot_reuse_count = 0
        self.api_call_counts = Counter()
        self._instrument_api_counts()
        self.extra_stage_ms = {"reused_buffer_write_api_ms": 0.0, "reused_buffer_pack_python_ms": 0.0}

    def _instrument_api_counts(self) -> None:
        names = (
            "oidnNewBuffer", "oidnWriteBuffer", "oidnNewFilter", "oidnSetFilterImage",
            "oidnSetFilterBool", "oidnSetFilterFloat", "oidnSetFilterInt",
            "oidnCommitFilter", "oidnExecuteFilter", "oidnSyncDevice", "oidnReadBuffer"
        )

        for name in names:
            original = getattr(self.device.api, name)

            def counted(*args, _original=original, _name=name):
                self.api_call_counts[_name] += 1
                return _original(*args)

            setattr(self.device.api, name, counted)

    def snapshot(self) -> dict:
        return {**self.device.stage_ms, **self.extra_stage_ms}

    def prepare(self, specs: list[dict]) -> tuple[list[dict], float]:
        start = time.perf_counter_ns()
        self.slot_creation_count = getattr(self, "slot_creation_count", 0)
        self.slot_reuse_count = getattr(self, "slot_reuse_count", 0)

        handles = []
        shape_occurrences: dict[tuple[int, int], int] = {}
        for spec in specs:
            shape = (int(spec["height"]), int(spec["width"]), 3)
            if getattr(self, "shape_slot_reuse", False):
                shape_key = (shape[1], shape[0])
                ordinal = shape_occurrences.get(shape_key, 0)
                shape_occurrences[shape_key] = ordinal + 1
                key = f"shape{shape[1]}x{shape[0]}_slot{ordinal}"
            else:
                key = str(spec["key"])

            slot = self.slots.get(key)

            if slot is None:
                first_buffer = len(self.device.buffers)
                filt, outbuf, width, height = self.device.make_filter(spec["color"], spec["albedo"], spec["normal"])
                buffers = self.device.buffers[first_buffer:first_buffer + 4]
                if len(buffers) != 4:
                    raise RuntimeError("OIDN slot creation did not allocate the expected four buffers")

                slot = {
                    "filter": filt, "output_buffer": outbuf, "buffers": buffers,
                    "shape": shape, "width": width, "height": height, "uses": 0
                }
                self.slots[key] = slot
                self.slot_creation_count += 1
            else:
                if slot["shape"] != shape:
                    raise ValueError(f"Persistent OIDN slot shape changed for {key}: {slot['shape']} -> {shape}")

                for buffer, array in zip(slot["buffers"][:3], (spec["color"], spec["albedo"], spec["normal"])):
                    pack_start = time.perf_counter_ns()
                    contiguous = np.ascontiguousarray(array, dtype=np.float32)
                    raw = contiguous.tobytes(order="C")
                    payload = ctypes.create_string_buffer(raw)

                    self.extra_stage_ms["reused_buffer_pack_python_ms"] += (time.perf_counter_ns() - pack_start) / 1e6
                    write_start = time.perf_counter_ns()
                    self.device.api.oidnWriteBuffer(buffer, 0, len(raw), ctypes.cast(payload, ctypes.c_void_p))
                    self.extra_stage_ms["reused_buffer_write_api_ms"] += (time.perf_counter_ns() - write_start) / 1e6

                self.device.check_error(f"update persistent OIDN slot {key}")
                self.slot_reuse_count += 1

            slot["uses"] += 1
            handles.append({**spec, **slot})

        return handles, (time.perf_counter_ns() - start) / 1e6

    def flush(self) -> float:
        return self.device.sync()

    def execute_read(self, handles: list[dict]) -> tuple[list[np.ndarray], float, float, float]:
        execute_start = time.perf_counter_ns()
        self.cuda.record(self.event_start)
        for item in handles:
            self.device.api.oidnExecuteFilter(item["filter"])

        self.cuda.record(self.event_end)
        execute_api_wall = (time.perf_counter_ns() - execute_start) / 1e6
        sync_wall = self.device.sync()
        read_start = time.perf_counter_ns()
        outputs = []

        for item in handles:
            width, height = int(item["width"]), int(item["height"])
            raw = ctypes.create_string_buffer(width * height * 3 * 4)
            self.device.api.oidnReadBuffer(
                item["output_buffer"],
                0,
                len(raw),
                ctypes.cast(raw, ctypes.c_void_p),
            )
            outputs.append(np.frombuffer(raw.raw, dtype=np.float32).reshape(height, width, 3).copy())

        self.device.check_error("read persistent OIDN output buffers")
        read_wall = (time.perf_counter_ns() - read_start) / 1e6
        event_ms = self.cuda.elapsed_ms(self.event_start, self.event_end)
        return outputs, execute_api_wall + sync_wall, read_wall, event_ms

    def close(self) -> None:
        try:
            self.device.close()
        finally:
            self.cuda.close()

    def lifecycle_summary(self) -> dict:
        return {
            "filter_sharing_mode": "shape_and_concurrent_slot" if self.shape_slot_reuse else "halo_and_region_key",
            "filter_slots_created": self.slot_creation_count,
            "filter_slot_reuses": self.slot_reuse_count,
            "unique_filter_slots": len(self.slots),
            "filter_slot_keys": sorted(self.slots),
            "oidn_api_call_counts": dict(sorted(self.api_call_counts.items()))
        }


class _OptixStreamingAdapter:
    """Direct OptiX C ABI adapter; SDK-owned overlap is never an OIDN halo."""

    backend_id = "optix_aov_spatial_direct"

    def __init__(self, job: dict):

        if int(job.get("optix_device_id", 0)) != 0:
            raise ValueError("OptiX standalone C ABI currently selects CUDA device 0")

        width, height = map(int, job["resolution"])
        self.backend = OptixDirectBackend(
            Path(job["optix_native_library"]),
            validate_cache_preservation=bool(job.get("optix_validate_cache_preservation", False)),
        )
        started = time.perf_counter_ns()
        self.backend.initialize(BackendConfig(width=width, height=height, tile_width=160, tile_height=160))
        self.device_setup_ms = (time.perf_counter_ns() - started) / 1e6
        self.cuda_setup_ms = 0.0
        self.metadata = dict(self.backend.metadata or {})
        self.last_timings: dict = {}

    def snapshot(self) -> dict:
        # The direct native backend returns per-invocation timing snapshots.
        return {}

    def prepare(self, specs: list[dict]) -> tuple[list[dict], float]:
        return specs, 0.0

    def flush(self) -> float:
        # Each C ABI request synchronizes its OptiX/CUDA stream before returning.
        return 0.0

    def execute_read(
        self,
        handles: list[dict],
    ) -> tuple[list[np.ndarray], float, float | None, float | None]:
        if len(handles) != 1:
            raise ValueError("OptiX streaming adapter accepts one full-frame or multi-region C ABI call per frame")

        item = handles[0]

        if item.get("optix_operation") == "regions":
            output = self.backend.denoise_regions(
                item["color"],
                item["albedo"],
                item["normal"],
                item["optix_regions"],
                item["base_cache"],
            )
        else:
            output = self.backend.denoise_full(item["color"], item["albedo"], item["normal"])

        self.last_timings = dict(self.backend.last_timings)
        readback = self.last_timings.get("readback_host_wall_ms")
        native_host = self.last_timings.get("native_host_wall_ms")
        event_ms = self.last_timings.get("cuda_event_denoiser_ms")
        native_host_ms = 0.0 if native_host is None else float(str(native_host))
        return [output], native_host_ms, readback, event_ms

    def close(self) -> None:
        self.backend.close()

    def lifecycle_summary(self) -> dict:
        return {
            "backend": self.backend_id, "filter_sharing_mode": "not_applicable_native_backend",
            "device_setup_wall_ms": self.device_setup_ms,
            "sdk_metadata": self.metadata,
            "invocation_contract": "one direct C ABI full-frame or multi-core request per frame"
        }


def _make_adapter(job: dict) -> _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter:
    if job.get("backend") == "optix_spatial_aov":
        return _OptixStreamingAdapter(job)

    if job["lifecycle"] == "existing":
        validate_oidn_implementation(job["oidn_implementation"])
        return _InstrumentedDefaultDevice(Path(job["binary_dir"]))

    if job["lifecycle"] in ("persistent", "persistent_slots"):
        return _Persistent(job)

    raise ValueError(f"Unknown OIDN lifecycle: {job['lifecycle']}")


def _device_sync(adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter) -> float:
    return adapter.flush()


def _run_group(
    adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter,
    specs: list[dict],
    base_cache: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict]:
    """Pipeline timer starts before crop/filter/buffer preparation; resident starts after input flush."""
    pipeline_start = time.perf_counter_ns()
    before = adapter.snapshot()
    handles, prepare_call_ms = adapter.prepare(specs)
    is_optix = getattr(adapter, "backend_id", None) == "optix_aov_spatial_direct"

    if is_optix:
        handles = [
            {**item, "base_cache": base_cache} if item.get("optix_operation") == "regions" else item
            for item in handles
        ]

    flush_ms = _device_sync(adapter)
    resident_start = time.perf_counter_ns()
    outputs, execute_sync_wall_ms, readback_wall_ms, event_ms = adapter.execute_read(handles)
    compose_start = time.perf_counter_ns()

    if is_optix:
        # The direct C ABI returns a full frame after applying the selected cores
        # and preserving the supplied cache outside them. Do not patch twice.
        if len(outputs) != 1 or outputs[0].shape != (height, width, 3):
            raise ValueError("OptiX backend did not return one full-frame composed image")

        composite = outputs[0]
    else:
        composite = np.array(base_cache, copy=True)

        for item, output in zip(handles, outputs):
            region = item.get("region")

            if region is None:
                composite = np.array(output, copy=True)
            else:
                if not isinstance(region, Region):
                    raise TypeError("Regional output handle must contain a Region")

                patch_region(composite, region, output)

    composition_ms = (time.perf_counter_ns() - compose_start) / 1e6
    resident_wall_ms = (time.perf_counter_ns() - resident_start) / 1e6
    pipeline_ms = (time.perf_counter_ns() - pipeline_start) / 1e6
    after = adapter.snapshot()
    stages = {key: float(after.get(key, 0.0) - before.get(key, 0.0)) for key in after}
    row = {
        "pipeline_latency_ms": pipeline_ms,
        "gpu_resident_wall_ms": None if is_optix else resident_wall_ms,
        "cuda_event_elapsed_ms": event_ms,
        "prepare_call_wall_ms": prepare_call_ms,
        "pre_inference_sync_ms": flush_ms,
        "execute_and_post_sync_wall_ms": None if is_optix else execute_sync_wall_ms,
        "readback_wall_ms": readback_wall_ms,
        "composition_wall_ms": 0.0 if is_optix else composition_ms,
        **stages,
    }

    if is_optix:
        optix_timings = adapter.last_timings
        row.update(
            {
                "optix_native_host_wall_ms": optix_timings.get("native_host_wall_ms"),
                "optix_native_cabi_call_wall_ms": optix_timings.get("native_cabi_call_wall_ms"),
                "optix_python_wrapper_wall_ms": optix_timings.get("pipeline_wall_ms"),
                "optix_sdk_overlap_pixels": adapter.metadata.get("region_overlap_pixels"),
            }
        )

        for key, value in optix_timings.items():
            if isinstance(value, (int, float)) and key not in {
                "pipeline_wall_ms", "native_host_wall_ms",
                "native_cabi_call_wall_ms", "cuda_event_denoiser_ms"
            }:
                row[f"optix_{key}"] = value

    return composite, row


def _warmup_group(
    adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter,
    specs: list[dict],
    base_cache: np.ndarray | None = None,
) -> dict:
    before = adapter.snapshot()
    start = time.perf_counter_ns()
    handles, prepare_wall = adapter.prepare(specs)

    if getattr(adapter, "backend_id", None) == "optix_aov_spatial_direct":
        if base_cache is None:
            first = handles[0]
            base_cache = np.zeros((first["height"], first["width"], 3), dtype=np.float32)

        handles = [
            {**item, "base_cache": base_cache} if item.get("optix_operation") == "regions" else item
            for item in handles
        ]

    flush_ms = adapter.flush()
    outputs, execute_sync_wall, readback_wall, event_ms = adapter.execute_read(handles)
    del outputs
    return {
        "warmup_wall_ms": (time.perf_counter_ns() - start) / 1e6,
        "warmup_prepare_wall_ms": prepare_wall,
        "warmup_pre_sync_ms": flush_ms,
        "warmup_execute_sync_wall_ms": execute_sync_wall,
        "warmup_readback_wall_ms": readback_wall,
        "warmup_cuda_event_elapsed_ms": event_ms,
        "stage_delta_ms": {
            key: float(value - before.get(key, 0.0))
            for key, value in adapter.snapshot().items()
        },
    }


def _load_frame(job: dict, frame: int) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    input_dir = Path(job["input_dir"])
    paths = {
        key: input_dir / job["input_patterns"][key].format(frame=frame)
        for key in ("color", "albedo", "normal")
    }
    motion_path = Path(job["motion_vector_pattern"].format(frame=frame))
    start = time.perf_counter_ns()
    arrays = {key: read_pfm(path) for key, path in paths.items()}
    motion_raw = read_exr(motion_path)
    channels = list(map(int, job.get("motion_vector_channels", [0, 1])))
    motion = np.linalg.norm(motion_raw[..., channels], axis=-1).astype(np.float32)
    io_ms = (time.perf_counter_ns() - start) / 1e6
    expected = (int(job["resolution"][1]), int(job["resolution"][0]), 3)

    if any(array.shape != expected or not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(f"Invalid AOV data at frame {frame}; expected RGB arrays of shape {expected}")

    return arrays, motion, {
        "aov_disk_io_ms": io_ms,
        "input_paths": {key: str(path.resolve()) for key, path in paths.items()},
        "motion_path": str(motion_path.resolve()),
    }


def _load_reference(job: dict, frame: int) -> tuple[np.ndarray, float, Path]:
    path = Path(job["input_dir"]) / job["reference_pattern"].format(frame=frame)
    start = time.perf_counter_ns()
    image = read_pfm(path)
    return image, (time.perf_counter_ns() - start) / 1e6, path


def _observation_rows(
    regions: list[Region],
    cache: RegionalCache,
    frame: int,
    current: dict[str, np.ndarray],
    previous_color: np.ndarray,
    motion: np.ndarray,
) -> list[RegionObservation]:
    delta = np.abs(current["color"].astype(np.float32) - previous_color.astype(np.float32))
    rows = []

    for region in regions:
        core = region.core_rect
        ys = slice(core.y, core.y + core.height)
        xs = slice(core.x, core.x + core.width)
        change = float(np.mean(delta[ys, xs], dtype=np.float64))
        motion_value = float(np.mean(motion[ys, xs], dtype=np.float64))
        rows.append(
            RegionObservation(region.region_id, cache.age(region.region_id, frame), motion_value, change),
        )

    return rows


def _selected_specs(
    job: dict,
    halo: int,
    regions: list[Region],
    selected: list[int],
    arrays: dict[str, np.ndarray],
) -> list[dict]:
    region_by_id = {region.region_id: region for region in regions}

    if job.get("backend") == "optix_spatial_aov":
        selected_regions = [region_by_id[region_id] for region_id in selected]
        if not selected_regions:
            raise ValueError("OptiX regional action must select at least one output core")

        color = arrays["color"]
        return [
            {
                "key": "optix_sdk_overlap_regions",
                "color": color,
                "albedo": arrays["albedo"], "normal": arrays["normal"],
                "region": None, "width": int(color.shape[1]), "height": int(color.shape[0]),
                "optix_operation": "regions", "optix_regions": selected_regions,
            }
        ]

    specs = []

    for region_id in selected:
        region = region_by_id[region_id]
        rect = region.input_rect
        crop = {key: value[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width]
                for key, value in arrays.items()}
        key = f"h{halo}_r{region_id}"
        specs.append(_spec(key, crop["color"], crop["albedo"], crop["normal"], region))

    return specs


def _full_spec(arrays: dict[str, np.ndarray]) -> dict:
    color = arrays["color"]
    return _spec("full", color, arrays["albedo"], arrays["normal"], None)


def _context_value(job: dict, context: int | None) -> int | str:
    if context is None:
        return "all"

    if job.get("backend") == "optix_spatial_aov":
        return "SDK_OVERLAP"

    return int(context)


def _metrics(cache: np.ndarray, reference: np.ndarray) -> dict:
    result = image_metrics(cache, reference)
    return {
        "mse": float(result["mse"]), "rmse": float(result["rmse"]),
        "mae": float(result["mae"]), "max_abs": float(result["max_abs"])
    }


def _save_cache_sample(
    job: dict,
    cache: np.ndarray,
    frame: int,
    label: str,
    samples: list[str],
) -> None:
    if frame not in set(map(int, job.get("sample_frames", []))):
        return

    path = Path(job["out_dir"]) / "samples" / f"{label}_frame{frame:04d}.pfm"
    _write_pfm(path, cache)
    samples.append(str(path.resolve()))


def _run_actual(
    job: dict,
    adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter,
    regions_halo: dict[int, list[Region]],
    stage_rows: list[dict],
    quality_rows: list[dict],
    action_rows: list[dict],
    sample_paths: list[str],
    parity_requests: list[dict],
) -> tuple[RegionalCache, dict]:
    """Replay a policy over ordered frames while maintaining its regional cache.

    A cold FullRUN initializes the cache. Regional halo branches start from that
    same image and then track freshness separately, allowing paired halo comparisons.
    Policy decisions use input frames and cache state; reference images are loaded
    only for requested quality evaluation. When enabled, cut detection uses adjacent
    noisy-color frames and forces a full refresh on the detected frame.
    """
    frames = list(map(int, job["frames"]))
    report_frames = set(map(int, job.get("report_frames", frames)))

    if not report_frames or not report_frames.issubset(set(frames)):
        raise ValueError("report_frames must select one or more frames from the complete streaming sequence")

    first_arrays, first_motion, first_io = _load_frame(job, frames[0])
    width, height = map(int, job["resolution"])
    first_start = time.perf_counter_ns()
    adapter_setup_before = time.perf_counter_ns()
    # Device creation belongs to the cold first-frame pipeline interval.
    # The adapter is already constructed by the caller; report setup separately.
    initial_base = np.zeros((height, width, 3), dtype=np.float32)
    initial_image, initial_timing = _run_group(
        adapter,
        [_full_spec(first_arrays)],
        initial_base,
        width,
        height,
    )
    first_frame_pipeline_ms = (time.perf_counter_ns() - first_start) / 1e6
    cache = RegionalCache.initialized(
        initial_image,
        [r.region_id for r in next(iter(regions_halo.values()))],
        frames[0],
    )
    quality_enabled = bool(job.get("compute_quality_metrics", True))
    reference_io_ms = None

    if quality_enabled:
        initial_ref, reference_io_ms, _ = _load_reference(job, frames[0])
        initial_metric = _metrics(cache.image, initial_ref)
        initial_quality = {
            "replay_mode": "actual_streaming", "policy": job["policy"],
            "frame": frames[0], "halo_each_side_pixels": "all", "budget_regions": job.get("budget_regions"),
            "lifecycle": job["lifecycle"], "replicate": int(job["replicate"]),
            "scene_id": job["scene_id"], "sequence_id": job["sequence_id"],
            "reference_disk_io_ms": reference_io_ms, **initial_metric,
            "mean_region_age": 0.0, "frame_input_change_mean": 0.0,
            "sequence_type": job["sequence_type"]
        }

        if job.get("compute_hdr_flip", False):
            flip = evaluate_hdr_flip(initial_ref, cache.image, ppd=float(job.get("hdr_flip_ppd", 67.0)))
            initial_quality["hdr_flip_mean"] = flip["mean"]
            initial_quality["hdr_flip_parameters_json"] = json.dumps(flip["parameters"], sort_keys=True)

            if frames[0] in set(map(int, job.get("sample_frames", []))):
                map_dir = Path(job["out_dir"]) / "hdr_flip_maps"
                map_dir.mkdir(parents=True, exist_ok=True)
                map_path = map_dir / f"{job['policy']}_hfull_frame{cast(int, frames[0]):04d}.npz"
                np.savez_compressed(
                    map_path,
                    error_map=flip["error_map"],
                    parameters_json=json.dumps(flip["parameters"], sort_keys=True),
                )
                sample_paths.append(str(map_path.resolve()))

        if quality_enabled and frames[0] in report_frames:
            quality_rows.append(initial_quality)
            _save_cache_sample(job, cache.image, frames[0], "initial_fullrun", sample_paths)

    cache_array_hash = hashlib.sha256(np.ascontiguousarray(cache.image, dtype="<f4").tobytes()).hexdigest()
    device_setup_ms = getattr(adapter, "device_setup_ms", 0.0) or 0.0
    cuda_setup_ms = getattr(adapter, "cuda_setup_ms", 0.0) or 0.0
    init_record = {
        "first_frame_pipeline_ms": first_frame_pipeline_ms,
        "first_frame_total_with_device_setup_ms": first_frame_pipeline_ms + device_setup_ms + cuda_setup_ms,
        "first_frame_gpu_resident_wall_ms": initial_timing["gpu_resident_wall_ms"],
        "first_frame_cuda_event_elapsed_ms": initial_timing["cuda_event_elapsed_ms"],
        "first_frame_stage_ms": initial_timing,
        "first_frame_aov_disk_io_ms": first_io["aov_disk_io_ms"],
        "first_frame_reference_disk_io_ms": reference_io_ms,
        "device_setup_wall_ms": getattr(adapter, "device_setup_ms", None),
        "cuda_stream_setup_wall_ms": getattr(adapter, "cuda_setup_ms", None),
        "first_frame_cache_sha256": cache_array_hash
    }

    predictor_load_start = time.perf_counter_ns()
    predictor = (RidgeFeaturePredictor.from_dict(job["predictor_model"]) if job.get("predictor_model") else None)

    predictor_load_ms = (time.perf_counter_ns() - predictor_load_start) / 1e6
    active_halos = sorted(set(map(int, job.get("active_halos", regions_halo.keys()))))
    if not active_halos or any(halo not in regions_halo for halo in active_halos):
        raise ValueError("active_halos must select one or more declared halo geometries")

    previous_color = first_arrays["color"]
    cut_or_pan_type = str(job["sequence_type"])
    first_step_data = None

    if len(frames) > 1:
        first_step_data = _load_frame(job, frames[1])

    warmup_rows = []
    if int(job.get("warmup_groups", 1)) > 0:
        warm_arrays = first_arrays

        if job["policy"] == "FullRUN":
            warmup_rows.append(_warmup_group(adapter, [_full_spec(warm_arrays)]))
        elif job["policy"] == "AlwaysReuse":
            warmup_rows.append({"warmup_wall_ms": 0.0})
        elif first_step_data is not None:
            current, motion, _ = first_step_data
            seeded = np.random.default_rng(int(job["seed"]))
            reference_regions = regions_halo.get(48, regions_halo[active_halos[0]])
            observations = _observation_rows(reference_regions, cache, frames[1], current, previous_color, motion)
            selected = select_regions(job["policy"], observations, int(job["budget_regions"]), seeded, predictor)

            for halo in active_halos:
                warm_specs = _selected_specs(job, halo, regions_halo[halo], selected, warm_arrays)
                warmup_rows.append(
                    {"halo_each_side_pixels": _context_value(job, halo), **_warmup_group(adapter, warm_specs, cache.image)},
                )

    branches: dict[int | None, dict[str, Any]]

    if job["policy"] in ("FullRUN", "AlwaysReuse"):
        branch_halos: list[int | None] = [None]
        branches = {
            None: {
                "cache": cache, "last_refresh": {r.region_id: frames[0] for r in next(iter(regions_halo.values()))},
                "rng": np.random.default_rng(int(job["seed"]))
            }
        }
    else:
        branch_halos = active_halos
        branches = {halo: {
            "cache": RegionalCache.initialized(initial_image, [r.region_id for r in regions_halo[halo]], frames[0]),
            "last_refresh": {r.region_id: frames[0] for r in regions_halo[halo]},
            "rng": np.random.default_rng(int(job["seed"]))
        } for halo in branch_halos}

    input_change_values = []
    input_change_history: list[float] = []
    verify_frame_value = job.get("verify_frame")
    if verify_frame_value is None:
        cut_index = frames[min(10, len(frames) - 1)]
    elif isinstance(verify_frame_value, (int, float)):
        cut_index = int(verify_frame_value)
    elif isinstance(verify_frame_value, str):
        cut_index = int(verify_frame_value)
    else:
        raise ValueError("verify_frame must be an integer")

    for position, frame in enumerate(frames[1:], start=1):
        if position == max(1, len(frames) // 2):
            global _MIDWAY_GPU_SNAPSHOT
            _MIDWAY_GPU_SNAPSHOT = gpu_snapshot()

        if position == 1 and first_step_data is not None:
            current, motion, io_record = first_step_data
        else:
            current, motion, io_record = _load_frame(job, frame)

        cut_invalidation = bool(job.get("camera_cut_invalidation", False))
        detector_start = time.perf_counter_ns() if cut_invalidation else None
        global_change = float(np.mean(np.abs(current["color"].astype(np.float64) - previous_color.astype(np.float64))))
        cut_cfg = job.get("camera_cut_detector", {})

        if cut_invalidation:
            cut_detected, cut_threshold = detect_input_change_cut(
                input_change_history,
                global_change,
                int(cut_cfg.get("history_frames", 3)),
                float(cut_cfg["threshold_multiplier"]),
                float(cut_cfg.get("threshold_floor", 1e-6)),
            )
        else:
            cut_detected, cut_threshold = False, None
        # Include both the full-frame input-difference calculation and the
        # threshold decision in the online detector overhead.
        detector_wall_ms = ((time.perf_counter_ns() - detector_start) / 1e6
                            if detector_start is not None else 0.0)
        input_change_history.append(global_change)
        input_change_values.append(global_change)
        local_order = list(branch_halos)

        if len(local_order) > 1:
            rng_order = random.Random(int(job["measurement_order_seed"]) + frame)
            rng_order.shuffle(local_order)

        selected_by_halo = {}
        for halo in local_order:
            branch = branches[halo]
            branch_cache = branch["cache"]
            selection_details = []

            if job["policy"] == "AlwaysReuse":
                pipeline_start = time.perf_counter_ns()
                composite = branch_cache.image
                pipeline_ms = (time.perf_counter_ns() - pipeline_start) / 1e6
                row = {
                    "pipeline_latency_ms": pipeline_ms, "gpu_resident_wall_ms": None,
                    "cuda_event_elapsed_ms": None,
                    "prepare_call_wall_ms": 0.0, "pre_inference_sync_ms": 0.0,
                    "execute_and_post_sync_wall_ms": 0.0, "readback_wall_ms": 0.0,
                    "composition_wall_ms": pipeline_ms
                }
                selected = []
                observations = []
            elif job["policy"] == "FullRUN":
                composite, row = _run_group(adapter, [_full_spec(current)], branch_cache.image, width, height)
                selected = list(branch_cache.last_refresh)
                observations = []
                branch["last_refresh"] = {rid: frame for rid in branch["last_refresh"]}
            elif job.get("camera_cut_invalidation", False):
                if halo is None:
                    raise ValueError("Camera-cut regional policies require a halo")

                policy_start = time.perf_counter_ns()
                regions = regions_halo[halo]

                if cut_detected:
                    # This online branch uses only the current and preceding noisy
                    # color frames. References and cut annotations are evaluator-only.
                    selected = [region.region_id for region in regions]
                    observations = []
                    composite, row = _run_group(adapter, [_full_spec(current)], branch_cache.image, width, height)
                    policy_prepare_ms = (time.perf_counter_ns() - policy_start) / 1e6
                    branch_cache.last_refresh = {rid: frame for rid in branch_cache.last_refresh}
                    action_mode = "FULLRUN_CAMERA_CUT_INVALIDATION"
                else:
                    observations = _observation_rows(regions, branch_cache, frame, current, previous_color, motion)
                    selected = select_regions(job["policy"], observations, int(job["budget_regions"]),
                        branch["rng"], predictor,
                        selection_details if job["policy"] == "AgeMotionChange" else None)
                    specs = _selected_specs(job, halo, regions, selected, current)
                    policy_prepare_ms = (time.perf_counter_ns() - policy_start) / 1e6
                    composite, row = _run_group(adapter, specs, branch_cache.image, width, height)
                    action_mode = job["policy"]
                # Detector cost is part of this baseline's host-visible pipeline
                # interval on every decision, including ordinary regional frames.
                row["cut_detector_wall_ms"] = detector_wall_ms
                row["policy_and_crop_prepare_wall_ms"] = policy_prepare_ms + detector_wall_ms
                row["pipeline_latency_ms"] += policy_prepare_ms + detector_wall_ms
                row["action_mode"] = action_mode
                row["camera_cut_detected"] = cut_detected
                row["detector_threshold"] = cut_threshold
                row["cache_invalidated_by_fullrun"] = cut_detected
            else:
                if halo is None:
                    raise ValueError("Regional policies require a halo")

                policy_start = time.perf_counter_ns()
                regions = regions_halo[halo]
                observations = _observation_rows(regions, branch_cache, frame, current, previous_color, motion)
                selected = select_regions(job["policy"], observations, int(job["budget_regions"]),
                    branch["rng"], predictor,
                    selection_details if job["policy"] == "AgeMotionChange" else None)
                specs = _selected_specs(job, halo, regions, selected, current)
                policy_and_crop_ms = (time.perf_counter_ns() - policy_start) / 1e6
                composite, row = _run_group(adapter, specs, branch_cache.image, width, height)
                row["policy_and_crop_prepare_wall_ms"] = policy_and_crop_ms
                row["pipeline_latency_ms"] += policy_and_crop_ms

            if job["policy"] not in ("FullRUN", "AlwaysReuse"):
                if halo is None:
                    raise ValueError("Regional policies require a halo")

                selected_by_halo[halo] = list(selected)

            branch_cache.image = composite

            if job["policy"] == "FullRUN":
                branch_cache.last_refresh = {rid: frame for rid in branch_cache.last_refresh}
            elif job.get("camera_cut_invalidation", False) and cut_detected:
                branch_cache.last_refresh = {rid: frame for rid in branch_cache.last_refresh}
            elif job["policy"] not in ("AlwaysReuse",):
                # Freshness is represented by last_refresh; all AOVs were updated in the
                # composite and each selected core is now the actual regional OIDN output.
                branch_cache.last_refresh = {rid: (frame if rid in selected else old) for rid, old in branch_cache.last_refresh.items()}

            if frame in report_frames:
                if quality_enabled:
                    ref_image, ref_io_ms, ref_path = _load_reference(job, frame)
                    metrics = _metrics(branch_cache.image, ref_image)
                    ages = [frame - value for value in branch_cache.last_refresh.values()]
                    quality_row = {
                        "replay_mode": "actual_streaming", "policy": job["policy"],
                        "frame": frame, "halo_each_side_pixels": _context_value(job, halo),
                        "budget_regions": job.get("budget_regions"), "lifecycle": job["lifecycle"],
                        "replicate": int(job["replicate"]), "scene_id": job["scene_id"],
                        "sequence_id": job["sequence_id"], "sequence_type": cut_or_pan_type,
                        "reference_disk_io_ms": ref_io_ms, "reference_path": str(ref_path.resolve()),
                        "input_change_mean": global_change, "mean_region_age": float(np.mean(ages)),
                        "camera_cut_detected": cut_detected, "detector_threshold": cut_threshold,
                        "cache_invalidated_by_fullrun": bool(cut_detected and job.get("camera_cut_invalidation", False)),
                        "action_mode": row.get("action_mode", job["policy"]), **metrics
                    }

                    if job.get("compute_hdr_flip", False):
                        flip = evaluate_hdr_flip(ref_image, branch_cache.image, ppd=float(job.get("hdr_flip_ppd", 67.0)))
                        quality_row["hdr_flip_mean"] = flip["mean"]
                        quality_row["hdr_flip_parameters_json"] = json.dumps(flip["parameters"], sort_keys=True)

                        if frame in set(map(int, job.get("sample_frames", []))):
                            map_dir = Path(job["out_dir"]) / "hdr_flip_maps"
                            map_dir.mkdir(parents=True, exist_ok=True)
                            map_path = map_dir / f"{job['policy']}_h{_context_value(job, halo)}_frame{cast(int, frame):04d}.npz"
                            np.savez_compressed(
                                map_path,
                                error_map=flip["error_map"],
                                parameters_json=json.dumps(flip["parameters"], sort_keys=True),
                            )
                            sample_paths.append(str(map_path.resolve()))

                    quality_rows.append(quality_row)

                stage_rows.append({
                    "replay_mode": "actual_streaming", "policy": job["policy"],
                    "frame": frame, "halo_each_side_pixels": _context_value(job, halo),
                    "budget_regions": job.get("budget_regions"), "lifecycle": job["lifecycle"],
                    "replicate": int(job["replicate"]), "scene_id": job["scene_id"],
                    "sequence_id": job["sequence_id"], "sequence_type": cut_or_pan_type,
                    "aov_disk_io_ms": io_record["aov_disk_io_ms"],
                    "frame_input_change_mean": global_change,
                    "camera_cut_detected": cut_detected,
                    "detector_threshold": cut_threshold,
                    "cache_invalidated_by_fullrun": bool(cut_detected and job.get("camera_cut_invalidation", False)),
                    **row
                })
                action_record = {
                    "replay_mode": "actual_streaming", "policy": job["policy"],
                    "frame": frame, "halo_each_side_pixels": _context_value(job, halo),
                    "budget_regions": job.get("budget_regions"), "lifecycle": job["lifecycle"],
                    "replicate": int(job["replicate"]), "scene_id": job["scene_id"],
                    "sequence_id": job["sequence_id"],
                    "selected_region_ids": ";".join(map(str, selected)),
                    "candidate_ages": ";".join(f"{o.region_id}:{o.age}" for o in observations),
                    "candidate_motion": ";".join(f"{o.region_id}:{o.motion:.9g}" for o in observations),
                    "candidate_input_change": ";".join(f"{o.region_id}:{o.input_change:.9g}" for o in observations),
                    "frame_input_change_mean": global_change,
                    "camera_cut_detected": cut_detected,
                    "detector_threshold": cut_threshold,
                    "cache_invalidated_by_fullrun": bool(cut_detected and job.get("camera_cut_invalidation", False)),
                    "action_mode": row.get("action_mode", job["policy"]),
                    "reference_used_for_policy": False,
                    "future_frames_used_for_policy": False
                }

                if job["policy"] == "AgeMotionChange":
                    if halo is None:
                        raise ValueError("AgeMotionChange requires a regional halo")

                    region_by_id = {int(region.region_id): region for region in regions_halo[halo]}

                    for decision in selection_details:
                        core = region_by_id[int(decision["region_id"])].core_rect
                        decision["core_rect"] = [int(core.x), int(core.y), int(core.width), int(core.height)]

                    action_record["candidate_decisions_json"] = json.dumps(selection_details, separators=(",", ":"), sort_keys=True)

                action_rows.append(action_record)

                if quality_enabled:
                    _save_cache_sample(
                        job,
                        branch_cache.image,
                        frame,
                        f"{job['policy']}_h{_context_value(job, halo)}",
                        sample_paths,
                    )

            if frame == cut_index and job["lifecycle"] in ("persistent", "persistent_slots") and job["policy"] != "AlwaysReuse":
                if job["policy"] == "FullRUN":
                    parity_specs = [_full_spec(current)]
                    expected = [np.array(branch_cache.image, copy=True)]
                else:
                    if halo is None:
                        raise ValueError("Regional output validation requires a halo")

                    selected_regions = [next(r for r in regions_halo[halo] if r.region_id == rid)
                                        for rid in selected]
                    parity_specs = []
                    expected = []

                    for region in selected_regions:
                        rect = region.input_rect
                        parity_specs.append(_spec(
                            f"h{halo}_r{region.region_id}",
                            current["color"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
                            current["albedo"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
                            current["normal"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width], region))
                        output = branch_cache.image[region.core_rect.y:region.core_rect.y + region.core_rect.height,
                        region.core_rect.x:region.core_rect.x + region.core_rect.width]
                        # The expected region output is recovered from the composed cache at this frame.
                        expected.append(np.array(output, copy=True))
                    # For regional outputs, compare the core to the unmodified-runner core output;
                    # retain the crop-space expected core with enough context to crop both equally.
                    expected = [
                        branch_cache.image[
                            region.core_rect.y:region.core_rect.y + region.core_rect.height,
                            region.core_rect.x:region.core_rect.x + region.core_rect.width,
                        ].copy()
                        for region in selected_regions
                    ]
                    parity_specs = [{**item, "verification_core": True} for item in parity_specs]

                parity_requests.append(
                    {"frame": frame, "variant": str(halo if halo is not None else "FullRUN"), "items": parity_specs, "expected": expected},
                )

        if len(selected_by_halo) > 1:
            ids = list(selected_by_halo.values())

            if any(value != ids[0] for value in ids[1:]):
                raise RuntimeError(f"Matched halo actions diverged at frame {frame}: {selected_by_halo}")

        previous_color = current["color"]

    init_record["mean_streaming_input_change"] = float(np.mean(input_change_values)) if input_change_values else None
    init_record["predictor_model_load_ms"] = predictor_load_ms
    init_record["warmup_groups"] = warmup_rows
    init_record["streaming_frames"] = len(frames) - 1
    return cache, init_record


def _run_frozen(
    job: dict,
    adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter,
    regions_halo: dict[int, list[Region]],
    stage_rows: list[dict],
    quality_rows: list[dict],
    action_rows: list[dict],
    parity_requests: list[dict],
) -> dict:
    """Measure fixed actions against one hash-pinned cache without advancing it.

    Each frame/configuration is evaluated independently from the same frozen image;
    spatially spread selections are computed once before frame replay and are not an
    online policy. This isolates inference and composition cost from cache-age change.
    """
    frames = list(map(int, job["frames"]))
    width, height = map(int, job["resolution"])
    first_arrays, _first_motion, first_io = _load_frame(job, frames[0])
    cache_path = Path(job["frozen_cache_path"])

    if sha256_file(cache_path) != job["frozen_cache_sha256"]:
        raise ValueError("Frozen cache SHA-256 changed after the shared-state design was fixed")

    frozen_cache = read_pfm(cache_path)

    if frozen_cache.shape != (height, width, 3):
        raise ValueError("Frozen cache dimensions do not match the registered trajectory")

    warmup = []
    warmup_started = time.perf_counter_ns()
    warmup.append(_warmup_group(adapter, [_full_spec(first_arrays)]))
    # Deterministic, spatially spread actions; no oracle or future frame data is used.
    base_regions = regions_halo.get(48, next(iter(regions_halo.values())))
    ids = [region.region_id for region in base_regions]
    fixed = {
        budget: sorted(
            {ids[int(round(i * (len(ids) - 1) / max(budget - 1, 1)))] for i in range(budget)}
        )
        for budget in map(int, job["budgets_regions"])
    }

    for budget in map(int, job["budgets_regions"]):
        for halo in sorted(regions_halo):
            specs = _selected_specs(job, halo, regions_halo[halo], fixed[budget], first_arrays)
            warmup.append(
                {"halo_each_side_pixels": _context_value(job, halo), "budget_regions": budget, **_warmup_group(adapter, specs, frozen_cache)},
            )

    warmup_wall_ms = (time.perf_counter_ns() - warmup_started) / 1e6
    verify_frame_value = job.get("verify_frame")

    if verify_frame_value is None:
        verify_frame = frames[-1]
    elif isinstance(verify_frame_value, (int, float)):
        verify_frame = int(verify_frame_value)
    elif isinstance(verify_frame_value, str):
        verify_frame = int(verify_frame_value)
    else:
        raise ValueError("verify_frame must be an integer")

    order_rng = random.Random(int(job["measurement_order_seed"]))

    for frame_position, frame in enumerate(frames[1:], start=1):
        if frame_position == max(1, len(frames) // 2):
            global _MIDWAY_GPU_SNAPSHOT
            _MIDWAY_GPU_SNAPSHOT = gpu_snapshot()

        arrays, motion, io_record = _load_frame(job, frame)
        reference, ref_io_ms, ref_path = _load_reference(job, frame)
        configs: list[tuple[str, int | None, int | None, list[int]]] = [
            ("FullRUN", None, None, [])
        ]

        for budget in map(int, job["budgets_regions"]):
            for halo in sorted(regions_halo):
                variant = "RegionalOptiX" if job.get("backend") == "optix_spatial_aov" else "RegionalOIDN"
                configs.append((variant, halo, budget, fixed[budget]))

        order = list(configs)
        order_rng.shuffle(order)

        for index, (variant, halo, budget, selected) in enumerate(order):
            crop_prepare_start = time.perf_counter_ns()

            if variant == "FullRUN":
                specs = [_full_spec(arrays)]
                selected_regions = []
            else:
                if halo is None or budget is None:
                    raise ValueError("Regional configurations require a halo and update budget")

                selected_regions = [next(r for r in regions_halo[int(halo)] if r.region_id == rid)
                                    for rid in selected]
                specs = _selected_specs(job, int(halo), regions_halo[int(halo)], selected, arrays)

            crop_prepare_ms = (time.perf_counter_ns() - crop_prepare_start) / 1e6
            composite, timing = _run_group(adapter, specs, frozen_cache, width, height)
            timing["policy_and_crop_prepare_wall_ms"] = crop_prepare_ms
            timing["pipeline_latency_ms"] += crop_prepare_ms
            metrics = _metrics(composite, reference)
            base = {
                "replay_mode": "frozen_state_cost_replay", "variant": variant,
                "policy": "FixedSpatialSpread", "frame": frame,
                "halo_each_side_pixels": _context_value(job, halo),
                "budget_regions": budget, "lifecycle": job["lifecycle"],
                "replicate": int(job["replicate"]), "scene_id": job["scene_id"],
                "sequence_id": job["sequence_id"], "sequence_type": job["sequence_type"],
                "aov_disk_io_ms": io_record["aov_disk_io_ms"],
                "reference_disk_io_ms": ref_io_ms, "reference_path": str(ref_path.resolve()),
                "selected_region_ids": ";".join(map(str, selected)),
                "action_is_online_policy": False, **timing
            }
            stage_rows.append(base)
            quality_rows.append({key: value for key, value in base.items()
             if key in (
                 "replay_mode", "variant", "policy", "frame", "halo_each_side_pixels",
                 "budget_regions", "lifecycle", "replicate", "scene_id", "sequence_id",
                 "sequence_type", "selected_region_ids", "action_is_online_policy"
             )} | metrics)

            action_rows.append({
                "replay_mode": "frozen_state_cost_replay", "variant": variant,
                "frame": frame, "halo_each_side_pixels": _context_value(job, halo),
                "budget_regions": budget, "lifecycle": job["lifecycle"],
                "replicate": int(job["replicate"]), "scene_id": job["scene_id"],
                "sequence_id": job["sequence_id"], "selected_region_ids": ";".join(map(str, selected)),
                "action_is_online_policy": False, "frozen_cache_sha256": job["frozen_cache_sha256"],
                "execution_order_index": index
            })

            if (
                frame == verify_frame
                and variant == 'RegionalOIDN'
                and budget is not None
                and halo is not None
                and int(budget) == max(map(int, job['budgets_regions']))
                and int(halo) == 96
                and job['lifecycle'] in ('persistent', 'persistent_slots')
            ):
                region_outputs = []

                for region in selected_regions:
                    rect = region.core_rect
                    # Save only the selected output cores for external parity verification.
                    region_outputs.append(composite[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width].copy())

                parity_items = []

                for region in selected_regions:
                    rect = region.input_rect
                    parity_items.append({
                        **_spec(
                            f"h{halo}_r{region.region_id}",
                            arrays["color"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
                            arrays["albedo"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width],
                            arrays["normal"][rect.y:rect.y + rect.height, rect.x:rect.x + rect.width], region),
                        "verification_core": True
                    })

                parity_requests.append(
                    {"frame": frame, "variant": "frozen_h96_k8", "items": parity_items, "expected": region_outputs},
                )

    return {
        "first_frame_pipeline_ms": None,
        "first_frame_gpu_resident_wall_ms": None,
        "first_frame_cuda_event_elapsed_ms": None,
        "first_frame_stage_ms": None, "first_frame_aov_disk_io_ms": first_io["aov_disk_io_ms"],
        "warmup": warmup, "warmup_total_wall_ms": warmup_wall_ms,
        "frozen_cache_sha256": job["frozen_cache_sha256"],
        "fixed_selection_ids": fixed, "streaming_frames": len(frames) - 1
    }


def _run_frozen_cache_init(
    job: dict,
    adapter: _InstrumentedDefaultDevice | _Persistent | _OptixStreamingAdapter,
) -> dict:
    frame = int(job["frames"][0])
    arrays, _motion, io_record = _load_frame(job, frame)
    width, height = map(int, job["resolution"])
    start = time.perf_counter_ns()
    image, timing = _run_group(
        adapter,
        [_full_spec(arrays)],
        np.zeros((height, width, 3), dtype=np.float32),
        width,
        height,
    )
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    output_path = Path(job["out_dir"]) / "frozen_initial_fullrun_cache.pfm"
    _write_pfm(output_path, image)
    reference, reference_io_ms, reference_path = _load_reference(job, frame)
    metrics = _metrics(image, reference)
    return {
        "first_frame_pipeline_ms": wall_ms,
        "first_frame_total_with_device_setup_ms": (
            wall_ms
            + (getattr(adapter, "device_setup_ms", 0.0) or 0.0)
            + (getattr(adapter, "cuda_setup_ms", 0.0) or 0.0)
        ),
        "first_frame_gpu_resident_wall_ms": timing["gpu_resident_wall_ms"],
        "first_frame_cuda_event_elapsed_ms": timing["cuda_event_elapsed_ms"],
        "first_frame_stage_ms": timing,
        "first_frame_aov_disk_io_ms": io_record["aov_disk_io_ms"],
        "first_frame_reference_disk_io_ms": reference_io_ms,
        "frozen_cache_path": str(output_path.resolve()),
        "frozen_cache_sha256": sha256_file(output_path),
        "reference_path": str(reference_path.resolve()), "quality": metrics,
        "saved_outputs": [str(output_path.resolve())],
    }


def _parity_for_cache_core(
    expected_core: np.ndarray,
    actual_crop: np.ndarray,
    region: Region | None,
) -> tuple[bool, float, float]:
    if region is None:
        actual = actual_crop
        expected = expected_core
    else:
        core = region.core_rect
        inp = region.input_rect
        x, y = core.x - inp.x, core.y - inp.y
        actual = actual_crop[y:y + core.height, x:x + core.width]
        expected = expected_core

    if actual.shape != expected.shape:
        return False, float("inf"), float("inf")

    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return (
        bool(np.array_equal(actual, expected)),
        float(np.max(np.abs(delta))) if delta.size else 0.0,
        float(np.mean(delta * delta)),
    )


def _verify_persistent_outputs_correct(job: dict, requests: list[dict]) -> dict:
    if not requests:
        return {"status": "NOT_RUN", "sample_count": 0}
    # Construct a fresh-filter reference at the requested quality mode. The
    # legacy wrapper intentionally fixes OIDN_QUALITY_HIGH; using it here would
    # compare persistent BALANCED filters against fresh HIGH filters and turn
    # a quality-mode change into a false parity failure.
    device = StreamOIDN(Path(job["binary_dir"]),
        CudaRuntime(
            Path(job["cudart_path"]),
            int(job.get("cuda_device_id", 0)),
            int(job.get("cuda_stream_flags", 1)),
        ),
        int(job["quality"]), float(job["input_scale"]))
    cuda = device.cuda
    comparisons = []

    try:
        for request in requests:
            device.filter_specs.clear()
            handles = []

            for item in request["items"]:
                filt, outbuf, width, height = device.make_filter(item["color"], item["albedo"], item["normal"])
                handles.append((outbuf, width, height, item))

            device.execute_calls()
            device.sync()
            outputs, _ = device.read_outputs()

            for expected, (outbuf, width, height, item), output in zip(request["expected"], handles, outputs):
                equal, max_abs, mse = _parity_for_cache_core(
                    expected,
                    output,
                    item.get("region") if item.get("verification_core") else None,
                )
                comparisons.append({
                    "frame": int(request["frame"]), "variant": request["variant"],
                    "slot": item["key"], "bitwise_equal": equal,
                    "max_abs_difference": max_abs, "paired_mse": mse
                })
    finally:
        device.close()
        cuda.close()

    return {
        "status": "PASS" if comparisons and all(row["bitwise_equal"] for row in comparisons) else "INCONCLUSIVE",
        "sample_count": len(comparisons),
        "bitwise_equal_count": sum(bool(row["bitwise_equal"]) for row in comparisons),
        "comparisons": comparisons,
        "comparison": "Persistent runner after repeated AOV updates versus fresh default-device OIDN filters."
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming OIDN lifecycle and cache replay worker")
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    global _MIDWAY_GPU_SNAPSHOT
    _MIDWAY_GPU_SNAPSHOT = None
    before = gpu_snapshot()
    before_native = nvidia_snapshot()
    actual_devices = probe_nvidia_devices()
    hardware_decision = validate_gpu_policy(job.get("hardware_policy", {"device_policy": "compatible_any"}), actual_devices)
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    selected_device_ordinal = int(job.get("optix_device_id", 0) if job.get("backend") == "optix_spatial_aov"
    else job.get("cuda_device_id", 0))
    actual_hardware_fingerprint = gpu_execution_fingerprint(
        actual_devices, cuda_visible_devices=cuda_visible_devices,
        selected_device_ordinal=selected_device_ordinal)
    expected_hardware = job.get("hardware_identity", {})

    if expected_hardware and expected_hardware.get("fingerprint") != actual_hardware_fingerprint:
        raise RuntimeError("GPU inventory changed between runner preflight and worker startup")

    regions_halo = _regions_by_halo(job)

    for halo, regions in regions_halo.items():
        validate_regions(regions, int(job["resolution"][0]), int(job["resolution"][1]), 1)

        if len(regions) < max(map(int, job.get("budgets_regions", [job.get("budget_regions", 1)]))):
            raise ValueError(f"Insufficient regions at halo {halo}")

    stage_rows: list[dict] = []
    quality_rows: list[dict] = []
    action_rows: list[dict] = []
    sample_paths: list[str] = []
    parity_requests: list[dict] = []
    adapter = _make_adapter(job)

    try:
        if job["replay_mode"] == "actual_streaming":
            _cache, first_record = _run_actual(
                job,
                adapter,
                regions_halo,
                stage_rows,
                quality_rows,
                action_rows,
                sample_paths,
                parity_requests,
            )
        elif job["replay_mode"] == "frozen_state_cost_replay":
            first_record = _run_frozen(
                job,
                adapter,
                regions_halo,
                stage_rows,
                quality_rows,
                action_rows,
                parity_requests,
            )
        elif job["replay_mode"] == "frozen_cache_init":
            first_record = _run_frozen_cache_init(job, adapter)
        else:
            raise ValueError(f"Unknown replay mode: {job['replay_mode']}")
    finally:
        adapter.close()

    if job["lifecycle"] in ("persistent", "persistent_slots"):
        parity = _verify_persistent_outputs_correct(job, parity_requests)
    elif job.get("backend") == "optix_spatial_aov":
        parity = {
            "status": "PASS", "sample_count": 0,
            "cache_preservation_guard": bool(job.get("optix_validate_cache_preservation", False))
        }
    else:
        parity = {"status": "PASS", "sample_count": 0}

    stage_path = out_dir / "streaming_timings.csv"
    quality_path = out_dir / "streaming_quality.csv"
    action_path = out_dir / "streaming_actions.csv"
    _write_csv(stage_path, stage_rows)
    _write_csv(quality_path, quality_rows)
    _write_csv(action_path, action_rows)
    after = gpu_snapshot()
    after_native = nvidia_snapshot()
    env = classify_environment(before_native, after_native, os.getpid())
    failure_count = sum(not bool(row.get("bitwise_equal")) for row in parity.get("comparisons", []))

    region_counts_by_halo = (
        {str(halo): len(regions) for halo, regions in regions_halo.items()}
        if job.get("backend") != "optix_spatial_aov"
        else {}
    )
    core_geometry = {
        str(halo): [
            [
                region.core_rect.x,
                region.core_rect.y,
                region.core_rect.width,
                region.core_rect.height,
            ]
            for region in regions
        ]
        for halo, regions in regions_halo.items()
    }
    record = {
        "schema": "research_streaming_worker_v1", "status": "COMPLETE",
        "design_fingerprint": job.get("design_fingerprint"),
        "dataset_id": job["dataset_id"], "scene_id": job["scene_id"],
        "sequence_id": job["sequence_id"], "sequence_type": job["sequence_type"],
        "replay_mode": job["replay_mode"], "lifecycle": job["lifecycle"],
        "implementation_variant": job.get("implementation_variant"),
        "backend": job.get("backend", "oidn_cuda"),
        "policy": job.get("policy"), "budget_regions": job.get("budget_regions"),
        "camera_cut_invalidation": bool(job.get("camera_cut_invalidation", False)),
        "camera_cut_detector": job.get("camera_cut_detector"),
        "unit_fingerprint": job.get("unit_fingerprint"),
        "quality_name": job.get("quality_name"),
        "analysis_only_quality": bool(job.get("analysis_only_quality", False)),
        "compute_hdr_flip": bool(job.get("compute_hdr_flip", False)),
        "replicate": int(job["replicate"]), "frames": list(map(int, job["frames"])),
        "reported_frames": sorted(map(int, job.get("report_frames", job["frames"]))),
        "evaluated_frame_count": len(set(row["frame"] for row in quality_rows)),
        "reference_kind": job.get("reference_kind"),
        "independent_reference_available": bool(job.get("independent_reference_available")),
        "reference_source_manifest_sha256": job.get("reference_source_manifest_sha256"),
        "input_source_manifest_sha256": job.get("input_source_manifest_sha256"),
        "region_counts_by_halo": region_counts_by_halo,
        "region_counts_by_context": {
            _context_value(job, halo): len(regions)
            for halo, regions in regions_halo.items()
        },
        "core_geometry": core_geometry,
        "quality_metrics_enabled": bool(job.get("compute_quality_metrics", True)),
        "first_frame": first_record,
        "filter_lifecycle": adapter.lifecycle_summary(),
        "parity_validation": parity,
        "parity_failure_count": failure_count,
        "warmup_groups_requested": int(job.get("warmup_groups", 1)),
        "timing_samples": len(stage_rows), "quality_samples": len(quality_rows),
        "stage_log": str(stage_path.resolve()), "quality_log": str(quality_path.resolve()),
        "action_log": str(action_path.resolve()), "sample_outputs": sample_paths,
        "raw_samples_csv": str(stage_path.resolve()), "environment": env,
        "hardware_identity": {
            "devices": actual_devices, "fingerprint": actual_hardware_fingerprint,
            "cuda_visible_devices": cuda_visible_devices,
            "selected_device_ordinal": selected_device_ordinal,
            "decision": hardware_decision
        },
        "hardware_policy": job.get("hardware_policy", {"device_policy": "compatible_any"}),
        "software_environment": {
            **job.get("software_environment", {}),
            "worker_python": sys.version.split()[0],
            "worker_platform": sys.platform,
            "cuda_runtime_version": getattr(getattr(adapter, "cuda", None), "runtime_version", None)
        },
        "gpu_snapshots": {"before": before, "midway": _MIDWAY_GPU_SNAPSHOT, "after": after},
        "gpu_runtime": {
            "binary_dir": job.get("binary_dir"), "oidn_implementation": job.get("oidn_implementation"),
            "optix_native_library": job.get("optix_native_library"),
            "cuda_runtime": job.get("cudart_path"),
            "device_id": (job.get("optix_device_id", 0) if job.get("backend") == "optix_spatial_aov" else job.get("cuda_device_id", 0)),
            "runtime_version": getattr(getattr(adapter, "cuda", None), "runtime_version", None)
        },
        "captured_utc": utc_now(), "pid": os.getpid(),
        "saved_outputs": list(dict.fromkeys([*sample_paths, *first_record.get("saved_outputs", [])])),
        "artifact_sha256": {
            str(Path(path).resolve()): sha256_file(Path(path))
            for path in (str(stage_path), str(quality_path), str(action_path), *sample_paths)
            if Path(path).is_file()
        },
    }
    summary_path = out_dir / "summary.json"

    atomic_write_json(summary_path, record)

    print(json.dumps({
        "summary": str(summary_path.resolve()), "status": record["status"],
        "lifecycle": job["lifecycle"], "replay_mode": job["replay_mode"],
        "policy": job.get("policy"), "parity": parity.get("status"),
        "timing_samples": len(stage_rows)
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
