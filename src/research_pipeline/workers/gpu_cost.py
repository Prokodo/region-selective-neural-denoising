import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ..core.io import atomic_write_json, sha256_file, utc_now as _shared_utc
from ..denoising.native_runtime import read_pfm
from ..denoising.oidn_capi import DefaultDeviceOIDN, validate_oidn_implementation


def _utc() -> str:
    return _shared_utc()


def _write_csv_atomic(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


class CudaRuntime:
    """CUDA runtime stream/events used by OIDN through oidnNewCUDADevice."""

    def __init__(self, cudart_path: Path, device_id: int, stream_flags: int):
        if os.name != "nt":
            raise RuntimeError("The frozen CUDA runtime shim currently targets Windows")
        self.lib = ctypes.WinDLL(str(cudart_path))
        self.lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self.lib.cudaSetDevice.restype = ctypes.c_int
        self.lib.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.cudaRuntimeGetVersion.restype = ctypes.c_int
        self.lib.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.lib.cudaStreamCreateWithFlags.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int
        self.lib.cudaEventCreateWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        self.lib.cudaEventCreateWithFlags.restype = ctypes.c_int
        self.lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaEventDestroy.restype = ctypes.c_int
        self.lib.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.cudaEventRecord.restype = ctypes.c_int
        self.lib.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaEventSynchronize.restype = ctypes.c_int
        self.lib.cudaEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
            ctypes.c_void_p
        ]
        self.lib.cudaEventElapsedTime.restype = ctypes.c_int
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self._check(self.lib.cudaSetDevice(int(device_id)), "cudaSetDevice")
        version = ctypes.c_int()
        self._check(self.lib.cudaRuntimeGetVersion(ctypes.byref(version)), "cudaRuntimeGetVersion")
        self.runtime_version = int(version.value)
        self.stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreateWithFlags(ctypes.byref(self.stream), int(stream_flags)), "cudaStreamCreateWithFlags")
        self._owned_events: list[ctypes.c_void_p] = []

    def _check(self, code: int, stage: str) -> None:
        if code:
            message = self.lib.cudaGetErrorString(code)
            raise RuntimeError(f"{stage} failed: cuda error {code}: {message.decode(errors='replace') if message else ''}")

    def new_event(self) -> ctypes.c_void_p:
        event = ctypes.c_void_p()
        self._check(self.lib.cudaEventCreateWithFlags(ctypes.byref(event), 0), "cudaEventCreateWithFlags")
        self._owned_events.append(event)
        return event

    def record(self, event: ctypes.c_void_p) -> None:
        self._check(self.lib.cudaEventRecord(event, self.stream), "cudaEventRecord")

    def elapsed_ms(self, start: ctypes.c_void_p, end: ctypes.c_void_p) -> float:
        self._check(self.lib.cudaEventSynchronize(end), "cudaEventSynchronize")
        elapsed = ctypes.c_float()
        self._check(self.lib.cudaEventElapsedTime(ctypes.byref(elapsed), start, end), "cudaEventElapsedTime")
        return float(elapsed.value)

    def close(self) -> None:
        for event in reversed(self._owned_events):
            try:
                self._check(self.lib.cudaEventDestroy(event), "cudaEventDestroy")
            except (RuntimeError, OSError, ctypes.ArgumentError):
                pass

        if getattr(self, "stream", None):
            try:
                self._check(self.lib.cudaStreamDestroy(self.stream), "cudaStreamDestroy")
            except (RuntimeError, OSError, ctypes.ArgumentError):
                pass


class StreamOIDN:
    def __init__(self, binary_dir: Path, cuda: CudaRuntime, quality: int, input_scale: float):
        self._dll_cookie = os.add_dll_directory(str(binary_dir))
        self.api = ctypes.CDLL(str(binary_dir / "OpenImageDenoise.dll"))
        a = self.api
        a.oidnNewCUDADevice.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        a.oidnNewCUDADevice.restype = ctypes.c_void_p
        a.oidnCommitDevice.argtypes = [ctypes.c_void_p]
        a.oidnSyncDevice.argtypes = [ctypes.c_void_p]
        a.oidnNewFilter.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        a.oidnNewFilter.restype = ctypes.c_void_p
        a.oidnNewBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        a.oidnNewBuffer.restype = ctypes.c_void_p
        a.oidnWriteBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        a.oidnReadBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
        a.oidnSetFilterImage.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_size_t
        ]

        a.oidnSetFilterBool.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        a.oidnSetFilterFloat.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
        a.oidnSetFilterInt.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        a.oidnCommitFilter.argtypes = [ctypes.c_void_p]
        a.oidnExecuteFilter.argtypes = [ctypes.c_void_p]
        a.oidnGetDeviceError.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
        a.oidnGetDeviceError.restype = ctypes.c_int
        a.oidnReleaseFilter.argtypes = [ctypes.c_void_p]
        a.oidnReleaseBuffer.argtypes = [ctypes.c_void_p]
        a.oidnReleaseDevice.argtypes = [ctypes.c_void_p]
        self.buffers: list[int] = []
        self.filters: list[int] = []
        self.filter_specs: list[dict] = []
        ids = (ctypes.c_int * 1)(0)
        streams = (ctypes.c_void_p * 1)(cuda.stream.value)
        self.device = a.oidnNewCUDADevice(ids, streams, 1)

        if not self.device:
            raise RuntimeError("oidnNewCUDADevice(deviceID=0, caller CUDA stream) failed")
        t0 = time.perf_counter_ns()
        a.oidnCommitDevice(self.device)
        self.device_commit_ms = (time.perf_counter_ns() - t0) / 1e6
        self.check_error("commit device")
        self.quality = int(quality)
        self.input_scale = float(input_scale)
        self.cuda = cuda
        self.write_event_pairs: list[tuple[ctypes.c_void_p, ctypes.c_void_p]] = []
        self.filter_commit_event_pairs: list[tuple[ctypes.c_void_p, ctypes.c_void_p]] = []
        self.stage_ms = {
            "buffer_allocation_api_ms": 0.0,
            "host_array_pack_ms": 0.0,
            "buffer_write_api_ms": 0.0,
            "filter_create_and_config_api_ms": 0.0,
            "filter_commit_api_ms": 0.0,
        }

    def check_error(self, stage: str) -> None:
        msg = ctypes.c_char_p()
        code = self.api.oidnGetDeviceError(self.device, ctypes.byref(msg))

        if code:
            raise RuntimeError(f"OIDN error at {stage}: code={code}, message={msg.value!r}")

    def _new_buffer(self, arr: np.ndarray, transfer: bool) -> int:
        if transfer:
            pack0 = time.perf_counter_ns()
            contiguous = np.ascontiguousarray(arr, dtype=np.float32)
            raw = contiguous.tobytes(order="C")
            self.stage_ms["host_array_pack_ms"] += (time.perf_counter_ns() - pack0) / 1e6
        else:
            contiguous = np.ascontiguousarray(arr, dtype=np.float32)
            raw = None
        t0 = time.perf_counter_ns()
        buf = self.api.oidnNewBuffer(self.device, int(contiguous.nbytes))
        self.stage_ms["buffer_allocation_api_ms"] += (time.perf_counter_ns() - t0) / 1e6

        if not buf:
            raise RuntimeError(f"OIDN buffer allocation failed for {contiguous.shape}")
        self.buffers.append(buf)
        if transfer:
            if raw is None:
                raise RuntimeError("Transfer buffers require packed image bytes")

            payload = ctypes.create_string_buffer(raw)
            event_start, event_end = self.cuda.new_event(), self.cuda.new_event()
            self.cuda.record(event_start)
            t0 = time.perf_counter_ns()
            self.api.oidnWriteBuffer(buf, 0, len(raw), ctypes.cast(payload, ctypes.c_void_p))
            self.stage_ms["buffer_write_api_ms"] += (time.perf_counter_ns() - t0) / 1e6
            self.cuda.record(event_end)
            self.write_event_pairs.append((event_start, event_end))
        return buf

    def make_filter(self, color: np.ndarray, albedo: np.ndarray, normal: np.ndarray) -> tuple[int, int, int, int]:
        h, w, _ = color.shape
        t0 = time.perf_counter_ns()
        bufs = [self._new_buffer(x, True) for x in (color, albedo, normal)]
        bufs.append(self._new_buffer(np.empty_like(color), False))
        filt = self.api.oidnNewFilter(self.device, b"RT")

        if not filt:
            raise RuntimeError("OIDN RT filter creation failed")

        self.filters.append(filt)
        for name, buf in zip((b"color", b"albedo", b"normal", b"output"), bufs):
            self.api.oidnSetFilterImage(filt, name, buf, 3, w, h, 0, 0, 0)

        self.api.oidnSetFilterBool(filt, b"hdr", True)
        self.api.oidnSetFilterFloat(filt, b"inputScale", self.input_scale)
        self.api.oidnSetFilterInt(filt, b"quality", self.quality)
        self.stage_ms["filter_create_and_config_api_ms"] += (time.perf_counter_ns() - t0) / 1e6
        event_start, event_end = self.cuda.new_event(), self.cuda.new_event()

        self.cuda.record(event_start)
        t0 = time.perf_counter_ns()
        self.api.oidnCommitFilter(filt)
        self.stage_ms["filter_commit_api_ms"] += (time.perf_counter_ns() - t0) / 1e6
        self.cuda.record(event_end)
        self.filter_commit_event_pairs.append((event_start, event_end))
        self.check_error(f"commit {w}x{h} filter")
        self.filter_specs.append({"filter": filt, "output_buffer": bufs[3], "width": w, "height": h})
        return filt, bufs[3], w, h

    def execute_calls(self) -> float:
        t0 = time.perf_counter_ns()
        for spec in self.filter_specs:
            self.api.oidnExecuteFilter(spec["filter"])

        return (time.perf_counter_ns() - t0) / 1e6

    def sync(self) -> float:
        t0 = time.perf_counter_ns()
        self.api.oidnSyncDevice(self.device)
        elapsed = (time.perf_counter_ns() - t0) / 1e6
        self.check_error("sync device")
        return elapsed

    def read_outputs(self) -> tuple[list[np.ndarray], float]:
        result = []
        elapsed = 0.0

        for spec in self.filter_specs:
            w, h = int(spec["width"]), int(spec["height"])
            raw = ctypes.create_string_buffer(w * h * 3 * 4)
            t0 = time.perf_counter_ns()
            self.api.oidnReadBuffer(spec["output_buffer"], 0, len(raw), ctypes.cast(raw, ctypes.c_void_p))
            elapsed += (time.perf_counter_ns() - t0) / 1e6
            result.append(np.frombuffer(raw.raw, dtype=np.float32).reshape(h, w, 3).copy())

        self.check_error("read output buffers")
        return result, elapsed

    def write_event_elapsed_sums(self) -> tuple[float, float]:
        transfer = sum(self.cuda.elapsed_ms(a, b) for a, b in self.write_event_pairs)
        commits = sum(self.cuda.elapsed_ms(a, b) for a, b in self.filter_commit_event_pairs)
        return transfer, commits

    def close(self) -> None:
        for filt in self.filters:
            self.api.oidnReleaseFilter(filt)

        for buf in self.buffers:
            self.api.oidnReleaseBuffer(buf)

        if self.device:
            self.api.oidnReleaseDevice(self.device)
            self.device = None

        self._dll_cookie.close()


def gpu_snapshot() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"status": "UNAVAILABLE", "error": "nvidia-smi was not found"}

    query = subprocess.run(
        [
            exe,
            "--query-gpu=name,driver_version,driver_model.current,pstate,utilization.gpu,temperature.gpu,clocks.gr,clocks_throttle_reasons.active,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    compute = subprocess.run(
        [exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    full = subprocess.run([exe], capture_output=True, text=True, timeout=15, check=False)
    graphic_rows = []
    in_processes = False

    for line in full.stdout.splitlines():
        if line.strip().startswith("Processes:"):
            in_processes = True
        elif in_processes and line.strip().startswith("|") and ("C+G" in line or " C " in line):
            graphic_rows.append(line.strip())
    return {
        "status": "AVAILABLE" if query.returncode == 0 else "ERROR",
        "query_returncode": query.returncode,
        "gpu_csv": query.stdout.strip() or None,
        "gpu_error": query.stderr.strip() or None,
        "compute_process_returncode": compute.returncode,
        "compute_process_csv": compute.stdout.strip() or None,
        "compute_process_error": compute.stderr.strip() or None,
        "visible_graphics_process_rows": graphic_rows,
        "driver_model_is_wddm": "WDDM" in full.stdout,
        "full_nvidia_smi_sha256": hashlib.sha256(full.stdout.encode("utf-8", errors="replace")).hexdigest(),
    }


def _output_quality_against_default(
    job: dict,
    source_arrays: dict,
    regions: list[dict],
    stream_outputs: list[np.ndarray],
) -> dict:
    validate_oidn_implementation(job["oidn_implementation"])
    default = DefaultDeviceOIDN(Path(job["binary_dir"]))

    reference_outputs = []
    try:
        if job["variant"] == "FullRUN":
            specs = [(source_arrays["color"], source_arrays["albedo"], source_arrays["normal"])]
        else:
            specs = []
            for region in regions:
                x, y, w, h = map(int, region["input_rect"])
                specs.append(
                    (
                        source_arrays["color"][y:y + h, x:x + w],
                        source_arrays["albedo"][y:y + h, x:x + w],
                        source_arrays["normal"][y:y + h, x:x + w],
                    )
                )
        filters = [default.make_filter(*parts)[0] for parts in specs]
        default.execute_group(filters)
        # Output buffers remain owned by the device; read them without recreating filters.
        output_handles = []
        # Four buffers are allocated per filter in the order color, albedo, normal, output.
        for i, parts in enumerate(specs):
            start = i * 4
            output_handles.append((default.buffers[start + 3], parts[0].shape[1], parts[0].shape[0]))
        reference_outputs = [default.read_output(buf, w, h) for buf, w, h in output_handles]
    finally:
        default.close()

    if len(reference_outputs) != len(stream_outputs):
        return {"output_match": False, "reason": "different output counts"}

    max_abs, mse, all_equal = 0.0, 0.0, True
    pixel_count = 0

    for actual, reference in zip(stream_outputs, reference_outputs):
        if actual.shape != reference.shape:
            return {"output_match": False, "reason": "output shapes differ"}
        delta = actual.astype(np.float64) - reference.astype(np.float64)
        max_abs = max(max_abs, float(np.max(np.abs(delta))) if delta.size else 0.0)
        mse += float(np.sum(delta * delta))
        pixel_count += int(delta.size)
        all_equal = all_equal and bool(np.array_equal(actual, reference))
    return {
        "output_match": True, "bitwise_equal": all_equal, "max_abs_difference": max_abs,
        "paired_pixel_mse": mse / max(1, pixel_count),
        "comparison": "caller-stream OIDN vs default-device OIDN C-API",
    }


def _compose(
    job: dict,
    source_arrays: dict,
    regions: list[dict],
    outputs: list[np.ndarray],
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter_ns()
    if job["variant"] == "FullRUN":
        composite = outputs[0].copy()
    else:
        # Input color is a timing-only, same-shape stand-in for the REUSE cache frame.
        # It never enters a quality metric; the time measured is the same core-paste operation.
        composite = source_arrays["color"].copy()
        for region, out in zip(regions, outputs):
            cx, cy, cw, ch = map(int, region["core_rect"])
            ix, iy, _, _ = map(int, region["input_rect"])
            sx, sy = cx - ix, cy - iy
            composite[cy : cy + ch, cx : cx + cw] = out[sy : sy + ch, sx : sx + cw]

    return composite, (time.perf_counter_ns() - t0) / 1e6


def _run_group(
    device: StreamOIDN,
    cuda: CudaRuntime,
    source_arrays: dict,
    regions: list[dict],
    job: dict,
    timing_mode: str,
    event_start: ctypes.c_void_p,
    event_end: ctypes.c_void_p,
    readback: bool = True,
) -> dict:
    event_on = timing_mode == "with_cuda_events"
    e2e_start = time.perf_counter_ns()
    call_start = time.perf_counter_ns()
    if event_on:
        cuda.record(event_start)

    execute_api_ms = device.execute_calls()
    if event_on:
        cuda.record(event_end)

    sync_wait_ms = device.sync()
    execute_sync_wall_ms = (time.perf_counter_ns() - call_start) / 1e6
    output_images: list[np.ndarray] = []
    readback_ms = 0.0
    composition_ms = 0.0

    if readback:
        output_images, readback_ms = device.read_outputs()
        composite, composition_ms = _compose(job, source_arrays, regions, output_images)
        del composite

    e2e_ms = (time.perf_counter_ns() - e2e_start) / 1e6
    cuda_event_ms = cuda.elapsed_ms(event_start, event_end) if event_on else None
    return {
        "timing_mode": timing_mode,
        "host_execute_api_ms": execute_api_ms,
        "host_sync_wait_ms": sync_wait_ms,
        "execute_and_sync_wall_ms": execute_sync_wall_ms,
        "readback_ms": readback_ms,
        "composition_ms": composition_ms,
        "end_to_end_latency_ms": e2e_ms,
        "cuda_event_elapsed_ms": cuda_event_ms,
        "timestamp_utc": _utc(),
        "output_images": output_images,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OIDN controlled CUDA stream cost worker")
    parser.add_argument("--job", required=True, type=Path)
    args = parser.parse_args()

    job = json.loads(args.job.read_text(encoding="utf-8"))
    wall_start_ns = time.perf_counter_ns()

    snapshots: dict[str, dict] = {"before": gpu_snapshot()}
    input_paths = {key: Path(value) for key, value in job["input_paths"].items()}

    hash_start = time.perf_counter_ns()
    input_hashes = {key: sha256_file(path) for key, path in input_paths.items()}
    input_hashing_ms = (time.perf_counter_ns() - hash_start) / 1e6
    for role, expected in (job.get("input_sha256") or {}).items():
        if input_hashes.get(role) != expected:
            raise ValueError(f"Input SHA-256 changed after the frozen design for {role}")

    reference_path = Path(job["reference_path"])
    if sha256_file(reference_path) != job.get("reference_sha256"):
        raise ValueError("Independent reference SHA-256 changed after the frozen design")

    for filename, expected in (job.get("oidn_runtime_sha256") or {}).items():
        if sha256_file(Path(job["binary_dir"]) / filename) != expected:
            raise ValueError(f"OIDN runtime SHA-256 changed after the frozen design: {filename}")

    validate_oidn_implementation(job["oidn_implementation"])
    if sha256_file(Path(job["cudart_path"])) != job.get("cudart_sha256"):
        raise ValueError("CUDA runtime SHA-256 changed after the frozen design")

    cold_frame_start_ns = time.perf_counter_ns()
    load_start = time.perf_counter_ns()
    source_arrays = {key: read_pfm(path) for key, path in input_paths.items()}
    input_load_ms = (time.perf_counter_ns() - load_start) / 1e6
    width, height = map(int, job["resolution"])

    if any(image.shape != (height, width, 3) for image in source_arrays.values()):
        raise ValueError("Profile PFM dimensions are inconsistent with the frozen dataset manifest")

    regions = list(job.get("regions", []))
    crop_start = time.perf_counter_ns()

    crops = []
    if job["variant"] == "FullRUN":
        crops.append((source_arrays["color"], source_arrays["albedo"], source_arrays["normal"]))
    else:
        if len(regions) != int(job["budget_regions"]):
            raise ValueError("The fixed oracle selection count does not match the configured refresh budget")

        for region in regions:
            x, y, w, h = map(int, region["input_rect"])
            crops.append(
                (
                    source_arrays["color"][y:y + h, x:x + w],
                    source_arrays["albedo"][y:y + h, x:x + w],
                    source_arrays["normal"][y:y + h, x:x + w],
                )
            )
    host_crop_ms = (time.perf_counter_ns() - crop_start) / 1e6

    cuda_path = Path(job["cudart_path"])
    cuda_start = time.perf_counter_ns()
    cuda = CudaRuntime(cuda_path, int(job.get("cuda_device_id", 0)), int(job.get("cuda_stream_flags", 1)))
    cuda_init_ms = (time.perf_counter_ns() - cuda_start) / 1e6
    group_start, group_end = cuda.new_event(), cuda.new_event()
    init_start = time.perf_counter_ns()

    device = None
    device = StreamOIDN(Path(job["binary_dir"]), cuda, int(job.get("quality", 6)), float(job.get("input_scale", 1.0)))
    oidn_device_setup_wall_ms = (time.perf_counter_ns() - init_start) / 1e6
    try:
        buffer_setup_start = time.perf_counter_ns()
        for color, albedo, normal in crops:
            device.make_filter(color, albedo, normal)

        setup_sync_ms = device.sync()
        write_event_ms, filter_commit_event_ms = device.write_event_elapsed_sums()
        buffer_filter_setup_wall_ms = (time.perf_counter_ns() - buffer_setup_start) / 1e6

        # The first call is reported as cold first-use; it is followed by the configured warm-ups.
        cold = _run_group(device, cuda, source_arrays, regions, job, "with_cuda_events", group_start, group_end, readback=True)
        cold.pop("output_images", None)
        cold_e2e_wall_ms = (time.perf_counter_ns() - cold_frame_start_ns) / 1e6
        for _ in range(int(job["warmup_groups_after_cold"])):
            _run_group(device, cuda, source_arrays, regions, job, "without_cuda_events", group_start, group_end, readback=False)

        # Counterbalanced pairs make event-instrumentation overhead observable while keeping
        # identical filters, inputs, outputs, and synchronization in both timing modes.
        rng = random.Random(int(job["measurement_order_seed"]))
        order = []
        for pair in range(int(job["measured_groups_per_timing_mode"])):
            pair_modes = ["with_cuda_events", "without_cuda_events"]
            rng.shuffle(pair_modes)
            order.extend((pair, mode, position) for position, mode in enumerate(pair_modes))
        rng.shuffle(order)
        raw_rows = []
        latest_outputs: list[np.ndarray] = []
        for sample_index, (pair, timing_mode, position) in enumerate(order):
            snapshots_before = None
            if sample_index == len(order) // 2:
                snapshots["midway"] = gpu_snapshot()

            row = _run_group(
                device,
                cuda,
                source_arrays,
                regions,
                job,
                timing_mode,
                group_start,
                group_end,
                readback=True,
            )
            output_images = row.pop("output_images", [])

            if output_images:
                latest_outputs = output_images

            row.update({
                "experiment_id": job["experiment_id"], "scene_id": job["scene_id"],
                "dataset_id": job["dataset_id"], "sequence_id": job["sequence_id"],
                "frame": int(job["frame"]), "state_schedule": job["state_schedule"],
                "state_sha256": job["state_sha256"], "replicate": int(job["replicate"]),
                "execution_order_index": int(job["execution_order_index"]),
                "variant": job["variant"], "halo_each_side_pixels": job.get("halo_each_side_pixels"),
                "budget_regions": job.get("budget_regions"), "region_count": len(regions),
                "selected_region_ids": ";".join(str(r["region_id"]) for r in regions),
                "fixed_selection_source": job.get("fixed_selection_source"),
                "paired_measurement_pair": pair, "within_pair_position": position,
                "sample_index": sample_index,
            })
            raw_rows.append(row)

        snapshots["after"] = gpu_snapshot()
        measured_wall_end_utc = _utc()
        # Verify that external-stream instrumentation changes neither numerical output nor
        # the original default-device OIDN path for this exact scene/frame/geometry.
        if not latest_outputs:
            latest_outputs, _ = device.read_outputs()

        output_parity = _output_quality_against_default(job, source_arrays, regions, latest_outputs)
        if job.get("require_default_stream_output_match", True) and not output_parity.get("bitwise_equal"):
            raise RuntimeError(f"Custom CUDA stream changed OIDN output: {output_parity}")

        telemetry_samples = [snapshots[k] for k in ("before", "midway", "after") if k in snapshots]
        wddm = any(s.get("driver_model_is_wddm") for s in telemetry_samples)

        utils = []
        for snap in telemetry_samples:
            try:
                utils.append(int(snap["gpu_csv"].split(",")[4].strip()))
            except (KeyError, IndexError, ValueError, AttributeError):
                pass

        graphics_contexts = sum(len(s.get("visible_graphics_process_rows", [])) for s in telemetry_samples)
        if wddm and (graphics_contexts or any(value > int(job.get("exploratory_utilization_threshold_percent", 2)) for value in utils)):
            environment_classification = "EXPLORATORY_WDDM_GRAPHICS_ACTIVITY_OR_CONTEXTS_OBSERVED"
        elif wddm:
            environment_classification = "EXPLORATORY_WDDM_NONEXCLUSIVE_NO_ACTIVITY_OBSERVED"
        elif graphics_contexts or any(value > int(job.get("exploratory_utilization_threshold_percent", 2)) for value in utils):
            environment_classification = "EXPLORATORY_EXTERNAL_GPU_ACTIVITY_OBSERVED"
        else:
            environment_classification = "NO_EXTERNAL_ACTIVITY_OBSERVED_NOT_EXCLUSIVITY_PROOF"

        samples_path = Path(job["out_dir"]) / "raw_samples.csv"
        fields = [
            "timestamp_utc", "experiment_id", "scene_id", "dataset_id", "sequence_id", "frame",
            "state_schedule", "state_sha256", "replicate", "execution_order_index", "variant",
            "halo_each_side_pixels", "budget_regions", "region_count", "selected_region_ids",
            "fixed_selection_source", "timing_mode", "paired_measurement_pair", "within_pair_position",
            "sample_index", "host_execute_api_ms", "host_sync_wait_ms", "execute_and_sync_wall_ms",
            "readback_ms", "composition_ms", "end_to_end_latency_ms", "cuda_event_elapsed_ms"
        ]
        _write_csv_atomic(samples_path, raw_rows, fields)

        total_pixels = width * height
        core_pixels = sum(int(r["core_rect"][2]) * int(r["core_rect"][3]) for r in regions)
        input_pixels = sum(int(r["input_rect"][2]) * int(r["input_rect"][3]) for r in regions)
        record = {
            "schema": "research_gpu_cost_measurement_v1", "status": "COMPLETE",
            "experiment_id": job["experiment_id"], "scene_id": job["scene_id"],
            "dataset_id": job["dataset_id"], "sequence_id": job["sequence_id"],
            "frame": int(job["frame"]), "state_schedule": job["state_schedule"],
            "state_sha256": job["state_sha256"], "reference_variant": job["reference_variant"],
            "resolution": [width, height], "variant": job["variant"],
            "halo_each_side_pixels": job.get("halo_each_side_pixels"),
            "budget_regions": job.get("budget_regions"), "regions": regions,
            "region_count": len(regions), "selected_region_ids": [int(r["region_id"]) for r in regions],
            "fixed_selection_source": job.get("fixed_selection_source"),
            "selection_is_offline_oracle": job["variant"] != "FullRUN",
            "total_frame_pixels": total_pixels, "updated_core_pixels": core_pixels,
            "input_context_pixels": input_pixels,
            "updated_core_pixel_fraction": core_pixels / total_pixels,
            "context_input_pixel_ratio_to_full_frame": input_pixels / total_pixels if job["variant"] != "FullRUN" else 1.0,
            "quality": int(job.get("quality", 6)), "hdr": True,
            "input_scale": float(job.get("input_scale", 1.0)),
            "setup_stages_ms": {
                "input_file_sha256_hashing": input_hashing_ms,
                "input_file_read": input_load_ms, "host_region_crop_views": host_crop_ms,
                "cuda_runtime_stream_and_events_setup": cuda_init_ms,
                "oidn_device_create_and_commit_wall": oidn_device_setup_wall_ms,
                **device.stage_ms,
                "oidn_device_sync_after_buffer_filter_setup": setup_sync_ms,
                "buffer_and_filter_setup_total_wall": buffer_filter_setup_wall_ms,
                "stream_elapsed_for_oidn_writebuffer_calls_sum": write_event_ms,
                "stream_elapsed_for_oidn_commitfilter_calls_sum": filter_commit_event_ms,
            },
            "cuda_runtime_version_integer": cuda.runtime_version,
            "cold_first_use_sample": cold,
            "cold_first_frame_e2e_wall_ms": cold_e2e_wall_ms,
            "warmup_groups_after_cold": int(job["warmup_groups_after_cold"]),
            "measured_groups_per_timing_mode": int(job["measured_groups_per_timing_mode"]),
            "raw_samples_csv": str(samples_path.resolve()),
            "raw_samples_sha256": sha256_file(samples_path),
            "process_replicate": int(job["replicate"]), "process_id": os.getpid(),
            "host": platform.node(), "captured_utc": _utc(),
            "measured_wall_window_ended_utc": measured_wall_end_utc,
            "input_sha256": {str(k): v for k, v in input_hashes.items()},
            "oidn_implementation": job["oidn_implementation"],
            "oidn_runtime_sha256": job["oidn_runtime_sha256"],
            "cudart_sha256": sha256_file(cuda_path),
            "environment_classification": environment_classification,
            "environment_activity_summary": {
                "wddm_observed": wddm, "gpu_utilization_samples_percent": utils,
                "visible_graphics_context_rows_across_snapshots": graphics_contexts,
                "nvidia_smi_snapshots": snapshots,
            },
            "default_device_output_parity": output_parity,
        }

        out_path = Path(job["out_path"])
        atomic_write_json(out_path, record)
        print(json.dumps({
            "record": str(out_path.resolve()), "status": "COMPLETE",
            "environment": environment_classification,
            "output_bitwise_equal": output_parity.get("bitwise_equal")
        }))
    finally:
        if device is not None:
            device.close()
        cuda.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"GPU COST WORKER FAILURE: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
