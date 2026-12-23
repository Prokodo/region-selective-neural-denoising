import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import ctypes
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from ..data.geometry import Rect, Region
from ..core.io import sha256_file
from ..workers import gpu_cost as _gpu_cost


ROOT = Path(__file__).resolve().parents[3]
NATIVE_DIR = ROOT / "src" / "native"
NATIVE_CMAKE = NATIVE_DIR / "CMakeLists.txt"
DEFAULT_OPTIX_ROOT = ROOT / "vendor" / "Falcor" / "external" / "packman" / "optix"
DEFAULT_NATIVE_DLL = ROOT / "tmp" / "optix_standalone" / "research_optix_backend.dll"
DEFAULT_NATIVE_EXE = ROOT / "tmp" / "optix_standalone" / "research_optix_denoiser.exe"


def _native_source_sha256() -> str:
    digest = hashlib.sha256()

    for path in sorted(
        candidate
        for candidate in NATIVE_DIR.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in {".cpp", ".h", ".hpp"}
    ):
        digest.update(path.relative_to(NATIVE_DIR).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")

    return digest.hexdigest()


@dataclass(frozen=True)
class BackendConfig:
    width: int
    height: int
    tile_width: int = 160
    tile_height: int = 160


@runtime_checkable
class DenoiserBackend(Protocol):
    """Small lifecycle API; policies/cache composition remain in the pipeline."""

    backend_id: str

    def close(self) -> None: ...

    def synchronize(self) -> None: ...

    def initialize(self, config: BackendConfig) -> None: ...

    def denoise_full(self, color: np.ndarray, albedo: np.ndarray, normal: np.ndarray) -> np.ndarray: ...

    def denoise_regions(self, color: np.ndarray, albedo: np.ndarray, normal: np.ndarray, regions: Sequence[Region | Rect], cache: np.ndarray) -> np.ndarray: ...


def _validate_rgb(image: np.ndarray, width: int, height: int, name: str) -> np.ndarray:
    value = np.asarray(image, dtype=np.float32)
    if value.shape != (height, width, 3) or not np.isfinite(value).all():
        raise ValueError(
            f"{name} must be finite float32 HxWx3 with shape "
            f"{(height, width, 3)}, got {value.shape}"
        )

    return np.ascontiguousarray(value)


def _core_rect(region: Region | Rect) -> Rect:
    return region.core_rect if isinstance(region, Region) else region


def _core_mask(
    regions: Sequence[Region | Rect],
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)

    for item in regions:
        rect = _core_rect(item)
        rect.validate(width, height)
        if rect.width > max_width or rect.height > max_height:
            raise ValueError(f"Core {rect} exceeds backend tile maximum {max_width}x{max_height}")

        mask[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width] = True

    return mask


def _cache_preserved_outside_mask(output: np.ndarray, cache: np.ndarray, mask: np.ndarray) -> bool:
    """Exact debug/test assertion for the regional cache-composition contract."""
    if output.shape != cache.shape or mask.shape != output.shape[:2]:
        raise ValueError("Output, cache, and region mask dimensions must agree")

    return bool(np.array_equal(output[~mask], cache[~mask]))


def build_optix_native_backend(
    *,
    optix_root: Path = DEFAULT_OPTIX_ROOT,
    build_dir: Path = ROOT / "tmp" / "optix_standalone_build",
) -> dict:
    """Build the tiny SDK worker using the installed C++ toolchain and CUDA runtime."""
    optix_root = Path(optix_root).resolve(strict=True)
    if not (optix_root / "include" / "optix.h").is_file():
        raise FileNotFoundError(f"OptiX headers not found under {optix_root}")

    if shutil.which("cmake") is None:
        raise RuntimeError("CMake is required to build the standalone OptiX worker")

    build_dir = Path(build_dir).resolve()
    exe = DEFAULT_NATIVE_EXE.resolve()
    dll = DEFAULT_NATIVE_DLL.resolve()
    exe.parent.mkdir(parents=True, exist_ok=True)

    configure = [
        "cmake",
        "-S",
        str(NATIVE_DIR),
        "-B",
        str(build_dir),
        "-G",
        "Visual Studio 17 2022",
        "-A",
        "x64",
        f"-DOPTIX_ROOT={optix_root}",
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE={exe.parent}",
    ]
    configured = subprocess.run(
        configure,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if configured.returncode:
        raise RuntimeError(
            "OptiX backend CMake configure failed:\n" + configured.stdout + configured.stderr
        )

    built = subprocess.run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
            "4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if built.returncode or not exe.is_file() or not dll.is_file():
        raise RuntimeError("OptiX backend build failed:\n" + built.stdout + built.stderr)

    return {
        "executable": str(exe),
        "executable_sha256": sha256_file(exe),
        "shared_library": str(dll),
        "shared_library_sha256": sha256_file(dll),
        "source_sha256": _native_source_sha256(),
        "cmake_sha256": sha256_file(NATIVE_CMAKE),
        "optix_root": str(optix_root),
        "optix_header_sha256": sha256_file(optix_root / "include" / "optix.h"),
        "build_dir": str(build_dir),
        "configure_stdout": configured.stdout.strip(),
        "build_stdout": built.stdout.strip(),
    }


class OptixStandaloneBackend:
    """Persistent native OptiX AOV worker for independent full and region calls."""
    backend_id = "optix_aov_spatial_standalone"

    def __init__(self, executable: Path | None = None, *, stderr_log: Path | None = None):
        self.executable = Path(executable or DEFAULT_NATIVE_EXE)
        self.stderr_log = stderr_log
        self.config: BackendConfig | None = None
        self.process: subprocess.Popen[str] | None = None
        self._tmp: tempfile.TemporaryDirectory[str] | None = None

        self._stderr_stream = None
        self._lock = threading.Lock()
        self.metadata: dict | None = None

    def initialize(self, config: BackendConfig) -> None:
        if self.process is not None:
            raise RuntimeError("OptiX backend is already initialized")

        if not self.executable.is_file():
            raise FileNotFoundError(f"Standalone OptiX worker is missing: {self.executable}")

        if min(config.width, config.height, config.tile_width, config.tile_height) <= 0:
            raise ValueError("Image and tile dimensions must be positive")

        self.config = config
        self._tmp = tempfile.TemporaryDirectory(prefix="research_optix_io_")

        if self.stderr_log:
            Path(self.stderr_log).parent.mkdir(parents=True, exist_ok=True)
            self._stderr_stream = Path(self.stderr_log).open("a", encoding="utf-8")
        else:
            self._stderr_stream = open(os.devnull, "w", encoding="utf-8")

        self.process = subprocess.Popen(
            [
                str(self.executable),
                "--server",
                "--width",
                str(config.width),
                "--height",
                str(config.height),
                "--tile-width",
                str(config.tile_width),
                "--tile-height",
                str(config.tile_height),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_stream,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        process = self.process
        if process is None or process.stdout is None:
            self.close()
            raise RuntimeError("OptiX backend process did not expose a readiness stream")

        ready = process.stdout.readline().rstrip("\r\n")

        if not ready.startswith("READY\t"):
            code = process.poll()
            self.close()
            raise RuntimeError(
                f"OptiX backend failed to initialize (exit={code}, response={ready!r})"
            )

        try:
            self.metadata = json.loads(ready.split("\t", 1)[1])
        except json.JSONDecodeError as exc:
            self.close()
            raise RuntimeError(
                f"Invalid READY metadata from OptiX backend: {ready!r}"
            ) from exc

    def _write_arrays(self, workspace: Path, arrays: dict[str, np.ndarray]) -> dict[str, Path]:
        assert self.config is not None

        paths = {}
        for name, array in arrays.items():
            value = _validate_rgb(array, self.config.width, self.config.height, name)
            path = workspace / f"{name}.f32"
            value.tofile(path)
            paths[name] = path

        return paths

    def _request(self, fields: list[str], output_path: Path) -> tuple[np.ndarray, dict]:
        if (
            not self.process
            or not self.process.stdin
            or not self.process.stdout
            or not self.config
        ):
            raise RuntimeError("OptiX backend is not initialized")

        line = "\t".join(fields)

        if any("\n" in value or "\r" in value or "\t" in value for value in fields):
            raise ValueError("Native worker protocol fields cannot contain tabs or newlines")

        with self._lock:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
            response = self.process.stdout.readline().rstrip("\r\n")

        if response.startswith("ERROR\t"):
            raise RuntimeError(f"OptiX backend request failed: {response.split(chr(9), 1)[1]}")

        if not response.startswith("OK\t"):
            raise RuntimeError(f"Unexpected OptiX backend response: {response!r}")

        output = np.fromfile(output_path, dtype=np.float32)
        expected = self.config.width * self.config.height * 3

        if output.size != expected or not np.isfinite(output).all():
            raise RuntimeError(
                f"OptiX output failed validation: {output.size} floats, expected {expected}"
            )

        return (
            output.reshape(self.config.height, self.config.width, 3).copy(),
            json.loads(response.split("\t", 1)[1]),
        )

    def denoise_full(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray:
        if self._tmp is None:
            raise RuntimeError("OptiX backend is not initialized")

        workspace = Path(self._tmp.name) / uuid.uuid4().hex
        workspace.mkdir()

        paths = self._write_arrays(
            workspace,
            {"color": color, "albedo": albedo, "normal": normal},
        )
        output = workspace / "output.f32"
        result, _ = self._request(
            [
                "full",
                str(paths["color"]),
                str(paths["albedo"]),
                str(paths["normal"]),
                str(output),
            ],
            output,
        )
        return result

    def denoise_regions(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
        regions: Sequence[Region | Rect],
        cache: np.ndarray,
    ) -> np.ndarray:
        if self._tmp is None or self.config is None:
            raise RuntimeError("OptiX backend is not initialized")

        if not regions:
            raise ValueError("Regional denoising requires at least one core")

        workspace = Path(self._tmp.name) / uuid.uuid4().hex
        workspace.mkdir()

        paths = self._write_arrays(
            workspace,
            {"color": color, "albedo": albedo, "normal": normal, "cache": cache},
        )
        rects = [_core_rect(region) for region in regions]
        rect_path = workspace / "regions.csv"

        with rect_path.open("w", encoding="ascii", newline="\n") as stream:
            for rect in rects:
                stream.write(f"{rect.x},{rect.y},{rect.width},{rect.height}\n")

        output = workspace / "output.f32"
        result, _ = self._request(
            [
                "regions",
                str(paths["color"]),
                str(paths["albedo"]),
                str(paths["normal"]),
                str(paths["cache"]),
                str(rect_path),
                str(output),
            ],
            output,
        )
        mask = _core_mask(
            regions,
            self.config.width,
            self.config.height,
            self.config.tile_width,
            self.config.tile_height,
        )

        if not np.array_equal(result[~mask], np.asarray(cache, dtype=np.float32)[~mask]):
            raise RuntimeError(
                "OptiX regional backend modified pixels outside the selected output cores"
            )

        return result

    def synchronize(self) -> None:
        # Each request is synchronized by the native worker before it replies.
        if self.process and self.process.poll() is not None:
            raise RuntimeError(
                f"OptiX backend exited unexpectedly with code {self.process.returncode}"
            )

    def close(self) -> None:
        process, self.process = self.process, None

        if process is not None:
            try:
                if process.stdin and process.poll() is None:
                    process.stdin.write("quit\n")
                    process.stdin.flush()

                process.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait(timeout=5)
            finally:
                if process.stdin:
                    process.stdin.close()

                if process.stdout:
                    process.stdout.close()

        if self._stderr_stream is not None:
            self._stderr_stream.close()
            self._stderr_stream = None

        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self) -> "OptixStandaloneBackend":
        if self.process is None:
            raise RuntimeError("Call initialize() before entering the backend context")

        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class _OptixRegionC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint),
        ("y", ctypes.c_uint),
        ("width", ctypes.c_uint),
        ("height", ctypes.c_uint),
    ]


_OPTIX_TIMING_FIELD_NAMES = (
            "worker_initialization_wall_ms",
            "cuda_context_initialization_wall_ms",
            "optix_context_stream_setup_wall_ms",
            "image_buffer_allocation_wall_ms",
            "full_denoiser_create_host_ms",
            "full_memory_query_host_ms",
            "full_state_scratch_allocation_host_ms",
            "full_denoiser_setup_host_ms",
            "regional_denoiser_create_host_ms",
            "regional_memory_query_host_ms",
            "regional_state_scratch_allocation_host_ms",
            "regional_denoiser_setup_host_ms",
            "initialization_sync_wall_ms",
            "input_upload_host_api_ms",
            "input_upload_cuda_event_ms",
            "cache_upload_host_api_ms",
            "cache_upload_cuda_event_ms",
            "cache_compose_host_api_ms",
            "cache_compose_cuda_event_ms",
            "hdr_intensity_host_api_ms",
            "hdr_intensity_cuda_event_ms",
            "denoiser_invoke_host_api_ms",
            "denoiser_invoke_cuda_event_ms",
            "synchronization_wait_wall_ms",
            "readback_host_wall_ms",
            "output_validation_host_ms",
            "region_validation_host_ms",
            "native_call_wall_ms",
            "native_other_host_wall_ms",
)


class _OptixTimingBreakdownC(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in _OPTIX_TIMING_FIELD_NAMES]


class OptixDirectBackend:
    """In-process C ABI wrapper used for fair pipeline timing and streaming replay."""

    backend_id = "optix_aov_spatial_direct"

    def __init__(self, library: Path | None = None, *, validate_cache_preservation: bool = False):
        self.library_path = Path(library or DEFAULT_NATIVE_DLL)
        # Full-image checking is a debug/test guard, not part of the denoising
        # algorithm. It is deliberately disabled in measured production replay.
        self.validate_cache_preservation = bool(validate_cache_preservation)
        self.library = None
        self.handle = ctypes.c_void_p()
        self.config: BackendConfig | None = None
        self.metadata: dict | None = None
        self.last_timings: dict = {}

    def initialize(self, config: BackendConfig) -> None:
        if self.handle:
            raise RuntimeError("OptiX direct backend is already initialized")

        if not self.library_path.is_file():
            raise FileNotFoundError(
                f"Standalone OptiX shared library is missing: {self.library_path}"
            )

        if min(config.width, config.height, config.tile_width, config.tile_height) <= 0:
            raise ValueError("Image and tile dimensions must be positive")

        library = ctypes.WinDLL(str(self.library_path))
        library.research_optix_create.argtypes = [
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.research_optix_create.restype = ctypes.c_void_p
        library.research_optix_destroy.argtypes = [ctypes.c_void_p]
        library.research_optix_destroy.restype = None
        library.research_optix_overlap.argtypes = [ctypes.c_void_p]
        library.research_optix_overlap.restype = ctypes.c_uint
        library.research_optix_device.argtypes = [ctypes.c_void_p]
        library.research_optix_device.restype = ctypes.c_char_p
        library.research_optix_get_timings.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_OptixTimingBreakdownC),
        ]
        library.research_optix_get_timings.restype = ctypes.c_int
        pointer = ctypes.POINTER(ctypes.c_float)
        error_pointer = ctypes.POINTER(ctypes.c_char)
        library.research_optix_full.argtypes = [
            ctypes.c_void_p,
            pointer,
            pointer,
            pointer,
            pointer,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            error_pointer,
            ctypes.c_int,
        ]
        library.research_optix_full.restype = ctypes.c_int
        library.research_optix_regions.argtypes = [
            ctypes.c_void_p,
            pointer,
            pointer,
            pointer,
            ctypes.POINTER(_OptixRegionC),
            ctypes.c_size_t,
            pointer,
            pointer,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            error_pointer,
            ctypes.c_int,
        ]
        library.research_optix_regions.restype = ctypes.c_int
        error = ctypes.create_string_buffer(2048)
        handle = library.research_optix_create(
            config.width,
            config.height,
            config.tile_width,
            config.tile_height,
            error,
            len(error),
        )

        if not handle:
            raise RuntimeError(
                "OptiX backend initialization failed: "
                + error.value.decode("utf-8", errors="replace")
            )

        self.library = library
        self.handle = ctypes.c_void_p(handle)
        self.config = config
        self.metadata = {
            "device": library.research_optix_device(self.handle).decode(
                "utf-8",
                errors="replace",
            ),
            "optix_header_version": 90000,
            "region_overlap_pixels": int(library.research_optix_overlap(self.handle)),
            "model": "AOV spatial",
            "guides": ["albedo", "world_normal"],
            "transport": "in-process C ABI",
            "cache_preservation_guard": (
                "enabled_debug"
                if self.validate_cache_preservation
                else "disabled_in_timed_path; composition covered by native and unit tests"
            ),
            "setup_timing": self._native_timing_snapshot(),
        }

    def _native_timing_snapshot(self) -> dict:
        if self.library is None or not self.handle:
            return {}

        payload = _OptixTimingBreakdownC()
        code = self.library.research_optix_get_timings(self.handle, ctypes.byref(payload))

        if code:
            raise RuntimeError("OptiX native timing snapshot could not be read")

        return {name: float(getattr(payload, name)) for name in _OPTIX_TIMING_FIELD_NAMES}

    def _array(self, value: np.ndarray, name: str) -> np.ndarray:
        if self.config is None:
            raise RuntimeError("OptiX direct backend is not initialized")

        return _validate_rgb(value, self.config.width, self.config.height, name)

    @staticmethod
    def _float_pointer(array: np.ndarray):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _check(self, code: int, error: ctypes.Array) -> None:
        if code:
            raise RuntimeError(
                "OptiX backend request failed: "
                + error.value.decode("utf-8", errors="replace")
            )

    def denoise_full(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray:
        if self.library is None or not self.handle or self.config is None:
            raise RuntimeError("OptiX direct backend is not initialized")

        total_start = time.perf_counter_ns()
        stage_start = time.perf_counter_ns()
        arrays = [
            self._array(value, name)
            for value, name in zip(
                (color, albedo, normal),
                ("color", "albedo", "normal"),
            )
        ]
        input_validation_ms = (time.perf_counter_ns() - stage_start) / 1e6

        stage_start = time.perf_counter_ns()
        output = np.empty(
            (self.config.height, self.config.width, 3),
            dtype=np.float32,
        )
        output_allocation_ms = (time.perf_counter_ns() - stage_start) / 1e6
        wall_ms, gpu_event_ms = ctypes.c_double(), ctypes.c_float()
        error = ctypes.create_string_buffer(2048)
        native_start = time.perf_counter_ns()
        code = self.library.research_optix_full(
            self.handle,
            *(self._float_pointer(a) for a in arrays),
            self._float_pointer(output),
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_event_ms),
            error,
            len(error),
        )
        native_cabi_wall_ms = (time.perf_counter_ns() - native_start) / 1e6
        self._check(code, error)

        breakdown = self._native_timing_snapshot()
        self.last_timings = {
            **breakdown,
            "pipeline_wall_ms": (time.perf_counter_ns() - total_start) / 1e6,
            "native_host_wall_ms": float(wall_ms.value),
            "native_cabi_call_wall_ms": native_cabi_wall_ms,
            "python_input_validation_wall_ms": input_validation_ms,
            "python_output_allocation_wall_ms": output_allocation_ms,
            "python_region_marshalling_wall_ms": 0.0,
            "python_cache_preservation_check_wall_ms": 0.0,
            "cuda_event_denoiser_ms": float(gpu_event_ms.value),
        }
        return output

    def denoise_regions(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
        regions: Sequence[Region | Rect],
        cache: np.ndarray,
    ) -> np.ndarray:
        if self.library is None or not self.handle or self.config is None:
            raise RuntimeError("OptiX direct backend is not initialized")

        if not regions:
            raise ValueError("Regional denoising requires at least one core")

        total_start = time.perf_counter_ns()
        stage_start = time.perf_counter_ns()
        arrays = [
            self._array(value, name)
            for value, name in zip(
                (color, albedo, normal),
                ("color", "albedo", "normal"),
            )
        ]
        initial = self._array(cache, "cache")
        input_validation_ms = (time.perf_counter_ns() - stage_start) / 1e6
        stage_start = time.perf_counter_ns()
        rects = [_core_rect(region) for region in regions]
        mask = (
            _core_mask(
                regions,
                self.config.width,
                self.config.height,
                self.config.tile_width,
                self.config.tile_height,
            )
            if self.validate_cache_preservation
            else None
        )
        native_rects = (_OptixRegionC * len(rects))(
            *[
                _OptixRegionC(rect.x, rect.y, rect.width, rect.height)
                for rect in rects
            ]
        )
        region_marshalling_ms = (time.perf_counter_ns() - stage_start) / 1e6
        stage_start = time.perf_counter_ns()
        output = np.empty_like(initial)
        output_allocation_ms = (time.perf_counter_ns() - stage_start) / 1e6
        wall_ms, gpu_event_ms = ctypes.c_double(), ctypes.c_float()
        error = ctypes.create_string_buffer(2048)
        native_start = time.perf_counter_ns()
        code = self.library.research_optix_regions(
            self.handle,
            *(self._float_pointer(a) for a in arrays),
            native_rects,
            len(rects),
            self._float_pointer(initial),
            self._float_pointer(output),
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_event_ms),
            error,
            len(error),
        )
        native_cabi_wall_ms = (time.perf_counter_ns() - native_start) / 1e6
        self._check(code, error)

        cache_preservation_check_ms = 0.0

        if self.validate_cache_preservation:
            stage_start = time.perf_counter_ns()
            assert mask is not None

            if not _cache_preserved_outside_mask(output, initial, mask):
                raise RuntimeError(
                    "OptiX regional backend modified pixels outside selected output cores"
                )

            cache_preservation_check_ms = (time.perf_counter_ns() - stage_start) / 1e6

        breakdown = self._native_timing_snapshot()
        self.last_timings = {
            **breakdown,
            "pipeline_wall_ms": (time.perf_counter_ns() - total_start) / 1e6,
            "native_host_wall_ms": float(wall_ms.value),
            "native_cabi_call_wall_ms": native_cabi_wall_ms,
            "python_input_validation_wall_ms": input_validation_ms,
            "python_output_allocation_wall_ms": output_allocation_ms,
            "python_region_marshalling_wall_ms": region_marshalling_ms,
            "python_cache_preservation_check_wall_ms": cache_preservation_check_ms,
            "cuda_event_denoiser_ms": float(gpu_event_ms.value),
        }
        return output

    def synchronize(self) -> None:
        # C ABI calls return only after synchronizing the stream and readback.
        return None

    def close(self) -> None:
        if self.library is not None and self.handle:
            self.library.research_optix_destroy(self.handle)

        self.handle = ctypes.c_void_p()
        self.library = None

    def __enter__(self) -> "OptixDirectBackend":
        if not self.handle:
            raise RuntimeError("Call initialize() before entering the backend context")

        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class OidnBackendAdapter:
    """Adapter over the audited StreamOIDN implementation; selection stays external."""

    backend_id = "oidn_rt_cuda_adapter"

    def __init__(
        self,
        binary_dir: Path,
        cudart_path: Path,
        *,
        quality: int,
        input_scale: float = 1.0,
        device_id: int = 0,
        stream_flags: int = 1,
    ):
        self.binary_dir = Path(binary_dir)
        self.cudart_path = Path(cudart_path)
        self.quality = int(quality)
        self.input_scale = float(input_scale)
        self.device_id = int(device_id)
        self.stream_flags = int(stream_flags)
        self.config: BackendConfig | None = None
        self.cuda = None
        self.device = None

    def initialize(self, config: BackendConfig) -> None:
        if self.device is not None:
            raise RuntimeError("OIDN backend is already initialized")

        self.config = config
        self.cuda = _gpu_cost.CudaRuntime(self.cudart_path, self.device_id, self.stream_flags)
        self.device = _gpu_cost.StreamOIDN(
            self.binary_dir,
            self.cuda,
            self.quality,
            self.input_scale,
        )

    def _execute(self, arrays: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        if self.device is None:
            raise RuntimeError("OIDN backend is not initialized")

        self.device.filter_specs.clear()

        filt, outbuf, width, height = self.device.make_filter(*arrays)
        self.device.execute_calls()
        self.device.sync()

        outputs, _ = self.device.read_outputs()

        if len(outputs) != 1 or outputs[0].shape != (height, width, 3):
            raise RuntimeError("OIDN adapter returned an unexpected output shape")

        return outputs[0]

    def denoise_full(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray:
        if self.config is None:
            raise RuntimeError("OIDN backend is not initialized")

        arrays = (
            _validate_rgb(color, self.config.width, self.config.height, "color"),
            _validate_rgb(albedo, self.config.width, self.config.height, "albedo"),
            _validate_rgb(normal, self.config.width, self.config.height, "normal"),
        )

        return self._execute(arrays)

    def denoise_regions(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
        regions: Sequence[Region | Rect],
        cache: np.ndarray,
    ) -> np.ndarray:
        if self.config is None:
            raise RuntimeError("OIDN backend is not initialized")

        arrays = (
            _validate_rgb(color, self.config.width, self.config.height, "color"),
            _validate_rgb(albedo, self.config.width, self.config.height, "albedo"),
            _validate_rgb(normal, self.config.width, self.config.height, "normal"),
        )

        result = _validate_rgb(cache, self.config.width, self.config.height, "cache").copy()

        for item in regions:
            core = _core_rect(item)
            input_rect = item.input_rect if isinstance(item, Region) else core

            crop = (
                arrays[0][
                    input_rect.y:input_rect.y + input_rect.height,
                    input_rect.x:input_rect.x + input_rect.width,
                ],
                arrays[1][
                    input_rect.y:input_rect.y + input_rect.height,
                    input_rect.x:input_rect.x + input_rect.width,
                ],
                arrays[2][
                    input_rect.y:input_rect.y + input_rect.height,
                    input_rect.x:input_rect.x + input_rect.width,
                ],
            )
            filtered = self._execute(crop)

            x0, y0 = core.x - input_rect.x, core.y - input_rect.y
            core_output = filtered[y0:y0 + core.height, x0:x0 + core.width]
            if core_output.shape != (core.height, core.width, 3):
                raise RuntimeError("OIDN input region does not contain its requested output core")

            result[core.y:core.y + core.height, core.x:core.x + core.width] = core_output

        return result

    def synchronize(self) -> None:
        if self.device is not None:
            self.device.sync()

    def close(self) -> None:
        if self.device is not None:
            self.device.close()
            self.device = None

        if self.cuda is not None:
            self.cuda.close()
            self.cuda = None
