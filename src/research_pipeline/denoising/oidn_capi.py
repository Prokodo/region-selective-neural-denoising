import ctypes
import hashlib
import os
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np


OIDN_IMPLEMENTATION_ID = "research_pipeline.denoising.oidn_capi.DefaultDeviceOIDN"


def resolve_oidn_binary_dir(
    configured_dir: str | Path | None,
    project_root: Path,
    environment: Mapping[str, str] | None = None,
) -> Path:
    env = os.environ if environment is None else environment
    raw = env.get("RESEARCH_OIDN_BIN") or configured_dir

    if not raw:
        raise RuntimeError(
            "Set RESEARCH_OIDN_BIN or configure oidn.binary_dir to the OIDN CUDA DLL directory"
        )

    path = Path(raw).expanduser()

    if not path.is_absolute():
        path = project_root / path

    return path.resolve()


def oidn_implementation_record() -> dict[str, str]:
    source = Path(__file__).resolve()
    return {
        "id": OIDN_IMPLEMENTATION_ID,
        "path": str(source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def validate_oidn_implementation(record: dict) -> None:
    current = oidn_implementation_record()

    if (
        not isinstance(record, dict)
        or record.get("id") != current["id"]
        or record.get("sha256") != current["sha256"]
    ):
        raise ValueError(
            "OIDN implementation does not match the implementation recorded in this job"
        )


class DefaultDeviceOIDN:
    """Minimal ctypes binding for batched OIDN CUDA filters.

    Filter and buffer handles remain owned by the instance until ``close``. Group
    execution synchronizes the device before callers read outputs, so timing and
    readback boundaries stay explicit in the worker pipeline.
    """

    def __init__(self, binary_dir: str | Path) -> None:
        self.binary_dir = Path(binary_dir).expanduser().resolve()
        self._dll_cookie = os.add_dll_directory(str(self.binary_dir))
        self.api = ctypes.CDLL(str(self.binary_dir / "OpenImageDenoise.dll"))
        a = self.api
        a.oidnNewDevice.argtypes = [ctypes.c_int]
        a.oidnNewDevice.restype = ctypes.c_void_p
        a.oidnCommitDevice.argtypes = [ctypes.c_void_p]
        a.oidnSyncDevice.argtypes = [ctypes.c_void_p]
        a.oidnNewFilter.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        a.oidnNewFilter.restype = ctypes.c_void_p
        a.oidnNewBuffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        a.oidnNewBuffer.restype = ctypes.c_void_p
        a.oidnWriteBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        a.oidnReadBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        a.oidnSetFilterImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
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
        self.device = a.oidnNewDevice(3)

        if not self.device:
            raise RuntimeError("OIDN CUDA device creation failed")

        self.buffers: list[int] = []
        self.filters: list[int] = []
        a.oidnCommitDevice(self.device)
        self.check_error("commit device")

    def check_error(self, stage: str) -> None:
        msg = ctypes.c_char_p()
        code = self.api.oidnGetDeviceError(self.device, ctypes.byref(msg))

        if code:
            raise RuntimeError(f"OIDN error at {stage}: code={code}, message={msg.value!r}")

    def buffer(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr.tobytes(order="C")

        buf = self.api.oidnNewBuffer(self.device, len(raw))
        if not buf:
            raise RuntimeError(f"OIDN buffer allocation failed for {arr.shape}")

        payload = ctypes.create_string_buffer(raw)
        self.api.oidnWriteBuffer(buf, 0, len(raw), ctypes.cast(payload, ctypes.c_void_p))
        self.buffers.append(buf)
        return buf

    def make_filter(
        self,
        color: np.ndarray,
        albedo: np.ndarray,
        normal: np.ndarray,
    ) -> tuple[int, int, int, int]:
        h, w, _ = color.shape
        bufs = [self.buffer(x) for x in (color, albedo, normal, np.empty_like(color))]

        filt = self.api.oidnNewFilter(self.device, b"RT")
        if not filt:
            raise RuntimeError("OIDN RT filter creation failed")

        self.filters.append(filt)
        for name, buf in zip((b"color", b"albedo", b"normal", b"output"), bufs):
            self.api.oidnSetFilterImage(filt, name, buf, 3, w, h, 0, 0, 0)

        self.api.oidnSetFilterBool(filt, b"hdr", True)
        self.api.oidnSetFilterFloat(filt, b"inputScale", 1.0)
        self.api.oidnSetFilterInt(filt, b"quality", 6)
        self.api.oidnCommitFilter(filt)
        self.check_error(f"commit {w}x{h} filter")
        return filt, bufs[3], w, h

    def execute_group(self, filters: list[int]) -> float:
        start = time.perf_counter_ns()
        for filt in filters:
            self.api.oidnExecuteFilter(filt)

        self.api.oidnSyncDevice(self.device)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
        self.check_error("execute/sync")
        return elapsed_ms

    def read_output(self, buf: int, width: int, height: int) -> np.ndarray:
        raw = ctypes.create_string_buffer(width * height * 3 * 4)
        self.api.oidnReadBuffer(buf, 0, len(raw), ctypes.cast(raw, ctypes.c_void_p))
        return np.frombuffer(raw.raw, dtype=np.float32).reshape(height, width, 3).copy()

    def close(self) -> None:
        for filt in self.filters:
            self.api.oidnReleaseFilter(filt)

        for buf in self.buffers:
            self.api.oidnReleaseBuffer(buf)

        self.api.oidnReleaseDevice(self.device)
        self._dll_cookie.close()
