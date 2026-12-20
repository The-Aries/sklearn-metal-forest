"""Thin PyObjC wrapper around the Metal compute API."""

from __future__ import annotations

import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import Metal
except ImportError:  # pragma: no cover - exercised only without PyObjC
    Metal = None

KERNEL_DIR = Path(__file__).with_name("kernels")


def available() -> bool:
    return Metal is not None and Metal.MTLCreateSystemDefaultDevice() is not None


class Buffer:
    """A shared-storage Metal buffer with a zero-copy NumPy view."""

    def __init__(self, device, nbytes: int):
        nbytes = max(int(nbytes), 16)
        self.mtl = device.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)
        if self.mtl is None:
            raise MemoryError(f"Metal could not allocate {nbytes} bytes")
        self.nbytes = nbytes
        self._raw = self.mtl.contents().as_buffer(nbytes)

    def view(self, dtype, count=None, offset=0):
        dtype = np.dtype(dtype)
        if count is None:
            count = (self.nbytes - offset) // dtype.itemsize
        return np.frombuffer(self._raw, dtype=dtype, count=count, offset=offset)


class Device:
    def __init__(self, sources: list[str], defines: dict[str, int] | None = None):
        if Metal is None:
            raise RuntimeError("PyObjC Metal bindings are not installed")
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("No Metal device is available")
        self.queue = self.device.newCommandQueue()
        header = "".join(f"#define {k} {v}\n" for k, v in (defines or {}).items())
        source = header + "\n".join((KERNEL_DIR / s).read_text() for s in sources)
        options = Metal.MTLCompileOptions.new()
        # Strict IEEE float32 semantics: the tie test x[p] <= x[p-1] + 1e-7f must
        # round exactly like the CPU.
        options.setFastMathEnabled_(False)
        library, error = self.device.newLibraryWithSource_options_error_(source, options, None)
        if library is None:
            raise RuntimeError(f"Metal compilation failed:\n{error}")
        self.library = library
        self._pipelines = {}

    def buffer(self, nbytes: int) -> Buffer:
        return Buffer(self.device, nbytes)

    def pipeline(self, name: str):
        p = self._pipelines.get(name)
        if p is None:
            fn = self.library.newFunctionWithName_(name)
            if fn is None:
                raise KeyError(name)
            p, error = self.device.newComputePipelineStateWithFunction_error_(fn, None)
            if p is None:
                raise RuntimeError(f"pipeline {name}: {error}")
            self._pipelines[name] = p
        return p

    @property
    def max_working_set(self) -> int:
        return int(self.device.recommendedMaxWorkingSetSize())


PROFILE: dict | None = None  # set to {} to time every dispatch separately


class Batch:
    """Encode several dispatches into one command buffer."""

    def __init__(self, dev: Device):
        self.dev = dev
        self.cb = dev.queue.commandBuffer()
        self.enc = self.cb.computeCommandEncoder()

    def dispatch(self, name: str, n: int, buffers, params: bytes | None = None, tg: int = 64):
        if n <= 0:
            return
        pso = self.dev.pipeline(name)
        enc = self.enc
        enc.setComputePipelineState_(pso)
        for i, b in enumerate(buffers):
            enc.setBuffer_offset_atIndex_(b.mtl, 0, i)
        if params is not None:
            enc.setBytes_length_atIndex_(params, len(params), len(buffers))
        tg = min(tg, int(pso.maxTotalThreadsPerThreadgroup()))
        enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(tg, 1, 1))
        if PROFILE is not None:
            enc.endEncoding()
            self.cb.commit()
            self.cb.waitUntilCompleted()
            PROFILE[name] = PROFILE.get(name, 0.0) + float(self.cb.GPUEndTime() - self.cb.GPUStartTime())
            self.cb = self.dev.queue.commandBuffer()
            self.enc = self.cb.computeCommandEncoder()

    def commit(self):
        self.enc.endEncoding()
        self.cb.commit()
        return self

    def wait(self) -> float:
        self.cb.waitUntilCompleted()
        err = self.cb.error()
        if err is not None:
            raise RuntimeError(f"Metal command buffer failed: {err}")
        return float(self.cb.GPUEndTime() - self.cb.GPUStartTime())


def pack(fmt: str, *values) -> bytes:
    data = struct.pack(fmt, *values)
    return data + b"\0" * (-len(data) % 16)


@lru_cache(maxsize=None)
def test_device() -> Device:
    return Device(["softfloat.metal", "softfloat_test.metal"])
