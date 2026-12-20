# Native components

This document describes the native denoising components, their build requirements, and CPU-only native tests.

## OIDN integration

The OIDN C-API adapter is implemented in [`src/research_pipeline/denoising/oidn_capi.py`](../src/research_pipeline/denoising/oidn_capi.py).

The adapter supports two execution modes:

- Default device: uses `oidnNewDevice(3)` with CUDA execution managed by OIDN.
- Caller stream: uses `oidnNewCUDADevice` with an externally supplied CUDA stream.

Each mode maintains a separate device and resource lifecycle.

The adapter uses the external OIDN 2.5.1 Windows CUDA runtime.
Library requirements and runtime configuration are described in [DEPENDENCIES.md](DEPENDENCIES.md).

## CPU-only native tests

The native geometry and scheduling helpers can be compiled and tested without Falcor or a GPU.

Run the following commands from the repository root:

```powershell
cmake -S tests/native -B tmp/native_cpu_tests
cmake --build tmp/native_cpu_tests --config Release
ctest --test-dir tmp/native_cpu_tests -C Release --output-on-failure
```

## Standalone OptiX worker

Building the standalone OptiX worker requires CMake, a compatible C++ compiler, the CUDA Toolkit, and OptiX SDK 9.0.0.

Set the SDK path and build the worker from the repository root:

```powershell
$env:OPTIX_ROOT = "<installed OptiX SDK directory>"
python research.py build-optix --optix-root $env:OPTIX_ROOT
```

The build files and compiled binaries are written to:

| Directory                     | Contents                              |
|-------------------------------|---------------------------------------|
| `tmp/optix_standalone_build/` | CMake build files.                    |
| `tmp/optix_standalone/`       | Worker executable and shared library. |

The build command reports SHA-256 checksums for the source files, SDK headers, and compiled binaries.
GPU execution is verified separately.

## Falcor render pass

The OptiX render pass is built against the pinned Falcor 9.0 source using the project-specific patch.

The build produces the following files within the Falcor build tree:

```text
bin/Release/
  plugins/OptixDenoiser.dll
  shaders/RenderPasses/OptixDenoiser/
```

Instructions for preparing the Falcor checkout, applying the patch, and building the renderer and plugin are provided in [FALCOR_SETUP.md](FALCOR_SETUP.md).
