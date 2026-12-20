# Falcor setup

This guide covers the installation of Falcor, integration of the OptiX denoiser, and configuration of the rendering runtime used in the experiments.

## Falcor source

The experiments use [NVIDIA Falcor 9.0](https://github.com/NVIDIAGameWorks/Falcor) at revision [`759aad033ff610fb0d82c74f7e0a508d0096d5f2`](https://github.com/NVIDIAGameWorks/Falcor/tree/759aad033ff610fb0d82c74f7e0a508d0096d5f2).
The render-pass integration targets this revision.

Run the following commands from the repository root in PowerShell.
The example places Falcor under `vendor/`, which is excluded from Git.

```powershell
$projectRoot = (Resolve-Path .).Path
$falcorRoot = Join-Path $projectRoot "vendor/Falcor"
if (Test-Path $falcorRoot) { throw "Falcor checkout already exists: $falcorRoot" }
New-Item -ItemType Directory -Force -Path (Split-Path $falcorRoot) | Out-Null
git clone https://github.com/NVIDIAGameWorks/Falcor.git $falcorRoot
Set-Location $falcorRoot
git checkout --detach 759aad033ff610fb0d82c74f7e0a508d0096d5f2
git submodule sync --recursive
git submodule update --init --recursive
```

Verify the source revision and confirm that the checkout contains no local changes:

```powershell
git rev-parse HEAD
git status --short
```

## OptiX render-pass integration

Apply the project patch to the Falcor checkout:

```powershell
$env:REGION_SELECTIVE_SOURCE_ROOT = $projectRoot
$patch = Join-Path $projectRoot "cmake/falcor/optix-denoiser.patch"
git apply --check $patch
git apply $patch
```

The patch replaces the upstream `OptixDenoiser` implementation with the project implementation and extends Falcor context construction to accept a transient-resource heap.
The default heap remains unchanged for existing two-argument context construction.

The CMake integration is defined in [OptixDenoiser.cmake](../cmake/falcor/OptixDenoiser.cmake).

## Build

Building Falcor requires Visual Studio 2022 with the C++ workload and Windows SDK.
Run the Falcor setup script to retrieve its dependencies:

```powershell
.\setup.bat
```

Install NVIDIA OptiX SDK 9.0.0 under `external/packman/optix/` in the Falcor checkout.
The SDK directory must contain `include/optix.h`.

Configure and build Mogwai and the OptiX denoiser plugin:

```powershell
cmake -S . -B build/windows-vs2022 -G "Visual Studio 17 2022" -A x64 `
  '-DCMAKE_POLICY_VERSION_MINIMUM=3.5' `
  -DREGION_SELECTIVE_SOURCE_ROOT="$env:REGION_SELECTIVE_SOURCE_ROOT"

cmake --build build/windows-vs2022 --config Release --target Mogwai OptixDenoiser
```

The CMake policy setting is required for compatibility between the pinned pybind11 2.9.2 submodule and CMake 4.1.

The build produces the following runtime components:

```text
build/windows-vs2022/bin/Release/
  Mogwai.exe
  plugins/OptixDenoiser.dll
  shaders/RenderPasses/OptixDenoiser/
```

Verify the renderer and plugin binaries:

```powershell
$mogwai = Join-Path $falcorRoot "build/windows-vs2022/bin/Release/Mogwai.exe"
$optixPlugin = Join-Path $falcorRoot "build/windows-vs2022/bin/Release/plugins/OptixDenoiser.dll"
if (-not (Test-Path $mogwai)) { throw "Mogwai.exe was not built: $mogwai" }
if (-not (Test-Path $optixPlugin)) { throw "OptixDenoiser.dll was not built: $optixPlugin" }
Set-Location $projectRoot
```

These checks verify the presence of the compiled binaries without running GPU denoising.

## Runtime configuration

Configure the renderer, native libraries, and external data paths:

```powershell
$env:FALCOR_ROOT = $falcorRoot
$env:FALCOR_BIN = Join-Path $falcorRoot "build/windows-vs2022/bin/Release"
$env:MOGWAI_EXE = Join-Path $env:FALCOR_BIN "Mogwai.exe"
$env:FALCOR_MEDIA_ROOT = "<Falcor media directory>"
$env:RESEARCH_SCENE_ASSET_ROOT = "<registered scene asset directory>"
$env:RESEARCH_DATA_ROOT = "<external data root containing datasets/ and runner/>"
$env:RESEARCH_EXISTING_VIEW_ROOT = "<external input-view directory>"
$env:RESEARCH_EXISTING_VIEW_MANIFEST = "<matching view manifest>"
$env:RESEARCH_OIDN_BIN = "<OIDN 2.5.1 Windows CUDA bin directory>"
```

The OIDN directory must contain `OpenImageDenoise.dll` and `OpenImageDenoise_device_cuda.dll`.
The external view manifest and referenced files must match the identities and SHA-256 checksums specified in the experiment configuration.

The external software and data requirements are documented in [DEPENDENCIES.md](DEPENDENCIES.md).

## Standalone OptiX worker

Experiment stages using the standalone OptiX backend require the C-ABI worker.
Build the worker from the repository root using the installed OptiX SDK:

```powershell
$env:OPTIX_ROOT = Join-Path $falcorRoot "external/packman/optix"
python research.py build-optix --optix-root $env:OPTIX_ROOT
$env:RESEARCH_OPTIX_DLL = Join-Path $projectRoot "tmp/optix_standalone/research_optix_backend.dll"
```

## Runtime verification

Check the installed runtime components and experiment configuration:

```powershell
python research.py doctor --config configs/benchmark/runner.yaml
python research.py reproduce --profile publication --dry-run
```

These commands check the runtime requirements without executing rendering or denoising experiments.

Additional information about the Falcor build system is available in the upstream [getting-started guide](https://github.com/NVIDIAGameWorks/Falcor/blob/759aad033ff610fb0d82c74f7e0a508d0096d5f2/docs/getting-started.md).
