# Environment Setup Runbook: Falcor, CUDA, OIDN and OptiX on Windows

You are setting up the build and runtime environment for this repository on Windows x64 with PowerShell. Execute the steps in order, and do not continue past a failed gate.
Keep all downloaded SDKs, checkouts and build scratch files under the dedicated `toolchain/` directory so the source tree stays clean. Run every command from the repository root unless a step states otherwise.

## 1. Operating rules

Read these rules before running anything.

1. **No GPU workloads.** Do not pass `--execute` or `--execute-gpu`, and do not start a campaign, unless the experiment owner has explicitly authorized it.
2. **No destructive operations.** Preserve all local changes. Never run `git reset` or `git clean`, and never overwrite an existing directory; create a new session directory instead.
3. **No substitutions.** Do not use a newer Falcor revision, a CPU-only OIDN build or a headers-only OptiX package. If a step fails, record the exact error message and stop.
4. **No invented inputs.** Captured images, AOVs, references and scene assets are not public. The experiment owner must supply authorized paths; never guess them.
5. **A build is not a reproduction.** A successful build or preflight does not show that the original image-level experiments can be reproduced.

## 2. Verification stages

The procedure has three independent stages. Report each one separately.

| Stage                         | Purpose                                                              | Requires GPU          |
|-------------------------------|----------------------------------------------------------------------|-----------------------|
| 1. CPU validation             | Validate the published data packet and export tables and figures     | No                    |
| 2. Native and renderer builds | Compile Falcor, the OptiX plugin and the standalone worker           | No (compilation only) |
| 3. Experiment preflight       | Report missing external data and runtimes without executing anything | No                    |

Stage 1 can pass while GPU reproduction remains blocked.

## 3. Required components

| Component       | Requirement                                                                                   |
|-----------------|-----------------------------------------------------------------------------------------------|
| OS and compiler | Windows x64, Visual Studio 2022 with the C++ workload, Windows SDK                            |
| CMake           | 3.24 or newer                                                                                 |
| Python          | 3.11 or newer (the archived analysis environment was tested with 3.14)                        |
| Falcor          | 9.0 at commit `759aad033ff610fb0d82c74f7e0a508d0096d5f2`                                      |
| CUDA Toolkit    | CUDA 13.2 family to match the archived environment; OIDN 2.5.1 CUDA builds need 12.8 or newer |
| OptiX SDK       | 9.0.0 (requires NVIDIA driver R570 or newer)                                                  |
| OIDN            | 2.5.1 Windows x64 binaries including the CUDA device plugin                                   |

Obtain every dependency from its publisher:

- [Falcor repository](https://github.com/NVIDIAGameWorks/Falcor), at the exact commit above.
- [OptiX SDK 9.0.0 legacy downloads](https://developer.nvidia.com/designworks/optix/downloads/legacy), Windows 64-bit package. An NVIDIA Developer account and license acceptance may be required.
- [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive).
- [OIDN downloads](https://www.openimagedenoise.org/downloads.html), Windows x64 2.5.1 package. Its `bin` directory must contain `OpenImageDenoise_device_cuda.dll`.

Falcor’s `setup.bat` fetches only the dependencies declared by the pinned checkout. It does not replace the OptiX SDK step. The OptiX root must directly contain `include/optix.h`.

## 4. Session workspace

Check the current worktree first. Then create an isolated session directory under `toolchain/`:

```powershell
$ErrorActionPreference = "Stop"
$projectRoot   = (Resolve-Path .).Path
$toolchainRoot = Join-Path $projectRoot "toolchain"
$sessionId     = Get-Date -Format "yyyyMMdd_HHmmss"
$sessionRoot   = Join-Path $toolchainRoot ("session_" + $sessionId)
$vendorRoot    = Join-Path $sessionRoot "vendor"
$falcorRoot    = Join-Path $vendorRoot "Falcor"

New-Item -ItemType Directory -Force -Path $vendorRoot | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $sessionRoot "tmp") | Out-Null
```

The repository must provide `toolchain/.gitignore`, which excludes SDKs, checkouts, Python environments, logs and build outputs from source control. Directory layout:

| Path                            | Content                     |
|---------------------------------|-----------------------------|
| `toolchain/.venv`               | Isolated Python environment |
| `toolchain/session_<id>/vendor` | Falcor, OptiX SDK and OIDN  |
| `toolchain/session_<id>/tmp`    | CMake build scratch files   |
| `toolchain/SETUP_REPORT.md`     | Final setup report          |

## 5. Toolchain check

Run these checks before downloading or building anything. Use a **Developer PowerShell for VS 2022** for all native build steps.

```powershell
python --version
git --version
cmake --version
nvcc --version
nvidia-smi
where.exe cl
```

If `cl.exe` is missing, install the **Desktop development with C++** workload and a Windows SDK, then reopen Developer PowerShell. 
Do not install a different driver over a working one just to add the CUDA Toolkit; first check the OptiX release notes and the GPU vendor’s compatibility guidance.

## 6. Stage 1: CPU validation

Create an isolated Python environment and install the locked test dependencies:

```powershell
py -3 -m venv toolchain/.venv
toolchain/.venv/Scripts/Activate.ps1
python -m pip install -r requirements-test.lock.txt
```

Validate the published data packet before touching any GPU dependency:

```powershell
python -B research.py validate --scope release
python -B research.py test --scope release
python -B research.py reproduce --profile publication --cpu-only
```

The CPU reproduction exports tables and figures from archived numerical records into `runs/publication/exports/`. It does not render scenes, run denoising, train models or execute GPU benchmarks.

## 7. Pinned Falcor checkout

Never clone over an existing directory. If the target already exists, inspect it and use a new session directory.

```powershell
if (Test-Path -LiteralPath $falcorRoot) {
    throw "Falcor checkout already exists; inspect it or start a new toolchain session."
}

git clone https://github.com/NVIDIAGameWorks/Falcor.git $falcorRoot
Set-Location $falcorRoot
git checkout --detach 759aad033ff610fb0d82c74f7e0a508d0096d5f2
git submodule sync --recursive
git submodule update --init --recursive
git rev-parse HEAD
```

**Gate:** the final command must print `759aad033ff610fb0d82c74f7e0a508d0096d5f2`. Then let the pinned checkout fetch its declared dependencies:

```powershell
.\setup.bat
```

This step needs network access and can take a while. If Packman reports a download or access error, record the exact error and stop. Do not substitute a newer Falcor revision or dependency.

## 8. OptiX SDK 9.0.0

Install the full Windows x64 SDK under `toolchain/session_<id>/vendor/OptiX_SDK_9.0.0`. The SDK root must directly contain `include/optix.h`. Do not use the headers-only `optix-dev` repository. Read and comply with the SDK’s `LICENSE.txt` before using or distributing it.

The complete SDK is also published at the official [`NVIDIA/optix-sdk` v9.0.0 tag](https://github.com/NVIDIA/optix-sdk/tree/v9.0.0), which was used for this repository’s setup test. To fetch that exact tag:

```powershell
$optixRoot = Join-Path $vendorRoot "OptiX_SDK_9.0.0"
if (Test-Path -LiteralPath $optixRoot) {
    throw "OptiX directory already exists; inspect it rather than overwriting it."
}
git clone --branch v9.0.0 --depth 1 https://github.com/NVIDIA/optix-sdk.git $optixRoot
```

If the SDK is installed from the NVIDIA portal instead, set `$optixRoot` to that installation directory. Verify the root, then export it:

```powershell
$optixHeader = Join-Path $optixRoot "include/optix.h"
if (-not (Test-Path -LiteralPath $optixHeader -PathType Leaf)) {
    throw "OptiX SDK is missing: $optixHeader"
}
$env:OPTIX_ROOT = $optixRoot
```

Falcor’s OptiX render pass looks under `external/packman/optix`. Link that path to the SDK with a junction, without replacing an existing Packman directory:

```powershell
$falcorOptixRoot = Join-Path $falcorRoot "external/packman/optix"
if (Test-Path -LiteralPath $falcorOptixRoot) {
    if (-not (Test-Path -LiteralPath (Join-Path $falcorOptixRoot "include/optix.h"))) {
        throw "Falcor OptiX path exists but has no include/optix.h; inspect it before changing it."
    }
} else {
    New-Item -ItemType Junction -Path $falcorOptixRoot -Target $optixRoot | Out-Null
}

Test-Path -LiteralPath (Join-Path $env:OPTIX_ROOT "include/optix.h")
Test-Path -LiteralPath (Join-Path $falcorOptixRoot "include/optix.h")
```

**Gate:** both results must be `True`. Never point `OPTIX_ROOT` at an installer, a parent folder or a headers-only repository.

## 9. CUDA and OIDN

Install a compatible NVIDIA driver and CUDA Toolkit. For the archived environment, use the CUDA 13.2 family recorded in `docs/ENVIRONMENT.md`; the OIDN 2.5.1 CUDA backend requires Toolkit 12.8 or newer. Confirm that `nvcc --version` reports the selected toolkit and that `nvidia-smi` lists the intended GPU.

Extract the OIDN 2.5.1 Windows x64 ZIP into `toolchain/session_<id>/vendor/oidn-2.5.1`. The official archive creates a nested `oidn-2.5.1.x64.windows` directory. Verify both required DLLs and export the runtime path:

```powershell
$oidnPackageRoot = Join-Path $vendorRoot "oidn-2.5.1"
$oidnRoot = Join-Path $oidnPackageRoot "oidn-2.5.1.x64.windows"
$oidnBin = Join-Path $oidnRoot "bin"
foreach ($dll in @("OpenImageDenoise.dll", "OpenImageDenoise_device_cuda.dll")) {
    if (-not (Test-Path -LiteralPath (Join-Path $oidnBin $dll) -PathType Leaf)) {
        throw "OIDN CUDA runtime file is missing: $(Join-Path $oidnBin $dll)"
    }
}
$env:RESEARCH_OIDN_BIN = $oidnBin
```

Do not substitute a CPU-only OIDN build for the configured CUDA backend. If the package lacks `OpenImageDenoise_device_cuda.dll`, stop and obtain or build a CUDA-enabled OIDN 2.5.1 with `OIDN_DEVICE_CUDA=ON` and CUDA Toolkit 12.8 or newer. Record its exact version and build provenance in `toolchain/SETUP_REPORT.md`.

## 10. Stage 2a: patch and build Falcor

Return to the repository root and check the patch before applying it:

```powershell
Set-Location $projectRoot
$env:REGION_SELECTIVE_SOURCE_ROOT = $projectRoot
$patch = Join-Path $projectRoot "cmake/falcor/optix-denoiser.patch"

git -C $falcorRoot apply --check $patch
git -C $falcorRoot apply $patch
```

Configure and build the pinned renderer and plugin:

```powershell
Set-Location $falcorRoot
cmake -S . -B build/windows-vs2022 -G "Visual Studio 17 2022" -A x64 `
  '-DCMAKE_POLICY_VERSION_MINIMUM=3.5' `
  -DREGION_SELECTIVE_SOURCE_ROOT="$env:REGION_SELECTIVE_SOURCE_ROOT"
cmake --build build/windows-vs2022 --config Release --target Mogwai OptixDenoiser
```

The policy flag is required with CMake 4.1 because this Falcor revision vendors pybind11 2.9.2. Keep the flag if the same compatibility error appears, and do not edit the pinned submodule to work around it.

**Gate:** verify the build outputs, then return to the repository root.

```powershell
$mogwai = Join-Path $falcorRoot "build/windows-vs2022/bin/Release/Mogwai.exe"
$optixPlugin = Join-Path $falcorRoot "build/windows-vs2022/bin/Release/plugins/OptixDenoiser.dll"
if (-not (Test-Path -LiteralPath $mogwai)) { throw "Mogwai was not built: $mogwai" }
if (-not (Test-Path -LiteralPath $optixPlugin)) { throw "OptiX plugin was not built: $optixPlugin" }
Set-Location $projectRoot
```

## 11. Stage 2b: standalone OptiX worker

This builds the project’s C-ABI library and worker executable. It compiles code only; it does not initialize OptiX on the GPU or run denoising.

```powershell
python -B research.py build-optix `
  --optix-root $optixRoot `
  --build-dir (Join-Path $sessionRoot "tmp/optix_standalone_build")
```

CMake files go to the selected build directory. Runtime artifacts are written to `tmp/optix_standalone/` in the repository root.

**Gate:** both `tmp/optix_standalone/research_optix_denoiser.exe` and `tmp/optix_standalone/research_optix_backend.dll` must exist. Then export:

```powershell
$env:RESEARCH_OPTIX_DLL = Join-Path $projectRoot "tmp/optix_standalone/research_optix_backend.dll"
```

## 12. Renderer and external data paths

Set these in the same PowerShell session, using the actual directories authorized for this experiment:

```powershell
$env:FALCOR_ROOT = $falcorRoot
$env:FALCOR_BIN = Join-Path $falcorRoot "build/windows-vs2022/bin/Release"
$env:MOGWAI_EXE = Join-Path $env:FALCOR_BIN "Mogwai.exe"
$env:FALCOR_MEDIA_ROOT = "<licensed Falcor media directory>"
$env:RESEARCH_SCENE_ASSET_ROOT = "<registered scene asset directory>"
$env:RESEARCH_DATA_ROOT = "<external root containing datasets and runner inputs>"
$env:RESEARCH_EXISTING_VIEW_ROOT = "<external input-view directory>"
$env:RESEARCH_EXISTING_VIEW_MANIFEST = "<matching view manifest>"
```

The placeholders cannot be downloaded from this repository. Do not invent paths or use unrelated scene files; manifests and hashes must match the selected experiment configuration.

## 13. Stage 3: non-executing preflight

```powershell
python -B research.py doctor --config configs/benchmark/runner.yaml
python -B research.py reproduce --profile publication --dry-run
```

- `doctor` reports the installed runtime paths and identifies any missing external data.
- The dry run must report `gpu_work_started: false` and `writes_performed: false`.
- A dry run that lists missing external data is useful evidence, but it does not mean the GPU campaign is ready.

Once the runtime is present, repeat the archived CPU regression check:

```powershell
python -B research.py test --scope release
```

## 14. Completion criteria

Record the following independently in `toolchain/SETUP_REPORT.md`:

| # | Item to report                                                                |
|---|-------------------------------------------------------------------------------|
| 1 | Falcor commit, and whether `setup.bat` finished                               |
| 2 | Versions of CUDA Toolkit, NVIDIA driver, Visual Studio and CMake              |
| 3 | Whether the OIDN 2.5.1 CUDA DLL and Falcor’s Mogwai and plugin files exist    |
| 4 | OptiX SDK root, `include/optix.h` hash and the standalone worker build result |
| 5 | `doctor` and dry-run statuses, including every missing external input         |
| 6 | Whether any GPU command was run (must be `no` for setup verification)         |

Full setup requires all external captured inputs, references, matching manifests and scene assets in addition to the renderer and runtime. Never infer successful end-to-end execution from compilation alone.

## 15. Stop conditions

| Situation                                             | Action                                                 |
|-------------------------------------------------------|--------------------------------------------------------|
| Packman or `setup.bat` fails                          | Record the exact error and stop                        |
| `git rev-parse HEAD` does not print the pinned commit | Stop; do not continue                                  |
| `include/optix.h` is missing                          | Fix the SDK root; never use a headers-only package     |
| `OpenImageDenoise_device_cuda.dll` is missing         | Obtain a CUDA-enabled OIDN 2.5.1, otherwise stop       |
| A target directory already exists                     | Do not overwrite; start a new session directory        |
| External data is missing                              | Request it from the experiment owner; do not invent it |
| A step would start GPU work                           | Do not run it without explicit authorization           |
