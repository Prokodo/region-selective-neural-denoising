# Agent setup runbook: Falcor, CUDA, OIDN and OptiX on Windows

Your task is to make the existing project runnable on the machine on which you are invoked. Inspect the host environment, identify missing dependencies, and perform the necessary installation, configuration and build steps supported by the host platform.

Adapt the setup procedure to the available hardware, operating system and installed software while preserving the project's original implementation and experimental configuration.

The following directories are strictly read-only:

- `configs/`
- `datasets/`
- `docs/`
- `pdf/`
- `results/`
- `src/`
- `tests/`

Do not create, modify, move, rename or delete any files within these directories, including through build scripts, validation commands or automated tools.

Keep all setup-related dependencies, temporary files, build artifacts and logs within the dedicated `toolchain/` directory. Do not modify the project to accommodate the host environment.

If the host cannot satisfy a requirement, identify the limitation, complete all remaining compatible setup steps and report what is required to make the project runnable.

Do not execute experiments, regenerate publication results or initiate GPU workloads.

## 1. Operating rules

Read these rules before running anything.

1. **No GPU workloads.** Do not pass `--execute` or `--execute-gpu`, and do not start a campaign, unless the experiment owner has explicitly authorized it.
2. **No destructive operations.** Preserve all local changes. Never run `git reset` or `git clean`, and never overwrite an existing directory; create a new session directory instead.
3. **No substitutions.** Do not use a newer Falcor revision, a CPU-only OIDN build or a headers-only OptiX package. If a gate fails, stop its dependent steps. Record the failing command, exit code and diagnostic, redacting secrets. Continue independent checks when safe.

4. **No invented inputs.** Captured images, AOVs, references and scene assets are not public. The experiment owner must supply authorized paths; never guess them.
5. **A build is not a reproduction.** A successful build or preflight does not show that the original image-level experiments can be reproduced.

## 2. Verification stages

Use PASS, FAIL, BLOCKED or SKIPPED for each stage and substage. FAIL means an attempted verification failed. BLOCKED means a prerequisite is unavailable. SKIPPED means a check was deliberately omitted with a recorded reason. A missing input can block experiment readiness even when a diagnostic runs correctly.

Stop all execution if continuing risks overwriting user work, exposing credentials or starting an unauthorized workload. Write the report if safe. Do not edit tracked files, commit, push, accept licenses on someone else's behalf or change system software without authorization. Retry a transient download failure once in a fresh destination. Never retry by changing versions or disabling verification.

| Stage                         | Purpose                                                                 | Requires GPU          |
|-------------------------------|-------------------------------------------------------------------------|-----------------------|
| 1. CPU validation             | Validate the published data packet and export tables and figures        | No                    |
| 2. Native and renderer builds | Compile Falcor, the OptiX plugin and the standalone worker              | No (compilation only) |
| 3. Experiment preflight       | Report missing external data and runtimes without launching experiments | No                    |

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

After Stage 1, obtain missing native dependencies from its publisher:

- [Falcor repository](https://github.com/NVIDIAGameWorks/Falcor), at the exact commit above.
- [OptiX SDK 9.0.0 legacy downloads](https://developer.nvidia.com/designworks/optix/downloads/legacy), Windows 64-bit package. An NVIDIA Developer account and license acceptance may be required.
- [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive).
- [OIDN downloads](https://www.openimagedenoise.org/downloads.html), Windows x64 2.5.1 package. Its `bin` directory must contain `OpenImageDenoise_device_cuda.dll`.

Falcor’s `setup.bat` fetches only the dependencies declared by the pinned checkout. It does not replace the OptiX SDK step. The OptiX root must directly contain `include/optix.h`.

## 4. Session workspace

Check the current worktree first and inspect any existing local changes before setup. Then create an isolated session directory under `toolchain/`:

```powershell
$ErrorActionPreference = "Stop"
if ($env:OS -ne "Windows_NT" -or -not [Environment]::Is64BitProcess) {
    throw "Use a 64-bit Windows PowerShell process."
}
$repo = git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0 -or (Resolve-Path $repo).Path -ne (Get-Location).Path) {
    throw "Start at the Git repository root."
}
git status --short --untracked-files=normal
if ($LASTEXITCODE -ne 0) { throw "Cannot inspect worktree." }
git check-ignore -q -- toolchain/session_probe/report.md
if ($LASTEXITCODE -ne 0) { throw "Verify toolchain ignore rules before writing." }
$projectRoot   = (Resolve-Path .).Path
$toolchainRoot = Join-Path $projectRoot "toolchain"
$sessionId     = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$sessionRoot   = Join-Path $toolchainRoot ("session_" + $sessionId)
$vendorRoot    = Join-Path $sessionRoot "vendor"
$falcorRoot    = Join-Path $vendorRoot "Falcor"

New-Item -ItemType Directory -Force -Path $toolchainRoot | Out-Null
if (Test-Path -LiteralPath $sessionRoot) {
    throw "Toolchain session already exists; choose a new session ID: $sessionRoot"
}
New-Item -ItemType Directory -Path $sessionRoot | Out-Null
New-Item -ItemType Directory -Path $vendorRoot | Out-Null
New-Item -ItemType Directory -Path (Join-Path $sessionRoot "tmp") | Out-Null
```

The root `.gitignore` already excludes `/toolchain/`, including the downloaded SDKs, checkouts, Python environment, logs, build outputs, and the local setup report. A nested `toolchain/.gitignore` is not required. Directory layout:

| Path                                     | Content                                                        |
|------------------------------------------|----------------------------------------------------------------|
| `toolchain/session_<id>/.venv`           | Isolated Python environment                                    |
| `toolchain/session_<id>/vendor`          | Falcor, OptiX SDK and OIDN                                     |
| `toolchain/session_<id>/tmp`             | CMake build scratch files                                      |
| `toolchain/session_<id>/SETUP_REPORT.md` | Final setup report                                             |
| `tmp/optix_standalone/`                  | Worker executable and runtime library emitted by `build-optix` |

## 5. Execution and reporting

Initialize the report before running checks. Append results after each step. If workspace creation is blocked, return the report in chat. Keep logs local and exclude credentials, private data and signed URLs.

```powershell
$report = Join-Path $sessionRoot "SETUP_REPORT.md"
Set-Content -LiteralPath $report -Value "# Setup session $sessionId" -Encoding UTF8
$venv = Join-Path $sessionRoot ".venv"
$python = Join-Path $venv "Scripts/python.exe"
git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw "Cannot identify project revision." }
git --version
py -3 --version
```

Record the project revision and versions. For every native command, including batch files, inspect `$LASTEXITCODE` immediately before running the next command. A nonzero exit fails the current step unless explicitly classified as a diagnostic below. PowerShell's error preference alone is insufficient. Run commands individually or insert explicit checks in scripts. Inspect Boolean checks and expected output as well.

Before using either shared output directory (`runs/publication/exports/` or `tmp/optix_standalone/`), check for existing entries, including hidden files and links. If populated or redirected, block only the affected write unless the CLI documents an isolated destination. Never delete or move prior results. Confirm new outputs are ignored by Git or use an authorized isolated workspace.

## 6. Stage 1 · CPU validation

Verify Python 3.11+ and the presence of `research.py` and `requirements-test.lock.txt`. Use a verified Python executable if the launcher is unavailable. Keep the environment local to this session.

```powershell
py -3 -m venv $venv
& $python -m pip install -r requirements-test.lock.txt
& $python -m pip check
```

Validate the published data packet before touching any GPU dependency:

```powershell
& $python -B research.py validate --scope release
& $python -B research.py test --scope release
& $python -B research.py reproduce --profile publication --cpu-only
```

The CPU reproduction exports tables and figures from archived numerical records into `runs/publication/exports/`. It does not render scenes, run denoising, train models or execute GPU benchmarks.

**Gate** · Require successful validation, passing release tests and fresh table and figure exports. Record test counts and output paths. If validation fails, skip publication export. Record independent test results separately.

## 7. Native prerequisites and pinned Falcor checkout

Use Developer PowerShell for VS 2022. If a new shell is needed, restore the recorded session variables explicitly and verify all paths before resuming. Check each prerequisite separately.

```powershell
where.exe cl
$env:VSCMD_VER
cmake --version
nvcc --version
nvidia-smi
```

Confirm the x64 compiler, Windows SDK, CMake and CUDA Toolkit against Section 3. A missing compiler in a normal shell may indicate an uninitialized developer environment. Treat driver and GPU inventory as diagnostics. A missing GPU alone does not block compilation. Use nvcc to identify the installed toolkit. Resolve missing build prerequisites before compiling. Skip system installation unless authorized. A working driver must not be replaced just to install the toolkit.

### Falcor source

Never clone over an existing directory. If the target already exists, inspect it and use a new session directory.

```powershell
if (Test-Path -LiteralPath $falcorRoot) {
    throw "Falcor checkout already exists; inspect it or start a new toolchain session."
}

git clone https://github.com/NVIDIAGameWorks/Falcor.git $falcorRoot
Set-Location $falcorRoot
git checkout --detach 759aad033ff610fb0d82c74f7e0a508d0096d5f2
if ((git rev-parse HEAD) -ne "759aad033ff610fb0d82c74f7e0a508d0096d5f2") {
    throw "Unexpected Falcor revision."
}
git submodule sync --recursive
git submodule update --init --recursive
git rev-parse HEAD
```

**Gate:** the final command must print `759aad033ff610fb0d82c74f7e0a508d0096d5f2`. Then let the pinned checkout fetch its declared dependencies:

```powershell
.\setup.bat
```

This step needs network access and can take a while. If Packman reports a download or access error, record the exact error and stop the Falcor branch. Do not substitute a newer Falcor revision or dependency.

## 8. OptiX SDK 9.0.0

Install the full Windows x64 SDK under `toolchain/session_<id>/vendor/OptiX_SDK_9.0.0`. The SDK root must directly contain `include/optix.h`. Do not use the headers-only `optix-dev` repository. Read and comply with the SDK’s `LICENSE.txt` before using or distributing it.

Choose exactly one source. The complete SDK is also published at the official [`NVIDIA/optix-sdk` v9.0.0 tag](https://github.com/NVIDIA/optix-sdk/tree/v9.0.0), which was used for this repository’s setup test. To fetch that exact tag:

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

Skip the following junction and dual-path check if Falcor setup failed. The verified standalone SDK remains usable for Section 11.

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

**Gate** · Both results must be `True`. Record the resolved SDK revision or installer provenance and the SHA-256 of both headers using `Get-FileHash -Algorithm SHA256`. Verify that the Falcor path resolves to the selected SDK or a verified identical SDK tree. A matching header alone cannot establish full package identity. If the existing path conflicts, block the renderer build and leave it intact. Never point `OPTIX_ROOT` at an installer, a parent folder or a headers-only repository.

## 9. CUDA and OIDN

Use the CUDA 13.2 family recorded in `docs/ENVIRONMENT.md`. Record the exact toolkit version. Verify driver compatibility separately before reporting runtime readiness. Missing OIDN blocks OIDN readiness. Continue builds that do not depend on it.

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

Do not substitute a CPU-only OIDN build for the configured CUDA backend. If the package lacks `OpenImageDenoise_device_cuda.dll`, obtain or, if authorized, build a CUDA-enabled OIDN 2.5.1 with `OIDN_DEVICE_CUDA=ON` and CUDA Toolkit 12.8 or newer. Record its exact version and build provenance in `toolchain/session_<id>/SETUP_REPORT.md`.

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

Return to the project root even if Section 10 failed. Verify the SDK and native toolchain independently. Apply the shared output guard in Section 5.

This builds the project’s C-ABI library and worker executable. It compiles code only; it does not initialize OptiX on the GPU or run denoising.

```powershell
Set-Location $projectRoot
& $python -B research.py build-optix `
  --optix-root $optixRoot `
  --build-dir (Join-Path $sessionRoot "tmp/optix_standalone_build")
```

CMake files go to the selected build directory. Runtime artifacts are written to `tmp/optix_standalone/` in the repository root.

**Gate:** both `tmp/optix_standalone/research_optix_denoiser.exe` and `tmp/optix_standalone/research_optix_backend.dll` must exist. Then export:

```powershell
$env:RESEARCH_OPTIX_DLL = Join-Path $projectRoot "tmp/optix_standalone/research_optix_backend.dll"
```

## 12. Renderer and external data paths

Export only verified renderer paths after the renderer gate passes. Clear stale overrides in the dedicated process before diagnostics. Never change persistent environment variables.

```powershell
$env:FALCOR_ROOT = $falcorRoot
$env:FALCOR_BIN = Join-Path $falcorRoot "build/windows-vs2022/bin/Release"
$env:MOGWAI_EXE = Join-Path $env:FALCOR_BIN "Mogwai.exe"
```

Use only owner-authorized values for these process variables. Leave missing values unset and proceed to diagnostics.

| Variable                        | Expected input                      |
|---------------------------------|-------------------------------------|
| FALCOR_MEDIA_ROOT               | Licensed Falcor media directory     |
| RESEARCH_SCENE_ASSET_ROOT       | Registered scene assets             |
| RESEARCH_DATA_ROOT              | External datasets and runner inputs |
| RESEARCH_EXISTING_VIEW_ROOT     | Captured input views                |
| RESEARCH_EXISTING_VIEW_MANIFEST | Matching manifest file              |

Check path types, readability and agreement with the selected configuration, manifests and available reference hashes. Report unverified identities explicitly. Never substitute sample scenes or generate missing captures.

## 13. Stage 3 · Non-executing preflight

Run both diagnostics independently if the Python environment works. Confirm the CLI supports the requested flags first. If a diagnostic exits nonzero solely because required inputs are absent, record its exit code and mark readiness BLOCKED. Treat unexpected errors as FAIL. If a safety flag is absent or ambiguous, do not infer safety. If either flag is true, stop immediately and report the incident.

```powershell
Set-Location $projectRoot
& $python -B research.py doctor --config configs/benchmark/runner.yaml
& $python -B research.py reproduce --profile publication --dry-run
```

- `doctor` reports the installed runtime paths and identifies any missing external data.
- The dry run must report `gpu_work_started: false` and `writes_performed: false`.
- A dry run that lists missing external data is useful evidence, but it does not mean the GPU campaign is ready.

Return to the project root before all diagnostics. Once the runtime is present, repeat the archived CPU regression check:

```powershell
& $python -B research.py test --scope release
```

## 14. Completion criteria

Record the following independently in `toolchain/session_<id>/SETUP_REPORT.md`:

| # | Item to report                                                                |
|---|-------------------------------------------------------------------------------|
| 1 | Falcor commit, and whether `setup.bat` finished                               |
| 2 | Versions of CUDA Toolkit, NVIDIA driver, Visual Studio and CMake              |
| 3 | Whether the OIDN 2.5.1 CUDA DLL and Falcor’s Mogwai and plugin files exist    |
| 4 | OptiX SDK root, `include/optix.h` hash and the standalone worker build result |
| 5 | `doctor` and dry-run statuses, including every missing external input         |
| 6 | Whether any GPU workload was run (must be `no` for setup verification)        |

Full setup requires all external captured inputs, references, matching manifests and scene assets in addition to the renderer and runtime. Never infer successful end-to-end execution from compilation alone.

## 15. Final handoff

Return to the project root and compare the final Git status with the initial snapshot. Report unexpected changes without reverting them. Include the project revision, session path, package sources, verified versions, CPU export inventory and all failed or skipped checks. Distinguish device inventory queries from GPU workloads.

Use this summary in the report and in the final response. Replace each pending entry with a status and evidence.

| Check                            | Status  | Evidence or blocker             |
|----------------------------------|---------|---------------------------------|
| CPU validation and release tests | Pending | Counts and failures             |
| Publication export               | Pending | New tables and figures          |
| Falcor and OptiX plugin          | Pending | Revision and artifacts          |
| Standalone worker                | Pending | Executable and DLL              |
| OIDN CUDA package                | Pending | Version and DLL paths           |
| Doctor                           | Pending | Exit code and findings          |
| Dry run                          | Pending | Exit code and both safety flags |
| Post-setup regression            | Pending | Test counts                     |
| External input readiness         | Pending | Missing or unverified inputs    |

Conclude with the smallest remaining actions, grouped by owner. Request missing assets or approvals together. Explicitly state whether GPU work started. A complete setup establishes prerequisite availability only. Image-level reproduction remains unverified until a separately authorized experiment has run and its outputs have been checked.
