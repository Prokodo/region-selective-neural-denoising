# Agent setup verification report

Date: 2026-12-20

## Result

The documented Windows setup successfully downloaded and built the pinned Falcor 9.0 checkout,
Falcor's OptiX render-pass plugin and the repository's standalone OptiX worker. The OIDN 2.5.1
CUDA-enabled Windows package was downloaded and its runtime files were verified. The CPU release
tests pass. The full experiment remains blocked by external captured
inputs, references and scene assets that are not in the repository. No rendering, denoising,
training, timing benchmark or GPU experiment was run.

## Versions and artifacts

- Python 3.14.0, CMake 4.1, MSVC 19.42.34435, CUDA Toolkit 13.2.51.
- NVIDIA GeForce RTX 5060 Ti, driver 617.42. `nvidia-smi` was used only for the doctor inventory.
- Falcor 9.0 commit `759aad033ff610fb0d82c74f7e0a508d0096d5f2`; submodules and `setup.bat` completed.
- NVIDIA OptiX SDK tag `v9.0.0`; `include/optix.h` SHA-256:
  `b008c86e963ab076270204d5847f3b0c2239152cab9a9c019f83c1621d93dbaf`.
- OIDN 2.5.1 Windows archive extracted; `OpenImageDenoise.dll` and
  `OpenImageDenoise_device_cuda.dll` are present.
- Falcor build produced `Mogwai.exe` and `plugins/OptixDenoiser.dll`.
- Native build produced `tmp/optix_standalone/research_optix_denoiser.exe` and
  `tmp/optix_standalone/research_optix_backend.dll`.

## Verification

| Check | Result |
|---|---|
| `python -B research.py validate --scope release` | Passed; 408 files hash-validated and no errors. |
| `python -B research.py test --scope release` | Passed; 117 tests. |
| Falcor `setup.bat` | Passed after pinned Falcor clone and submodule initialization. |
| CMake configure for Falcor | Passed with `CMAKE_POLICY_VERSION_MINIMUM=3.5` for the pinned pybind11 submodule under CMake 4.1. |
| Falcor `Mogwai` and `OptixDenoiser` build | Passed. |
| `python -B research.py build-optix ...` | Passed; native worker and C-ABI DLL built. |
| `python -B research.py doctor --config configs/benchmark/runner.yaml` | `READY_ANALYSIS_ONLY`; Falcor/Mogwai, OIDN CUDA and OptiX library are available. |
| `python -B research.py reproduce --profile publication --dry-run` | `DRY_RUN_READY_EXTERNAL_DEPENDENCIES_MISSING`; `gpu_work_started=false`, `writes_performed=false`. |

## Remaining blockers

`doctor` and the dry run still report missing `RESEARCH_DATA_ROOT`, `RESEARCH_EXISTING_VIEW_ROOT`,
`RESEARCH_EXISTING_VIEW_MANIFEST`, the pinned quality CSV and the moving-gallery animation asset.
Those inputs are not included and have no public download in this repository. Provide the authorized
external data and scene paths before expecting a full experiment preflight to pass.

The first native build attempt exposed duplicate `kPixelBytes` definitions in `src/native/image_data.cpp`
and `image_data.h`; the local duplicate was removed and the native build then passed. Falcor's first
CMake configure also needed the CMake 4 compatibility flag. The DLSS dependency download required
network-enabled execution; after it completed, configure and build passed.
