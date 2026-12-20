# Dependencies

This document describes the software dependencies, native runtimes, external datasets, and input configuration required by the experiment code.

## Python dependencies

The project requires Python 3.11 or later. Python dependencies are specified in `pyproject.toml`, with tested package versions pinned in `requirements-test.lock.txt`.

## HDR-FLIP evaluator

Image-based HDR-FLIP evaluation requires the official NVIDIA [flip-evaluator](https://pypi.org/project/flip-evaluator/) package, distributed under the BSD 3-Clause License.

```powershell
python -m pip install ".[hdr-flip]"
```

The optional dependency pins version 1.7.

The experiments use ACES tone mapping, 67 pixels per degree, and the exposure parameters recorded for each image pair.

Image rescoring requires external PFM or EXR image pairs and a manifest using schema `hdr_flip_rescore_manifest_v1`.
The manifest contains a `comparisons` array with the following fields:

| Field                      | Description                   |
|----------------------------|-------------------------------|
| `id`                       | Comparison identifier.        |
| `expected_mean`            | Recorded mean HDR-FLIP score. |
| `reference.path`           | Reference image path.         |
| `reference.sha256`         | Reference image checksum.     |
| `test.path`                | Test image path.              |
| `test.sha256`              | Test image checksum.          |
| `parameters.ppd`           | Pixels per degree.            |
| `parameters.tonemapper`    | Tone mapping operator.        |
| `parameters.numExposures`  | Number of exposures.          |
| `parameters.startExposure` | Initial exposure.             |
| `parameters.stopExposure`  | Final exposure.               |

Relative image paths are resolved from the manifest directory.

## Renderer and native runtimes

Repeating the rendering and denoising experiments requires the following components:

| Component                | Requirement                                                                                                                                                                                                 |
|--------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Falcor / Mogwai          | [Falcor 9.0](https://github.com/NVIDIAGameWorks/Falcor/tree/759aad033ff610fb0d82c74f7e0a508d0096d5f2) at revision `759aad033ff610fb0d82c74f7e0a508d0096d5f2`, including Mogwai and matching renderer media. |
| Intel Open Image Denoise | [OIDN 2.5.1](https://www.openimagedenoise.org/downloads.html), Windows CUDA build.                                                                                                                          |
| NVIDIA CUDA              | Compatible toolkit, runtime, and GPU driver.                                                                                                                                                                |
| NVIDIA OptiX             | OptiX SDK 9.0.0 and the project-specific native backend.                                                                                                                                                    |

The OIDN binary directory must contain:

- `OpenImageDenoise.dll`
- `OpenImageDenoise_device_cuda.dll`

The SDKs, compiled binaries, and complete renderer media are not distributed with the repository.

Licensing information is provided in [ASSET_LICENSES.md](ASSET_LICENSES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## External datasets

Image-based experiments require the original noisy inputs, AOVs, reference images, and corresponding scene assets.
These files are not included in the repository.

The distributed numerical archive contains the training labels, quality and timing measurements, model checkpoints, and other records required for CPU reproduction.
Its contents are described in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

### Data paths

Configure the external inputs required by the selected experiment:

| Environment variable                | Description                                                                                      |
|-------------------------------------|--------------------------------------------------------------------------------------------------|
| `RESEARCH_DATA_ROOT`                | External data root containing the `datasets/` and `runner/` input trees.                         |
| `RESEARCH_EXISTING_VIEW_ROOT`       | Input-view directories containing `view_manifest.json`, noisy color, AOVs, and reference images. |
| `RESEARCH_EXISTING_VIEW_MANIFEST`   | Cohort-level view manifest.                                                                      |
| `RESEARCH_EXISTING_LABELS_CSV`      | Original six-scene training labels when an external source is required.                          |
| `RESEARCH_EXISTING_LABELS_MANIFEST` | Training label provenance manifest.                                                              |
| `RESEARCH_EXISTING_512_QUALITY_CSV` | Original six-scene quality replay records required by selected experiment stages.                |
| `RESEARCH_SCENE_ASSET_ROOT`         | Scene assets organized according to the `datasets/scenes/` layout.                               |

### Runtime paths

| Environment variable  | Description                                                                                                        |
|-----------------------|--------------------------------------------------------------------------------------------------------------------|
| `FALCOR_ROOT`         | Falcor checkout directory.                                                                                         |
| `FALCOR_BIN`          | Directory containing the compiled Mogwai executable and renderer runtime.                                          |
| `MOGWAI_EXE`          | Path to `Mogwai.exe`.                                                                                              |
| `FALCOR_MEDIA_ROOT`   | Falcor media directory.                                                                                            |
| `RESEARCH_OIDN_BIN`   | OIDN binary directory used by both OIDN execution modes. Overrides `oidn.binary_dir` in the runtime configuration. |
| `RESEARCH_CUDART_DLL` | Explicit CUDA runtime DLL path when automatic discovery cannot locate the required library.                        |
| `RESEARCH_OPTIX_DLL`  | Compiled standalone OptiX C-ABI library.                                                                           |

External inputs must match the identities and SHA-256 checksums specified in the experiment configuration.

## Dataset catalog

The dataset catalog in `datasets/manifest.yaml` defines dataset identities, generation settings, and external input paths.

Dataset and capture paths are resolved through `RESEARCH_DATA_ROOT`, scene media through `FALCOR_MEDIA_ROOT`, and renderer binaries through `FALCOR_ROOT`.

The catalog does not contain or download the original image sequences.
Newly generated datasets are written under `runs/datasets/`.

### Capture generation

Dataset generation and Falcor capture are implemented in:

- `src/research_pipeline/data/generation.py`
- `src/research_pipeline/data/falcor_capture.py`

The capture implementation supports fixed-seed path tracing, AOV output, and camera and light callbacks for direct captures of up to 16 samples per pixel per frame.

## Dependency verification

Check the installed runtime components and external input requirements before executing experiments:

```powershell
python research.py doctor --config configs/benchmark/runner.yaml
python research.py reproduce --profile publication --dry-run
```

Preflight checks stop execution when required inputs or runtime components are missing.

Experiment execution is described in the [reproduction guide](REPRODUCTION.md).
