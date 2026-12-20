# Third-party notices

## Python dependencies

| Package        | Version   | License                                                                  |
|----------------|-----------|--------------------------------------------------------------------------|
| matplotlib     | 3.10.7    | [Matplotlib license](https://matplotlib.org/stable/project/license.html) |
| numpy          | 2.3.5     | BSD-3-Clause                                                             |
| opencv-python  | 4.13.0.92 | Apache-2.0 (OpenCV), MIT (packaging)                                     |
| pandas         | 2.3.3     | BSD-3-Clause                                                             |
| PyYAML         | 6.0.3     | MIT                                                                      |
| scikit-learn   | 1.7.2     | BSD-3-Clause                                                             |
| pytest         | 8.4.2     | MIT                                                                      |
| flip-evaluator | 1.7       | [BSD-3-Clause](https://github.com/NVlabs/flip/blob/main/LICENSE)         |

Direct and optional dependencies are defined in [pyproject.toml](../pyproject.toml). The complete set of pinned CPU and test dependencies is listed in [requirements-test.lock.txt](../requirements-test.lock.txt).

Transitive dependencies and bundled libraries retain their respective licenses.

## External software

| Component                | Version | License                                                                                                                                  |
|--------------------------|---------|------------------------------------------------------------------------------------------------------------------------------------------|
| Intel Open Image Denoise | 2.5.1   | [Apache-2.0](https://github.com/RenderKit/oidn/blob/v2.5.1/LICENSE.txt)                                                                  |
| NVIDIA CUDA Toolkit      | 13.2    | [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html)                                                                        |
| NVIDIA OptiX SDK         | 9.0.0   | [NVIDIA SDK, Samples and Tools License Agreement](https://developer.nvidia.com/designworks/sdk-samples-tools-software-license-agreement) |
| Falcor / Mogwai          | 759aad0 | [BSD-3-Clause](https://github.com/NVIDIAGameWorks/Falcor/blob/759aad033ff610fb0d82c74f7e0a508d0096d5f2/LICENSE.md)                       |
| NVIDIA graphics driver   | 617.42  | NVIDIA driver license terms                                                                                                              |

External SDKs, executables, and runtime libraries are not included in this repository and remain subject to their respective licenses.

The experimental software and runtime configuration are documented in [ENVIRONMENT.md](ENVIRONMENT.md).

## Scene assets

Scene licenses and attribution are documented in [ASSET_LICENSES.md](ASSET_LICENSES.md).
