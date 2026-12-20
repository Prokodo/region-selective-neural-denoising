# Environment

This document describes the hardware configuration and software versions used in the experiments and the requirements for running experiments on other GPUs.

## Python environment

The project requires Python 3.11 or later. CPU analysis and figure generation were tested with Python 3.14 using the package versions specified in `requirements-test.lock.txt`.
HDR-FLIP 1.7 evaluation was tested separately with Python 3.11.9.

| Package       | Tested version |
|---------------|----------------|
| NumPy         | 2.3.5          |
| pandas        | 2.3.3          |
| OpenCV Python | 4.13.0.92      |
| PyYAML        | 6.0.3          |
| Matplotlib    | 3.10.7         |
| scikit-learn  | 1.7.2          |
| pytest        | 8.4.2          |

## Hardware and software configuration

The following configuration was recorded during the experiment campaign.

| Component                | Version or specification                   |
|--------------------------|--------------------------------------------|
| GPU                      | NVIDIA GeForce RTX 5060 Ti                 |
| GPU driver               | 617.42                                     |
| CPU                      | AMD64 Family 26 Model 68 Stepping 0        |
| Logical processors       | 16                                         |
| Operating system         | Windows, build 26200                       |
| Driver model             | WDDM                                       |
| Intel Open Image Denoise | 2.5.1                                      |
| NVIDIA OptiX SDK         | 9.0.0                                      |
| CUDA toolkit/runtime     | 13.2                                       |
| CUDA UMD                 | 13.4                                       |
| Falcor                   | `759aad033ff610fb0d82c74f7e0a508d0096d5f2` |

## GPU compatibility

The benchmark configuration uses `hardware.device_policy: compatible_any`.
New experiments can run on GPUs compatible with the selected denoising backend and its runtime requirements.

Each worker records the GPU inventory, device UUIDs, driver version, CUDA visibility, selected device ordinal, Python environment, and native runtime paths and checksums.
Checkpoints are specific to compatible device selections, and result aggregation rejects mixed-device records and records without complete hardware identification.

To run experiments on another GPU, create a copy of `configs/benchmark/runner.yaml`, assign a new experiment namespace, and set a separate `output_root` under `runs/benchmark/`.

Check the experiment configuration before execution:

```powershell
python research.py run --config <config.yaml> --stage <stage> --scene <scene-id> `
  --trajectory <trajectory-id> --configuration <configuration-id> --dry-run
```

Execute the selected experiment:

```powershell
python research.py run --config <config.yaml> --stage <stage> --scene <scene-id> `
  --trajectory <trajectory-id> --configuration <configuration-id> --execute-gpu
```

New outputs are stored separately from the archived experiment records.

The standalone OptiX pilot supports compatible GPUs. 
Its `--strict-original-hardware` option requires the recorded NVIDIA GeForce RTX 5060 Ti and driver 617.42.

## Reproduction scope

External runtime requirements are documented in [DEPENDENCIES.md](DEPENDENCIES.md), and Falcor build instructions are provided in [FALCOR_SETUP.md](FALCOR_SETUP.md).
