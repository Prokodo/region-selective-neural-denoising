# Reproduction guide

This guide covers numerical result verification, plot generation, supplementary analyses, and the requirements for repeating the rendering and denoising experiments.

All commands are intended to be run from the repository root in PowerShell.

## Environment setup

The project supports Python 3.11 or later. This example creates a Python 3.11 environment and installs the pinned dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-test.lock.txt
python -m pip check
python research.py setup
```

The hardware configuration, software versions, and native runtime components used in the experiments are documented in [ENVIRONMENT.md](ENVIRONMENT.md).

## Numerical reproduction

Before running the analyses, validate the distributed experiment records against the reproducibility manifest. 
The validation checks file availability and SHA-256 checksums.

```powershell
python research.py validate --scope release
```

Run the publication analysis workflow using the distributed numerical data:

```powershell
python research.py reproduce --profile publication --cpu-only
```

This workflow processes the archived experiment records without an NVIDIA GPU or native rendering and denoising runtimes. 
It reproduces numerical analyses from the available measurements; it does not recalculate every image-quality metric from full render sequences.

The contents and scope of the distributed datasets are described in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

Archived experiment records are stored under `results/`. Newly generated outputs are written under runs/, which is excluded from Git.

## Optional plots and supplementary analysis

Plot generation is optional and is not required to validate or export the archived numerical results. 
To create plots supported by the distributed inputs, run:

```powershell
python research.py figures
```

The command writes Figure 3 and Supplementary Figures S1–S7 to `runs/publication/exports/figures/<timestamp>/`.
It does not generate the Figure 1 schematic or Figure 2 image montage because their source assets are not distributed.

Recalculate the area-weighting analysis reported in Supplementary table S13:

```powershell
python research.py s13
```

The command recalculates the area-weighting analysis from the distributed training labels and LOSO checkpoints. 
Its CSV exports and report go to `runs/publication/analyses/area_weighting/<timestamp>/`.

## HDR-FLIP evaluation

Recalculating HDR-FLIP scores from image pairs requires the official NVIDIA FLIP evaluator. Install the
version used in the study while retaining the pinned Python dependencies:

```powershell
python -m pip install ".[hdr-flip]"
```

This rescore command requires external PFM or EXR image pairs and a manifest; those image pairs are not
included in the repository. The manifest uses schema `hdr_flip_rescore_manifest_v1` with a `comparisons`
array. Each row records an `id`, `expected_mean`, `reference` and `test` objects (`path` and `sha256`),
and `parameters` (`ppd`, `tonemapper`, `numExposures`, `startExposure`, and `stopExposure`). Relative
image paths are resolved from the manifest directory.

```powershell
python research.py hdr-flip-rescore --manifest .\pairs.json
```

The evaluation uses ACES tone mapping and the original pixels-per-degree and exposure parameters
associated with each image pair. Recalculated scores are compared with the recorded values without
modifying the original results.

The report is written under `runs/publication/validation/hdr_flip/<timestamp>/`.

The input manifest format and image requirements are documented in [DEPENDENCIES.md](DEPENDENCIES.md).

## Rendering and denoising experiments

Repeating the rendering and denoising experiments requires the original image datasets, reference
sequences, scene assets, and compatible installations of Falcor, Intel Open Image Denoise, CUDA, and
NVIDIA OptiX.

Before running the experiments, configure the external data paths and runtime components according to
[DEPENDENCIES.md](DEPENDENCIES.md). Instructions for compiling the native components and
integrating the denoiser implementations with Falcor are provided in [BUILD.md](BUILD.md).

Check the experiment configuration, input paths, and runtime requirements:

```powershell
python research.py reproduce --profile publication --dry-run
```

Once the required inputs and software are available, execute the experiment workflow:

```powershell
$runStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$runId = "publication_$runStamp"
python research.py reproduce --profile publication --execute --run-id $runId
```

Each campaign is stored under `runs/publication/campaigns/<run-id>/`. To resume an interrupted run, use the same ID and add `--resume`. 
The distributed records from the original experiments remain unchanged.

The dry run checks execution requirements but does not perform rendering, denoising, or numerical evaluation. 
Repeating the complete experiment workflow requires external inputs beyond those distributed with the repository.
