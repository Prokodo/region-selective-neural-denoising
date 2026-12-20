# Quantifying the limits of region-selective neural denoising

This repository contains the research code, experiment configurations, and archived numerical evidence for
a study of region-selective neural denoising in Monte Carlo path tracing.

The study evaluates a spatial cache of denoised image regions that is updated over successive frames
without temporal reprojection. It examines OIDN and OptiX quality, region scheduling, cross-scene
prediction, reconstruction error, and GPU execution cost.

## Contents

- `src/`: denoising, scheduling, experiment, and analysis implementations.
- `configs/` and `datasets/`: experiment settings, scene definitions, and dataset protocols.
- `results/`: archived measurements, model checkpoints, and provenance records, indexed by SHA-256 in `results/manifest.json`.
- `tests/`: CPU regression tests.

New outputs are written under `runs/`, which is ignored by Git. Publication outputs are grouped by task:

```text
runs/publication/
  campaigns/<run-id>/
  exports/reproduction/<timestamp>/
  exports/figures/<timestamp>/
  analyses/area_weighting/<timestamp>/
  analyses/feature_associations/<timestamp>/
  validation/hdr_flip/<timestamp>/
```

## Quick start

Run the following commands from the repository root to validate the archived data and reproduce the numerical results on the CPU:

```powershell
python research.py validate --scope release
python research.py reproduce --profile publication --cpu-only
```

The CPU workflows verify and export archived results without recalculating all image quality metrics from the original image sequences. 
Repeating the rendering and denoising experiments requires external image datasets, reference sequences, scene assets, Falcor/Mogwai, OIDN, CUDA, and OptiX.

Optional: `python research.py figures` exports figure 3 and supplementary figures S1–S7 from archived numerical records. 
It does not generate the schematic in figure 1 or the image montage in figure 2 because the source assets are not included. 
Run `python research.py s13` to recalculate the area-weighting analysis.

See the [reproduction guide](docs/REPRODUCTION.md) for commands and prerequisites, [data availability](docs/DATA_AVAILABILITY.md)
for the archived evidence, and [dependencies](docs/DEPENDENCIES.md) for external software and data requirements.

## Documentation

| Document                                                | Contents                                                                          |
|---------------------------------------------------------|-----------------------------------------------------------------------------------|
| [Reproduction guide](docs/REPRODUCTION.md)                   | Environment setup, CPU reproduction, figures, HDR-FLIP, and experiment execution. |
| [Data availability](docs/DATA_AVAILABILITY.md)               | Distributed records and external inputs required for new experiments.             |
| [Build instructions](docs/BUILD.md)                     | Native components and Falcor integration.                                         |
| [Dependencies](docs/DEPENDENCIES.md)                    | External software, data paths, and runtime configuration.                         |
| [Environment](docs/ENVIRONMENT.md)                      | Recorded hardware and software versions.                                          |

## License

The source code is licensed under the [Apache License 2.0](LICENSE). Licensing information for external
software and assets is provided in [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) and
[ASSET_LICENSES.md](docs/ASSET_LICENSES.md).
