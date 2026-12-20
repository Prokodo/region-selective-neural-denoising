# Data availability

The repository contains numerical results, matched-action oracle data, FeaturePredictor training labels and fitted models, and experiment configurations.

Archived results and their SHA-256 checksums are listed in [results/manifest.json](../results/manifest.json). 

## Experimental datasets

| Experiment                     | Dataset                                                             |
|--------------------------------|---------------------------------------------------------------------|
| Streaming evaluation           | 12 scenes, 24 camera trajectories, frames 24–39                     |
| Static control                 | HFGeometry, 64 frames                                               |
| One-step oracle                | 6 trajectories, 270 cache states, 58,320 matched evaluation records |
| Predictor transfer             | 6 training scenes and 6 test scenes                                 |
| Leave-one-scene-out evaluation | 12 held-out-scene folds                                             |
| Predictor analysis             | 1,035 contexts from 12 scenes and 17 trajectories                   |

Additional dataset metadata are provided in [datasets/manifest.yaml](../datasets/manifest.yaml). The catalog describes eight historical datasets, including the six parent trajectories from Arcade, Bunny, and CornellBox used in the predictor transfer evaluation.

## Image data

The complete rendering datasets, reference sequences, auxiliary rendering buffers (AOVs), and original Falcor media collection are not included. 
These data are required to repeat the rendering and denoising experiments or recalculate image-based metrics from the original pixels.

## Reproduction

The archived data can be used to verify the published numerical results and generate plots. Image-based figures require the original rendering datasets.

Instructions for reproducing these results are provided in [REPRODUCTION.md](REPRODUCTION.md). Additional data requirements and directory layouts for rendering and denoising experiments are documented in [DEPENDENCIES.md](DEPENDENCIES.md).

For information on scene and asset licenses, see [ASSET_LICENSES.md](ASSET_LICENSES.md).
