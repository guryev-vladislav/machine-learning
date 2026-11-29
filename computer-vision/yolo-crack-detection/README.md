а# YOLO Crack Detection

Binary image classification for concrete crack detection (`crack` / `no_crack`) using Ultralytics YOLO classification models with a deterministic mechanics-based validator as a second stage.

## Overview

The pipeline trains a binary YOLO classifier on balanced `crack`/`no_crack` images and uses a two-stage cascade for video inference:

1. **YOLO classifier** — probabilistic image-level prediction
2. **Mechanics validator** — extracts a dark, elongated candidate mask, checks its geometry and cross-section, then analyzes nearby substrate with GLCM and four-orientation Gabor texture features

Output frames are annotated as concrete-like crack, non-concrete texture, rejected crack geometry, or uncertain material.

The YOLO classifier does not produce segmentation masks. The second stage creates a heuristic candidate mask from each positive frame; pixel counts are image-processing estimates, not learned segmentation or calibrated physical measurements.

## Combined dataset

The dataset converter downloads SDNET2018, DeepCrack, and the Kaggle wood-surface-defects dataset, then creates:

- `data/dataset/{train,val}/{crack,no_crack}` for binary YOLO training. Concrete cracks, wood images annotated as `Crack`/`Knot_with_Crack`, SDNET non-cracks, and wood images without those crack labels are included. DeepCrack label masks are not used as classifier images.
- `data/material_eval/validation/{no_crack,concrete_crack,wood_crack}` for tuning the mechanics layer. These images are excluded from YOLO weight fitting and disjoint from test sources.
- `data/material_eval/test/{no_crack,concrete_crack,wood_crack}` as a material-labeled holdout excluded from training and threshold tuning.

```bash
python -m src.data_preparation.dataset_converter
python main.py --skip-prepare-data --run-name combined-baseline
python evaluate.py \
  --model outputs/combined-baseline_<timestamp>/best_model.pt \
  --dataset data/material_eval \
  --split validation \
  --min-substrate-entropy 2.0 \
  --min-gabor-energy 0.025 \
  --max-directional-anisotropy 0.25
```

Use `--split test` for a final descriptive evaluation. Do not select thresholds from
test results. Validation reports include the per-positive substrate entropy, Gabor
energy, and directional anisotropy used by the mechanics layer.

The configured mechanics thresholds (`entropy=2.0`, Gabor energy `0.025`, and
anisotropy `0.25`) were selected using validation results from an earlier 3-epoch
smoke model and were not retuned for the 50-epoch production model. On the
production model's validation evaluation, decisive material accuracy for concrete
crack candidates was 95.6% at 52.2% coverage; 47.8% of YOLO-positive concrete
crack images remained uncertain. End-to-end concrete-crack recall was 36.2%, with
96.7% specificity. These are validation results, not an independent test
estimate. Keep the test split untouched while improving or tuning the mechanics
layer.

Every `main.py`/`train.py` launch creates its own `outputs/<run-name>_<timestamp>/`
directory. Ultralytics training files are written directly into that run instead of a
shared top-level `runs/` directory. The best checkpoint is stored once as
`best_model.pt`; `training/` keeps the training history, configuration, plots, and
the last checkpoint for resuming.

```text
outputs/
  <training-run>/
    best_model.pt
    metrics.json
    run_manifest.json
    reports/training_report.md
    plots/
      class_distribution.png
      training_curves.png
      validation_metrics.png
      training_confusion_matrix.png
      training_confusion_matrix_normalized.png
    training/
      args.yaml
      results.csv
      weights/last.pt
  evaluation_<timestamp>/
    evaluation_metrics.json
    evaluation_report.md
    predictions.csv
    plots/
  evaluation_validation_<timestamp>/
    ...
```

`evaluate.py` defaults to a new timestamped evaluation folder directly under
`outputs/`, separate from the model's training-run folder. Pass `--output-dir` to
choose another location. Each evaluation saves
per-image predictions, JSON metrics, a Markdown report, confusion matrices, category
metric charts, and material-verdict coverage/uncertainty charts. Repeated evaluations
are kept separately rather than overwriting earlier results.

The wood dataset's YOLO labels are mapped using its eight exported classes; `Crack` and `Knot_with_Crack` count as crack-positive, while other classes and empty annotations count as no-crack. The evaluation reports YOLO crack detection separately from the final concrete-crack decision and the algorithmic material verdict. Treat these scores as an initial experiment: the source datasets differ in camera, scale, and material appearance, and the mechanics anisotropy threshold was preliminarily adjusted after inspecting this holdout. Its scores are therefore exploratory, not an independent final estimate.

The [wood dataset on Kaggle](https://www.kaggle.com/datasets/nomihsa965/large-scale-image-dataset-of-wood-surface-defects) is listed as CC BY 4.0; retain its attribution if redistributing derived data.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CPU smoke test — synthetic dataset, 1 epoch
python main.py --config configs/quickstart.yaml --smoke-test --run-name quickstart
```

## Training

```bash
# Production config (50 epochs, CUDA)
python main.py --config configs/train_config.yaml --run-name baseline

# Override CLI flags
python main.py --config configs/train_config.yaml \
  --epochs 20 --batch-size 8 --device cpu --run-name baseline-cpu
```

Key settings in `configs/train_config.yaml`: `epochs`, `batch_size`, `imgsz`, `device`, `workers`, dataset paths.

## Video Inference

```bash
python -m src.inference.video_processor \
  --video data/videos/input.mp4 \
  --model outputs/<run_name>/best_model.pt
```

Creates `outputs/inference_<timestamp>/` with the annotated video, text and JSON reports, and a run manifest with frame-level statistics and measured FPS. An explicit `--output` path is still supported; its reports are saved beside that file.

```python
from src.inference.video_processor import VideoProcessor

processor = VideoProcessor(model_path='outputs/baseline_20261028/best_model.pt')
result_path = processor.process_video('data/videos/input.mp4')
```

Custom validator thresholds:

```python
from src.utils.crack_mechanics_validator import ConcreteCrackMechanicsValidator

validator = ConcreteCrackMechanicsValidator(
    tortuosity_range=(1.1, 2.3),
    min_texture_variance=15.0,
    min_profile_score=0.2,
    acceptance_threshold=0.67,
)
```

## Evaluation

```bash
python evaluate.py \
  --model outputs/<run_name>/best_model.pt \
  --dataset data/material_eval
```

Per-category metrics on the selected split: TP, FP, TN, FN, Recall, Precision, Specificity, Accuracy. The material-labeled set also reports GLCM/Gabor verdict accuracy among decisive results, decision coverage, uncertainty rate, and the end-to-end concrete-crack decision. Reports and machine-readable data are saved in a timestamped `outputs/evaluation_*/` folder. Validation can guide threshold tuning; test must remain untouched until decisions are final.

## Project Structure

```
configs/              YAML configs (production + smoke-test)
src/
  data_preparation/   Dataset conversion, downloaders, video generation
  models/             YOLO model adapter (train / predict / export)
  inference/          Video processing with two-stage cascade
  utils/              Config, logging, metrics, visualization, mechanics validator
scripts/              Synthetic dataset generator, subset sampler
tests/                Unit tests
data/                 YOLO-format datasets and videos
outputs/              One timestamped folder per training run, with reports and evaluations
```

## Configuration

Two YAML configs:

| Config | device | epochs | batch | imgsz | model |
|---|---|---|---|---|---|
| `configs/train_config.yaml` | cuda:0 | 50 | 8 | 416 | yolo26n-cls |
| `configs/quickstart.yaml` | cpu | 1 | 2 | 224 | yolo11n-cls |

CLI flags override YAML values. Config class (`src/utils/config.py`) validates splits, class names, and resolves paths.

## Logging

```bash
# JSON logging + debug (store the log inside the run folder when setting LOG_FILE)
LOG_FILE=outputs/<run>/run.json LOGGER_MIN_LEVEL=DEBUG python main.py --config configs/quickstart.yaml --smoke-test --run-name quickstart

# OpenTelemetry tracing
LOGGER_TRACE_ENABLED=true OTEL_EXPORTER_OTLP_ENDPOINT=localhost:4317 python main.py --config configs/quickstart.yaml --smoke-test
```

## Testing

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m compileall -q src main.py train.py scripts tests
```

## Mechanics Validator

Deterministic second-stage checks applied to YOLO crack candidates:

| Check | Method | Threshold |
|---|---|---|
| Tortuosity | skeleton path length / Euclidean distance | (1.05, 2.5) |
| Texture | Laplacian variance on morphological ring | ≥ 10.0 |
| Intensity Profile | V/U-shaped dark cross-section score | ≥ 0.15 |
| Substrate material cue | GLCM entropy/contrast and Gabor orientation anisotropy | configured in `mechanics` |

The material verdict is `concrete_like`, `non_concrete_like`, or `uncertain`. A frame is verified as a concrete-like crack only when the crack checks pass and the adjacent texture supports the concrete-like heuristic. Thresholds are configurable in `configs/train_config.yaml`.

## Improving the Classical Mechanics Layer

The current YOLO model is an image classifier, not a segmenter. The mechanics
validator creates its own candidate crack mask with adaptive thresholding and
morphological filtering. A binary mask can support crack-shape measurements, but
cannot identify the substrate by itself: material cues must be measured from
pixels in the original image, such as the texture ring around the candidate.

The following plan keeps the second stage deterministic and avoids a neural
material classifier:

1. **Keep a reproducible baseline.** Record the current thresholds, per-image
   feature values, material verdicts, and evaluation metrics. Confirm all
   material labels and group splits by source image (and by video/subject where
   available) to prevent near-duplicate leakage.
2. **Improve candidate geometry features.** Starting from the candidate mask,
   evaluate skeleton length, width from a distance transform, width variation,
   compactness, elongation, branch count, and tortuosity. Use these as
   crack-plausibility checks, not as proof of concrete.
3. **Measure substrate texture from the source pixels.** Exclude the candidate
   pixels and compare a local ring and a wider surrounding patch. Evaluate
   GLCM contrast/homogeneity/entropy, LBP histograms, and multi-orientation
   Gabor energy and anisotropy; check whether simple color and illumination
   normalization improves stability. The mask should select the region, while
   texture/color values come from the original frame.
4. **Calibrate transparent rules on validation only.** Compare individual
   features and small combinations, set thresholds to an explicit target
   (for example, minimum decisive accuracy at a reported coverage), and reserve
   an uncertainty band for ambiguous cases. Include hard negatives such as
   wood cracks, knots, asphalt, stone, shadows, and joints when labels are
   available. Do not tune against the test split.
5. **Run ablations and robustness checks.** Compare the existing rule, geometry
   only, texture only, and geometry-plus-texture on the same validation
   examples. Report decisive accuracy together with coverage and uncertainty,
   plus end-to-end concrete-crack recall, specificity, and wood rejection.
   Repeat across source groups, lighting, image scale, and camera conditions.
6. **Freeze the method before final evaluation.** Select the rule and thresholds
   using validation, document the selected operating point and limitations, then
   evaluate once on the untouched test split.

These papers motivate parts of this plan; they do not establish that the current
features or thresholds will distinguish concrete from wood in this dataset:

- Medina et al., [“Crack Detection in Concrete Tunnels Using a Gabor Filter
  Invariant to Rotation”](https://pmc.ncbi.nlm.nih.gov/articles/PMC5539543/),
  *Sensors*, 2017, 17(7), 1670. Uses rotation-invariant Gabor filtering for
  concrete crack pixel detection and reports 95.27% balanced accuracy on its
  tunnel dataset. This supports oriented texture filters for crack detection,
  not cross-material classification.
- [“Automatic recognition system for concrete cracks with support vector
  machine based on crack features”](https://www.nature.com/articles/s41598-024-71075-1),
  *Scientific Reports*, 2024. Examines handcrafted crack-shape features,
  including compactness and occupancy-related features. This supports testing
  mask geometry descriptors; it is not evidence that mask shape alone identifies
  concrete.
- [“Identifying Wood Based on Near-Infrared Spectra and Four Gray-Level
  Co-Occurrence Matrix Texture Features”](https://www.mdpi.com/1999-4907/12/11/1527),
  *Forests*, 2021, 12(11), 1527. Combines GLCM texture features with
  near-infrared spectra for wood-species identification. This motivates
  evaluating texture descriptors, but its NIR/species task differs from
  classifying visible-light concrete versus wood.

## Scope

The crack candidate mask and material verdict are classical image-processing heuristics, not a trained segmentation or material-recognition model. Rough isotropic textures such as asphalt can resemble concrete; calibrate and validate thresholds on representative labeled materials before using this verdict operationally.
