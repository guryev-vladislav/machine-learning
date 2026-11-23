а# YOLO Crack Detection

Binary image classification for concrete crack detection (`crack` / `no_crack`) using Ultralytics YOLO classification models with a deterministic mechanics-based validator as a second stage.

## Overview

The pipeline trains a YOLO classification model on balanced crack/no_crack datasets (DeepCrack, SDNET2018) and uses a two-stage cascade for video inference:

1. **YOLO classifier** — probabilistic image-level prediction
2. **Mechanics validator** — deterministic checks on tortuosity, texture roughness, and intensity profile to filter false positives

Output frames are annotated: green for verified cracks, yellow for YOLO false positives rejected by mechanics, gray for no_crack.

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
  --model outputs/<run_name>/best_model.pt \
  --output outputs/result.mp4
```

Writes an annotated video, a text report, and a JSON report with frame-level statistics and measured FPS.

```python
from src.inference.video_processor import VideoProcessor

processor = VideoProcessor(model_path='outputs/baseline_20261028/best_model.pt')
result_path = processor.process_video('data/videos/input.mp4', 'outputs/result.mp4')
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
python evaluate.py
```

Per-category metrics on held-out test sets: TP, FP, TN, FN, Recall, Precision, Specificity, Accuracy.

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
outputs/              Run outputs (models, metrics, reports)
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
# JSON logging + debug
LOG_FILE=outputs/run.json LOGGER_MIN_LEVEL=DEBUG python main.py --config configs/quickstart.yaml --smoke-test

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

Mean confidence ≥ `acceptance_threshold` (default 0.6) → verified.

## Scope

Image-level classification only — no bounding boxes or segmentation masks. The mechanics validator filters implausible candidates but does not replace proper model validation on target-domain data.
