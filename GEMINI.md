# GEMINI.md

## Project Overview

**RF-DETR** (Roboflow DETR) is a state-of-the-art, real-time transformer-based object detection and instance segmentation model architecture. Developed by Roboflow and licensed under Apache 2.0, it is the first real-time model to exceed 60 AP on the COCO benchmark.

### Core Technologies
- **Framework:** PyTorch
- **Backbone:** DINOv2 (with windowed attention for efficiency)
- **Architecture:** Lightweight DETR (LW-DETR)
- **Deployment:** ONNX, TensorRT via Roboflow Inference
- **Configuration:** Pydantic-based configuration management

### Architecture Highlights
- `rfdetr.models.lwdetr.LWDETR`: The core model definition.
- `rfdetr/detr.py`: High-level API (`RFDETRBase`, `RFDETRNano`, etc.) for easy training and inference.
- `rfdetr/models/backbone/`: DINOv2-based backbones with windowed attention.
- `rfdetr/models/transformer.py`: Efficient transformer implementation for detection.
- `rfdetr/engine.py`: Training (`train_one_epoch`) and evaluation (`evaluate`) logic.
- `rfdetr/config.py`: Configuration classes for various model scales (`Nano`, `Small`, `Medium`, `Base`, `Large`, `SegPreview`).

## High-Level API Usage

The `rfdetr` library provides a user-friendly API for training and inference.

### Inference
```python
from rfdetr import RFDETRBase
import supervision as sv

model = RFDETRBase()
detections = model.predict("image.jpg")
# Detections are returned as supervision.Detections objects
```

### Optimization
```python
model.optimize_for_inference(compile=True, batch_size=1)
```

### Training
```python
model.train(dataset_dir="path/to/dataset", epochs=100)
```

## Building and Running

### Installation
```bash
pip install -e .
```

### Training
The project provides a CLI entry point `rfdetr`.

**Train from COCO dataset:**
```bash
rfdetr --coco_dir /path/to/coco_dataset
```

**Train from Roboflow project:**
```bash
rfdetr --api_key YOUR_API_KEY --workspace WORKSPACE_NAME --project_name PROJECT_NAME --dataset_version VERSION
```

**Custom Training via `main.py`:**
```bash
python rfdetr/main.py --dataset_file coco --coco_path /path/to/coco --batch_size 4 --epochs 100
```

### Evaluation
```bash
python rfdetr/main.py --eval --resume /path/to/checkpoint.pth --dataset_file coco --coco_path /path/to/coco
```

### Export to ONNX
```bash
python rfdetr/main.py export_model --resume /path/to/checkpoint.pth --simplify
```

## Development Conventions

### Coding Standards
- **Formatting:** `black`, `isort`
- **Linting:** `ruff`, `mypy`
- **Testing:** `pytest` (Tests are located in `tests/` if present, otherwise check for inline tests or examples).
- **Type Hinting:** Extensively used with Pydantic for configuration validation.

### Key Practices
- **Model EMA:** Exponential Moving Average of model weights is used during training for better stability (`ModelEma` in `rfdetr/util/utils.py`).
- **Distributed Training:** Supported via `torch.distributed`.
- **Mixed Precision:** AMP (Automated Mixed Precision) is supported and recommended for training.
- **Config Management:** Use classes in `rfdetr/config.py` to define model hyperparameters.
- **Data Handling:** Uses `NestedTensor` to manage batched images with varying aspect ratios and padding masks.

### Model Scales
- **Nano:** Optimized for extreme edge performance.
- **Small/Medium/Base:** Balanced performance and speed.
- **Large:** Maximum accuracy.
- **SegPreview:** Specialized for real-time instance segmentation.
