# Flask Lid Recognition

A zero-shot visual recognition project for detecting and identifying a specific thermos flask lid using **Grounding DINO** and **DINOv2**.

## Overview

This project explores a zero-shot approach to recognizing a specific object without training a dedicated object detection model.

It combines text-guided object detection with visual feature extraction and similarity matching.

### Main Components

- **Grounding DINO:** Detects candidate objects using a natural-language text prompt.
- **DINOv2:** Extracts visual embeddings from reference images and detected regions.
- **Cosine Similarity:** Compares extracted features with stored reference embeddings.
- **OpenVINO:** Runs the DINOv2 model on CPU using an optimized inference format.
- **OpenCV:** Captures and displays webcam frames.

## Project Modes

### 1. Manual ROI Recognition

Run `main.py` to:
- Load the local DINOv2 model.
- Extract or load reference image embeddings.
- Capture webcam frames.
- Select an object region manually.
- Compare the selected region with reference embeddings.

### 2. Automatic Zero-Shot Detection

Run `live_detection.py` to:
- Detect candidate flask lids using Grounding DINO.
- Extract features from detected regions using DINOv2.
- Run DINOv2 through OpenVINO on CPU.
- Compare detected objects with reference embeddings.
- Display recognition results and inference timing.

## Project Structure

```text
Flask_Lid_Recognition/
│
├── main.py
├── live_detection.py
├── export_dinov2.py
├── rebuild_reference_embeddings.py
├── test_combined.py
├── test_grounding_dino.py
├── test_openvino.py
│
├── dataset/
│   ├── reference/
│   │   └── flask_lid/
│   └── augmented/
│       └── flask_lid/
│
├── models/
│   ├── dinov2-base/
│   ├── dinov2.xml
│   ├── flask_lid_features.npz
│   └── flask_lid_cropped_features.npz
│
├── requirements.txt
└── README.md
```

Model weights, datasets, and generated embeddings are not included in this repository.

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd Flask_Lid_Recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model and Dataset Setup

The project expects a local DINOv2 model directory:

```text
models/dinov2-base/
```

For manual ROI recognition, reference images should be placed in:

```text
dataset/reference/flask_lid/
dataset/augmented/flask_lid/
```

For automatic detection, the following files are expected:

```text
models/dinov2.xml
models/flask_lid_cropped_features.npz
```

Grounding DINO is loaded through the Hugging Face model identifier:

`IDEA-Research/grounding-dino-tiny`

The required local model files and reference embeddings must be prepared separately before running the corresponding scripts.

## Usage

Manual ROI recognition:

```bash
python main.py
```

Automatic zero-shot detection:

```bash
python live_detection.py
```

The automatic detection script uses the webcam. Press `Q` or `ESC` to exit.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- DINOv2
- Grounding DINO
- OpenVINO
- OpenCV
- NumPy
- Pillow

## Notes

This repository represents an experimental computer vision prototype. Inference speed and recognition accuracy depend on the hardware, input conditions, reference images, and model configuration.