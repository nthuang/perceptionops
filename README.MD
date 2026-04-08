# PerceptionOps

An end-to-end computer vision system for road-scene understanding built on **BDD100K**.

The project includes:

- **Object detection** for road-scene objects
- **3-class drivable-area segmentation**
- **Custom PyTorch datasets and training loops**
- **Evaluation, checkpointing, and visualization**
- **MLflow experiment tracking**
- **FiftyOne qualitative inspection**
- **FastAPI deployment layer**
- **Dockerized serving setup**

This project is designed as a **production-minded applied ML system**, combining model training, experiment tracking, error analysis, qualitative inspection, API serving, and containerized deployment.

## Dataset

This project uses the **BDD100K** dataset:

```bibtex
@InProceedings{bdd100k,
    author = {Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht and Darrell, Trevor},
    title = {BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning},
    booktitle = {The IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    month = {June},
    year = {2020}
}
```

## Tech Stack

- Python
- PyTorch
- Torchvision
- FastAPI
- Docker
- MLflow
- FiftyOne

## Project Scope

### Narrow Project Claim

This project delivers an **end-to-end perception pipeline** with:

- a **CPU-constrained object detection baseline**
- a **drivable-area segmentation baseline**
- **tracked training runs and saved artifacts with MLflow**
- **documented failure cases**, especially for small objects
- **qualitative dataset and prediction inspection with FiftyOne**
- a **deployed FastAPI inference service**
- a **Dockerized API workflow**

Because training was performed on a **local CPU-only setup**, the current results should be treated as **working baselines**, not fully optimized final models.

---

# Detection Baseline Results

## Model Setup

| Item | Value |
|---|---|
| Model | Faster R-CNN MobileNetV3 320 FPN |
| Framework | PyTorch / Torchvision |
| Training hardware | CPU-only |
| Input image size | 320 × 320 |
| Train subset size | 1,500 images |
| Validation subset size | 300 images |
| Batch size | 1 |
| Epochs run | 8 |
| Confidence threshold for inference | 0.25 |
| Best checkpoint | `best_det_model.pth` |
| Best epoch | Epoch 2 |

## Qualitative Summary

This baseline detector works best on large, common objects such as **cars**, but struggles on **small objects** such as **traffic lights** and **traffic signs**. Performance on **people**, **riders**, and other less frequent classes is also limited under the current CPU-only training setup.

## Evaluation Snapshot

The model was evaluated on validation images using the saved best checkpoint.

- strongest class: **car**
- moderate performance: **bus**, **truck**
- weak performance: **person**
- very weak performance: **traffic light**, **traffic sign**

## Per-Class Counts from Evaluation

| Class | GT | Pred | Matched | Missed | False Positives |
|---|---:|---:|---:|---:|---:|
| bike | 1 | 0 | 0 | 1 | 0 |
| bus | 9 | 6 | 3 | 6 | 3 |
| car | 512 | 397 | 150 | 362 | 247 |
| motor | 3 | 0 | 0 | 3 | 0 |
| person | 76 | 6 | 2 | 74 | 4 |
| rider | 3 | 0 | 0 | 3 | 0 |
| traffic light | 123 | 6 | 0 | 123 | 6 |
| traffic sign | 153 | 24 | 2 | 151 | 22 |
| train | 0 | 0 | 0 | 0 | 0 |
| truck | 21 | 10 | 3 | 18 | 7 |
| **Total** | **901** | **449** | **160** | **741** | **289** |

## Key Takeaways

- The detector establishes a working end-to-end baseline for road-scene object detection.
- The model learns useful structure for large vehicles, especially cars.
- **Small-object detection is the main failure mode** in this CPU-constrained setup.
- This detector baseline is most useful for **pipeline validation**, **qualitative inspection**, and **future comparison against improved training setups**.

---

# Drivable-Area Segmentation Results

## Model Setup

| Item | Value |
|---|---|
| Task | 3-class drivable-area segmentation |
| Model | Simple U-Net |
| Framework | PyTorch |
| Training hardware | CPU-only |
| Input image size | 256 × 512 |
| Train subset size | 3,000 images |
| Validation subset size | 500 images |
| Batch size | 2 |
| Best checkpoint | `best_seg_model.pth` |

## Quantitative Results

| Class | IoU |
|---|---:|
| Background | 0.8666 |
| Direct drivable area | 0.4169 |
| Alternative drivable area | 0.2063 |
| **Mean IoU** | **0.4966** |
| **Pixel Accuracy** | **0.8491** |

## Pixel Distribution on Validation Set

| Class | GT Pixels | Predicted Pixels |
|---|---:|---:|
| Background | 1,089,031,888 | 1,038,408,738 |
| Direct drivable area | 158,132,332 | 172,266,291 |
| Alternative drivable area | 63,555,780 | 100,044,971 |

## Summary

The segmentation model produced a solid baseline for drivable-area understanding on BDD100K. It performed best on the **background** class, achieved moderate performance on the **direct drivable area** class, and showed weaker performance on the **alternative drivable area** class.

Overall, the model reached:

- **84.91% pixel accuracy**
- **0.4966 mean IoU**

These results suggest that the model learns the main road structure reasonably well, but still struggles with more ambiguous drivable-region boundaries, especially for the **alternative drivable** class. Despite CPU-only training, the segmentation pipeline provides a useful and reproducible baseline for **evaluation**, **qualitative visualization**, and **deployment testing**.

---

# Experiment Tracking and Qualitative Inspection

## MLflow

Training runs for both detection and segmentation are tracked with **MLflow**, including:

- run parameters
- per-epoch training and validation metrics
- saved checkpoints
- logged model artifacts
- qualitative prediction examples

This makes it easier to compare runs, inspect training behavior, and keep the project reproducible.

## FiftyOne

**FiftyOne** was used for qualitative dataset and prediction inspection, helping analyze label quality, visualize model outputs, and review failure cases such as missed small objects and ambiguous drivable-area boundaries.

---

# FastAPI Inference Service

The project includes a FastAPI deployment layer for serving both detection and segmentation predictions.

## Available Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/predict/detection` | POST | Object detection on an uploaded image |
| `/predict/segmentation` | POST | Segmentation metadata and optional raw mask |
| `/predict/segmentation/summary` | POST | Segmentation class pixel summary |
| `/predict/segmentation/overlay` | POST | Segmentation overlay PNG |
| `/predict/segmentation/mask` | POST | Colorized segmentation mask PNG |

## Detection Output

The detection endpoint returns:

- image size
- predicted bounding boxes
- class IDs
- class names
- confidence scores
- applied confidence threshold

## Segmentation Output

The segmentation endpoints support:

- raw class mask output
- per-class pixel summary
- colorized mask visualization
- overlay visualization on the original image

---

# Docker

The API is containerized with Docker for reproducible local deployment.

## Requirements

- Docker Desktop
- WSL integration enabled if using WSL2 on Windows

## Build the Image

```bash
docker build --no-cache -t perceptionops .
```

## Run the Container

```bash
docker run --rm -p 8000:8000 perceptionops
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## Docker Compose

For local development with auto-reload:

```bash
docker compose up --build
```

Stop it with:

```bash
docker compose down
```

## Notes

- The Dockerized API serves the trained detection and segmentation checkpoints.
- The deployment setup is currently **CPU-oriented**.
- This container setup is intended for **local development**, **demo usage**, and **API validation**.

---

# Local Run

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run the API locally:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the docs:

```text
http://127.0.0.1:8000/docs
```

---

# Project Structure

```text
perceptionops/
├── app/
│   ├── main.py
│   ├── inference.py
│   ├── config.py
│   └── modeling.py
├── scripts/
│   ├── train_det.py
│   ├── train_seg.py
│   └── bdd_dataset.py
├── models/
│   └── checkpoints/
│       ├── best_det_model.pth
│       └── best_seg_model.pth
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .dockerignore
```

---

# Current Limitations

- Training was performed on a **local CPU-only machine**
- Detection performance is limited on **small objects**
- Detection was trained on a **small subset**
- Segmentation remains stronger than detection under the current hardware constraints
- Current deployment is designed for **single-image inference**, not large-scale batch serving

---

# Future Work

- train detection on a larger subset or GPU-backed environment
- improve small-object detection performance
- add batch inference endpoints
- add stronger evaluation metrics for detection
- compare stronger backbones against the current CPU baseline
- extend deployment beyond single-image local inference

---

# Summary

PerceptionOps provides a full road-scene perception workflow on BDD100K, from **custom dataset handling** and **CPU-based model training** to **experiment tracking**, **qualitative inspection**, **evaluation**, **visualization**, **API serving**, and **Dockerized deployment**.

The current system demonstrates:

- a working **detection baseline**
- a stronger **segmentation baseline**
- **MLflow-tracked experiments**
- **FiftyOne-based qualitative inspection**
- clear **failure case analysis**
- a functioning **FastAPI + Docker deployment layer**


