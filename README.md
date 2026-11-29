# Siamese MobileNetV3 for Rock Recognition

A computer-vision prototype that uses a **Siamese Neural Network with a MobileNetV3 Small backbone** to learn image embeddings and compare visual similarity. The project explores a potential vision component for an autonomous drone mission: identifying rock references, capturing images, and recognizing a docking marker.

> **Project status:** Model training and a webcam/video state-machine prototype are implemented. Independent test-set performance has not yet been established. This repository does not implement physical drone navigation, orbit control, PX4 commands, landing, or charging.

## Overview

The Siamese model processes two images through a shared feature extractor and produces 128-dimensional, L2-normalized embeddings. The Euclidean distance between the embeddings is used as a similarity measure:

- Smaller distance: the two images are more similar in the learned embedding space.
- Larger distance: the two images are less similar in the learned embedding space.

The simulation extracts an embedding from each camera/video frame and compares it with embeddings generated from reference images.

## Features

- MobileNetV3 Small feature extractor.
- Siamese shared-weight embedding network.
- 128-dimensional L2-normalized embeddings.
- Contrastive loss with margin `2.0`.
- Image augmentation in the training dataset.
- PyTorch training with Adam and `ReduceLROnPlateau`.
- Webcam or video-file input through OpenCV.
- Reference-image matching for Rock 1, optional Rock 2, and a docking marker.
- SEARCH, ORBIT, DOCK, and DOCKED software states.
- Periodic image capture during the ORBIT capture state.

## Model architecture

The implementation in `notebooks/siamese_local.ipynb` uses:

1. **Backbone:** `torchvision.models.mobilenet_v3_small` initialized with ImageNet pretrained weights during training.
2. **Feature extractor:** MobileNetV3 Small `features`.
3. **Pooling:** Adaptive average pooling to `1 × 1`.
4. **Embedding head:**
   - `Linear(576, 256)`
   - `Hardswish`
   - `BatchNorm1d(256)`
   - `Dropout(0.3)`
   - `Linear(256, 128)`
   - `Hardswish`
5. **Output:** L2-normalized 128-dimensional embedding.

The backbone is initially frozen, with the final feature block unfrozen for fine-tuning. Both image branches share the same model weights.

### Training configuration in the notebook

| Setting | Value |
|---|---:|
| Backbone | MobileNetV3 Small |
| Embedding dimension | 128 |
| Loss | Contrastive Loss |
| Contrastive margin | 2.0 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Batch size | 16 |
| Epochs | 20 |
| Scheduler | ReduceLROnPlateau |
| Checkpoint filename | `siamese_model1.pth` |

These are the settings in the current notebook; they are not a claim of optimal hyperparameters.

## Dataset layout

The notebook expects one directory per class:

```text
dataset/
├── background/
├── Marker/
├── rock1/
└── rock2/
```

Supported image extensions are `.jpg`, `.jpeg`, and `.png`.

The dataset used for development is small. Augmentation increases training variation but does **not** create additional independent real-world samples. Keep original images from the same scene, burst, or video sequence together when creating future train/validation/test splits to reduce data leakage.

Do not upload images unless you own them or have permission to redistribute them. If the dataset cannot be shared, document how users can arrange their own dataset locally.

## Repository structure

```text
siamese-rock-recognition/
├── README.md
├── requirements.txt
├── notebooks/
│   └── siamese_local.ipynb
├── simulation/
│   └── simulate.py
├── models/
│   └── README.md
├── results/
│   └── screenshots/
└── .gitignore
```

The paths above are a suggested GitHub layout. Place the supplied notebook and corrected simulation script in the corresponding folders, or adjust the commands below to match your actual layout.

## Installation

Python 3.10 or 3.11 is a sensible starting point. Install a PyTorch build appropriate for your operating system and hardware.

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/siamese-rock-recognition.git
cd siamese-rock-recognition
```

### 2. Create and activate a virtual environment

Windows:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
```

Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch and TorchVision

Install the matching `torch` and `torchvision` builds for your machine by following the official selector:

https://pytorch.org/get-started/locally/

For a CPU-only environment, the standard pip installation may be sufficient. For NVIDIA GPU use, select the CUDA build supported by your driver and platform.

### 4. Install the remaining dependencies

```bash
pip install -r requirements.txt
```

## Training

1. Arrange the dataset using the folder structure shown above.
2. Open `notebooks/siamese_local.ipynb`.
3. Update `DATASET_ROOT` to point to your local dataset directory.
4. Run the notebook cells in order.
5. The notebook saves the best checkpoint according to its **training loss** as `siamese_model1.pth` in the current working directory.

Example path configuration:

```python
from pathlib import Path

DATASET_ROOT = Path("path/to/dataset")
SAVE_PATH = Path("siamese_model1.pth")
```

The current notebook does not use a separate validation set for checkpoint selection. Its saved checkpoint should therefore be treated as a training-loss-selected checkpoint, not a validation-best model.

## Running the simulation

The simulation supports a webcam or a video file. It compares frames against supplied reference images.

Example using a webcam:

```bash
python simulation/simulate.py \
  --checkpoint siamese_model1.pth \
  --rock1 "dataset/rock1/rock1_reference.jpg" \
  --rock2 "dataset/rock2/rock2_reference.jpg" \
  --marker "dataset/Marker/marker_reference.jpg" \
  --source 0
```

On Windows PowerShell, the command can be entered on one line:

```powershell
python simulation\simulate.py --checkpoint siamese_model1.pth --rock1 "dataset\rock1\rock1_reference.jpg" --rock2 "dataset\rock2\rock2_reference.jpg" --marker "dataset\Marker\marker_reference.jpg" --source 0
```

Example using a video:

```bash
python simulation/simulate.py \
  --checkpoint siamese_model1.pth \
  --rock1 "dataset/rock1/rock1_reference.jpg" \
  --marker "dataset/Marker/marker_reference.jpg" \
  --source "path/to/drone_video.mp4"
```

If Rock 2 is not supplied, omit the `--rock2` argument.

### Useful options

| Argument | Purpose | Default |
|---|---|---|
| `--checkpoint` | Trained model checkpoint | `siamese_model1.pth` |
| `--rock1` | Rock 1 reference image | Required |
| `--rock2` | Optional Rock 2 reference image | Not set |
| `--marker` | Docking marker reference image | Required |
| `--source` | Camera index or video path | `0` |
| `--threshold` | Provisional embedding-distance threshold | `0.6` |
| `--skip-frames` | Run inference once every N frames | `3` |
| `--confirm-frames` | Consecutive matches required | `3` |
| `--capture-dir` | Directory for captured frames | `captures` |

The default threshold is **provisional**, not a validated operating threshold. It should be selected using a representative validation set before drawing performance conclusions.

During ORBIT, the script saves camera frames to the capture directory. It does not move the camera or drone around the target.

## Evaluation status and limitations

No independent test dataset or reliable held-out accuracy result is currently available. The current dataset is small, and training-time augmentation does not replace independent data.

| Evaluation item | Current status |
|---|---|
| Model implementation | Implemented |
| Training run | Completed in the development notebook |
| Training-loss checkpoint | Saved by notebook |
| Independent test accuracy | Not evaluated |
| Precision, recall, F1-score | Not evaluated |
| ROC-AUC | Not evaluated |
| Calibrated similarity threshold | Not established |
| Webcam/video state-machine prototype | Implemented |
| Drone flight / orbit control | Not implemented |
| PX4 / ROS 2 integration | Not implemented |
| Physical docking / charging | Not implemented |
| Jetson Orin Nano benchmark | Not reported |

The similarity score is not a calibrated probability or a class-confidence score. A low embedding distance alone does not prove that an object has been correctly recognized.

The current simulation is a **frame-level image similarity prototype**. It compares the whole camera frame with reference images; it does not localize a rock with a bounding box or segmentation mask. The ORBIT state captures frames rather than executing a circular trajectory. The DOCKED state is a software status only.

For a defensible research evaluation, collect more independent images, split them by capture session/source before augmentation, select the threshold on validation data, and report metrics once on a held-out test set.

## Future work

- Expand the original dataset with varied viewpoints, distances, lighting, and backgrounds.
- Create leakage-aware train, validation, and test splits.
- Evaluate verification accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
- Calibrate the embedding-distance threshold on validation data.
- Add object localization or detection so the system can identify where a rock appears in a frame.
- Benchmark inference latency, throughput, and memory use.
- Explore deployment on NVIDIA Jetson Orin Nano.
- Investigate ROS 2 and PX4 SITL integration for a future simulated flight-control workflow.

## License

Choose a license before publishing. If you want others to reuse the source code, add an appropriate license file (for example, MIT) and make sure you have the rights to publish all included assets and datasets.

## Author

**Nikhil Vijai**

GitHub: `https://github.com/YOUR-USERNAME`
