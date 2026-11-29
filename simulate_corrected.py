"""
Siamese MobileNetV3 Small camera/video simulation.

IMPORTANT:
- The model definition and preprocessing below match siamese_local.ipynb.
- Default checkpoint: siamese_model1.pth (the notebook's SAVE_PATH).
- This is a vision/state-machine prototype. ORBIT only captures frames;
  it does NOT command a drone to move. DOCK only reports marker detection;
  it does NOT issue a landing command.

Example (Windows):
    python simulate.py --checkpoint siamese_model1.pth ^
        --rock1 "content/dataset/rock1/rock1(3).jpeg" ^
        --marker "content/dataset/Marker/img1.jpeg" --camera 0

Example (video file):
    python simulate.py --checkpoint siamese_model1.pth ^
        --rock1 path/to/rock1.jpg --marker path/to/marker.jpg ^
        --source path/to/video.mp4
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import mobilenet_v3_small
from torchvision import transforms


# ---------------------------------------------------------------------
# MODEL: kept consistent with siamese_local.ipynb
# ---------------------------------------------------------------------
class SiameseMobileNetV3(nn.Module):
    def __init__(self):
        super().__init__()

        # The notebook constructs the same architecture with pretrained
        # weights during training. At inference, weights are loaded from
        # the checkpoint, so weights=None avoids an unnecessary download.
        backbone = mobilenet_v3_small(weights=None)
        self.backbone = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(576, 256),
            nn.Hardswish(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.Hardswish(),
        )

    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor):
        return self.forward_once(x1), self.forward_once(x2)


# Must match inference_transform in siamese_local.ipynb.
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def load_model(checkpoint_path: Path, device: torch.device) -> SiameseMobileNetV3:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}\n"
            "Check the path or pass --checkpoint with the correct .pth file. "
            "Your siamese_local.ipynb saves siamese_model1.pth by default."
        )

    model = SiameseMobileNetV3().to(device)

    try:
        state = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        state = torch.load(checkpoint_path, map_location=device)

    # Support checkpoints saved either as a raw state_dict or
    # as {"state_dict": ...}.
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Handle DataParallel checkpoints, if present.
    if isinstance(state, dict) and state and all(
        key.startswith("module.") for key in state
    ):
        state = {key.removeprefix("module."): value
                 for key, value in state.items()}

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_reference_embedding(
    image_path: Path,
    model: SiameseMobileNetV3,
    device: torch.device,
) -> torch.Tensor:
    if not image_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        embedding = model.forward_once(tensor)

    return embedding


def frame_to_tensor(frame_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert OpenCV BGR frame using the notebook's RGB preprocessing."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    return IMAGE_TRANSFORM(image).unsqueeze(0).to(device)


def parse_source(value: str):
    """Convert numeric camera identifiers to int; leave video paths as strings."""
    return int(value) if value.isdigit() else value


def main():
    parser = argparse.ArgumentParser(
        description="Siamese MobileNetV3 rock-recognition simulation"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("siamese_model1.pth"),
        help="Model checkpoint produced by siamese_local.ipynb",
    )
    parser.add_argument(
        "--rock1",
        type=Path,
        required=True,
        help="Reference image for Rock 1",
    )
    parser.add_argument(
        "--marker",
        type=Path,
        required=True,
        help="Reference image for the docking marker",
    )
    parser.add_argument(
        "--rock2",
        type=Path,
        default=None,
        help="Optional reference image for Rock 2",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (0) or video file path",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        help="Distance threshold; provisional until calibrated on validation data",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=3,
        help="Run inference once every N frames",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=3,
        help="Consecutive matching inference frames required for detection",
    )
    parser.add_argument(
        "--orbit-captures",
        type=int,
        default=5,
        help="Number of images to save while in ORBIT state",
    )
    parser.add_argument(
        "--capture-every",
        type=int,
        default=10,
        help="Save one frame every N inference updates while orbiting",
    )
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=Path("captures"),
        help="Directory for saved target images",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Requested camera frame width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Requested camera frame height",
    )
    args = parser.parse_args()

    if args.threshold <= 0:
        parser.error("--threshold must be greater than zero")
    if args.skip_frames < 1 or args.confirm_frames < 1:
        parser.error("--skip-frames and --confirm-frames must be >= 1")
    if args.capture_every < 1 or args.orbit_captures < 1:
        parser.error("--capture-every and --orbit-captures must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_model(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint.resolve()}")

    references = {
        "ROCK1": load_reference_embedding(args.rock1, model, device),
        "MARKER": load_reference_embedding(args.marker, model, device),
    }
    if args.rock2 is not None:
        references["ROCK2"] = load_reference_embedding(
            args.rock2, model, device
        )

    print("Reference embeddings loaded:")
    for name in references:
        print(f"  - {name}")

    args.capture_dir.mkdir(parents=True, exist_ok=True)

    source = parse_source(str(args.source))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera/video source: {args.source}. "
            "Try --source 0, or check the video path and camera permissions."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    state = "SEARCH"
    frame_index = 0
    inference_index = 0
    orbit_saved = 0
    positive_streak = 0
    last_label = "NO MATCH"
    last_distance = float("inf")
    last_inference_time = 0.0
    fps_times = deque(maxlen=30)
    print("\nSimulation running. Press Q or ESC to quit.")
    print(
        f"Threshold={args.threshold:.3f} (provisional), "
        f"inference every {args.skip_frames} frame(s)"
    )

    try:
        while True:
            loop_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("Video/camera frame unavailable; stopping.")
                break

            frame_index += 1

            if frame_index % args.skip_frames == 0:
                inference_start = time.perf_counter()
                input_tensor = frame_to_tensor(frame, device)

                with torch.inference_mode():
                    frame_embedding = model.forward_once(input_tensor)

                    # SEARCH: compare against all rock references and select
                    # the nearest candidate. A match is accepted only if the
                    # nearest distance is below the configured threshold.
                    if state == "SEARCH":
                        distances = {
                            name: F.pairwise_distance(
                                ref, frame_embedding
                            ).item()
                            for name, ref in references.items()
                            if name.startswith("ROCK")
                        }
                        last_label, last_distance = min(
                            distances.items(), key=lambda item: item[1]
                        )
                        matched = last_distance < args.threshold

                        if matched:
                            positive_streak += 1
                        else:
                            positive_streak = 0

                        if positive_streak >= args.confirm_frames:
                            state = "ORBIT"
                            orbit_saved = 0
                            positive_streak = 0
                            print(
                                f"[DETECTED] {last_label}, "
                                f"distance={last_distance:.4f}. "
                                "Entering ORBIT capture state."
                            )

                    elif state == "ORBIT":
                        # Keep capturing while the target remains similar.
                        target_name = last_label
                        target_ref = references[target_name]
                        last_distance = F.pairwise_distance(
                            target_ref, frame_embedding
                        ).item()

                        if inference_index % args.capture_every == 0:
                            timestamp = time.strftime("%Y%m%d_%H%M%S")
                            filename = (
                                f"{target_name.lower()}_{timestamp}_"
                                f"{time.time_ns() % 1_000_000_000:09d}.jpg"
                            )
                            output_path = args.capture_dir / filename
                            if cv2.imwrite(str(output_path), frame):
                                orbit_saved += 1
                                print(
                                    f"[CAPTURE] {output_path} "
                                    f"({orbit_saved}/{args.orbit_captures})"
                                )

                        if orbit_saved >= args.orbit_captures:
                            state = "DOCK"
                            positive_streak = 0
                            print(
                                "[STATE] Capture quota reached. "
                                "Entering DOCK marker-search state."
                            )

                    elif state == "DOCK":
                        last_label = "MARKER"
                        last_distance = F.pairwise_distance(
                            references["MARKER"], frame_embedding
                        ).item()
                        matched = last_distance < args.threshold

                        if matched:
                            positive_streak += 1
                        else:
                            positive_streak = 0

                        if positive_streak >= args.confirm_frames:
                            state = "DOCKED"
                            print(
                                f"[MARKER DETECTED] distance={last_distance:.4f}. "
                                "Simulation reports docking/landing condition."
                            )

                    elif state == "DOCKED":
                        last_label = "MARKER"
                        last_distance = F.pairwise_distance(
                            references["MARKER"], frame_embedding
                        ).item()

                inference_index += 1
                last_inference_time = time.perf_counter() - inference_start

            # Approximate display-loop FPS (not model-only inference FPS).
            now = time.perf_counter()
            fps_times.append(now)
            fps = (
                (len(fps_times) - 1) / (fps_times[-1] - fps_times[0])
                if len(fps_times) > 1 and fps_times[-1] > fps_times[0]
                else 0.0
            )

            color = (0, 200, 0) if last_distance < args.threshold else (0, 0, 255)
            cv2.putText(
                frame, f"STATE: {state}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2
            )
            cv2.putText(
                frame, f"REFERENCE: {last_label}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.putText(
                frame, f"DISTANCE: {last_distance:.3f}", (10, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            cv2.putText(
                frame, f"THRESHOLD: {args.threshold:.3f}", (10, 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
            )
            cv2.putText(
                frame, f"DISPLAY FPS: {fps:.1f}", (10, 148),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1
            )
            cv2.putText(
                frame, f"INFERENCE: {last_inference_time*1000:.1f} ms",
                (10, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1
            )

            cv2.imshow("Siamese MobileNetV3 - Recognition Simulation", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nSimulation stopped.")
    print(f"Images saved: {orbit_saved}")
    print(
        "Note: this script performs visual matching and state transitions only. "
        "It does not control a physical drone, orbit trajectory, or landing."
    )


if __name__ == "__main__":
    main()
