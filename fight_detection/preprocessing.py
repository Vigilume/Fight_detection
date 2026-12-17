import cv2
import numpy as np
import torch

from .config import FRAME_SIZE, NUM_FRAMES


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w = frame.shape[:2]

    scale = FRAME_SIZE / max(h, w)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    frame = cv2.resize(
        frame, (nw, nh),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros(
        (FRAME_SIZE, FRAME_SIZE, 3),
        dtype=np.uint8
    )

    x = (FRAME_SIZE - nw) // 2
    y = (FRAME_SIZE - nh) // 2

    canvas[y:y+nh, x:x+nw] = frame

    return canvas


def prepare_clip(frames) -> torch.Tensor:
    if len(frames) != NUM_FRAMES:
        raise ValueError(f"Expected {NUM_FRAMES} frames")

    clip = np.stack(frames).astype(np.float32) / 255.0

    clip = np.ascontiguousarray(
        clip.transpose(3, 0, 1, 2)
    )

    return torch.from_numpy(clip).unsqueeze(0)