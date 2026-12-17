
from collections import deque
from math import floor

import numpy as np
import torch

from .config import (
    SAMPLE_FPS,
    NUM_FRAMES,
    STRIDE_SECONDS,
    MAX_CONSECUTIVE_MISSING,
    MAX_DUPLICATED_FRAMES
)
from .preprocessing import preprocess_frame, prepare_clip


class FrameBuffer:

    def __init__(self):
        self.sample_interval = 1 / SAMPLE_FPS
        self.stride_frames = SAMPLE_FPS * STRIDE_SECONDS

        self.frames = deque(maxlen=NUM_FRAMES)
        self.duplicated = deque(maxlen=NUM_FRAMES)

        self.reset_count = 0
        self.reset()

    def reset(self):
        self.frames.clear()
        self.duplicated.clear()

        self.start_time = None
        self.last_timestamp = None
        self.window_end = None
        self.sample_count = 0

        self.reset_count += 1

    def update(self, frame: np.ndarray, timestamp: float) -> torch.Tensor | None:

        self.window_end = None

        # Validate timestamps
        if ((self.last_timestamp is not None) and (timestamp <= self.last_timestamp)):
            raise ValueError("Timestamps must be increasing")

        if self.start_time is None:
            self.start_time = timestamp

        next_sample = (self.start_time + self.sample_count * self.sample_interval)

        # Ignore early frames
        if timestamp + 1e-6 < next_sample:
            self.last_timestamp = timestamp
            return None

        # Calculate missed sampling slots
        missed = max(0, floor((timestamp - next_sample + 1e-6) / self.sample_interval))

        # Reset if too many consecutive samples are missing
        if missed > MAX_CONSECUTIVE_MISSING:
            self.reset()
            self.start_time = timestamp
            missed = 0

        self.last_timestamp = timestamp

        clip = None

        # Fill missing slots, then append the actual frame
        for i in range(missed + 1):

            # Check whether inference is due
            if (
                len(self.frames) == NUM_FRAMES
                and (self.sample_count - NUM_FRAMES)
                % self.stride_frames == 0
            ):
                self.window_end = (self.start_time+ self.sample_count * self.sample_interval)

                # Reject clips with excessive duplication
                if sum(self.duplicated) <= MAX_DUPLICATED_FRAMES:
                    clip = prepare_clip(list(self.frames))

            is_duplicate = i < missed

            if is_duplicate:
                self.frames.append(self.frames[-1])
            else:
                self.frames.append(preprocess_frame(frame))

            self.duplicated.append(is_duplicate)
            self.sample_count += 1

        return clip
