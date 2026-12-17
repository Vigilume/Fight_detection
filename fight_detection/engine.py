
from collections import deque
from dataclasses import dataclass

import numpy as np

from .buffer import FrameBuffer
from .model import FightModel
from .config import (
    ON_THRESHOLD,
    OFF_THRESHOLD,
    HISTORY_SIZE,
    REQUIRED_POSITIVES,
    EXIT_COUNT
)


@dataclass
class Prediction:
    frame_id: int
    timestamp: float
    probability: float


@dataclass
class FightResult:
    frame_id: int
    timestamp: float
    fight_prob: float | None
    confirmed_fight: bool | None
    start: Prediction | None = None

    @property
    def alert(self) -> bool:
        return self.start is not None


class FightEngine:

    def __init__(self, model: FightModel):
        self.model = model
        self.buffer = FrameBuffer()

        self.history = deque(maxlen=HISTORY_SIZE)

        self.reset_confirmation()

    def reset_confirmation(self):
        self.history.clear()
        self.active = False
        self.low_count = 0

    def reset(self):
        self.buffer.reset()
        self.reset_confirmation()

    def confirm(
        self,
        prediction: Prediction
    ) -> Prediction | None:

        self.history.append(prediction)

        if not self.active:

            positives = [
                p for p in self.history
                if p.probability >= ON_THRESHOLD
            ]

            if len(positives) >= REQUIRED_POSITIVES:
                self.active = True
                self.low_count = 0

                return positives[0]

        else:

            if prediction.probability < OFF_THRESHOLD:
                self.low_count += 1
            else:
                self.low_count = 0

            if self.low_count >= EXIT_COUNT:
                self.active = False
                self.low_count = 0

        return None

    def update(
        self,
        frame: np.ndarray,
        frame_id: int,
        timestamp: float
    ) -> FightResult | None:

        previous_reset = self.buffer.reset_count

        clip = self.buffer.update(frame, timestamp)

        # Buffer reset due to missing frames
        if self.buffer.reset_count != previous_reset:
            self.reset_confirmation()

            return FightResult(
                frame_id=frame_id,
                timestamp=timestamp,
                fight_prob=None,
                confirmed_fight=None
            )

        # Inference is not due yet
        if self.buffer.window_end is None:
            return None

        # Clip rejected due to excessive duplication
        if clip is None:
            self.reset_confirmation()

            return FightResult(
                frame_id=frame_id,
                timestamp=timestamp,
                fight_prob=None,
                confirmed_fight=None
            )

        probability = self.model.predict(clip)

        prediction = Prediction(
            frame_id=frame_id,
            timestamp=timestamp,
            probability=probability
        )

        start = self.confirm(prediction)

        return FightResult(
            frame_id=frame_id,
            timestamp=timestamp,
            fight_prob=probability,
            confirmed_fight=self.active,
            start=start
        )
