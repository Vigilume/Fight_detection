
import json
from pathlib import Path

from .model import FightModel
from .engine import FightEngine


class FightBridge:

    def __init__(
        self,
        model: FightModel | None = None,
        predictions_path: str | None = None
    ):
        self.model = model if model is not None else FightModel()

        self.engines: dict[str, FightEngine] = {}

        self.predictions_path = (
            Path(predictions_path)
            if predictions_path is not None
            else None
        )

        if self.predictions_path is not None:
            self.predictions_path.parent.mkdir(
                parents=True, exist_ok=True
            )

    def update(self, frame_record: dict) -> list[dict]:

        camera_id = frame_record["camera_id"]
        frame_id = int(frame_record["frame_id"])
        timestamp = float(frame_record["timestamp"])
        frame = frame_record["frame"]

        # Retrieve or create the camera's engine
        if camera_id not in self.engines:
            self.engines[camera_id] = FightEngine(self.model)

        engine = self.engines[camera_id]

        result = engine.update(
            frame=frame,
            frame_id=frame_id,
            timestamp=timestamp
        )

        # No inference result yet
        if result is None:
            return []

        # Save all prediction results for evaluation
        if self.predictions_path is not None:

            record = {
                "camera_id": camera_id,
                "frame_id": result.frame_id,
                "timestamp": result.timestamp,
                "fight_prob": result.fight_prob,
                "confirmed_fight": result.confirmed_fight,
                "alert": result.alert
            }

            with self.predictions_path.open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(record) + "\n")

        # No newly confirmed fight
        if not result.alert:
            return []

        # Generate confirmed fight event
        return [
            {
                "camera_id": camera_id,
                "event_type": "fight",
                "start_frame": result.start.frame_id,
                "confirmed_frame": result.frame_id,
                "start_time_s": result.start.timestamp,
                "confirmed_time_s": result.timestamp,
                "fight_prob": result.fight_prob
            }
        ]

    def reset_camera(self, camera_id: str):
        self.engines.pop(camera_id, None)

    def reset(self):
        self.engines.clear()
