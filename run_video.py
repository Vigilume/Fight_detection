
import argparse
import json
import math
from pathlib import Path

import cv2

from fight_detection.bridge import FightBridge


def run_video(video_path: str, output_dir: str):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)

        bridge = FightBridge(
            predictions_path=output_dir / "predictions.jsonl"
        )

        events = []
        frame_id = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_id / fps

            new_events = bridge.update({
                "camera_id": "cam_01",
                "frame_id": frame_id,
                "timestamp": timestamp,
                "frame": frame
            })

            for event in new_events:
                events.append(event)
                print(json.dumps(event, indent=4))

            frame_id += 1

        with (output_dir / "events.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(events, f, indent=4)

        print(f"Processed frames: {frame_id}")
        print(f"Detected fights: {len(events)}")

    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()

    run_video(args.video, args.output_dir)
