
import argparse
import json
from pathlib import Path

import cv2


def visualize(video_path, results_dir):

    results_dir = Path(results_dir)

    with (results_dir / "predictions.jsonl").open(
        encoding="utf-8"
    ) as f:
        predictions = {
            record["frame_id"]: record
            for line in f
            if line.strip()
            for record in [json.loads(line)]
        }

    with (results_dir / "events.json").open(
        encoding="utf-8"
    ) as f:
        events = json.load(f)

    alert_frames = {
        event["confirmed_frame"] for event in events
    }

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    output_path = results_dir / "visualized.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError("Could not create output video")

    frame_id = 0
    current = None
    alert_until = -1

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = frame_id / fps

            # Update prediction when a new result exists
            if frame_id in predictions:
                current = predictions[frame_id]

            # Display new alerts for two seconds
            if frame_id in alert_frames:
                alert_until = timestamp + 2

            probability = (
                current["fight_prob"]
                if current is not None else None
            )

            active = (
                current["confirmed_fight"]
                if current is not None else None
            )

            # Determine visualization state
            if active is None:
                status = "WAITING / UNKNOWN"
                color = (0, 165, 255)

            elif active:
                status = "FIGHT DETECTED"
                color = (0, 0, 255)

            else:
                status = "NO CONFIRMED FIGHT"
                color = (0, 200, 0)

            probability_text = (
                f"{probability:.2%}"
                if probability is not None else "N/A"
            )

            # Draw colored border
            cv2.rectangle(
                frame,
                (3, 3),
                (width - 4, height - 4),
                color,
                5
            )

            # Information panel
            cv2.rectangle(
                frame,
                (10, 10),
                (min(450, width - 10), 155),
                (20, 20, 20),
                -1
            )

            lines = [
                status,
                f"Fight probability: {probability_text}",
                f"Time: {timestamp:.2f}s",
                f"Frame: {frame_id}"
            ]

            for i, text in enumerate(lines):
                cv2.putText(
                    frame,
                    text,
                    (20, 38 + i * 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color if i == 0 else (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

            # Probability bar
            if probability is not None:
                bar_width = max(1, min(300, width - 40))

                cv2.rectangle(
                    frame,
                    (20, 170),
                    (20 + bar_width, 185),
                    (80, 80, 80),
                    -1
                )

                filled = int(bar_width * probability)

                cv2.rectangle(
                    frame,
                    (20, 170),
                    (20 + filled, 185),
                    color,
                    -1
                )

            # Newly confirmed fight alert
            if timestamp < alert_until:
                cv2.putText(
                    frame,
                    "NEW FIGHT ALERT!",
                    (20, height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA
                )

            writer.write(frame)

            frame_id += 1

    finally:
        cap.release()
        writer.release()

    print(f"Processed frames: {frame_id}")
    print(f"Saved visualization: {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--results-dir", required=True)

    args = parser.parse_args()

    visualize(args.video, args.results_dir)
