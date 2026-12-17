
import argparse
import json
from pathlib import Path

import cv2


def annotate(video_path, output_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise ValueError("Invalid video metadata")

    frame_id = 0
    playing = False

    events = []
    start_frame = None

    loaded_frame_id = -1
    frame = None

    try:
        while True:

            if frame_id != loaded_frame_id:

                if frame_id != loaded_frame_id + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

                success, frame = cap.read()

                if not success:
                    break

                loaded_frame_id = frame_id

            display = frame.copy()

            timestamp = frame_id / fps

            lines = [
                f"Frame: {frame_id}/{total_frames - 1}",
                f"Time: {timestamp:.3f}s",
                f"Annotated fights: {len(events)}",
                (
                    f"Fight started at: {start_frame / fps:.3f}s"
                    if start_frame is not None
                    else "No open annotation"
                )
            ]

            for i, text in enumerate(lines):
                cv2.putText(
                    display,
                    text,
                    (15, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

            cv2.imshow("Ground Truth Annotation", display)

            delay = max(1, round(1000 / fps)) if playing else 0

            key = cv2.waitKey(delay) & 0xFF

            if key == ord(" "):
                playing = not playing

            elif key == ord("d"):
                frame_id += 1
                playing = False

            elif key == ord("a"):
                frame_id -= 1
                playing = False

            elif key == ord("l"):
                frame_id += round(fps)
                playing = False

            elif key == ord("j"):
                frame_id -= round(fps)
                playing = False

            elif key == ord("s"):
                if start_frame is None:
                    start_frame = frame_id
                    print(f"Fight started: {timestamp:.3f}s")

            elif key == ord("e"):
                if (
                    start_frame is not None
                    and frame_id > start_frame
                ):
                    event = {
                        "event_id": f"GT{len(events) + 1:03d}",
                        "camera_id": "cam_01",
                        "event_type": "fight",
                        "start_frame": start_frame,
                        "end_frame": frame_id,
                        "start_time_s": start_frame / fps,
                        "end_time_s": frame_id / fps
                    }

                    events.append(event)
                    start_frame = None

                    print(json.dumps(event, indent=4))

            elif key == ord("u"):
                if start_frame is not None:
                    start_frame = None
                elif events:
                    events.pop()

                print("Last annotation undone")

            elif key == ord("q"):
                if start_frame is not None:
                    print("Finish or undo the open annotation first")
                    playing = False
                    continue

                break

            elif playing:
                frame_id += 1

            frame_id = max(0, min(frame_id, total_frames - 1))

            if frame_id == total_frames - 1:
                playing = False

    finally:
        cap.release()
        cv2.destroyAllWindows()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if start_frame is not None:
        raise RuntimeError("Unfinished fight annotation")

    events.sort(key=lambda event: event["start_frame"])

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(events, f, indent=4)

    print(f"Saved {len(events)} annotations to {output_path}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    annotate(args.video, args.output)
