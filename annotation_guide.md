# Fight Detection — Ground Truth Annotation Guide

## 1. Purpose

Manually annotate the actual start and end of each fight in a recorded video. These annotations will be used to evaluate event detection accuracy and confirmation/termination delays.

Use the original video, not the visualized output, to avoid bias from model predictions.

## 2. Run the annotation tool

From the `Fight_detection` project root, with your Python environment activated:

```powershell
python annotate_ground_truth.py --video "..\Demo\videos\WhatsApp Video 2026-12-13 at 9.50.34 PM.mp4" --output "ground_truth/test_01.json"
```

The video opens paused. Click the video window if keyboard controls do not respond.

## 3. Keyboard controls

| Key | Action |
| --- | --- |
| `Space` | Play / pause |
| `D` | Move forward one frame |
| `A` | Move backward one frame |
| `L` | Move forward approximately one second |
| `J` | Move backward approximately one second |
| `S` | Mark fight start |
| `E` | Mark fight end |
| `U` | Cancel an open annotation, or undo the last completed annotation |
| `Q` | Save and quit |

## 4. Annotation procedure

1. Play the original video and review the entire footage.
2. Pause near the beginning of a fight.
3. Use `A` and `D` to locate the first frame showing clear fighting behavior. Press `S`.
4. Continue watching until the fight stops.
5. Locate the first frame where fighting has stopped. Press `E`.
6. Repeat for every separate fight in the video. If there are no fights, save an empty list.
7. Press `Q` to save. Finish or undo any open annotation before quitting.

### Annotation rules

- Label observable fighting behavior, not merely people standing near each other or preparing to fight.
- Do not use model probabilities or alert timestamps to choose boundaries.
- Label short fights as well as long ones; do not exclude events because the model might miss them.
- Apply a consistent definition of when a fight ends. Record ambiguous boundaries separately if necessary.
- If a fight continues until the video ends, mark the last visible frame and record separately that the end is censored; the current tool has no censored-event field.
- Use a fresh output path for each video or annotation revision to avoid overwriting existing labels.

## 5. Output format

File: `ground_truth/test_01.json`

Illustrative example only (not actual labels for the test video):

```json
[
    {
        "event_id": "GT001",
        "camera_id": "cam_01",
        "event_type": "fight",
        "start_frame": 3240,
        "end_frame": 3660,
        "start_time_s": 108.0,
        "end_time_s": 122.0
    }
]
```

All timestamps are in seconds relative to the beginning of the video. Frame IDs are zero-based. The current script assumes constant FPS and calculates timestamps as `frame_id / fps`.

## 6. Next step — Evaluation

Compare the ground truth against the existing outputs:

```text
Fight_detection/
├── annotate_ground_truth.py
├── ground_truth/
│   └── test_01.json
└── results/
    └── test_01/
        ├── events.json
        ├── predictions.jsonl
        └── visualized.mp4
```

The future `evaluate_fights.py` will measure event-level precision, recall, F1-score, and confirmation delay (`confirmed_time_s - ground_truth_start_time_s`). Termination delay can be measured using the deactivation timestamps in `predictions.jsonl` when a matching end is observable.

**Important:** `start_time_s` in the generated detection events is the first supporting positive prediction's timestamp, not the manually observed start of a fight. The annotation script and future evaluator are not yet runtime-verified.
