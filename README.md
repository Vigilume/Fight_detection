# Vigilume — Fight Detection

A scene-level fight detection module for the Vigilume intelligent surveillance system. It uses a fine-tuned MoViNet-A2 video classifier and a temporal confirmation engine to turn continuous video frames into fight events. The module can run on recorded videos independently of the rest of the surveillance pipeline and can accept frames from multiple cameras through a shared interface.

## 1. Features

- Fight / non-fight classification using MoViNet-A2.
- Timestamp-based frame sampling and overlapping five-second clips.
- Bounded frame duplication for short interruptions, with clip-quality validation.
- Temporal voting and hysteresis to reduce unstable detections and repeated alerts.
- Independent per-camera buffers and confirmation state with one shared model.
- JSON-compatible fight events and optional JSONL prediction logging.
- Offline video replay, annotated video generation, manual ground-truth annotation and event-level evaluation.

## 2. Architecture

```mermaid
flowchart TD
    A[Video frames or upstream video pipeline] --> B[FightBridge]
    B --> C[Per-camera FightEngine]
    C --> D[FrameBuffer]
    D --> E[Frame preprocessing and clip preparation]
    E --> F[Shared FightModel / MoViNet-A2]
    F --> G[Temporal confirmation]
    G --> H[FightResult]
    H --> I[Bridge: new fight events]
    H --> J[Optional prediction log]
    I --> K[Downstream event consumer]
```

The bridge routes each incoming frame to its camera's engine. The engine calls the buffer and runs inference only when a valid clip is ready. Each engine maintains its own prediction history; the model instance is shared to avoid loading a checkpoint for every camera.

## 3. Project structure

```text
Fight_detection/
├── fight_detection/
│   ├── __init__.py
│   ├── config.py                # Model, sampling and confirmation parameters
│   ├── preprocessing.py         # Frame and clip preparation
│   ├── buffer.py                # Timestamp sampling, sliding window, missing slots
│   ├── model.py                 # Checkpoint loading and inference
│   ├── engine.py                # Temporal confirmation for a single camera
│   └── bridge.py                # Multi-camera interface and event output
├── notebooks/                   # Experimental notebook
├── weights/
│   └── movinet_a2_fight_best_Batch4.pth
├── run_video.py                 # Offline end-to-end inference
├── visualize.py                 # Render saved predictions on the video
├── annotate_ground_truth.py     # Manual fight interval annotation
├── annotation_guide.md           # Annotation instructions
├── evaluate_fights.py            # Event matching, metrics and delays
├── results/                     # Generated experiment outputs
├── ground_truth/                # Generated or supplied annotations
├── .gitignore
└── README.md
```

`results/` and `ground_truth/` are output locations and may not exist before running the tools. Model weights and video datasets must be available locally.

## 4. Setup

### Requirements

- Python 3.10 or newer (with versions supported by the installed dependencies).
- PyTorch, NumPy and OpenCV (`opencv-python`, including GUI support for annotation).
- The PyTorch MoViNet implementation exposing `movinets.MoViNet` and `movinets.config._C`, compatible with the training checkpoint.
- A CUDA-compatible GPU and CUDA-enabled PyTorch are recommended; CPU inference is also supported by the model wrapper.

Use the same environment and MoViNet implementation used for the original notebook. Exact dependency versions have not yet been pinned in a requirements file.

From the repository root, activate an existing compatible Python environment, or create a local virtual environment if needed:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

A newly created environment requires the dependencies listed above.

Verify that the dependencies are importable:

```bash
python -c "import cv2, numpy, torch; from movinets import MoViNet; from movinets.config import _C; print('Imports OK'); print('CUDA:', torch.cuda.is_available())"
```

If setting up a new environment, install PyTorch appropriate to your hardware, NumPy, OpenCV and the same MoViNet package/revision used during training. Do not substitute a different implementation without checking checkpoint compatibility.

Place the checkpoint at:

```text
weights/movinet_a2_fight_best_Batch4.pth
```

The model loads `checkpoint["model_state_dict"]`. `FightModel` automatically selects CUDA if available, otherwise CPU; CUDA autocast is enabled for CUDA inference.

## 5. Model and configuration

The selected checkpoint is a MoViNet-A2 binary classifier trained for fight recognition using RWF-2000. Its inference configuration uses `causal=False`, `pretrained=False`, `num_classes=2` and `tf_like=True`.

All runtime settings are centralized in `fight_detection/config.py`.

| Parameter | Default | Description |
| --- | ---: | --- |
| `FRAME_SIZE` | 224 | Square input resolution |
| `SAMPLE_FPS` | 5 | Target sampled frames per second |
| `WINDOW_SECONDS` | 5 | Nominal clip duration |
| `NUM_FRAMES` | 25 | Sampled frames per clip |
| `STRIDE_SECONDS` | 1 | Interval between scheduled predictions |
| `FIGHT_CLASS_ID` | 1 | Fight class index |
| `ON_THRESHOLD` | 0.5 | Positive prediction threshold |
| `OFF_THRESHOLD` | 0.3 | Low prediction threshold for deactivation |
| `HISTORY_SIZE` | 5 | Maximum prediction history |
| `REQUIRED_POSITIVES` | 3 | Positives required to confirm a fight |
| `EXIT_COUNT` | 3 | Consecutive low predictions required to end a fight |
| `MAX_CONSECUTIVE_MISSING` | 2 | Maximum missed sampling slots before a buffer reset |
| `MAX_DUPLICATED_FRAMES` | 3 | Maximum inserted duplicate slots per valid clip |

The missing-frame thresholds are experimental defaults, not established optimal values for this checkpoint. Confirmation thresholds and evaluation tolerances should also be validated on independent footage.

### Frame preprocessing

1. Convert OpenCV BGR frames to RGB.
2. Resize while preserving the aspect ratio.
3. Center the image in a black 224 × 224 canvas (letterbox).
4. Stack 25 frames and normalize pixel values to `[0, 1]`.
5. Rearrange dimensions to the model's input tensor format: `(1, 3, 25, 224, 224)` (batch, channels, time, height, width).

### Temporal sampling and missing frames

The buffer samples frames on a fixed timestamp grid, with a 0.2-second sampling interval. It retains the most recent 25 sampled frames using a bounded deque. The clip advances by five sample slots per scheduled prediction, so consecutive clips overlap by 20 samples.

| Situation | Buffer behavior |
| --- | --- |
| Frame arrives before the next sampling time | Ignore for sampling |
| No missed sample slots | Append the preprocessed real frame |
| One or two consecutive missed slots | Fill the slots with the previous sampled frame |
| Three or more consecutive missed slots | Reset the buffer and start a new sequence |
| More than three inserted duplicate slots in a clip | Skip inference for that clip |

The `duplicated` deque tracks inserted copies; it does not detect duplicated images already present in the input video. `reset_count` lets the engine detect automatic resets. `window_end` distinguishes a rejected scheduled clip from an update on which inference was not due.

The current buffer emits a clip at its scheduled end boundary before appending the triggering sample. With regular timestamps, the first clip contains samples at 0.0–4.8 seconds and is emitted at 5.0 seconds. Subsequent predictions are scheduled one second apart.

### Temporal confirmation

The classifier returns the softmax score for the fight class. The engine uses these scores to maintain the scene-level fight state:

```mermaid
stateDiagram-v2
    [*] --> Inactive
    Inactive --> Active: At least 3 of last 5 scores >= 0.5 / emit alert
    Active --> Inactive: 3 consecutive scores below 0.3
    Active --> Active: No exit confirmation yet
    Inactive --> Inactive: Insufficient positive predictions
```

A full five-prediction history is not required for activation. With three immediately positive predictions and an uninterrupted stream, the earliest alert after initialization is approximately seven seconds into the video. This is a warm-up property, not a universal fight detection delay.

An active fight does not emit another alert on each inference. A rejected clip or buffer reset clears confirmation history and returns an unknown internal state (`None`), not an observed negative prediction. This policy may allow a continuing fight to generate a new alert after recovery; incident deduplication and alternative interruption policies remain future work.

## 6. Integration API

Create a persistent bridge once and send it decoded video frames in chronological order for each camera:

```python
from fight_detection.bridge import FightBridge

bridge = FightBridge()

# Within the upstream video processing loop:
events = bridge.update({
    "camera_id": camera_id,
    "frame_id": frame_id,
    "timestamp": timestamp,
    "frame": frame,
})
```

| Input field | Type | Description |
| --- | --- | --- |
| `camera_id` | `str` | Stable camera identifier |
| `frame_id` | `int` | Source frame identifier (zero-based in the offline runner) |
| `timestamp` | `float` | Source video timestamp in seconds, strictly increasing per camera |
| `frame` | `numpy.ndarray` | Decoded BGR image |

The input dictionary is an in-process Python interface, not a JSON transport format: NumPy image arrays are not directly JSON serializable. Live integration should use original capture/presentation timestamps rather than Python processing time.

The bridge returns a list of newly confirmed events. If no new fight is confirmed, it returns `[]`. The same bridge can accept frames from different cameras, with a separate `FightEngine` for each camera. Calls are synchronous; concurrency, queueing and cross-camera scheduling are not implemented by this interface.

To remove a disconnected camera's state or clear all camera states:

```python
bridge.reset_camera("cam_01")
bridge.reset()
```

These methods do not unload the shared model. If a camera reconnects with timestamps restarted, reset its engine first.

### Event output

Example from the recorded-video smoke test:

```json
[
  {
    "camera_id": "cam_01",
    "event_type": "fight",
    "start_frame": 3300,
    "confirmed_frame": 3360,
    "start_time_s": 110.0,
    "confirmed_time_s": 112.0,
    "fight_prob": 0.9965368509292603
  }
]
```

| Field | Description |
| --- | --- |
| `camera_id` | Camera that produced the event |
| `event_type` | `fight` |
| `start_frame` | Triggering frame ID of the first supporting positive prediction |
| `confirmed_frame` | Triggering frame ID of the confirming prediction |
| `start_time_s` | Timestamp of the first supporting positive prediction |
| `confirmed_time_s` | Timestamp of the confirming prediction |
| `fight_prob` | Raw fight-class probability at confirmation |

**Timestamp semantics:** `start_time_s` is not the physical start of the fight. A prediction uses the preceding five-second window. Event timestamps are those of the source frames that trigger inference, which normally coincide with the window boundaries but may differ under irregular sampling. `fight_prob` is a classifier score, not calibrated event-level confidence.

No participant IDs or zone IDs are emitted because this is a scene-level classifier. End-of-fight transitions and unavailable states are recorded in the optional prediction log rather than emitted as new fight events. Further conversion to the final project-wide API schema belongs to downstream integration.

### Optional prediction logging

```python
bridge = FightBridge(predictions_path="results/predictions.jsonl")
```

Example JSONL records (one JSON object per line):

```jsonl
{"camera_id":"cam_01","frame_id":3300,"timestamp":110.0,"fight_prob":0.6992543935775757,"confirmed_fight":false,"alert":false}
{"camera_id":"cam_01","frame_id":3360,"timestamp":112.0,"fight_prob":0.9965368509292603,"confirmed_fight":true,"alert":true}
{"camera_id":"cam_01","frame_id":3840,"timestamp":128.0,"fight_prob":0.023939194157719612,"confirmed_fight":false,"alert":false}
```

The log includes valid inference results (positive and negative), rejected clips and buffer interruptions. Unavailable results have `null` probability and confirmed state; the current format does not distinguish the interruption causes. Frames for which no inference is due are not logged. Logging is append-only, so use a fresh file for each experiment.

Saved probabilities can be replayed to evaluate alternative confirmation rules without repeating model inference. Changing frame sampling or missing-frame compensation requires new inference. A dedicated confirmation-replay script is not included yet.

## 7. Offline testing workflow

Run all commands from the repository root with the Python environment activated. Replace `path/to/video.mp4` with your input video path and `run_01` with a unique experiment name. Use the same video and experiment name throughout the workflow. The commands work in PowerShell and standard Unix shells.

### Step 1 — Run inference

```bash
python run_video.py --video "path/to/video.mp4" --output-dir "results/run_01"
```

Outputs: `events.json` and `predictions.jsonl`. The output directory must not already exist; use a different name when rerunning an experiment.

The runner reads recorded footage sequentially and uses `frame_id / fps` as the timestamp. It assumes constant frame rate; it does not simulate real camera outages or recover original capture timing from a recording.

### Step 2 — Annotate ground truth

Use the original video and label all scene-level fights before reviewing model predictions for an independent evaluation.

```bash
python annotate_ground_truth.py --video "path/to/video.mp4" --output "ground_truth/run_01.json"
```

| Key | Action |
| --- | --- |
| Space | Play / pause |
| A / D | Previous / next frame |
| J / L | Back / forward approximately one second |
| S | Mark fight start |
| E | Mark fight end |
| U | Undo open or last completed annotation |
| Q | Save and quit |

See [annotation_guide.md](annotation_guide.md) for details. Save `[]` for a video containing no fights. Annotate the first observable fight frame and the first frame where the fight has stopped. For a fight continuing through the end of a video, document the censored boundary and manually add `"end_censored": true` to that ground-truth record before evaluation.

Example ground-truth structure (illustrative, not actual labels for the smoke-test video):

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

Use non-overlapping scene-level intervals for each camera. The converter for existing UCF-Crime temporal annotations is deferred.

### Step 3 — Evaluate

```bash
python evaluate_fights.py --ground-truth "ground_truth/run_01.json" --results-dir "results/run_01"
```

Optional matching parameters:

```bash
python evaluate_fights.py --ground-truth "ground_truth/run_01.json" --results-dir "results/run_01" --early-tolerance 0.1 --late-tolerance 7.0 --exit-grace 2.0
```

The evaluator matches alerts one-to-one against ground-truth events on the same camera. An alert is eligible if its confirmation timestamp lies between `gt_start - early_tolerance` and `min(gt_start + late_tolerance, gt_end + exit_grace)`.

| Metric | Definition |
| --- | --- |
| TP / FP / FN | Matched alerts / unmatched alerts / unmatched ground-truth fights |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2 × TP / (2 × TP + FP + FN) |
| Confirmation delay | Alert timestamp − annotated fight start |
| Termination delay | Observed deactivation timestamp − annotated fight end |
| Unavailable records | Prediction records without a model probability |

Delay statistics include count, mean, median, P95, minimum and maximum. Termination delay is omitted when an end cannot be reliably attributed or observed (e.g. interruption, censored ground truth or end of footage before deactivation). Undefined metrics are represented as `null` rather than reported as zero. Alerts at or after the annotated end are counted separately.

Evaluation tolerances are experimental choices. Freeze them before evaluating independent test footage. The reported delays are measured in video time, not GPU processing latency or real-world notification latency.

### Step 4 — Visualize saved results

```bash
python visualize.py --video "path/to/video.mp4" --results-dir "results/run_01"
```

Open `results/run_01/visualized.mp4` in any compatible video player. The visualization shows the latest available probability, confirmation state, frame ID, timestamp and newly generated alerts. It uses the existing logs without running the model again. The current visualizer assumes single-camera constant-FPS footage and writes video without audio.

### Generated files

```text
results/run_01/
├── events.json
├── predictions.jsonl
├── visualized.mp4
└── evaluation/
    ├── summary.json
    └── matches.csv

ground_truth/
└── run_01.json
```

## 8. Verification status

The initial end-to-end test on a recorded 30 FPS video produced the following observed results:

| Measurement | Result |
| --- | ---: |
| Frames processed | 3,870 |
| Video duration (nominal) | 129 s |
| Prediction records | 124 |
| Generated fight alerts | 1 |
| First supporting positive prediction | 110 s |
| Confirmation | 112 s |
| Probability at confirmation | 0.99654 |
| Observed deactivation | 128 s |

The logs demonstrated activation after three positive predictions, suppression of repeated alerts during the active interval, and deactivation after three consecutive predictions below 0.3.

This is a pipeline smoke test, not an independent accuracy benchmark. The two seconds between the first supporting positive prediction and confirmation do not establish the delay from the real fight onset. Ground-truth event metrics have not yet been reported for this run.

## 9. Limitations and next steps

- **Scene-level detection:** the model cannot localize participants or distinguish simultaneous fights in one camera.
- **Temporal resolution:** five-second windows and one-second prediction strides can miss brief actions or delay alerts and deactivation. A video ending before a scheduled window boundary may leave footage unevaluated.
- **Missing frames:** duplication limits need controlled robustness experiments; a repeated frame is not evidence of what actually happened during the gap. The offline runner's frame-based timestamps do not test genuine capture gaps.
- **Unknown state:** interruptions can reset confirmation and generate another alert for an ongoing fight after recovery. The event-only interface does not expose a separate availability event.
- **Integration and performance:** live streaming, multi-camera isolation and throughput, GPU contention, and end-to-end latency still require dedicated validation. Inference and optional file logging are synchronous.
- **Evaluation:** evaluate independent positive and negative videos, report false alarms per monitoring hour and detection delays, and convert existing UCF-Crime temporal annotations when needed.
- **Reproducibility:** pin dependencies, record checkpoint version, configuration and dataset split with each experiment, and add automated buffer/engine tests and benchmarking.

Do not interpret the model's classifier score, the single-video smoke test, or an experimental threshold as proof of deployment-wide accuracy.

## 10. References

- [MoViNets: Mobile Video Networks for Efficient Video Recognition (CVPR 2021)](https://openaccess.thecvf.com/content/CVPR2021/html/Kondratyuk_MoViNets_Mobile_Video_Networks_for_Efficient_Video_Recognition_CVPR_2021_paper.html)
- [RWF-2000 Video Database for Violence Detection](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
- [UCF-Crime: Real-World Anomaly Detection in Surveillance Videos](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/)
- [A Large-Scale Robustness Analysis of Video Action Recognition Models (CVPR 2023)](https://arxiv.org/abs/2207.01398)
- [Benchmarking the Robustness of Temporal Action Detection Models Against Temporal Corruptions (CVPR 2024)](https://arxiv.org/abs/2403.20254)
- [GStreamer videorate — timestamp-based frame-rate correction](https://gstreamer.freedesktop.org/documentation/videorate/index.html)

The frame-loss robustness literature and video resampling tools motivate the missing-frame policy; they do not validate the specific duplication limits chosen here.
