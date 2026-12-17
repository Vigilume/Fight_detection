from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = (
    ROOT_DIR / "weights" / "movinet_a2_fight_best_Batch4.pth"
)

# Model input
FRAME_SIZE = 224
SAMPLE_FPS = 5
WINDOW_SECONDS = 5
NUM_FRAMES = SAMPLE_FPS * WINDOW_SECONDS
STRIDE_SECONDS = 1

# Model output
FIGHT_CLASS_ID = 1

# Temporal confirmation
ON_THRESHOLD = 0.5
OFF_THRESHOLD = 0.3

HISTORY_SIZE = 5
REQUIRED_POSITIVES = 3
EXIT_COUNT = 3

# Missing-frame handling
MAX_CONSECUTIVE_MISSING = 2
MAX_DUPLICATED_FRAMES = 3