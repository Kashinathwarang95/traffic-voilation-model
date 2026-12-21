from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "output"

MODEL_PATH = MODEL_DIR / "bestNew 1.pt"

CAMERA_1_SOURCE = str(
    VIDEO_DIR / "test_video_1.mp4"
)

CAMERA_2_SOURCE = str(
    VIDEO_DIR / "test_video_1.mp4"
)

CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30

VIOLATION_CONFIDENCE = 0.40
VEHICLE_CONFIDENCE = 0.45
PLATE_CONFIDENCE = 0.40

IMGSZ = 640

FRAME_QUEUE_SIZE = 2

VIOLATION_REARM_SECONDS = 2.0

# OCR settings
OCR_MIN_CONFIDENCE = 0.70

# Camera 1: Traffic violation video
# Same video for both cameras during initial testing
CAMERA_1_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")
CAMERA_2_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")
SHOW_WINDOWS = True
