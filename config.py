from pathlib import Path

# Main project directory
BASE_DIR = Path(__file__).resolve().parent

# Project folders
MODEL_DIR = BASE_DIR / "models"
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "output"

# Existing YOLO model
MODEL_PATH = MODEL_DIR / "bestNew 1.pt"

# Camera 1: Violation detection
VIOLATION_CONFIDENCE = 0.40

# Camera 2: Two-wheeler tracking
VEHICLE_CONFIDENCE = 0.45

# Camera 2: Number-plate detection
PLATE_CONFIDENCE = 0.40

# Camera settings
FRAME_QUEUE_SIZE = 2

# Camera matching settings
MAX_MATCH_TIME_DIFFERENCE = 2.0

# OCR settings
OCR_MIN_CONFIDENCE = 0.70

# Camera 1: Traffic violation video
# Same video for both cameras during initial testing
CAMERA_1_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")
CAMERA_2_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")