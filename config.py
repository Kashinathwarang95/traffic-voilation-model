# =====================================================
# MATCHING CONFIGURATION
# =====================================================

MAX_MATCH_TIME_DIFFERENCE = 0.50

OCR_MIN_CONFIDENCE = 0.70

MIN_MATCH_IOU = 0.15

MIN_MATCH_SCORE = 0.70

MIN_SUPPORT_FRAMES = 2

MATCH_AMBIGUITY_MARGIN = 0.12


# =====================================================
# VIOLATION CONFIGURATION
# =====================================================

VIOLATION_REARM_SECONDS = 2.0

# OCR settings
OCR_MIN_CONFIDENCE = 0.70

# Camera 1: Traffic violation video
# Same video for both cameras during initial testing
CAMERA_1_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")
CAMERA_2_SOURCE = str(VIDEO_DIR / "NO20260504-121032-000349F.MP4")
SHOW_WINDOWS = True

# =====================================================
# CAMERA CONFIGURATION
# =====================================================

CAMERA_WIDTH = 1920

CAMERA_HEIGHT = 1080

CAMERA_FPS = 30

FRAME_QUEUE_SIZE = 2


# =====================================================
# DISPLAY
# =====================================================

SHOW_WINDOWS = True
