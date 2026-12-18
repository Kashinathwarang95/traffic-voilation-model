import time
import uuid


def create_violation_event(
    camera_id,
    tracking_id,
    violation_type,
    confidence,
    frame_id,
    timestamp=None
):
    """
    Create a unique record for a detected traffic violation.
    """

    # Use the current time if no timestamp is provided.
    if timestamp is None:
        timestamp = time.time()

    event = {
        "event_id": str(uuid.uuid4()),
        "camera_id": camera_id,
        "tracking_id": tracking_id,
        "violation_type": violation_type,
        "confidence": float(confidence),
        "frame_id": frame_id,
        "timestamp": timestamp,
        "plate_number": None,
        "plate_confidence": None,
        "matching_status": "PENDING"
    }

    return event