import csv
import time
import uuid
import threading

from pathlib import Path
from datetime import datetime


# CSV columns used for every violation record.
CSV_FIELDS = [
    "event_id",
    "camera_id",
    "tracking_id",
    "violation_type",
    "confidence",
    "frame_id",
    "timestamp",
    "plate_number",
    "plate_confidence",
    "matching_status",
    "violation_image",
    "plate_image"
]

# Prevent simultaneous writes from interfering with each other.
_csv_lock = threading.Lock()


def get_output_paths(output_dir=None):

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "output"
    else:
        output_dir = Path(output_dir)

    violation_dir = output_dir / "violations"
    plate_dir = output_dir / "number_plates"
    database_dir = output_dir / "database"

    violation_dir.mkdir(parents=True, exist_ok=True)
    plate_dir.mkdir(parents=True, exist_ok=True)
    database_dir.mkdir(parents=True, exist_ok=True)

    return violation_dir, plate_dir, database_dir


def create_violation_event(
    camera_id,
    tracking_id,
    violation_type,
    confidence,
    frame_id,
    timestamp=None,
    bbox=None
):
    """
    Create a unique traffic violation event.
    """

    if timestamp is None:
        timestamp = time.time()

    event = {
        "event_id": str(uuid.uuid4()),
        "camera_id": camera_id,
        "tracking_id": tracking_id,
        "violation_type": violation_type,
        "confidence": float(confidence),
        "frame_id": frame_id,
        "timestamp": float(timestamp),
        "bbox": bbox,
        "plate_number": None,
        "plate_confidence": None,
        "matching_status": "PENDING",
        "violation_image": None,
        "plate_image": None
    }

    return event


def save_violation_evidence(event, frame, output_dir=None):
    """
    Save the image associated with a violation event.
    """

    import cv2

    violation_dir, _, _ = get_output_paths(output_dir)

    filename = (
        f"{event['violation_type']}_"
        f"{event['event_id']}.jpg"
    )

    image_path = violation_dir / filename

    if not cv2.imwrite(str(image_path), frame):
        raise IOError(f"Unable to save violation image: {image_path}")

    event["violation_image"] = str(image_path)

    return str(image_path)


def save_plate_evidence(event, plate_image, output_dir=None):
    """
    Save the cropped number plate image.
    """

    import cv2

    if plate_image is None or plate_image.size == 0:
        return None

    _, plate_dir, _ = get_output_paths(output_dir)

    filename = f"plate_{event['event_id']}.jpg"

    image_path = plate_dir / filename

    if not cv2.imwrite(str(image_path), plate_image):
        raise IOError(f"Unable to save plate image: {image_path}")

    event["plate_image"] = str(image_path)

    return str(image_path)


def save_event_record(event, output_dir=None):
    """
    Insert or update a violation event in the CSV database.
    """

    _, _, database_dir = get_output_paths(output_dir)

    csv_path = database_dir / "violation_records.csv"

    with _csv_lock:

        rows = []

        # Read existing records.
        if csv_path.exists():

            with open(csv_path, "r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

        # Convert event values into CSV-compatible values.
        record = {
            field: event.get(field)
            for field in CSV_FIELDS
        }

        record = {
            key: "" if value is None else str(value)
            for key, value in record.items()
        }

        # Update an existing event instead of creating duplicates.
        existing_index = next(
            (
                index
                for index, row in enumerate(rows)
                if row["event_id"] == event["event_id"]
            ),
            None
        )

        if existing_index is None:
            rows.append(record)
        else:
            rows[existing_index] = record

        # Write updated records.
        with open(csv_path, "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS
            )

            writer.writeheader()
            writer.writerows(rows)

    return str(csv_path)