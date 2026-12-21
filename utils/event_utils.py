import csv
import threading
import uuid

from pathlib import Path
import cv2


_csv_lock = threading.Lock()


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
    "plate_image",
    "camera2_tracking_id",
    "matching_score",
    "matching_iou",
    "matching_time_difference"
]


def ensure_output_dirs(output_dir):

    root = Path(output_dir)

    paths = {
        "root": root,
        "violations": root / "violations",
        "number_plates": root / "number_plates",
        "database": root / "database"
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


def create_violation_event(
    camera_id,
    tracking_id,
    violation_type,
    confidence,
    frame_id,
    timestamp,
    bbox,
    bike_bbox=None
):

    return {
        "event_id": str(uuid.uuid4())[:12],
        "camera_id": camera_id,
        "tracking_id": tracking_id,
        "violation_type": violation_type,
        "confidence": float(confidence),
        "frame_id": frame_id,
        "timestamp": float(timestamp),
        "bbox": bbox,
        "bike_bbox": bike_bbox,
        "plate_number": "",
        "plate_confidence": "",
        "matching_status": "PENDING",
        "violation_image": "",
        "plate_image": "",
        "camera2_tracking_id": "",
        "matching_score": "",
        "matching_iou": "",
        "matching_time_difference": ""
    }


def save_image(image, path):

    if image is None or image.size == 0:
        return None

    path = str(path)

    if cv2.imwrite(path, image):
        return path

    return None


def save_violation_evidence(event, frame, output_dir):

    paths = ensure_output_dirs(output_dir)

    path = (
        paths["violations"] /
        f'{event["violation_type"]}_{event["event_id"]}.jpg'
    )

    event["violation_image"] = save_image(
        frame,
        path
    ) or ""

    return event["violation_image"]


def save_plate_evidence(
    plate_image,
    frame_id,
    timestamp,
    output_dir
):

    paths = ensure_output_dirs(output_dir)

    name = (
        f"plate_f{frame_id}_"
        f"{int(timestamp * 1000)}_"
        f"{uuid.uuid4().hex[:6]}.jpg"
    )

    path = paths["number_plates"] / name

    return save_image(plate_image, path)


def save_event_record(event, output_dir):

    paths = ensure_output_dirs(output_dir)

    csv_path = paths["database"] / "violations.csv"

    with _csv_lock:

        rows = []

        if csv_path.exists():

            with csv_path.open(
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                reader = csv.DictReader(file)

                rows = list(reader)

        event_id = event["event_id"]

        updated = False

        for index, row in enumerate(rows):

            if row.get("event_id") == event_id:

                for field in CSV_FIELDS:

                    value = event.get(field, "")

                    if value is not None:
                        row[field] = value

                updated = True
                break

        if not updated:

            new_row = {}

            for field in CSV_FIELDS:
                new_row[field] = event.get(field, "")

            rows.append(new_row)

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS
            )

            writer.writeheader()

            writer.writerows(rows)