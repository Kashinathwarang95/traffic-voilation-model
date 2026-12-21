import cv2
from pathlib import Path

from config import (
    MODEL_PATH,
    OUTPUT_DIR,
    CAMERA_1_SOURCE,
    CAMERA_2_SOURCE,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    FRAME_QUEUE_SIZE,
    VIOLATION_CONFIDENCE,
    VEHICLE_CONFIDENCE,
    PLATE_CONFIDENCE,
    IMGSZ,
    VIOLATION_REARM_SECONDS,
    SHOW_WINDOWS
)

from cameras.camera1 import Camera1
from cameras.camera2 import Camera2

from detection.violation_detector import ViolationDetector
from detection.vehicle_detector import VehicleDetector
from detection.plate_detector import PlateDetector
from detection.ocr import OCRReader

from matching.observation_manager import ObservationManager
from matching.event_matcher import EventMatcher

from utils.event_utils import (
    ensure_output_dirs,
    create_violation_event,
    save_violation_evidence,
    save_plate_evidence,
    save_event_record
)

from utils.image_utils import (
    get_result_boxes,
    box_center,
    point_inside
)


def associate_person_to_bike(person_box, bike_box):

    x1, y1, x2, y2 = bike_box

    height = y2 - y1

    expanded = (
        x1 - 0.15 * height,
        y1 - 0.75 * height,
        x2 + 0.15 * height,
        y2 + 0.25 * height
    )

    return point_inside(
        box_center(person_box),
        expanded
    )


def find_bike_for_violation(violation, bikes):

    violation_center = box_center(
        violation["bbox"]
    )

    for bike in bikes:

        x1, y1, x2, y2 = bike["bbox"]

        expanded = (
            x1 - 30,
            y1 - 80,
            x2 + 30,
            y2 + 30
        )

        if point_inside(
            violation_center,
            expanded
        ):

            return bike

    return None


def find_bike_for_plate(plate, bikes):

    plate_center = box_center(
        plate["bbox"]
    )

    for bike in bikes:

        x1, y1, x2, y2 = bike["bbox"]

        expanded = (
            x1 - 20,
            y1 - 20,
            x2 + 20,
            y2 + 20
        )

        if point_inside(
            plate_center,
            expanded
        ):

            return bike

    return None


def run():

    if not Path(MODEL_PATH).exists():

        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    ensure_output_dirs(OUTPUT_DIR)

    print("\nLoading Camera 1 model...")

    violation_detector = ViolationDetector(
        MODEL_PATH,
        VIOLATION_CONFIDENCE,
        IMGSZ
    )

    print("\nLoading Camera 2 model...")

    vehicle_detector = VehicleDetector(
        MODEL_PATH,
        VEHICLE_CONFIDENCE,
        IMGSZ
    )

    plate_detector = PlateDetector(
        vehicle_detector,
        PLATE_CONFIDENCE
    )

    print("\nInitializing OCR...")

    ocr = OCRReader(gpu=False)

    observations = ObservationManager(
        max_age=10.0
    )

    matcher = EventMatcher(
        max_time_difference=0.50,
        min_ocr_confidence=0.70,
        min_iou=0.15
    )

    cam1 = Camera1(
        CAMERA_1_SOURCE,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        CAMERA_FPS,
        FRAME_QUEUE_SIZE
    )

    cam2 = Camera2(
        CAMERA_2_SOURCE,
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        CAMERA_FPS,
        FRAME_QUEUE_SIZE
    )

    # Stores continuously detected violations.
    active_violations = {}

    # Events waiting for Camera 2 plate observations.
    pending_events = []

    last_timestamp = 0.0

    event_count = 0

    try:

        cam1.start()
        cam2.start()

        print("\nBoth cameras started successfully.")
        print("Traffic monitoring started.")
        print("Press Q to stop.\n")

        while cam1.is_active() or cam2.is_active():

            item1 = cam1.read()
            item2 = cam2.read()

            # ==========================================
            # CAMERA 1 - VIOLATION DETECTION
            # ==========================================

            if item1 is not None:

                frame1 = item1["frame"]

                timestamp1 = item1["timestamp"]

                last_timestamp = max(
                    last_timestamp,
                    timestamp1
                )

                results1 = (
                    violation_detector.detect_and_track(
                        frame1
                    )
                )

                result1 = results1[0]

                detections1 = get_result_boxes(
                    result1
                )

                bikes1 = [
                    d for d in detections1
                    if d["class_id"] == 0
                ]

                violations1 = [
                    d for d in detections1
                    if d["class_id"] in (2, 4)
                ]

                riders1 = [
                    d for d in detections1
                    if d["class_id"] in (3, 6)
                ]

                # ----------------------------------
                # NO HELMET AND MOBILE PHONE
                # ----------------------------------

                for violation in violations1:

                    bike = find_bike_for_violation(
                        violation,
                        bikes1
                    )

                    if bike is None:
                        continue

                    track_id = bike["tracking_id"]

                    if violation["class_id"] == 2:

                        violation_type = "NO_HELMET"

                    else:

                        violation_type = "MOBILE_PHONE_USE"

                    if track_id is not None:

                        key = (
                            track_id,
                            violation_type
                        )

                    else:

                        center = box_center(
                            bike["bbox"]
                        )

                        key = (
                            round(center[0] / 50),
                            round(center[1] / 50),
                            violation_type
                        )

                    last_seen = active_violations.get(
                        key
                    )

                    if (
                        last_seen is not None
                        and timestamp1 - last_seen
                        < VIOLATION_REARM_SECONDS
                    ):

                        active_violations[key] = timestamp1

                        continue

                    active_violations[key] = timestamp1

                    event = create_violation_event(

                        camera_id="CAMERA_1_VIOLATION",

                        tracking_id=track_id,

                        violation_type=violation_type,

                        confidence=violation["confidence"],

                        frame_id=item1["frame_id"],

                        timestamp=timestamp1,

                        bbox=violation["bbox"],

                        bike_bbox=bike["bbox"]

                    )

                    save_violation_evidence(
                        event,
                        frame1,
                        OUTPUT_DIR
                    )

                    # Save the initial pending event.
                    save_event_record(
                        event,
                        OUTPUT_DIR
                    )

                    pending_events.append(event)

                    event_count += 1

                    print(
                        f"[VIOLATION] {violation_type} | "
                        f"Bike ID: {track_id} | "
                        f"Event: {event['event_id']}"
                    )

                # ----------------------------------
                # TRIPLE RIDING
                # ----------------------------------

                for bike in bikes1:

                    people = [
                        person
                        for person in riders1
                        if associate_person_to_bike(
                            person["bbox"],
                            bike["bbox"]
                        )
                    ]

                    if len(people) > 2:

                        track_id = bike["tracking_id"]

                        key = (
                            track_id,
                            "TRIPLE_RIDING"
                        )

                        last_seen = active_violations.get(
                            key
                        )

                        if (
                            last_seen is not None
                            and timestamp1 - last_seen
                            < VIOLATION_REARM_SECONDS
                        ):

                            active_violations[key] = timestamp1

                            continue

                        active_violations[key] = timestamp1

                        event = create_violation_event(

                            camera_id="CAMERA_1_VIOLATION",

                            tracking_id=track_id,

                            violation_type="TRIPLE_RIDING",

                            confidence=min(
                                p["confidence"]
                                for p in people
                            ),

                            frame_id=item1["frame_id"],

                            timestamp=timestamp1,

                            bbox=bike["bbox"],

                            bike_bbox=bike["bbox"]

                        )

                        save_violation_evidence(
                            event,
                            frame1,
                            OUTPUT_DIR
                        )

                        save_event_record(
                            event,
                            OUTPUT_DIR
                        )

                        pending_events.append(event)

                        event_count += 1

                        print(
                            f"[VIOLATION] TRIPLE_RIDING | "
                            f"Bike ID: {track_id}"
                        )

                # Remove inactive violation keys.
                active_violations = {
                    key: timestamp
                    for key, timestamp
                    in active_violations.items()
                    if (
                        timestamp1 - timestamp
                        <= VIOLATION_REARM_SECONDS
                    )
                }

                if SHOW_WINDOWS:

                    cv2.imshow(
                        "Camera 1 - Violations",
                        result1.plot()
                    )

            # ==========================================
            # CAMERA 2 - NUMBER PLATE DETECTION
            # ==========================================

            if item2 is not None:

                frame2 = item2["frame"]

                timestamp2 = item2["timestamp"]

                last_timestamp = max(
                    last_timestamp,
                    timestamp2
                )

                # Track bikes.
                bike_results = (
                    vehicle_detector.track_bikes(
                        frame2
                    )
                )

                bike_result = bike_results[0]

                bike_detections = get_result_boxes(
                    bike_result
                )

                bikes2 = [
                    d for d in bike_detections
                    if d["class_id"] == 0
                ]

                # Detect number plates.
                plate_results = plate_detector.detect(
                    frame2
                )

                plate_result = plate_results[0]

                plates = get_result_boxes(
                    plate_result
                )

                for plate in plates:

                    x1, y1, x2, y2 = map(
                        int,
                        plate["bbox"]
                    )

                    height, width = frame2.shape[:2]

                    x1 = max(0, x1)
                    y1 = max(0, y1)

                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    crop = frame2[
                        y1:y2,
                        x1:x2
                    ].copy()

                    if crop.size == 0:
                        continue

                    # Save plate crop immediately.
                    crop_path = save_plate_evidence(
                        crop,
                        item2["frame_id"],
                        timestamp2,
                        OUTPUT_DIR
                    )

                    if crop_path is None:
                        continue

                    # Find the bike associated with this plate.
                    bike = find_bike_for_plate(
                        plate,
                        bikes2
                    )

                    bike_track_id = None
                    bike_bbox = None

                    if bike is not None:

                        bike_track_id = bike["tracking_id"]

                        bike_bbox = bike["bbox"]

                    # OCR.
                    reading = ocr.read_plate(
                        crop
                    )

                    if reading is None:

                        print(
                            f"[PLATE] OCR unreadable | "
                            f"Saved: {crop_path}"
                        )

                        continue

                    observations.add_observation(

                        plate_number=reading["plate_number"],

                        confidence=reading["confidence"],

                        tracking_id=bike_track_id,

                        timestamp=timestamp2,

                        frame_id=item2["frame_id"],

                        detection_confidence=plate["confidence"],

                        plate_bbox=plate["bbox"],

                        bike_bbox=bike_bbox,

                        plate_image_path=crop_path,

                        status=reading["status"]

                    )

                    print(
                        f"[PLATE] {reading['plate_number']} | "
                        f"Status: {reading['status']} | "
                        f"Bike ID: {bike_track_id} | "
                        f"OCR: {reading['confidence']:.2f}"
                    )

                if SHOW_WINDOWS:

                    cv2.imshow(
                        "Camera 2 - Number Plates",
                        plate_result.plot()
                    )

            # ==========================================
            # MATCH CAMERA 1 EVENTS WITH CAMERA 2 PLATES
            # ==========================================

            current_observations = (
                observations.get_observations(
                    last_timestamp
                )
            )

            remaining_events = []

            for event in pending_events:

                old_status = event["matching_status"]

                matched_event = matcher.match(
                    event,
                    current_observations
                )

                if matched_event["matching_status"] == "MATCHED":

                    save_event_record(
                        matched_event,
                        OUTPUT_DIR
                    )

                    print(
                        "\n[MATCHED]"
                        f"\nViolation: {matched_event['violation_type']}"
                        f"\nPlate: {matched_event['plate_number']}"
                        f"\nCamera 1 Bike ID: {matched_event['tracking_id']}"
                        f"\nCamera 2 Bike ID: {matched_event['camera2_tracking_id']}"
                        f"\nIoU: {matched_event['matching_iou']}"
                        f"\nScore: {matched_event['matching_score']}\n"
                    )

                elif matched_event["matching_status"] == "AMBIGUOUS":

                    # Keep it pending for a later, clearer observation.
                    remaining_events.append(event)

                else:

                    # Keep waiting for Camera 2.
                    remaining_events.append(event)

            pending_events = remaining_events

            if SHOW_WINDOWS:

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

        # ==========================================
        # FINALIZE EVENTS THAT WERE NEVER MATCHED
        # ==========================================

        for event in pending_events:

            event["matching_status"] = "NO_MATCH"

            save_event_record(
                event,
                OUTPUT_DIR
            )

            print(
                f"[NO MATCH] "
                f"{event['violation_type']} | "
                f"Event: {event['event_id']}"
            )

        print("\nMonitoring completed.")

        print(
            f"Total violation events: {event_count}"
        )

    finally:

        cam1.stop()

        cam2.stop()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()