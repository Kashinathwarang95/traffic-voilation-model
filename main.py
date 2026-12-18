import cv2
import time
import math

from config import (
    MODEL_PATH,
    VIOLATION_CONFIDENCE,
    VEHICLE_CONFIDENCE,
    PLATE_CONFIDENCE,
    CAMERA_1_SOURCE,
    CAMERA_2_SOURCE,
    MAX_MATCH_TIME_DIFFERENCE,
    OCR_MIN_CONFIDENCE
)

from cameras.camera1 import Camera1
from cameras.camera2 import Camera2

from detection.violation_detector import ViolationDetector
from detection.plate_cropper import crop_number_plate
from detection.ocr import OCRReader

from tracking.vehicle_tracker import VehicleTracker

from utils.event_utils import (
    create_violation_event,
    save_violation_evidence,
    save_plate_evidence,
    save_event_record
)

from matching.observation_manager import ObservationManager
from matching.event_matcher import EventMatcher


# ==========================================================
# CLASS IDs FROM YOUR EXISTING YOLO MODEL
# ==========================================================

BIKE_CLASS = 0
NO_HELMET_CLASS = 2
RIDER_CLASS = 3
CALLING_CLASS = 4
PLATE_CLASS = 5
PILLION_CLASS = 6


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_frame_timestamp(camera_data):
    """
    Use video timestamp for recorded videos.
    Use monotonic capture timestamp for live cameras.
    Both cameras must use the same timestamp type.
    """

    timestamp = camera_data.get("video_timestamp")

    if timestamp is None:
        timestamp = camera_data.get("capture_timestamp")

    if timestamp is None:
        timestamp = time.monotonic()

    return float(timestamp)


def get_box_data(box):
    """
    Extract bounding box, class ID and confidence.
    """

    bbox = box.xyxy[0].cpu().tolist()

    class_id = int(box.cls[0].item())

    confidence = float(box.conf[0].item())

    return bbox, class_id, confidence


def get_box_center(bbox):

    x1, y1, x2, y2 = bbox

    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )


def is_inside(inner_bbox, outer_bbox, margin=0):

    ix, iy = get_box_center(inner_bbox)

    x1, y1, x2, y2 = outer_bbox

    return (
        x1 - margin <= ix <= x2 + margin
        and
        y1 - margin <= iy <= y2 + margin
    )


def is_duplicate_event(
    violation_type,
    bbox,
    timestamp,
    recent_events
):
    """
    Prevent creating an event repeatedly for the same
    visible violation across consecutive frames.

    Camera 1 currently uses detection rather than tracking,
    so this is a temporary spatial/time-based deduplication.
    """

    current_center = get_box_center(bbox)

    for previous in recent_events:

        if previous["violation_type"] != violation_type:
            continue

        time_difference = abs(
            timestamp - previous["timestamp"]
        )

        if time_difference > 3.0:
            continue

        previous_center = get_box_center(
            previous["bbox"]
        )

        distance = math.dist(
            current_center,
            previous_center
        )

        x1, y1, x2, y2 = bbox

        box_diagonal = math.sqrt(
            (x2 - x1) ** 2 +
            (y2 - y1) ** 2
        )

        if distance < max(40, box_diagonal * 0.35):
            return True

    return False


def find_bike_for_plate(plate_bbox, tracking_result):
    """
    Find the nearest detected bike containing the plate.

    Returns the Camera 2 tracking ID and bike bounding box.
    """

    boxes = tracking_result.boxes

    if boxes is None or len(boxes) == 0:
        return None, None

    tracking_ids = None

    if boxes.id is not None:
        tracking_ids = boxes.id.cpu().tolist()

    plate_center = get_box_center(plate_bbox)

    best_distance = float("inf")
    best_tracking_id = None
    best_bike_bbox = None

    for index, bike_box in enumerate(boxes):

        bike_bbox = bike_box.xyxy[0].cpu().tolist()

        bx, by = get_box_center(bike_bbox)

        x1, y1, x2, y2 = bike_bbox

        # Allow a small margin around the bike box.
        margin = 0.15 * max(
            x2 - x1,
            y2 - y1
        )

        px, py = plate_center

        if not (
            x1 - margin <= px <= x2 + margin
            and
            y1 - margin <= py <= y2 + margin
        ):
            continue

        distance = math.dist(
            plate_center,
            (bx, by)
        )

        if distance < best_distance:

            best_distance = distance

            best_bike_bbox = bike_bbox

            if tracking_ids is not None:
                best_tracking_id = int(
                    tracking_ids[index]
                )

    return best_tracking_id, best_bike_bbox


# ==========================================================
# CAMERA 1: CREATE VIOLATION EVENTS
# ==========================================================

def process_violations(
    results,
    frame,
    camera_data,
    recent_events
):

    timestamp = get_frame_timestamp(camera_data)

    frame_id = camera_data.get("frame_id")

    camera_id = camera_data.get(
        "camera_id",
        "CAMERA_1_VIOLATION"
    )

    created_events = []

    result = results[0]

    boxes = result.boxes

    if boxes is None:
        return created_events

    detections = []

    for box in boxes:

        bbox, class_id, confidence = get_box_data(box)

        detections.append({
            "bbox": bbox,
            "class_id": class_id,
            "confidence": confidence
        })

    # ------------------------------------------------------
    # NO HELMET AND MOBILE PHONE DETECTION
    # ------------------------------------------------------

    for detection in detections:

        class_id = detection["class_id"]

        bbox = detection["bbox"]

        confidence = detection["confidence"]

        violation_type = None

        if class_id == NO_HELMET_CLASS:

            violation_type = "NO_HELMET"

        elif class_id == CALLING_CLASS:

            violation_type = "MOBILE_PHONE_USE"

        if violation_type is None:
            continue

        if is_duplicate_event(
            violation_type,
            bbox,
            timestamp,
            recent_events
        ):
            continue

        event = create_violation_event(
            camera_id=camera_id,
            tracking_id=None,
            violation_type=violation_type,
            confidence=confidence,
            frame_id=frame_id,
            timestamp=timestamp,
            bbox=bbox
        )

        save_violation_evidence(
            event,
            frame
        )

        save_event_record(event)

        recent_events.append({
            "violation_type": violation_type,
            "bbox": bbox,
            "timestamp": timestamp
        })

        created_events.append(event)

        print(
            f"[VIOLATION] {violation_type} | "
            f"Event ID: {event['event_id']} | "
            f"Status: PENDING"
        )

    # ------------------------------------------------------
    # TRIPLE RIDING DETECTION
    # ------------------------------------------------------

    bike_detections = [
        d for d in detections
        if d["class_id"] == BIKE_CLASS
    ]

    rider_detections = [
        d for d in detections
        if d["class_id"] in (
            RIDER_CLASS,
            PILLION_CLASS
        )
    ]

    for bike in bike_detections:

        bike_bbox = bike["bbox"]

        associated_riders = []

        for rider in rider_detections:

            if is_inside(
                rider["bbox"],
                bike_bbox
            ):
                associated_riders.append(rider)

        rider_count = len(associated_riders)

        if rider_count <= 2:
            continue

        violation_type = "TRIPLE_RIDING"

        if is_duplicate_event(
            violation_type,
            bike_bbox,
            timestamp,
            recent_events
        ):
            continue

        confidence = sum(
            r["confidence"]
            for r in associated_riders
        ) / len(associated_riders)

        event = create_violation_event(
            camera_id=camera_id,
            tracking_id=None,
            violation_type=violation_type,
            confidence=confidence,
            frame_id=frame_id,
            timestamp=timestamp,
            bbox=bike_bbox
        )

        save_violation_evidence(
            event,
            frame
        )

        save_event_record(event)

        recent_events.append({
            "violation_type": violation_type,
            "bbox": bike_bbox,
            "timestamp": timestamp
        })

        created_events.append(event)

        print(
            f"[VIOLATION] TRIPLE_RIDING | "
            f"Detected persons: {rider_count} | "
            f"Event ID: {event['event_id']}"
        )

    # Remove old deduplication entries.
    recent_events[:] = [
        event
        for event in recent_events
        if timestamp - event["timestamp"] <= 3.0
    ]

    return created_events


# ==========================================================
# CAMERA 2: NUMBER PLATE DETECTION AND OCR
# ==========================================================

def process_number_plates(
    frame,
    tracking_result,
    yolo_model,
    ocr_reader,
    observation_manager,
    camera_data
):

    timestamp = get_frame_timestamp(camera_data)

    frame_id = camera_data.get("frame_id")

    display = tracking_result.plot()

    # ------------------------------------------------------
    # NUMBER PLATE DETECTION
    # ------------------------------------------------------

    plate_results = yolo_model.predict(
        source=frame,
        conf=PLATE_CONFIDENCE,
        classes=[PLATE_CLASS],
        verbose=False
    )

    for result in plate_results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            plate_bbox = box.xyxy[0].cpu().tolist()

            detection_confidence = float(
                box.conf[0].item()
            )

            plate_image = crop_number_plate(
                frame,
                plate_bbox
            )

            if plate_image is None:
                continue

            x1, y1, x2, y2 = map(
                int,
                plate_bbox
            )

            # --------------------------------------------------
            # ASSOCIATE PLATE WITH CAMERA 2 BIKE TRACK
            # --------------------------------------------------

            tracking_id, bike_bbox = find_bike_for_plate(
                plate_bbox,
                tracking_result
            )

            if tracking_id is None:
                continue

            # --------------------------------------------------
            # OCR
            # --------------------------------------------------

            ocr_result = ocr_reader.read_plate(
                plate_image
            )

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            if ocr_result is None:

                cv2.putText(
                    display,
                    "OCR failed",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2
                )

                continue

            plate_number = (
                ocr_result["plate_number"]
                .strip()
                .upper()
            )

            ocr_confidence = float(
                ocr_result["confidence"]
            )

            if ocr_confidence < OCR_MIN_CONFIDENCE:
                continue

            # --------------------------------------------------
            # STORE PLATE OBSERVATION
            # --------------------------------------------------

            observation = observation_manager.add_observation(
                plate_number=plate_number,
                confidence=ocr_confidence,
                tracking_id=tracking_id,
                timestamp=timestamp,
                frame_id=frame_id,
                detection_confidence=detection_confidence,
                bbox=plate_bbox
            )

            if observation is not None:

                # Keep the crop in memory until a violation
                # event is matched with this observation.
                if observation.get("plate_image") is None:
                    observation["plate_image"] = plate_image.copy()

            cv2.putText(
                display,
                plate_number,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            print(
                f"[PLATE] {plate_number} | "
                f"Bike Track ID: {tracking_id} | "
                f"OCR: {ocr_confidence:.2f}"
            )

    return display


# ==========================================================
# MATCH PENDING VIOLATION EVENTS WITH PLATE OBSERVATIONS
# ==========================================================

def match_pending_events(
    pending_events,
    observation_manager,
    event_matcher,
    current_timestamp
):

    observations = observation_manager.get_observations(
        current_timestamp=current_timestamp
    )

    for event in list(pending_events):

        # Do not reuse an observation already assigned
        # to another violation event.
        available_observations = [
            observation
            for observation in observations
            if not observation.get("_matched_event_id")
        ]

        updated_event = event_matcher.match(
            event,
            available_observations
        )

        if updated_event["matching_status"] == "MATCHED":

            matched_observation = None

            # Find the observation selected by the matcher.
            candidates = [
                observation
                for observation in available_observations
                if observation["plate_number"]
                == updated_event["plate_number"]
            ]

            if candidates:

                matched_observation = min(
                    candidates,
                    key=lambda observation: abs(
                        float(event["timestamp"])
                        - float(observation["timestamp"])
                    )
                )

            if matched_observation is not None:

                matched_observation["_matched_event_id"] = (
                    event["event_id"]
                )

                plate_image = matched_observation.get(
                    "plate_image"
                )

                if plate_image is not None:

                    save_plate_evidence(
                        event,
                        plate_image
                    )

                elif matched_observation.get("plate_image_path"):

                    event["plate_image"] = (
                        matched_observation["plate_image_path"]
                    )

            print(
                f"[MATCHED] Event ID: {event['event_id']} | "
                f"Plate: {event['plate_number']}"
            )

            pending_events.remove(event)

            save_event_record(event)

        elif updated_event["matching_status"] == "AMBIGUOUS":

            print(
                f"[AMBIGUOUS] Event ID: {event['event_id']} | "
                "Multiple possible plate observations."
            )

            save_event_record(event)

        else:

            # Keep the event pending for later observations.
            save_event_record(event)


# ==========================================================
# MAIN APPLICATION
# ==========================================================

def main():

    print("\nStarting Traffic Violation Detection System...")

    camera1 = None
    camera2 = None

    try:

        # --------------------------------------------------
        # 1. LOAD EXISTING YOLO MODEL
        # --------------------------------------------------

        violation_detector = ViolationDetector(
            model_path=str(MODEL_PATH),
            confidence=VIOLATION_CONFIDENCE
        )

        yolo_model = violation_detector.model

        print("\nExisting YOLO model loaded successfully!")

        print("\nDetection classes:")

        for class_id, class_name in violation_detector.class_names.items():
            print(f"{class_id}: {class_name}")

        # --------------------------------------------------
        # 2. INITIALIZE TRACKER
        # --------------------------------------------------

        vehicle_tracker = VehicleTracker(
            vehicle_model=yolo_model,
            confidence=VEHICLE_CONFIDENCE
        )

        print("\nVehicle tracker initialized!")

        # --------------------------------------------------
        # 3. INITIALIZE OCR
        # --------------------------------------------------

        ocr_reader = OCRReader()

        print("OCR initialized successfully!")

        # --------------------------------------------------
        # 4. INITIALIZE MATCHING MODULES
        # --------------------------------------------------

        observation_manager = ObservationManager(
            max_age=5.0
        )

        event_matcher = EventMatcher(
            max_time_difference=MAX_MATCH_TIME_DIFFERENCE,
            min_ocr_confidence=OCR_MIN_CONFIDENCE
        )

        pending_events = []

        recent_events = []

        print("Event matching modules initialized!")

        # --------------------------------------------------
        # 5. INITIALIZE CAMERAS
        # --------------------------------------------------

        camera1 = Camera1(
            source=CAMERA_1_SOURCE
        )

        camera2 = Camera2(
            source=CAMERA_2_SOURCE
        )

        camera1.start()
        camera2.start()

        print("\nBoth cameras started successfully!")

        # --------------------------------------------------
        # 6. CREATE DISPLAY WINDOWS
        # --------------------------------------------------

        window1 = "CAMERA 1 - VIOLATION DETECTION"

        window2 = "CAMERA 2 - BIKE TRACKING AND NUMBER PLATE"

        cv2.namedWindow(
            window1,
            cv2.WINDOW_NORMAL
        )

        cv2.namedWindow(
            window2,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            window1,
            720,
            480
        )

        cv2.resizeWindow(
            window2,
            720,
            480
        )

        last_timestamp = 0.0

        print("\nTraffic monitoring started.")

        print("Press Q to stop the application.")

        # --------------------------------------------------
        # 7. MAIN PROCESSING LOOP
        # --------------------------------------------------

        while True:

            camera1_data = camera1.read()

            camera2_data = camera2.read()

            # ==============================================
            # CAMERA 1: VIOLATION DETECTION
            # ==============================================

            if camera1_data is not None:

                frame1 = camera1_data["frame"]

                timestamp1 = get_frame_timestamp(
                    camera1_data
                )

                last_timestamp = max(
                    last_timestamp,
                    timestamp1
                )

                results1 = violation_detector.detect(
                    frame1
                )

                display1 = results1[0].plot()

                new_events = process_violations(
                    results=results1,
                    frame=display1,
                    camera_data=camera1_data,
                    recent_events=recent_events
                )

                pending_events.extend(new_events)

                cv2.imshow(
                    window1,
                    display1
                )

            # ==============================================
            # CAMERA 2: TRACKING AND NUMBER PLATE OCR
            # ==============================================

            if camera2_data is not None:

                frame2 = camera2_data["frame"]

                timestamp2 = get_frame_timestamp(
                    camera2_data
                )

                last_timestamp = max(
                    last_timestamp,
                    timestamp2
                )

                tracking_results = vehicle_tracker.track(
                    frame2
                )

                if tracking_results:

                    display2 = process_number_plates(
                        frame=frame2,
                        tracking_result=tracking_results[0],
                        yolo_model=yolo_model,
                        ocr_reader=ocr_reader,
                        observation_manager=observation_manager,
                        camera_data=camera2_data
                    )

                    cv2.imshow(
                        window2,
                        display2
                    )

            # ==============================================
            # MATCH EVENTS AND UPDATE CSV
            # ==============================================

            if pending_events:

                match_pending_events(
                    pending_events=pending_events,
                    observation_manager=observation_manager,
                    event_matcher=event_matcher,
                    current_timestamp=last_timestamp
                )

            # ==============================================
            # VIDEO COMPLETION
            # ==============================================

            if (
                camera1.ended
                and camera2.ended
                and camera1_data is None
                and camera2_data is None
            ):

                print("\nBoth videos completed.")

                break

            # ==============================================
            # EXIT
            # ==============================================

            if cv2.waitKey(1) & 0xFF == ord("q"):

                print("\nExit requested.")

                break

            if camera1_data is None and camera2_data is None:

                time.sleep(0.005)

    except Exception as error:

        print(f"\nApplication error: {error}")

        import traceback

        traceback.print_exc()

    finally:

        # --------------------------------------------------
        # RELEASE RESOURCES
        # --------------------------------------------------

        if camera1 is not None:
            camera1.stop()

        if camera2 is not None:
            camera2.stop()

        cv2.destroyAllWindows()

        print("\nTraffic Monitoring System stopped.")
        print("hello")


if __name__ == "__main__":

    main()