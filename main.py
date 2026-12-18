import cv2
import time

from config import (
    MODEL_PATH,
    VIOLATION_CONFIDENCE,
    PLATE_CONFIDENCE,
    CAMERA_1_SOURCE,
    CAMERA_2_SOURCE
)

from cameras.camera1 import Camera1
from cameras.camera2 import Camera2

from detection.violation_detector import ViolationDetector
from detection.plate_cropper import crop_number_plate
from detection.ocr import OCRReader

from tracking.vehicle_tracker import VehicleTracker


def main():

    print("Starting Traffic Violation Detection System...")

    camera1 = None
    camera2 = None

    try:

        # ==========================================
        # 1. LOAD EXISTING YOLO MODEL
        # ==========================================

        violation_detector = ViolationDetector(
            model_path=str(MODEL_PATH),
            confidence=VIOLATION_CONFIDENCE
        )

        # Reuse the same YOLO model for Camera 2.
        yolo_model = violation_detector.model

        print("\nYOLO model loaded successfully!")

        print("\nAvailable detection classes:")

        for class_id, class_name in violation_detector.class_names.items():
            print(f"{class_id}: {class_name}")

        # ==========================================
        # 2. INITIALIZE VEHICLE TRACKER
        # ==========================================

        vehicle_tracker = VehicleTracker(
            vehicle_model=yolo_model
        )

        print("\nVehicle tracker initialized!")

        # ==========================================
        # 3. INITIALIZE OCR
        # ==========================================

        ocr_reader = OCRReader()

        print("OCR initialized successfully!")

        # ==========================================
        # 4. INITIALIZE BOTH CAMERAS
        # ==========================================

        camera1 = Camera1(source=CAMERA_1_SOURCE)

        camera2 = Camera2(source=CAMERA_2_SOURCE)

        camera1.start()

        camera2.start()

        print("\nBoth cameras started successfully!")

        # ==========================================
        # 5. MAIN PROCESSING LOOP
        # ==========================================

        while True:

            camera1_data = camera1.read()

            camera2_data = camera2.read()

            # ======================================
            # CAMERA 1: VIOLATION DETECTION
            # ======================================

            if camera1_data is not None:

                frame1 = camera1_data["frame"]

                # Run existing YOLO violation model.
                results1 = violation_detector.detect(frame1)

                # Draw all detected classes.
                display1 = results1[0].plot()
                window_name = "CAMERA 1 - VIOLATION DETECTION"

                # 1. Create a resizable window
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

                # 2. Set the window size (width, height)
                cv2.resizeWindow(window_name, 720, 480)


                cv2.imshow(
                    window_name,
                    display1
                )

            # ======================================
            # CAMERA 2: BIKE TRACKING AND PLATE OCR
            # ======================================

            if camera2_data is not None:

                frame2 = camera2_data["frame"]

                display2 = frame2.copy()

                # ----------------------------------
                # A. TRACK TWO-WHEELERS
                # ----------------------------------

                tracking_results = vehicle_tracker.track(frame2)

                # Draw tracked motorcycle detections.
                display2 = tracking_results[0].plot()

                # ----------------------------------
                # B. DETECT NUMBER PLATES
                # ----------------------------------

                plate_results = yolo_model.predict(
                    source=frame2,
                    conf=PLATE_CONFIDENCE,
                    classes=[5],
                    verbose=False
                )

                # ----------------------------------
                # C. CROP AND READ NUMBER PLATES
                # ----------------------------------

                for result in plate_results:

                    if result.boxes is None:
                        continue

                    for box in result.boxes:

                        # Extract plate bounding box.
                        bbox = box.xyxy[0].cpu().tolist()

                        # Detection confidence.
                        plate_confidence = float(
                            box.conf[0].item()
                        )

                        # Crop number plate.
                        plate_image = crop_number_plate(
                            frame2,
                            bbox
                        )

                        if plate_image is None:
                            continue

                        # Run OCR.
                        ocr_result = ocr_reader.read_plate(
                            plate_image
                        )

                        x1, y1, x2, y2 = map(int, bbox)

                        # Draw number plate bounding box.
                        cv2.rectangle(
                            display2,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        if ocr_result is not None:

                            plate_number = ocr_result["plate_number"]

                            ocr_confidence = ocr_result["confidence"]

                            print(
                                f"Plate: {plate_number} | "
                                f"Detection: {plate_confidence:.2f} | "
                                f"OCR: {ocr_confidence:.2f}"
                            )

                            # Display recognized number.
                            cv2.putText(
                                display2,
                                plate_number,
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2
                            )

                        else:

                            cv2.putText(
                                display2,
                                "Plate detected - OCR failed",
                                (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 0, 255),
                                2
                            )
                window_name = "CAMERA 2 - BIKE TRACKING AND PLATE OCR"
                
                # 1. Create a resizable window
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

                # 2. Set the window size (width, height)
                cv2.resizeWindow(window_name, 720, 480)

                # Display Camera 2.
                cv2.imshow(
                    window_name,
                    display2
                )

            # ======================================
            # 6. CHECK VIDEO COMPLETION
            # ======================================

            if (
                camera1.ended
                and camera2.ended
                and camera1_data is None
                and camera2_data is None
            ):

                print("\nBoth videos completed.")

                break

            # Press Q to exit.
            if cv2.waitKey(1) & 0xFF == ord("q"):

                print("\nExit requested.")

                break

            # Avoid unnecessary CPU usage.
            if camera1_data is None and camera2_data is None:

                time.sleep(0.005)

    except Exception as error:

        print(f"\nApplication error: {error}")

    finally:

        # ==========================================
        # 7. RELEASE CAMERA RESOURCES
        # ==========================================

        if camera1 is not None:

            camera1.stop()

        if camera2 is not None:

            camera2.stop()

        cv2.destroyAllWindows()

        print("\nTraffic Monitoring System stopped.")


if __name__ == "__main__":

    main()