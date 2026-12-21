
from ultralytics import YOLO


class VehicleDetector:
    """
    Camera 2:
    Tracks bikes and detects number plates
    using the existing trained YOLO model.
    """

    BIKE_CLASS = 0
    PLATE_CLASS = 5

    def __init__(
        self,
        model_path,
        confidence=0.45,
        imgsz=640
    ):

        self.model = YOLO(model_path)

        self.confidence = confidence
        self.imgsz = imgsz

        print("[INFO] Vehicle detector initialized.")

    # --------------------------------------------------
    # TRACK BIKES
    # --------------------------------------------------

    def track_bikes(self, frame):

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[self.BIKE_CLASS],
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False
        )

        return results

    # --------------------------------------------------
    # DETECT NUMBER PLATES
    # --------------------------------------------------

    def detect_plates(
        self,
        frame,
        plate_confidence=0.40
    ):

        results = self.model.predict(
            source=frame,
            classes=[self.PLATE_CLASS],
            conf=plate_confidence,
            imgsz=self.imgsz,
            verbose=False
        )

        return results

    # --------------------------------------------------
    # RESET TRACKER
    # --------------------------------------------------

    def reset_tracker(self):

        self.model.predictor = None

        print("[INFO] Vehicle tracker reset.")
