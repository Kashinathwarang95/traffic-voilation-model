from ultralytics import YOLO


class PlateDetector:

    PLATE_CLASS = 5

    def __init__(self, model_path, confidence=0.40):
        """
        Initialize the existing YOLO model for number-plate detection.
        """

        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame):
        """
        Detect number plates in the camera frame.
        """

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            classes=[self.PLATE_CLASS],
            verbose=False
        )

        return results