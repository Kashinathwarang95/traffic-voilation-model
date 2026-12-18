from ultralytics import YOLO


class ViolationDetector:

    def __init__(self, model_path, confidence=0.40):
        """
        Load the existing trained traffic violation model.
        """

        self.model = YOLO(model_path)
        self.confidence = confidence

        # Get class names from the trained model.
        self.class_names = self.model.names

    def detect(self, frame):
        """
        Run existing YOLO model on a camera frame.
        """

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False,
            imgsz=640
        )

        return results