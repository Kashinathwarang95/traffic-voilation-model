class VehicleTracker:

    def __init__(self, vehicle_model, confidence=0.45):
        # Reuse the existing YOLO model.
        self.model = vehicle_model
        self.confidence = confidence

    def track(self, frame):

        # Class 0 = Bike
        results = self.model.track(
            source=frame,
            persist=True,
            conf=self.confidence,
            classes=[0],
            tracker="bytetrack.yaml",
            verbose=False,
            imgsz=448
        )

        return results