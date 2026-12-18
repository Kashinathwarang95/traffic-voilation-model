"""
The updated module will:
- Store the recognized plate number.
- Store OCR and YOLO confidence.
- Store Camera 2 tracking ID.
- Store video timestamp and frame ID.
- Retain recent observations for matching.
- Remove expired observations automatically.
- Avoid duplicate observations of the same plate within a short interval.

"""

import time
import threading


class ObservationManager:
    """
    Maintains recent number-plate observations from Camera 2.
    """

    def __init__(self, max_age=5.0, duplicate_window=0.5):

        self.observations = []
        self.max_age = max_age
        self.duplicate_window = duplicate_window
        self.lock = threading.Lock()

    def add_observation(
        self,
        plate_number,
        confidence,
        tracking_id,
        timestamp=None,
        frame_id=None,
        detection_confidence=None,
        bbox=None,
        plate_image_path=None
    ):
        """
        Store a number-plate observation.
        """

        if not plate_number:
            return None

        if timestamp is None:
            timestamp = time.time()

        observation = {
            "plate_number": str(plate_number).strip().upper(),
            "confidence": float(confidence),
            "tracking_id": tracking_id,
            "timestamp": float(timestamp),
            "frame_id": frame_id,
            "detection_confidence": (
                float(detection_confidence)
                if detection_confidence is not None
                else None
            ),
            "bbox": bbox,
            "plate_image_path": plate_image_path
        }

        with self.lock:

            # Remove expired observations.
            self._remove_expired(timestamp)

            # Avoid repeatedly storing the same plate
            # from the same track within a short interval.
            for existing in reversed(self.observations):

                same_plate = (
                    existing["plate_number"]
                    == observation["plate_number"]
                )

                same_track = (
                    existing["tracking_id"]
                    == observation["tracking_id"]
                )

                close_in_time = (
                    abs(
                        observation["timestamp"]
                        - existing["timestamp"]
                    )
                    <= self.duplicate_window
                )

                if same_plate and same_track and close_in_time:
                    return existing

            self.observations.append(observation)

        return observation

    def _remove_expired(self, current_timestamp):
        """
        Remove observations older than max_age.
        """

        self.observations = [
            observation
            for observation in self.observations
            if (
                current_timestamp - observation["timestamp"]
                <= self.max_age
            )
        ]

    def get_observations(self, current_timestamp=None):
        """
        Return recent observations.
        """

        if current_timestamp is None:
            current_timestamp = time.time()

        with self.lock:

            self._remove_expired(current_timestamp)

            return list(self.observations)

    def clear(self):
        """
        Clear all stored observations.
        """

        with self.lock:
            self.observations.clear()