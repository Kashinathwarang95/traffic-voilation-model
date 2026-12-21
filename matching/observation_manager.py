class ObservationManager:

    def __init__(self, max_age=10.0):

        self.max_age = max_age

        self.observations = []

    def add_observation(
        self,
        plate_number,
        confidence,
        tracking_id,
        timestamp,
        frame_id,
        detection_confidence,
        plate_bbox,
        bike_bbox,
        plate_image_path,
        status
    ):

        observation = {

            "plate_number": plate_number,

            "confidence": float(confidence),

            "tracking_id": tracking_id,

            "timestamp": float(timestamp),

            "frame_id": frame_id,

            "detection_confidence": float(
                detection_confidence
            ),

            "plate_bbox": plate_bbox,

            "bike_bbox": bike_bbox,

            "plate_image_path": str(
                plate_image_path
            ),

            "status": status,

            "used": False

        }

        self.observations.append(observation)

        return observation

    def get_observations(self, current_timestamp):

        self.observations = [

            obs for obs in self.observations

            if (
                current_timestamp -
                obs["timestamp"]
            ) <= self.max_age

        ]

        return list(self.observations)

    def clear(self):

        self.observations.clear()