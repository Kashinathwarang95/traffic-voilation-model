class ObservationManager:

    def __init__(self, max_age=10.0):

        self.max_age = max_age

        self.observations = []

    # --------------------------------------------------
    # ADD PLATE OBSERVATION
    # --------------------------------------------------

    def add_observation(
        self,
        plate_number,
        confidence,
        tracking_id,
        timestamp,
        frame_id,
        detection_confidence,
        plate_bbox,
        bike_bbox=None,
        plate_image_path=None,
        status="PARTIAL",
        association_id=None
    ):

        observation = {

            "plate_number": str(
                plate_number
            ).strip().upper(),

            "confidence": float(confidence),

            "tracking_id": tracking_id,

            "timestamp": float(timestamp),

            "frame_id": frame_id,

            "detection_confidence": float(
                detection_confidence
            ),

            "plate_bbox": plate_bbox,

            "bike_bbox": bike_bbox,

            "plate_image_path": plate_image_path,

            "status": status,

            "association_id": association_id,

            "used": False

        }

        self.observations.append(observation)

        return observation

    # --------------------------------------------------
    # GET OBSERVATIONS
    # --------------------------------------------------

    def get_observations(self, current_timestamp):

        current_timestamp = float(current_timestamp)

        self.remove_old_observations(
            current_timestamp
        )

        return self.observations

    # --------------------------------------------------
    # REMOVE OLD OBSERVATIONS
    # --------------------------------------------------

    def remove_old_observations(self, current_timestamp):

        self.observations = [

            observation

            for observation in self.observations

            if (
                current_timestamp
                - observation["timestamp"]
            ) <= self.max_age

        ]

    # --------------------------------------------------
    # CLEAR OBSERVATIONS
    # --------------------------------------------------

    def clear(self):

        self.observations.clear()

    # --------------------------------------------------
    # GET COUNT
    # --------------------------------------------------

    def count(self):

        return len(self.observations)