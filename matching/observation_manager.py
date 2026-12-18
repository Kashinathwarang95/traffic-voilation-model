"""
This module will store number-plate observations 
detected by Camera 2 so that the event matcher can compare them with Camera 1 violation events.
"""

import time


class ObservationManager:

    def __init__(self, max_age=5.0):
        """
        Store recent number-plate observations.

        max_age: How long an observation remains available (seconds).
        
        - add_observation() stores a detected plate and its tracking ID.
        - get_observations() returns recent observations.
        - max_age=5.0 keeps observations for up to five seconds.
        - clear() removes stored observations.
        
        """

        self.observations = []
        self.max_age = max_age

    def add_observation(self, plate_number, confidence, tracking_id, timestamp=None):
        """
        Add a new number-plate observation.
        """

        if timestamp is None:
            timestamp = time.time()

        observation = {
            "plate_number": plate_number,
            "confidence": float(confidence),
            "tracking_id": tracking_id,
            "timestamp": timestamp
        }

        self.observations.append(observation)

        return observation

    def get_observations(self):
        """
        Return recent observations and remove expired ones.
        """

        current_time = time.time()

        self.observations = [
            observation
            for observation in self.observations
            if current_time - observation["timestamp"] <= self.max_age
        ]

        return self.observations

    def clear(self):
        """
        Remove all stored observations.
        """

        self.observations.clear()