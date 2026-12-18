class EventMatcher:

    def __init__(self, max_time_difference=2.0):
        """
        Initialize the event matcher.

        max_time_difference:
            Maximum allowed time difference between
            a violation and a plate observation.
        """

        self.max_time_difference = max_time_difference

    def calculate_time_difference(self, event, observation):
        """
        Calculate the time difference between two observations.
        """

        event_time = event["timestamp"]
        observation_time = observation["timestamp"]

        return abs(event_time - observation_time)

    def match(self, event, observations):
        """
        Find a possible number-plate observation
        for a violation event.
        """

        candidates = []

        for observation in observations:

            time_difference = self.calculate_time_difference(
                event,
                observation
            )

            if time_difference <= self.max_time_difference:
                candidates.append(observation)

        # No suitable observation found.
        if not candidates:
            event["matching_status"] = "PENDING"
            return event

        # Do not assign a plate if multiple candidates exist.
        if len(candidates) > 1:
            event["matching_status"] = "AMBIGUOUS"
            return event

        # Assign the plate when exactly one candidate exists.
        best_match = candidates[0]

        event["plate_number"] = best_match["plate_number"]
        event["plate_confidence"] = best_match["confidence"]
        event["matching_status"] = "MATCHED"

        return event