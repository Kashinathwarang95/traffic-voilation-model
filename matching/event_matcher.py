"""
The matcher will:
1. Filter observations using the timestamp window.
2. Reject observations with insufficient OCR confidence.
3. Rank candidates by timestamp proximity and OCR confidence.
4. Reject ambiguous matches.
5. Assign the plate only when the evidence supports a unique candidate.
Important: This is still temporal matching, not verified cross-camera identity matching. We'll add vehicle association after integrating the tracking information.

"""

class EventMatcher:
    """
    Matches Camera 1 violation events with Camera 2
    number-plate observations.
    """

    def __init__(
        self,
        max_time_difference=2.0,
        min_ocr_confidence=0.70,
        ambiguity_margin=0.15
    ):

        self.max_time_difference = max_time_difference
        self.min_ocr_confidence = min_ocr_confidence
        self.ambiguity_margin = ambiguity_margin

    def calculate_time_difference(self, event, observation):

        return abs(
            float(event["timestamp"])
            - float(observation["timestamp"])
        )

    def match(self, event, observations):

        candidates = []

        for observation in observations:

            time_difference = self.calculate_time_difference(
                event,
                observation
            )

            if time_difference > self.max_time_difference:
                continue

            if observation["confidence"] < self.min_ocr_confidence:
                continue

            # Higher score means a better temporal/confidence candidate.
            time_score = 1.0 - (
                time_difference / self.max_time_difference
            )

            confidence_score = observation["confidence"]

            score = (
                0.60 * time_score
                + 0.40 * confidence_score
            )

            candidates.append({
                "observation": observation,
                "score": score,
                "time_difference": time_difference
            })

        if not candidates:

            event["matching_status"] = "PENDING"
            return event

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        best = candidates[0]

        # Reject competing candidates with similar scores.
        if len(candidates) > 1:

            second_best = candidates[1]

            if (
                best["score"] - second_best["score"]
                < self.ambiguity_margin
            ):

                event["matching_status"] = "AMBIGUOUS"
                return event

        observation = best["observation"]

        event["plate_number"] = observation["plate_number"]

        event["plate_confidence"] = observation["confidence"]

        event["camera2_tracking_id"] = observation["tracking_id"]

        event["matching_status"] = "MATCHED"

        event["matching_score"] = best["score"]

        return event