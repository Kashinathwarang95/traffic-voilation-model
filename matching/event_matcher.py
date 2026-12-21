from collections import defaultdict


class EventMatcher:

    def __init__(
        self,
        max_time_difference=0.50,
        min_ocr_confidence=0.70,
        min_iou=0.15,
        min_score=0.70,
        min_support_frames=2,
        ambiguity_margin=0.12
    ):

        self.max_time_difference = max_time_difference
        self.min_ocr_confidence = min_ocr_confidence
        self.min_iou = min_iou
        self.min_score = min_score
        self.min_support_frames = min_support_frames
        self.ambiguity_margin = ambiguity_margin

    # --------------------------------------------------
    # VALIDATE PLATE OBSERVATION
    # --------------------------------------------------

    def valid_observation(self, observation):

        if observation.get("used", False):
            return False

        if observation.get("status") != "VALID":
            return False

        if observation.get("tracking_id") is None:
            return False

        if observation.get("confidence", 0) < self.min_ocr_confidence:
            return False

        if not observation.get("plate_number"):
            return False

        return True

    # --------------------------------------------------
    # MATCH EVENT
    # --------------------------------------------------

    def match(self, event, observations):

        event_timestamp = float(event["timestamp"])

        # Without a validated cross-camera identity,
        # timestamp proximity alone cannot prove a match.
        candidates = defaultdict(list)

        for observation in observations:

            if not self.valid_observation(observation):
                continue

            observation_timestamp = float(
                observation["timestamp"]
            )

            time_difference = abs(
                event_timestamp - observation_timestamp
            )

            if time_difference > self.max_time_difference:
                continue

            # This field must come from a separately validated
            # cross-camera vehicle association process.
            event_association_id = event.get(
                "association_id"
            )

            observation_association_id = observation.get(
                "association_id"
            )

            if (
                event_association_id is None
                or observation_association_id is None
            ):
                continue

            if (
                event_association_id
                != observation_association_id
            ):
                continue

            track_id = observation["tracking_id"]

            candidates[track_id].append(observation)

        if not candidates:

            event["matching_status"] = "PENDING"

            return event

        # --------------------------------------------------
        # GROUP OBSERVATIONS BY PLATE NUMBER
        # --------------------------------------------------

        plate_candidates = []

        for track_id, track_observations in candidates.items():

            plate_groups = defaultdict(list)

            for observation in track_observations:

                plate = observation["plate_number"]

                plate_groups[plate].append(observation)

            for plate_number, plate_observations in plate_groups.items():

                if len(plate_observations) < self.min_support_frames:
                    continue

                average_confidence = sum(
                    item["confidence"]
                    for item in plate_observations
                ) / len(plate_observations)

                score = (
                    0.70 * average_confidence
                    + 0.30 * min(
                        1.0,
                        len(plate_observations) / 3
                    )
                )

                plate_candidates.append({

                    "tracking_id": track_id,

                    "plate_number": plate_number,

                    "observations": plate_observations,

                    "score": score,

                    "confidence": average_confidence,

                    "support_count": len(plate_observations)

                })

        if not plate_candidates:

            event["matching_status"] = "PENDING"

            return event

        plate_candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        best = plate_candidates[0]

        if best["score"] < self.min_score:

            event["matching_status"] = "PENDING_LOW_SCORE"

            return event

        # --------------------------------------------------
        # AMBIGUITY CHECK
        # --------------------------------------------------

        if len(plate_candidates) > 1:

            second = plate_candidates[1]

            difference = (
                best["score"] - second["score"]
            )

            if difference < self.ambiguity_margin:

                event["matching_status"] = "AMBIGUOUS"

                return event

        # --------------------------------------------------
        # SELECT BEST IMAGE
        # --------------------------------------------------

        best_observation = max(
            best["observations"],
            key=lambda item: item["confidence"]
        )

        event["plate_number"] = best["plate_number"]

        event["plate_confidence"] = round(
            best["confidence"],
            3
        )

        event["camera2_tracking_id"] = best["tracking_id"]

        event["matching_score"] = round(
            best["score"],
            3
        )

        event["support_frames"] = best["support_count"]

        event["plate_image"] = best_observation.get(
            "plate_image_path"
        )

        event["matching_status"] = "MATCHED"

        # Mark observations as used.
        for observation in best["observations"]:

            observation["used"] = True

        return event