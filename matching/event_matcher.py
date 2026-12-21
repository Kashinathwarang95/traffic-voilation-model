from collections import defaultdict
from difflib import SequenceMatcher
import math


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

    # --------------------------------------
    # 1. IOU
    # --------------------------------------

    def calculate_iou(self, box1, box2):

        if box1 is None or box2 is None:
            return 0.0

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])

        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        area1 = (
            max(0, box1[2] - box1[0]) *
            max(0, box1[3] - box1[1])
        )

        area2 = (
            max(0, box2[2] - box2[0]) *
            max(0, box2[3] - box2[1])
        )

        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # --------------------------------------
    # 2. CENTRE DISTANCE
    # --------------------------------------

    def calculate_center_distance(self, box1, box2):

        cx1 = (box1[0] + box1[2]) / 2
        cy1 = (box1[1] + box1[3]) / 2

        cx2 = (box2[0] + box2[2]) / 2
        cy2 = (box2[1] + box2[3]) / 2

        distance = math.sqrt(
            (cx1 - cx2) ** 2 +
            (cy1 - cy2) ** 2
        )

        diagonal = math.sqrt(
            (box1[2] - box1[0]) ** 2 +
            (box1[3] - box1[1]) ** 2
        )

        if diagonal <= 0:
            return 1.0

        return distance / diagonal

    # --------------------------------------
    # 3. BOUNDING BOX SCALE SIMILARITY
    # --------------------------------------

    def calculate_scale_similarity(self, box1, box2):

        width1 = max(1, box1[2] - box1[0])
        height1 = max(1, box1[3] - box1[1])

        width2 = max(1, box2[2] - box2[0])
        height2 = max(1, box2[3] - box2[1])

        width_ratio = min(width1, width2) / max(width1, width2)

        height_ratio = min(height1, height2) / max(height1, height2)

        return (width_ratio + height_ratio) / 2

    # --------------------------------------
    # 4. OCR TEXT SIMILARITY
    # --------------------------------------

    def text_similarity(self, text1, text2):

        text1 = "".join(
            c for c in text1.upper() if c.isalnum()
        )

        text2 = "".join(
            c for c in text2.upper() if c.isalnum()
        )

        return SequenceMatcher(
            None,
            text1,
            text2
        ).ratio()

    # --------------------------------------
    # 5. INDIVIDUAL OBSERVATION SCORE
    # --------------------------------------

    def calculate_candidate_score(self, event, observation):

        event_bbox = event.get("bike_bbox")
        observation_bbox = observation.get("bike_bbox")

        if event_bbox is None or observation_bbox is None:
            return None

        time_difference = abs(
            event["timestamp"] -
            observation["timestamp"]
        )

        if time_difference > self.max_time_difference:
            return None

        iou = self.calculate_iou(
            event_bbox,
            observation_bbox
        )

        center_distance = self.calculate_center_distance(
            event_bbox,
            observation_bbox
        )

        scale_similarity = self.calculate_scale_similarity(
            event_bbox,
            observation_bbox
        )

        if iou < self.min_iou:
            return None

        # Reject candidates whose centres are too far apart.
        if center_distance > 0.50:
            return None

        time_score = max(
            0.0,
            1 - time_difference / self.max_time_difference
        )

        center_score = max(
            0.0,
            1 - center_distance / 0.50
        )

        ocr_score = min(
            1.0,
            observation["confidence"]
        )

        score = (
            0.25 * time_score +
            0.30 * iou +
            0.20 * center_score +
            0.10 * scale_similarity +
            0.15 * ocr_score
        )

        return {
            "score": score,
            "iou": iou,
            "center_distance": center_distance,
            "scale_similarity": scale_similarity,
            "time_difference": time_difference,
            "observation": observation
        }

    # --------------------------------------
    # 6. MULTI-FRAME MATCHING
    # --------------------------------------

    def match(self, event, observations):

        event_bbox = event.get("bike_bbox")

        if event_bbox is None:

            event["matching_status"] = "PENDING_NO_BIKE"

            return event

        # Group observations by Camera 2 tracking ID.
        track_groups = defaultdict(list)

        for observation in observations:

            if observation["used"]:
                continue

            if observation["tracking_id"] is None:
                continue

            if observation["status"] != "VALID":
                continue

            if observation["confidence"] < self.min_ocr_confidence:
                continue

            result = self.calculate_candidate_score(
                event,
                observation
            )

            if result is None:
                continue

            track_id = observation["tracking_id"]

            track_groups[track_id].append(result)

        candidates = []

        for track_id, results in track_groups.items():

            if len(results) < self.min_support_frames:
                continue

            # Sort by observation timestamp.
            results.sort(
                key=lambda x: x["observation"]["timestamp"]
            )

            # Find the most consistently read plate.
            plate_groups = defaultdict(list)

            for result in results:

                plate = result["observation"]["plate_number"]

                plate_groups[plate].append(result)

            for plate_number, plate_results in plate_groups.items():

                if len(plate_results) < self.min_support_frames:
                    continue

                average_score = sum(
                    item["score"]
                    for item in plate_results
                ) / len(plate_results)

                average_iou = sum(
                    item["iou"]
                    for item in plate_results
                ) / len(plate_results)

                average_confidence = sum(
                    item["observation"]["confidence"]
                    for item in plate_results
                ) / len(plate_results)

                support_score = min(
                    1.0,
                    len(plate_results) / 3
                )

                final_score = (
                    0.75 * average_score +
                    0.25 * support_score
                )

                candidates.append({

                    "tracking_id": track_id,

                    "plate_number": plate_number,

                    "score": final_score,

                    "iou": average_iou,

                    "ocr_confidence": average_confidence,

                    "support_count": len(plate_results),

                    "results": plate_results

                })

        if not candidates:

            event["matching_status"] = "PENDING"

            return event

        candidates.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        best = candidates[0]

        if best["score"] < self.min_score:

            event["matching_status"] = "PENDING_LOW_SCORE"

            return event

        if len(candidates) > 1:

            second = candidates[1]

            difference = best["score"] - second["score"]

            if difference < self.ambiguity_margin:

                event["matching_status"] = "AMBIGUOUS"

                return event

        # Select the highest-confidence plate crop among
        # the supporting observations.
        best_observation_result = max(
            best["results"],
            key=lambda x: x["observation"]["confidence"]
        )

        best_observation = best_observation_result["observation"]

        # Mark all supporting observations as used.
        for result in best["results"]:

            result["observation"]["used"] = True

        event["plate_number"] = best["plate_number"]

        event["plate_confidence"] = round(
            best["ocr_confidence"],
            3
        )

        event["plate_image"] = (
            best_observation["plate_image_path"]
        )

        event["camera2_tracking_id"] = best["tracking_id"]

        event["matching_score"] = round(
            best["score"],
            3
        )

        event["matching_iou"] = round(
            best["iou"],
            3
        )

        event["support_frames"] = best["support_count"]

        event["matching_status"] = "MATCHED"

        return event