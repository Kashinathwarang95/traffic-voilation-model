import easyocr
import cv2


class OCRReader:

    def __init__(self):
        """
        Initialize EasyOCR for Indian number plates.
        """

        self.reader = easyocr.Reader(
            ['en'],
            gpu=False
        )

    def read_plate(self, plate_image):
        """
        Extract registration number from a cropped plate.
        """

        if plate_image is None or plate_image.size == 0:
            return None

        # Convert image to grayscale.
        gray = cv2.cvtColor(
            plate_image,
            cv2.COLOR_BGR2GRAY
        )

        # Read text from the number plate.
        results = self.reader.readtext(
            gray,
            detail=1,
            paragraph=False
        )

        if not results:
            return None

        # Select the text with the highest confidence.
        best_result = max(
            results,
            key=lambda item: item[2]
        )

        plate_number = best_result[1]
        confidence = float(best_result[2])

        return {
            "plate_number": plate_number,
            "confidence": confidence
        }