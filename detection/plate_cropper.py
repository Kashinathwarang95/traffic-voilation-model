def crop_number_plate(frame, bbox):
    """
    Crop a detected number plate from the original frame.

    Args:
        frame: Original Camera 2 frame.
        bbox: Bounding box coordinates (x1, y1, x2, y2).

    Returns:
        Cropped number-plate image.

        - bbox contains the plate's coordinates.
- We restrict coordinates to the frame boundaries.
- frame[y1:y2, x1:x2] extracts the number plate.
- The cropped image will be passed to OCR in a later step.
    """

    # Extract bounding-box coordinates.
    x1, y1, x2, y2 = map(int, bbox)

    # Get frame dimensions.
    height, width = frame.shape[:2]

    # Keep coordinates within frame boundaries.
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)

    # Crop the number plate.
    plate_crop = frame[y1:y2, x1:x2]

    # Return None if the crop is empty.
    if plate_crop.size == 0:
        return None

    return plate_crop