import cv2


def resize_frame(frame, width=None, height=None):
    """
    Resize a frame while maintaining its original aspect ratio.

    Args:
        frame: Input image/frame.
        width: Desired width.
        height: Desired height.

    Returns:
        Resized frame.
    """

    original_height, original_width = frame.shape[:2]

    # Calculate the new dimensions using the requested width.
    if width is not None:
        ratio = width / original_width
        new_width = width
        new_height = int(original_height * ratio)

    # Calculate the new dimensions using the requested height.
    elif height is not None:
        ratio = height / original_height
        new_height = height
        new_width = int(original_width * ratio)

    # If neither dimension is provided, return the original frame.
    else:
        return frame

    return cv2.resize(frame, (new_width, new_height))


def draw_box(frame, bbox, label="", confidence=None):
    """
    Draw a bounding box and label on a frame.

    Args:
        frame: Input image/frame.
        bbox: Bounding box coordinates (x1, y1, x2, y2).
        label: Object or violation name.
        confidence: Detection confidence score.

    Returns:
        Frame with bounding box and label.
    """

    x1, y1, x2, y2 = map(int, bbox)

    # Draw the bounding box.
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Add confidence to the label if provided.
    if confidence is not None:
        label = f"{label} {confidence:.2f}"

    # Draw the label above the bounding box.
    if label:
        cv2.putText(
            frame,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return frame