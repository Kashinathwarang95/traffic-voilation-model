from cameras.base_camera import BaseCamera


class Camera1(BaseCamera):
    """
    Camera 1 is dedicated to traffic violation detection.

    It inherits video capturing functionality 
    from BaseCamera.

    - camera_id: Unique identification of Camera 1.
- source: Video file path or USB camera index.
- queue_size: Maximum number of frames stored in the queue.
    """

    def __init__(self, source):

        # Initialize the parent BaseCamera class
        super().__init__(
            camera_id="CAMERA_1_VIOLATION",
            source=source,
            queue_size=2
        )