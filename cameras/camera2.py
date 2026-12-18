from cameras.base_camera import BaseCamera


class Camera2(BaseCamera):
    """
    Camera 2 is dedicated to number plate recognition.

    It inherits the video capturing functionality
    from the BaseCamera class.
    """

    def __init__(self, source):

        # Initialize the parent BaseCamera class
        super().__init__(
            camera_id="CAMERA_2_NUMBER_PLATE",
            source=source,
            queue_size=2
        )