import cv2
import time
import queue
import threading


class BaseCamera:
    """
    BaseCamera handles video capture for both cameras.

    Responsibilities:
    1. Open a video source.
    2. Capture frames continuously.
    3. Store frames in a separate queue.
    4. Maintain frame timestamps.
    5. Allow the main application to retrieve frames.
    """

    def __init__(self, camera_id, source, queue_size=2):

        # Unique identification for each camera
        self.camera_id = camera_id

        # Video file path or USB camera index
        # Example: "videos/camera1.mp4" or 0
        self.source = source

        # Maximum number of frames stored in the queue
        self.queue_size = queue_size

        # Each camera gets its own independent frame queue
        self.frame_queue = queue.Queue(
            maxsize=self.queue_size
        )

        # OpenCV video capture object
        self.capture = None

        # Thread responsible for continuous frame capture
        self.thread = None

        # Controls the execution of the capture thread
        self.running = False

        # Indicates whether the video has ended
        self.ended = False

        # Counts the captured frames
        self.frame_count = 0

        # Store video FPS and dimensions
        self.fps = 0
        self.width = 0
        self.height = 0

    def start(self):
        """
        Opens the video source and starts the capture thread.
        """

        # Open the camera or recorded video
        self.capture = cv2.VideoCapture(self.source)

        # Check whether the video source opened successfully
        if not self.capture.isOpened():

            raise RuntimeError(
                f"Unable to open {self.camera_id}: {self.source}"
            )

        # Read video properties
        self.fps = self.capture.get(
            cv2.CAP_PROP_FPS
        )

        self.width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        # Set camera running status
        self.running = True
        self.ended = False

        # Create a separate capture thread
        self.thread = threading.Thread(
            target=self.update,
            name=f"{self.camera_id}_CAPTURE_THREAD",
            daemon=True
        )

        # Start capturing frames
        self.thread.start()

        print(
            f"{self.camera_id} started | "
            f"Resolution: {self.width}x{self.height} | "
            f"FPS: {self.fps}"
        )

        return self

    def update(self):
        """
        Continuously captures frames in a separate thread.
        """

        while self.running:

            # Read one frame from the video source
            ret, frame = self.capture.read()

            # Stop when the video ends or frame capture fails
            if not ret:
                self.ended = True
                break

            # Increase frame counter
            self.frame_count += 1

            # Record the frame's video timestamp.
            # Useful when matching two recorded videos.
            video_timestamp = (
                self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            )

            # Record host monotonic time when frame was retrieved.
            # Useful for live processing and measuring latency.
            capture_timestamp = time.monotonic()

            # Package frame and metadata together
            frame_data = {
                "camera_id": self.camera_id,
                "frame_id": self.frame_count,
                "video_timestamp": video_timestamp,
                "capture_timestamp": capture_timestamp,
                "frame": frame
            }

            # If queue is full, discard the oldest frame
            # so that recent frames remain available.
            if self.frame_queue.full():

                try:
                    self.frame_queue.get_nowait()

                except queue.Empty:
                    pass

            # Add the latest frame to the queue
            self.frame_queue.put_nowait(frame_data)

        # Capture loop has ended
        self.running = False

    def read(self):
        """
        Retrieves the latest available frame.

        Returns:
            Dictionary containing frame and metadata,
            or None if no frame is available.
        """

        latest_frame = None

        # Drain the queue and retain the newest frame
        while True:

            try:
                latest_frame = self.frame_queue.get_nowait()

            except queue.Empty:
                break

        return latest_frame

    def stop(self):
        """
        Stops the capture thread and releases camera resources.
        """

        self.running = False

        # Wait for the capture thread to finish
        if self.thread is not None:

            self.thread.join(timeout=3)

        # Release the video source
        if self.capture is not None:

            self.capture.release()

        print(f"{self.camera_id} stopped.")