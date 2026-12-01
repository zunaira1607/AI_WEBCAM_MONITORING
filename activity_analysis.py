
import cv2
import numpy as np


class ActivityAnalyzer:

    def __init__(self):
        self.previous_frame = None

    def analyze(self, frame):

        # Convert frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Reduce image noise
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.previous_frame is None:
            self.previous_frame = gray
            return "Initializing movement analysis", 0

        # Compare current frame with previous frame
        difference = cv2.absdiff(
            self.previous_frame, gray
        )

        # Identify areas with significant changes
        _, threshold = cv2.threshold(
            difference, 25, 255, cv2.THRESH_BINARY
        )

        # Calculate movement percentage
        movement = np.count_nonzero(threshold)
        total_pixels = threshold.size

        movement_percentage = (movement / total_pixels) * 100

        self.previous_frame = gray

        # Basic movement classification
        if movement_percentage < 1:
            activity = "Low movement"
        elif movement_percentage < 8:
            activity = "Moderate movement"
        else:
            activity = "High movement"

        return activity, movement_percentage
