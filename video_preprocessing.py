
import cv2
import numpy as np
import torch
from collections import deque


class VideoPreprocessor:

    def __init__(self, sequence_length=16, image_size=224):

        self.sequence_length = sequence_length
        self.image_size = image_size

        # Store the most recent 16 video frames
        self.frames = deque(maxlen=sequence_length)

    def add_frame(self, frame):

        # Convert OpenCV BGR image to RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize frame to X3D input dimensions
        frame = cv2.resize(
            frame,
            (self.image_size, self.image_size)
        )

        # Store frame
        self.frames.append(frame)

        # Return None until 16 frames are collected
        if len(self.frames) < self.sequence_length:
            return None

        # Convert frames into a NumPy array
        video = np.stack(list(self.frames))

        # Convert to float tensor with values between 0 and 1
        video = torch.from_numpy(video).float() / 255.0

        # Change shape:
        # (Frames, Height, Width, Channels)
        # to:
        # (Batch, Channels, Frames, Height, Width)
        video = video.permute(3, 0, 1, 2).unsqueeze(0)

        # Apply the same normalization used in the inference test
        mean = torch.tensor([0.45, 0.45, 0.45]).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.225, 0.225, 0.225]).view(1, 3, 1, 1, 1)

        video = (video - mean) / std

        return video

    def reset(self):
        self.frames.clear()

    def is_ready(self):
        return len(self.frames) == self.sequence_length
