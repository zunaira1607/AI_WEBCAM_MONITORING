
import torch
import numpy as np
from pathlib import Path

from sv_model import create_model


class ViolenceDetector:

    def __init__(self, threshold=0.40):

        self.threshold = threshold
        self.device = torch.device("cpu")

        self.model_path = Path(
            "models/violence_detection/model/final_x3d_realtime.pt"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        print("Loading X3D-M violence detection model...")

        # Create the same architecture used during model validation
        self.model = create_model(
            backbone="x3d_m",
            num_classes=2,
            pretrained=False
        )

        # Safely load the checkpoint
        safe_numpy_types = [
            np._core.multiarray.scalar,
            np.dtype,
            type(np.dtype(np.float32)),
            type(np.dtype(np.float64)),
            type(np.dtype(np.int32)),
            type(np.dtype(np.int64))
        ]

        with torch.serialization.safe_globals(safe_numpy_types):

            checkpoint = torch.load(
                self.model_path,
                map_location="cpu",
                weights_only=True
            )

        if "model" in checkpoint:
            state_dict = checkpoint["model"]

        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict, strict=True)

        self.model.to(self.device)
        self.model.eval()

        torch.set_num_threads(2)

        self.class_names = [
            "Non-Violence",
            "Violence"
        ]

        print("Violence detection model loaded successfully.")

    def predict(self, video_tensor):

        if video_tensor is None:
            return None

        if video_tensor.shape != (1, 3, 16, 224, 224):
            raise ValueError(
                "Invalid video tensor shape: "
                f"{tuple(video_tensor.shape)}"
            )

        video_tensor = video_tensor.to(self.device)

        with torch.inference_mode():

            outputs = self.model(video_tensor)

            probabilities = torch.softmax(outputs, dim=1)

        non_violence_score = probabilities[0][0].item()
        violence_score = probabilities[0][1].item()

        predicted_index = torch.argmax(
            probabilities,
            dim=1
        ).item()

        predicted_class = self.class_names[predicted_index]

        potential_violence = (
            violence_score >= self.threshold
        )

        return {
            "prediction": predicted_class,
            "non_violence_score": round(
                non_violence_score * 100, 2
            ),
            "violence_score": round(
                violence_score * 100, 2
            ),
            "potential_violence": potential_violence
        }


if __name__ == "__main__":

    detector = ViolenceDetector()

    print("\nViolence detector is ready.")
    print("Device:", detector.device)
    print("Threshold:", detector.threshold)
    print("Classes:", detector.class_names)
