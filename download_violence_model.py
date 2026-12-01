
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

print("Downloading pretrained violence detection model...")

try:
    downloaded_file = hf_hub_download(
        repo_id="visionlab-ai/school-violence-detection-models",
        filename="final/final_x3d_realtime.pt"
    )

    destination = Path(
        "models/violence_detection/model/final_x3d_realtime.pt"
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(downloaded_file, destination)

    print("\nModel downloaded successfully!")
    print("Saved location:", destination)
    print(
        "File size:",
        round(destination.stat().st_size / (1024 * 1024), 2),
        "MB"
    )

except Exception as error:
    print("\nDownload failed:")
    print(error)
