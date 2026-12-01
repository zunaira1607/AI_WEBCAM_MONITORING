
import cv2
import time
import threading
import torch

from video_preprocessing import VideoPreprocessor
from violence_detection import ViolenceDetector
from alerts import AlertManager


class LiveDetection:

    def __init__(self):

        torch.set_num_threads(2)

        self.preprocessor = VideoPreprocessor(
            sequence_length=16,
            image_size=224
        )

        self.detector = ViolenceDetector(threshold=0.40)
        self.alert_manager = AlertManager(
    log_path="data/events.csv",
    cooldown_seconds=30
)

        self.camera = cv2.VideoCapture(0)

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_result = None

        self.running = False
        self.analysis_running = False

    def prediction_worker(self):

        while self.running:

            with self.lock:

                frame = self.latest_frame

                if frame is not None:
                    frame = frame.copy()

            if frame is None:
                time.sleep(0.01)
                continue

            video_tensor = self.preprocessor.add_frame(frame)

            if video_tensor is None:
                continue

            if self.analysis_running:
                continue

            self.analysis_running = True

            try:

                result = self.detector.predict(video_tensor)

                with self.lock:
                      self.latest_result = result

# Process the prediction through the alert manager
                self.alert_manager.process_result(result)

                print("\nAI Analysis:")
                print("Prediction:", result["prediction"])
                print("Violence:", result["violence_score"], "%")
                print("Non-Violence:", result["non_violence_score"], "%")
                print("Potential violence:", result["potential_violence"])

            except Exception as error:

                print("Prediction error:", error)

            finally:

                self.analysis_running = False

    def start(self):

        if not self.camera.isOpened():
            print("ERROR: Webcam unavailable.")
            return

        self.running = True

        worker = threading.Thread(
            target=self.prediction_worker,
            daemon=True
        )

        worker.start()

        print("Smooth live detection started.")
        print("Press Q to stop.")

        try:

            while self.running:

                success, frame = self.camera.read()

                if not success:
                    print("Camera frame error.")
                    break

                with self.lock:

                    self.latest_frame = frame.copy()
                    result = self.latest_result

                # Display status
                cv2.putText(
                    frame,
                    "WEBCAM ACTIVE",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                if result is None:

                    status = "COLLECTING FRAMES"
                    violence_score = 0.0
                    non_violence_score = 0.0

                else:

                    violence_score = result["violence_score"]
                    non_violence_score = result["non_violence_score"]

                    if result["potential_violence"]:
                        status = "POTENTIAL VIOLENCE FLAG"
                    else:
                        status = "NO VIOLENCE FLAGGED"

                status_color = (
                    (0, 0, 255)
                    if result is not None and result["potential_violence"]
                    else (0, 255, 0)
                )

                cv2.putText(
                    frame,
                    status,
                    (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    status_color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Violence: {violence_score:.2f}%",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Non-Violence: {non_violence_score:.2f}%",
                    (15, 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                if self.analysis_running:
                    analysis_status = "AI ANALYZING..."
                else:
                    analysis_status = "AI READY"

                cv2.putText(
                    frame,
                    analysis_status,
                    (15, 165),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.imshow(
                    "AI Webcam Violence Detection",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:

            self.running = False

            worker.join(timeout=5)

            self.camera.release()
            cv2.destroyAllWindows()

            print("\nWebcam stopped.")
            print("Camera released successfully.")


if __name__ == "__main__":

    app = LiveDetection()
    app.start()
