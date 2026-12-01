
import cv2
from ultralytics import YOLO


def run_person_detection():
    print("Loading YOLO model...")

    # Small YOLO model, suitable for CPU testing
    model = YOLO("yolov8n.pt")

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Unable to access webcam.")
        return

    print("Person detection started!")
    print("Press Q to stop.")

    frame_count = 0
    display_frame = None

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Unable to capture frame.")
                break

            frame = cv2.resize(frame, (640, 360))
            frame_count += 1

            # Run detection every 3 frames to reduce CPU load
            if frame_count % 3 == 0:
                results = model.predict(
                    frame,
                    classes=[0],       # Class 0 = person
                    conf=0.45,
                    imgsz=320,
                    device="cpu",
                    verbose=False
                )

                display_frame = results[0].plot()

            if display_frame is not None:
                cv2.imshow(
                    "AI Webcam - Person Detection",
                    display_frame
                )
            else:
                cv2.imshow(
                    "AI Webcam - Person Detection",
                    frame
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam stopped successfully.")


if __name__ == "__main__":
    run_person_detection()
