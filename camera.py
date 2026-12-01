
import cv2


def start_camera():

    # Connect to the laptop's built-in webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Unable to access webcam.")
        return

    print("Webcam started successfully!")
    print("Press Q to stop the camera.")

    try:
        while True:

            # Capture a video frame
            success, frame = camera.read()

            if not success:
                print("ERROR: Unable to capture frame.")
                break

            # Resize frame for efficient processing
            frame = cv2.resize(frame, (640, 360))

            # Display camera status
            cv2.putText(
                frame,
                "WEBCAM ACTIVE",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display live video
            cv2.imshow(
                "AI Webcam Violence Detection",
                frame
            )

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Release webcam and close windows
        camera.release()
        cv2.destroyAllWindows()
        print("Webcam stopped successfully.")


if __name__ == "__main__":
    start_camera()
