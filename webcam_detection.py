
import cv2
import time
from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam started! Press Q to quit.")

fps_values = []

try:
    while True:
        start_time = time.time()

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        # Object detection
        results = model.predict(
            source=frame,
            conf=0.5,
            verbose=False
        )

        # Draw bounding boxes
        annotated_frame = results[0].plot()

        # Calculate FPS
        elapsed_time = time.time() - start_time
        fps = 1 / elapsed_time if elapsed_time > 0 else 0

        fps_values.append(fps)
        average_fps = sum(fps_values) / len(fps_values)

        # Display FPS
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display object count
        object_count = len(results[0].boxes)

        cv2.putText(
            annotated_frame,
            f"Objects: {object_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "YOLO Smart Object Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

    if fps_values:
        print("Average FPS:", round(average_fps, 2))

    print("Webcam closed.")
