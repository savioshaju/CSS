

from ultralytics import YOLO
import cv2

# Load your trained model (replace with your model’s path)
model = YOLO(r"D:\Savio Shaju\infosys\SafetyEye\yolov8_ppe_detection\models\best_model\best.pt")

# Open your laptop camera (0 = default webcam)
cap = cv2.VideoCapture(0)

# Optional: Set camera resolution (can improve performance)
cap.set(3, 1280)  # width
cap.set(4, 720)   # height

while True:
    success, frame = cap.read()
    if not success:
        break

    # Run YOLO prediction on the current frame
    results = model(frame, stream=True)

    # Loop through the results and draw boxes on the frame
    for r in results:
        # The .plot() method automatically draws boxes + labels
        annotated_frame = r.plot()

    # Show the annotated live video
    cv2.imshow("Safety Detection - Live", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()

