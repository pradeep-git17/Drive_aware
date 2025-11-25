from ultralytics import YOLO
import cv2

model = YOLO(r"C:\Users\prade\runs\detect\train16\best (1).pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow("Traffic Sign Detection - Webcam", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
