import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model('hand_digit_model.keras')
IMG_SIZE = 100
class_labels = [str(i) for i in range(10)]  # '0' to '9'

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    x, y, w, h = 100, 100, 200, 200
    roi = frame[y:y+h, x:x+w]

    roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    roi_normalized = roi_resized.astype("float32") / 255.0
    roi_input = np.expand_dims(roi_normalized, axis=0)

    prediction = model.predict(roi_input)[0]
    class_idx = np.argmax(prediction)
    confidence = prediction[class_idx]
    label = class_labels[class_idx]

    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Hand Digit Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
