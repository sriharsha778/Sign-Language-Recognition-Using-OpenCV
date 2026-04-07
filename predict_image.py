# predict_image.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from config import MODEL_PATH, CLASS_LABELS
from utils import extract_features_from_image

def draw_landmarks_manual(frame, hand_landmarks):
    h, w, _ = frame.shape
    for lm in hand_landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

def main():
    # 1. Load the model
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    # 2. Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Cannot open webcam")
        return

    print("✅ System ready. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Error: Failed to grab frame")
            break

        # Flip for mirroring effect
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 3. Extract features and predict
        features, hand_landmarks = extract_features_from_image(frame_rgb)
        
        if features is not None:
            # Draw landmarks manually for Tasks API
            draw_landmarks_manual(frame, hand_landmarks)
            
            # Predict
            prediction_tensor = model(features, training=False)
            prediction = prediction_tensor.numpy()[0]
            
            class_idx = np.argmax(prediction)
            confidence = prediction[class_idx]
            label = CLASS_LABELS[class_idx]
            
            # Display Prediction
            color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
            text = f"Digit: {label} ({confidence:.2%})"
            cv2.putText(frame, text, (10, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        else:
            cv2.putText(frame, "No hand detected.", (10, 50),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)

        # Instructions
        h, w, _ = frame.shape
        cv2.putText(frame, "Sign a number | Press 'q' to quit", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Sign Language Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

