# utils.py
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Initialize MediaPipe HandLandmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options, 
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

def get_normalized_landmarks(hand_landmarks):
    """
    Extracts 21 landmarks, normalizes them relative to the wrist, 
    and scales them to be within [-1, 1] to make the model invariant
    to hand location and size.
    """
    landmarks = []
    
    # 1. Extract raw coordinates
    for lm in hand_landmarks:
        landmarks.append([lm.x, lm.y])
    
    # 2. Subtract wrist (index 0) to make it location invariant
    base_x, base_y = landmarks[0]
    normalized_landmarks = []
    for x, y in landmarks:
        normalized_landmarks.append([x - base_x, y - base_y])
        
    # 3. Scale by maximum absolute value to make it size invariant
    flat_landmarks = np.array(normalized_landmarks).flatten()
    max_val = np.max(np.abs(flat_landmarks))
    
    # Prevent division by zero
    if max_val > 0:
        flat_landmarks = flat_landmarks / max_val
        
    return flat_landmarks.tolist()

def extract_features_from_image(frame_rgb):
    """
    Processes an RGB image and returns the normalized feature array if a hand is found.
    Returns None if no hand is detected.
    """
    # Save debug image
    cv2.imwrite("static/debug.jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    detection_result = detector.detect(mp_image)
    
    # --- Recovery: Try Rotations if no hand was found ---
    # Many mobile cameras send rotated frames
    if not detection_result.hand_landmarks:
        for angle in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180]:
            rotated_frame = cv2.rotate(frame_rgb, angle)
            mp_image_rot = mp.Image(image_format=mp.ImageFormat.SRGB, data=rotated_frame)
            detection_result = detector.detect(mp_image_rot)
            if detection_result.hand_landmarks:
                break

    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]
        features = get_normalized_landmarks(hand_landmarks)
        # Add batch dimension
        return np.array([features]), hand_landmarks
    return None, None

def decode_image(contents):
    """
    Decodes image from raw bytes.
    """
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return frame


