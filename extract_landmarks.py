import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import pandas as pd
import numpy as np

# Initialize MediaPipe HandLandmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

DATASET_DIR = "Dataset"
CSV_PATH = "landmarks.csv"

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

def main():
    print("🚀 Starting landmark extraction...")
    data = []
    
    for class_folder in sorted(os.listdir(DATASET_DIR)):
        class_path = os.path.join(DATASET_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue
            
        print(f"Processing class '{class_folder}'...")
        for img_name in os.listdir(class_path):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            img_path = os.path.join(class_path, img_name)
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            # MediaPipe Tasks API expects mp.Image
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            
            detection_result = detector.detect(mp_image)
            
            if detection_result.hand_landmarks:
                # We only take the first detected hand
                features = get_normalized_landmarks(detection_result.hand_landmarks[0])
                data.append([class_folder] + features)
                
    # Save to CSV
    if data:
        # Create columns: label, x0, y0, ..., x20, y20
        columns = ['label']
        for i in range(21):
            columns.extend([f'x{i}', f'y{i}'])
            
        df = pd.DataFrame(data, columns=columns)
        df.to_csv(CSV_PATH, index=False)
        print(f"✅ Successfully extracted {len(df)} samples and saved to {CSV_PATH}")
    else:
        print("❌ No hands detected in the dataset.")

if __name__ == "__main__":
    main()
