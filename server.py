# server.py
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("hand_digit_model.keras")
IMG_SIZE = 100
class_labels = [str(i) for i in range(10)]  # '0' to '9'

app = FastAPI()

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (or specify your IP/frontend)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/test")
async def test():
    return "hello"

@app.post("/detect_digit")
async def detect_digit(file: UploadFile = File(...)):
    # Read image file
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Preprocess
    roi_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    roi_normalized = roi_resized.astype("float32") / 255.0
    roi_input = np.expand_dims(roi_normalized, axis=0)

    # Predict
    prediction = model.predict(roi_input)[0]
    class_idx = np.argmax(prediction)
    confidence = float(prediction[class_idx])
    label = class_labels[class_idx]

    return {"digit": label, "confidence": confidence}
