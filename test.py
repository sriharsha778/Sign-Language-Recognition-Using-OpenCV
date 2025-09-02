from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import uvicorn

# Load model
model = load_model("hand_digit_model.keras")
IMG_SIZE = 100
class_labels = [str(i) for i in range(10)]  # Digits 0-9

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/detect_digit")
async def detect_digit(file: UploadFile = File(...)):
    try:
        # Read image file
        contents = await file.read()
        np_img = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

        # Preprocess
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_normalized = img_resized.astype("float32") / 255.0
        img_input = np.expand_dims(img_normalized, axis=0)

        # Predict
        prediction = model.predict(img_input)[0]
        class_idx = np.argmax(prediction)
        confidence = prediction[class_idx]
        label = class_labels[class_idx]

        return {"prediction": f"{label} ({confidence:.2f})"}

    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
