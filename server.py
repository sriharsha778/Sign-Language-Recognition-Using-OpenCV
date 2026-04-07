# server.py
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException, status, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
import numpy as np
import cv2
import uvicorn
import base64
from tensorflow.keras.models import load_model

from config import MODEL_PATH, CLASS_LABELS, HOST, PORT
from utils import extract_features_from_image, decode_image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model variable
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown events.
    Loads the model once when the server starts.
    """
    global model
    try:
        logger.info(f"Loading model from {MODEL_PATH}...")
        model = load_model(MODEL_PATH)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Note: Do not block app startup if model fails, to allow testing API
        # raise RuntimeError(f"Could not load model at {MODEL_PATH}")
    
    yield
    # Clean up (if needed)
    logger.info("Shutting down server...")

def get_local_ip():
    """Returns the primary local IP address of this machine."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Doesn't have to be reachable - just need it for local address resolution
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

app = FastAPI(
    title="Sign Language Recognition API",
    description="API for detecting hand-signed digits from 0-9",
    version="1.0.0",
    lifespan=lifespan
)

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request, call_next):
    logger.info(f"Incoming request: {request.method} {request.url.path}")
    print(f"DEBUG: {request.method} {request.url.path}")
    response = await call_next(request)
    return response

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Simple health check endpoint."""
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/detect_digit", status_code=status.HTTP_200_OK)
async def detect_digit(file: UploadFile = File(...)):
    """
    Receives an image file and returns the predicted digit and confidence.
    """
    # 1. Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File provided is not an image."
        )

    try:
        # 2. Read and decode image
        contents = await file.read()
        frame = decode_image(contents)
        
        if frame is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Could not decode image."
            )

        # 3. Extract features via MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features, _ = extract_features_from_image(frame_rgb)
        
        if features is None:
            return {
                "digit": "None",
                "confidence": 0.0,
                "status": "No hand detected"
            }

        # 4. Predict
        prediction_tensor = model(features, training=False)
        prediction = prediction_tensor.numpy()[0]
        
        class_idx = np.argmax(prediction)
        confidence = float(prediction[class_idx])
        label = CLASS_LABELS[class_idx]

        return {
            "digit": label,
            "confidence": round(confidence, 4),
            "status": "success"
        }

    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )

# --- WebSocket Endpoint for Real-time Streaming ---
@app.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection opened.")
    try:
        while True:
            data = await websocket.receive_json()
            image_b64 = data.get("image", "")
            
            if not image_b64:
                continue
                
            # Strip the data:image/jpeg;base64, preamble
            header, encoded = image_b64.split(",", 1)
            image_data = base64.b64decode(encoded)
            
            # Decode to cv2 image
            frame = decode_image(image_data)
            if frame is None:
                await websocket.send_json({"status": "error", "message": "Could not decode image."})
                continue
                
            # Process with MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            features, _ = extract_features_from_image(frame_rgb)
            
            if features is None:
                await websocket.send_json({"status": "No hand detected"})
                continue
                
            # Predict
            prediction_tensor = model(features, training=False)
            prediction = prediction_tensor.numpy()[0]
            class_idx = np.argmax(prediction)
            
            await websocket.send_json({
                "digit": CLASS_LABELS[class_idx],
                "confidence": float(prediction[class_idx]),
                "status": "success"
            })
            
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected.")
    except Exception as e:
        logger.error(f"WebSocket Error: {e}")

# Mount static directory for frontend webapp
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import os
    local_ip = get_local_ip()
    
    # Use HTTP if run with --http flag (useful for public tunnels like localtunnel)
    use_http = "--http" in os.sys.argv
    
    print("\n" + "="*50)
    print(f"Sign Language Server!")
    print(f"Local: {'http' if use_http else 'https'}://localhost:{PORT}")
    print(f"Remote: {'http' if use_http else 'https'}://{local_ip}:{PORT}")
    print("="*50 + "\n")
    
    if use_http:
        uvicorn.run("server:app", host=HOST, port=PORT, reload=True)
    else:
        uvicorn.run("server:app", host=HOST, port=PORT, reload=True, ssl_keyfile="key.pem", ssl_certfile="cert.pem")
