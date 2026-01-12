from fastapi import FastAPI, File, UploadFile
from deepface import DeepFace
import numpy as np
import cv2

app = FastAPI()

def load_image(file: UploadFile):
    data = file.file.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

@app.post("/face-detection")
async def face_detection(img1: UploadFile = File(...), img2: UploadFile = File(...)):
    image1 = load_image(img1)
    image2 = load_image(img2)

    result = DeepFace.verify(
        img1_path=image1,
        img2_path=image2,
        model_name="ArcFace",
        enforce_detection=False
    )

    return {
        "verified": result["verified"],
        "distance": result["distance"],
        "threshold": result["threshold"],
        "model": result["model"],
    }
