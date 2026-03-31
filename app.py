import tempfile
import os
import logging
from fastapi import FastAPI, File, UploadFile, HTTPException
from deepface import DeepFace
import numpy as np
import cv2
import asyncio
from functools import partial

# App & Config
app = FastAPI(title="Face Verification API")

CUSTOM_THRESHOLD = 0.6

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Utils: Image Processing
def _decode_image(data: bytes) -> np.ndarray:
    """
    Decode raw bytes into OpenCV image.
    Raises ValueError if decoding fails.
    """
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image or unsupported format.")

    return np.ascontiguousarray(img)


async def load_image(file: UploadFile) -> np.ndarray:
    """
    Async image loader to avoid blocking event loop.
    """
    data = await file.read()
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _decode_image, data)


def _save_temp_image(image: np.ndarray) -> str:
    """
    Save numpy image to a temporary file and return path.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(tmp.name, image)
    tmp.close()
    return tmp.name


def _cleanup_files(*paths):
    """
    Delete temp files safely.
    """
    for path in paths:
        if path and os.path.exists(path):
            os.unlink(path)


# DeepFace Logic
def _verify_faces(path1: str, path2: str) -> dict:
    """
    Run DeepFace verification.
    Uses strong detector and enforces face detection.
    """
    return DeepFace.verify(
        img1_path=path1,
        img2_path=path2,
        model_name="ArcFace",
        detector_backend="mtcnn",   
        enforce_detection=True         
    )


def _check_face_exists(path: str):
    """
    Ensure at least one face exists in the image.
    """
    faces = DeepFace.extract_faces(
        img_path=path,
        detector_backend="mtcnn",
        enforce_detection=True
    )

    if not faces:
        raise ValueError("No face detected.")


# API Endpoint
@app.post("/face-detection")
async def face_detection(
    img1: UploadFile = File(...),
    img2: UploadFile = File(...)
):
    """
    Compare two face images and return verification result.
    """

    # Validate file types
    for f in (img1, img2):
        if f.content_type and not f.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"{f.filename} is not a valid image."
            )

    try:

        # Load images
        image1 = await load_image(img1)
        image2 = await load_image(img2)


        # Save temp files
        tmp1 = _save_temp_image(image1)
        tmp2 = _save_temp_image(image2)

        loop = asyncio.get_event_loop()


        # Ensure faces exist
        try:
            await loop.run_in_executor(None, _check_face_exists, tmp1)
            await loop.run_in_executor(None, _check_face_exists, tmp2)
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="No face detected in one of the images."
            )


        # Run DeepFace
        result = await loop.run_in_executor(
            None,
            partial(_verify_faces, tmp1, tmp2)
        )

        distance = float(result["distance"])


        # Custom decision
        verified = distance < CUSTOM_THRESHOLD

        logger.info(f"Distance: {distance} | Verified: {verified}")

        return {
            "verified": verified,                  # refuse DeepFace's decision
            "raw_verified": result["verified"],    # DeepFace's original decision
            "distance": round(distance, 6),
            "threshold": CUSTOM_THRESHOLD,
            "model": result["model"],
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(
            status_code=500,
            detail=f"Internal error: {str(e)}"
        )

    finally:
        # Cleanup
        _cleanup_files(
            locals().get("tmp1"),
            locals().get("tmp2")
        )