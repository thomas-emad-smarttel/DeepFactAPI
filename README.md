# Face Verification API

This is a FastAPI project that verifies if two faces match using DeepFace.

## Endpoints

- `POST /face-detection`
  Upload two images (`img1` and `img2`) to verify if they belong to the same person.

## Installation

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
