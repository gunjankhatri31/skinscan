"""SkinScan API, ONNX Runtime build.

Returns the melanoma probability for a dermatoscopic image, flags at the default
(0.5) and screening (0.23) thresholds, and a Grad-CAM heatmap.

The model is an ONNX export of the trained EfficientNet-B0 (see model/export_onnx.py).
Research and educational use only. Not a medical device.
"""
import base64
import io
import os
from contextlib import asynccontextmanager

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(HERE, 'model.onnx'))
ALLOWED_ORIGINS = os.environ.get('ALLOWED_ORIGINS', 'http://localhost:5173').split(',')
THRESHOLD_DEFAULT = 0.5
THRESHOLD_SCREENING = 0.23
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {'image/jpeg', 'image/png', 'image/webp', None}
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DISCLAIMER = ('Research and educational prototype. Not a medical device. '
              'Do not use this result for diagnosis or treatment decisions.')

state = {}


@asynccontextmanager
async def lifespan(app):
    state['session'] = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
    yield
    state.clear()


app = FastAPI(title='SkinScan API', version='1.1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                   allow_methods=['GET', 'POST'], allow_headers=['*'])


def preprocess(image):
    """Match torchvision's Resize, ToTensor, and Normalize for a PIL image."""
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def analyse(image):
    """Return the melanoma probability and a normalised 7 x 7 Grad-CAM map."""
    probs, cam = state['session'].run(None, {'image': preprocess(image)})
    cam = cam[0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return float(probs[0, 1]), cam


def jet(values):
    """Approximate the matplotlib 'jet' colormap for values in [0, 1]."""
    r = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def heatmap_png_base64(image, cam):
    cam_big = Image.fromarray(cam.astype(np.float32)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    cam_big = np.asarray(cam_big, dtype=np.float32)
    rgb = np.asarray(image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    overlay = np.clip(0.55 * rgb + 0.45 * jet(cam_big), 0, 1)
    buffer = io.BytesIO()
    Image.fromarray((overlay * 255).astype(np.uint8)).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': 'session' in state}


@app.post('/predict')
async def predict(file: UploadFile = File(...), heatmap: bool = True):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail='Upload a JPEG, PNG, or WebP image.')
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail='The image must be 10 MB or smaller.')
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except OSError:
        raise HTTPException(status_code=400, detail='The file could not be read as an image.')

    image = image.convert('RGB')
    prob, cam = analyse(image)
    result = {
        'melanoma_probability': round(prob, 4),
        'flagged_at_default_threshold': prob >= THRESHOLD_DEFAULT,
        'flagged_at_screening_threshold': prob >= THRESHOLD_SCREENING,
        'thresholds': {'default': THRESHOLD_DEFAULT, 'screening': THRESHOLD_SCREENING},
        'disclaimer': DISCLAIMER,
    }
    if heatmap:
        result['heatmap_png_base64'] = heatmap_png_base64(image, cam)
    return result