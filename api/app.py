"""SkinScan API.

Returns the melanoma probability for a dermatoscopic image, flags at the default
(0.5) and screening (0.23) thresholds, and a Grad-CAM heatmap.

Research and educational use only. Not a medical device.
"""
import base64
import io
import os
import threading
from contextlib import asynccontextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from matplotlib import cm
from PIL import Image
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    'MODEL_PATH', os.path.join(HERE, '..', 'model', 'weights', 'best.pt'))
ALLOWED_ORIGINS = os.environ.get('ALLOWED_ORIGINS', 'http://localhost:5173').split(',')
THRESHOLD_DEFAULT = 0.5
THRESHOLD_SCREENING = 0.23
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {'image/jpeg', 'image/png', 'image/webp', None}
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DISCLAIMER = ('Research and educational prototype. Not a medical device. '
              'Do not use this result for diagnosis or treatment decisions.')

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

state = {}
# The Grad-CAM hooks store activations on the model, so requests must not overlap.
lock = threading.Lock()


def load_model(path):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(path, map_location='cpu'))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # the input needs gradients, not the weights
    return model


class CamHooks:
    """Keeps the output and gradient of the last convolutional block."""

    def __init__(self, layer):
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self.gradients = grad


@asynccontextmanager
async def lifespan(app):
    model = load_model(MODEL_PATH)
    state['model'] = model
    state['hooks'] = CamHooks(model.features[-1])
    yield
    state.clear()


app = FastAPI(title='SkinScan API', version='1.0.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                   allow_methods=['GET', 'POST'], allow_headers=['*'])


def analyse(image):
    """Return the melanoma probability and a normalised Grad-CAM map (224 x 224)."""
    model, hooks = state['model'], state['hooks']
    x = preprocess(image).unsqueeze(0).requires_grad_(True)
    with lock:
        logits = model(x)
        prob = torch.softmax(logits.detach(), dim=1)[0, 1].item()
        logits[0, 1].backward()
        weights = hooks.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * hooks.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode='bilinear',
                            align_corners=False)
        cam = cam[0, 0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return prob, cam


def heatmap_png_base64(image, cam):
    rgb = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    overlay = np.clip(0.55 * rgb + 0.45 * cm.jet(cam)[..., :3], 0, 1)
    buffer = io.BytesIO()
    Image.fromarray((overlay * 255).astype(np.uint8)).save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')


@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': 'model' in state}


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