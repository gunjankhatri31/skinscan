import base64
import io
import os

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import models


@pytest.fixture(scope='module')
def client(tmp_path_factory):
    # A randomly initialised model is enough to test the plumbing, so the tests
    # don't need best.pt.
    weights = tmp_path_factory.mktemp('weights') / 'test.pt'
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    torch.save(model.state_dict(), weights)
    os.environ['MODEL_PATH'] = str(weights)

    import app as api  # imported after MODEL_PATH is set
    with TestClient(api.app) as c:
        yield c


def png_bytes(size=(64, 64), color=(180, 120, 90)):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, format='PNG')
    return buf.getvalue()


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json() == {'status': 'ok', 'model_loaded': True}


def test_predict_returns_probability_flags_and_heatmap(client):
    r = client.post('/predict', files={'file': ('lesion.png', png_bytes(), 'image/png')})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body['melanoma_probability'] <= 1.0
    assert body['thresholds'] == {'default': 0.5, 'screening': 0.23}
    assert 'Not a medical device' in body['disclaimer']
    png = base64.b64decode(body['heatmap_png_base64'])
    assert png[:8] == b'\x89PNG\r\n\x1a\n'


def test_flags_follow_thresholds(client):
    r = client.post('/predict?heatmap=false',
                    files={'file': ('lesion.png', png_bytes(), 'image/png')})
    body = r.json()
    p = body['melanoma_probability']
    assert body['flagged_at_default_threshold'] == (p >= 0.5)
    assert body['flagged_at_screening_threshold'] == (p >= 0.23)
    assert 'heatmap_png_base64' not in body


def test_rejects_non_image(client):
    r = client.post('/predict', files={'file': ('notes.png', b'not an image', 'image/png')})
    assert r.status_code == 400


def test_rejects_unsupported_type(client):
    r = client.post('/predict', files={'file': ('notes.txt', b'hello', 'text/plain')})
    assert r.status_code == 415


def test_rejects_oversized_upload(client):
    too_big = b'0' * (10 * 1024 * 1024 + 1)
    r = client.post('/predict', files={'file': ('big.png', too_big, 'image/png')})
    assert r.status_code == 413