"""Export the SkinScan melanoma classifier to ONNX and check it against PyTorch.

The exported model returns two outputs for an image batch:
  probs: softmax probabilities over [other, melanoma]
  cam:   Grad-CAM map (7 x 7) for the melanoma class

For a linear classifier after global average pooling, the Grad-CAM weights are
the classifier weights for the class, so the map can be computed inside the graph
without autograd. The parity check confirms this against gradient-based Grad-CAM.

Usage, from the project root in the Codespace:
    python model/export_onnx.py model/weights/best.pt
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.normpath(os.path.join(HERE, '..', 'api', 'model.onnx'))


def load_base(weights_path):
    base = models.efficientnet_b0(weights=None)
    base.classifier[1] = nn.Linear(base.classifier[1].in_features, 2)
    base.load_state_dict(torch.load(weights_path, map_location='cpu'))
    base.eval()
    return base


class ExportableCAM(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.features = base.features
        self.fc = base.classifier[1]

    def forward(self, x):
        f = self.features(x)                          # (N, 1280, 7, 7)
        logits = self.fc(f.mean(dim=(2, 3)))          # global average pool, then linear
        probs = torch.softmax(logits, dim=1)
        w = self.fc.weight[1]                         # melanoma class weights, (1280,)
        cam = F.relu(torch.einsum('nchw,c->nhw', f, w))
        return probs, cam


def export(base, out_path):
    wrapper = ExportableCAM(base).eval()
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(
        wrapper, dummy, out_path,
        input_names=['image'], output_names=['probs', 'cam'],
        opset_version=17, dynamo=False,
    )
    print(f'wrote {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)')


def reference_gradcam(base, x):
    """Gradient-based Grad-CAM for the melanoma class, as used in the PyTorch API."""
    f = base.features(x)
    f.retain_grad()
    logits = base.classifier(base.avgpool(f).flatten(1))
    logits[0, 1].backward()
    weights = f.grad.mean(dim=(2, 3), keepdim=True)
    return F.relu((weights * f).sum(dim=1))[0].detach().numpy()


def normalise(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def check_parity(base, out_path):
    import onnxruntime as ort

    torch.manual_seed(0)
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref_probs = torch.softmax(base(x), dim=1)[0].numpy()
    ref_cam = normalise(reference_gradcam(base, x))

    session = ort.InferenceSession(out_path, providers=['CPUExecutionProvider'])
    probs, cam = session.run(None, {'image': x.numpy()})

    prob_diff = np.abs(probs[0] - ref_probs).max()
    cam_diff = np.abs(normalise(cam[0]) - ref_cam).max()
    print(f'max probability difference: {prob_diff:.2e}')
    print(f'max Grad-CAM difference (normalised): {cam_diff:.2e}')
    assert prob_diff < 1e-4 and cam_diff < 1e-3, 'ONNX export does not match PyTorch'
    print('parity check passed')


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python model/export_onnx.py model/weights/best.pt')
    base = load_base(sys.argv[1])
    export(base, OUT_PATH)
    check_parity(base, OUT_PATH)


if __name__ == '__main__':
    main()