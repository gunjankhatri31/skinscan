"""Grad-CAM heatmaps for the binary melanoma model.

Loads best.pt from the attached training notebook output, then saves figures for
test images in three groups: melanoma detected, melanoma missed, and benign
lesions flagged as melanoma. Test predictions are used only to choose examples
to display. No threshold or setting is tuned on the test set.
"""
import csv
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

SEED = 42
THRESHOLD = 0.5
EXAMPLES_PER_GROUP = 3
IMG_SIZE = 224
SPLIT_DIR = '/kaggle/input/datasets/gunjankhatri31/skinscan-splits'
DATA_ROOT = '/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000'
OUT_DIR = '/kaggle/working/gradcam'
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TITLES = {
    'caught': 'Melanoma correctly detected',
    'missed': 'Melanoma missed (false negatives)',
    'false_alarm': 'Benign lesions flagged as melanoma (false positives)',
}

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def find_file(root, name):
    for folder, _, files in os.walk(root):
        if name in files:
            return os.path.join(folder, name)
    raise SystemExit(f'{name} not found under {root}. Add the training notebook as an input.')


def index_images(root):
    index = {}
    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith('.jpg'):
                index[os.path.splitext(name)[0]] = os.path.join(folder, name)
    return index


def load_model(weights_path):
    # Same architecture as train.py, without downloading pretrained weights.
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    return model.to(DEVICE).eval()


class GradCAM:
    """Grad-CAM for one layer, using PyTorch forward and gradient hooks."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradients)

    def _save_gradients(self, grad):
        self.gradients = grad

    def explain(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def melanoma_probability(model, image_path):
    x = eval_tf(Image.open(image_path).convert('RGB')).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0, 1].item()


def save_group_figure(name, picks, model, cam, images):
    fig, axes = plt.subplots(2, len(picks), figsize=(4 * len(picks), 8.5), squeeze=False)
    for col, (row, prob) in enumerate(picks):
        image = Image.open(images[row['image_id']]).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
        rgb = np.asarray(image) / 255.0
        heat = cam.explain(eval_tf(image).unsqueeze(0).to(DEVICE), class_idx=1)
        overlay = 0.55 * rgb + 0.45 * plt.cm.jet(heat)[..., :3]
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"{row['dx']}  |  P(melanoma) = {prob:.2f}")
        axes[1, col].imshow(overlay)
        axes[1, col].set_title('Grad-CAM for melanoma')
    for ax in axes.ravel():
        ax.axis('off')
    fig.suptitle(TITLES[name], fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'gradcam_{name}.png'), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_model(find_file('/kaggle/input', 'best.pt'))
    cam = GradCAM(model, model.features[-1])
    images = index_images(DATA_ROOT)

    with open(os.path.join(SPLIT_DIR, 'test.csv'), newline='') as f:
        test_rows = list(csv.DictReader(f))

    groups = {'caught': [], 'missed': [], 'false_alarm': []}
    for row in test_rows:
        is_mel = row['dx'] == 'mel'
        prob = melanoma_probability(model, images[row['image_id']])
        flagged = prob >= THRESHOLD
        if is_mel and flagged:
            groups['caught'].append((row, prob))
        elif is_mel:
            groups['missed'].append((row, prob))
        elif flagged:
            groups['false_alarm'].append((row, prob))

    # These counts should match the confusion matrix: 113, 59, and 124.
    print('caught:', len(groups['caught']), '| missed:', len(groups['missed']),
          '| false alarms:', len(groups['false_alarm']))

    rng = random.Random(SEED)
    summary = []
    for name, items in groups.items():
        picks = rng.sample(items, min(EXAMPLES_PER_GROUP, len(items)))
        save_group_figure(name, picks, model, cam, images)
        for row, prob in picks:
            summary.append({'group': name, 'image_id': row['image_id'],
                            'dx': row['dx'], 'melanoma_prob': round(prob, 4)})

    with open(os.path.join(OUT_DIR, 'examples.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['group', 'image_id', 'dx', 'melanoma_prob'])
        writer.writeheader()
        writer.writerows(summary)
    print(f'wrote figures and examples.csv to {OUT_DIR}')


if __name__ == '__main__':
    main()