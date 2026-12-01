"""Choose a melanoma threshold on validation data, then score the test set once.

Rule, fixed before any test result was seen:
  pick the HIGHEST threshold whose validation melanoma recall is >= TARGET_RECALL.
  A higher threshold means fewer false alarms, so this is the least aggressive
  threshold that still meets the target. If none reaches it, keep 0.5.
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torchvision import models, transforms

TARGET_RECALL = 0.85
SPLIT_DIR = '/kaggle/input/datasets/gunjankhatri31/skinscan-splits'
DATA_ROOT = '/kaggle/input/datasets/kmader/skin-cancer-mnist-ham10000'
OUT_PATH = '/kaggle/working/threshold_results.json'
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def find_file(root, name):
    for folder, _, files in os.walk(root):
        if name in files:
            return os.path.join(folder, name)
    raise SystemExit(f'{name} not found under {root}')


def index_images(root):
    index = {}
    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith('.jpg'):
                index[os.path.splitext(name)[0]] = os.path.join(folder, name)
    return index


def read_split(name):
    with open(os.path.join(SPLIT_DIR, f'{name}.csv'), newline='') as f:
        return list(csv.DictReader(f))


def load_model():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    weights = find_file('/kaggle/input', 'best.pt')
    model.load_state_dict(torch.load(weights, map_location=DEVICE))
    return model.to(DEVICE).eval()


@torch.no_grad()
def melanoma_probabilities(model, rows, images, batch_size=64):
    probs, labels = [], []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        x = torch.stack([eval_tf(Image.open(images[r['image_id']]).convert('RGB')) for r in chunk])
        probs.append(torch.softmax(model(x.to(DEVICE)), dim=1)[:, 1].cpu().numpy())
        labels.extend(int(r['dx'] == 'mel') for r in chunk)
    return np.concatenate(probs), np.array(labels)


def metrics_at(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'threshold': round(float(threshold), 2),
        'melanoma_recall': round(tp / (tp + fn), 4),
        'melanoma_precision': round(tp / (tp + fp), 4) if tp + fp else 0.0,
        'other_flagged_rate': round(fp / (fp + tn), 4),
        'macro_f1': round(f1_score(y, pred, average='macro'), 4),
        'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def main():
    model = load_model()
    images = index_images(DATA_ROOT)
    p_val, y_val = melanoma_probabilities(model, read_split('val'), images)
    p_test, y_test = melanoma_probabilities(model, read_split('test'), images)

    # Choose the threshold on validation data only.
    sweep = [metrics_at(y_val, p_val, t) for t in np.arange(0.05, 0.96, 0.01)]
    eligible = [m for m in sweep if m['melanoma_recall'] >= TARGET_RECALL]
    chosen = max(eligible, key=lambda m: m['threshold'])['threshold'] if eligible else 0.5

    # Score the test set once, at the chosen threshold and at the default for comparison.
    test_chosen = metrics_at(y_test, p_test, chosen)
    test_default = metrics_at(y_test, p_test, 0.5)

    result = {
        'rule': f'highest threshold with validation melanoma recall >= {TARGET_RECALL}',
        'target_met_on_validation': bool(eligible),
        'chosen_threshold': chosen,
        'validation_sweep': sweep,
        'test_at_default_0.5': test_default,
        'test_at_chosen': test_chosen,
    }
    with open(OUT_PATH, 'w') as f:
        json.dump(result, f, indent=2)

    print(f'target validation recall: {TARGET_RECALL} (met: {bool(eligible)})')
    print(f'chosen threshold: {chosen}')
    print('TEST at 0.5   :', test_default)
    print('TEST at chosen:', test_chosen)
    print(f'wrote {OUT_PATH}')


if __name__ == '__main__':
    main()