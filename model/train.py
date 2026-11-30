"""Fine-tune EfficientNet-B0 on the HAM10000 lesion-level splits.

Runs on a GPU notebook (Kaggle). Inputs:
  DATA_ROOT  folder with HAM10000_metadata.csv and the image folders
  SPLIT_DIR  folder with train.csv, val.csv, test.csv from model/split.py

Outputs in OUT_DIR: best.pt (best checkpoint) and metrics.json.
"""
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ---- configuration ---------------------------------------------------------
DATA_ROOT = '/kaggle/input/skin-cancer-mnist-ham10000'
SPLIT_DIR = '/kaggle/input/skinscan-splits'
OUT_DIR = '/kaggle/working'
TASK = 'binary'                 # 'binary' (melanoma vs rest) or '7class'
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
HEAD_EPOCHS = 3                 # train the classifier head only
FINETUNE_EPOCHS = 12            # then unfreeze the whole network
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
PATIENCE = 4                    # stop after this many epochs without val improvement
NUM_WORKERS = 2

DX_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
if TASK == 'binary':
    CLASS_NAMES = ['other', 'melanoma']
else:
    CLASS_NAMES = DX_CLASSES
NUM_CLASSES = len(CLASS_NAMES)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.1, 0.1, 0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def label_of(row):
    if TASK == 'binary':
        return int(row['dx'] == 'mel')
    return DX_CLASSES.index(row['dx'])


def read_split(name):
    with open(os.path.join(SPLIT_DIR, f'{name}.csv'), newline='') as f:
        return list(csv.DictReader(f))


def index_images(root):
    """Map image_id to file path. The path column in the split CSVs is ignored
    because it points to the machine that created the split."""
    index = {}
    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith('.jpg'):
                index[os.path.splitext(name)[0]] = os.path.join(folder, name)
    return index


class LesionDataset(Dataset):
    def __init__(self, rows, index, transform):
        self.items = [(index[r['image_id']], label_of(r)) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        image = Image.open(path).convert('RGB')
        return self.transform(image), label


def class_weights(rows):
    counts = np.bincount([label_of(r) for r in rows], minlength=NUM_CLASSES)
    weights = counts.sum() / (NUM_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
    return model


def set_backbone_trainable(model, trainable):
    for name, param in model.named_parameters():
        if not name.startswith('classifier'):
            param.requires_grad = trainable


def run_epoch(model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss, total_n = 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            loss = criterion(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(y)
        total_n += len(y)
    return total_loss / total_n


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            logits = model(x.to(DEVICE))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def summarize(y_true, probs):
    y_pred = probs.argmax(axis=1)
    labels = list(range(NUM_CLASSES))
    result = {
        'accuracy': float((y_pred == y_true).mean()),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro')),
        'recall_per_class': dict(zip(
            CLASS_NAMES,
            recall_score(y_true, y_pred, labels=labels, average=None).round(4).tolist(),
        )),
        'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if NUM_CLASSES == 2:
        result['roc_auc'] = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        result['roc_auc_macro'] = float(
            roc_auc_score(y_true, probs, multi_class='ovr', average='macro'))
    return result


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    train_rows = read_split('train')
    val_rows = read_split('val')
    test_rows = read_split('test')
    index = index_images(DATA_ROOT)
    missing = [r['image_id'] for r in train_rows + val_rows + test_rows
               if r['image_id'] not in index]
    if missing:
        raise SystemExit(f'{len(missing)} images not found under {DATA_ROOT}')
    print(f'task={TASK} classes={CLASS_NAMES} device={DEVICE}')
    print(f'images: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}')

    loaders = {
        'train': DataLoader(LesionDataset(train_rows, index, train_tf),
                            batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=USE_AMP),
        'val': DataLoader(LesionDataset(val_rows, index, eval_tf),
                          batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                          pin_memory=USE_AMP),
        'test': DataLoader(LesionDataset(test_rows, index, eval_tf),
                           batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                           pin_memory=USE_AMP),
    }

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_rows).to(DEVICE))
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    total_epochs = HEAD_EPOCHS + FINETUNE_EPOCHS
    best_f1, best_epoch, stale = -1.0, 0, 0
    history = []
    best_path = os.path.join(OUT_DIR, 'best.pt')
    optimizer, scheduler = None, None

    for epoch in range(1, total_epochs + 1):
        start = time.time()
        if epoch == 1:
            set_backbone_trainable(model, False)
            optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=HEAD_LR)
        elif epoch == HEAD_EPOCHS + 1:
            set_backbone_trainable(model, True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=FINETUNE_LR,
                                          weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=FINETUNE_EPOCHS)

        train_loss = run_epoch(model, loaders['train'], criterion, optimizer, scaler)
        if scheduler is not None:
            scheduler.step()

        y_val, p_val = predict(model, loaders['val'])
        val = summarize(y_val, p_val)
        history.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 4),
            'val_macro_f1': round(val['macro_f1'], 4),
            'val_accuracy': round(val['accuracy'], 4),
        })
        print(f"epoch {epoch:2d}/{total_epochs}  loss {train_loss:.4f}  "
              f"val macro-F1 {val['macro_f1']:.4f}  val acc {val['accuracy']:.4f}  "
              f"({time.time() - start:.0f}s)")

        if val['macro_f1'] > best_f1:
            best_f1, best_epoch, stale = val['macro_f1'], epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
            if epoch > HEAD_EPOCHS and stale >= PATIENCE:
                print(f'early stopping: no improvement for {PATIENCE} epochs')
                break

    # Final evaluation uses the best checkpoint. The test set is used only here.
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    y_val, p_val = predict(model, loaders['val'])
    y_test, p_test = predict(model, loaders['test'])
    results = {
        'task': TASK,
        'classes': CLASS_NAMES,
        'seed': SEED,
        'best_epoch': best_epoch,
        'images': {'train': len(train_rows), 'val': len(val_rows), 'test': len(test_rows)},
        'history': history,
        'val': summarize(y_val, p_val),
        'test': summarize(y_test, p_test),
    }
    with open(os.path.join(OUT_DIR, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f'\nbest epoch {best_epoch}, val macro-F1 {best_f1:.4f}')
    print(f"TEST accuracy {results['test']['accuracy']:.4f}  "
          f"macro-F1 {results['test']['macro_f1']:.4f}")
    print('TEST recall per class:', results['test']['recall_per_class'])
    print(f'wrote {OUT_DIR}/best.pt and metrics.json')


if __name__ == '__main__':
    main()
