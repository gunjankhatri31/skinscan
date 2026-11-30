"""Lesion-level, diagnosis-stratified train/val/test split for HAM10000.

Every image of a lesion goes to the same split, which prevents leakage.
Run from the project root: python model/split.py
"""
import csv
import os
import random
from collections import Counter, defaultdict

SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15
METADATA = os.path.join('data', 'HAM10000_metadata.csv')
OUT_DIR = os.path.join('data', 'splits')
SPLITS = ('train', 'val', 'test')


def load_rows():
    with open(METADATA, newline='') as f:
        return list(csv.DictReader(f))


def find_images(root='data'):
    paths = {}
    for folder, _, files in os.walk(root):
        for name in files:
            if name.lower().endswith('.jpg'):
                image_id = os.path.splitext(name)[0]
                paths[image_id] = os.path.join(folder, name).replace('\\', '/')
    return paths


def lesion_labels(rows):
    labels = {}
    for r in rows:
        prev = labels.setdefault(r['lesion_id'], r['dx'])
        if prev != r['dx']:
            raise ValueError(f"lesion {r['lesion_id']} has two labels: {prev}, {r['dx']}")
    return labels


def split_lesions(labels, seed=SEED):
    """Assign each lesion to a split, stratified by diagnosis."""
    rng = random.Random(seed)
    by_dx = defaultdict(list)
    for lesion, dx in sorted(labels.items()):
        by_dx[dx].append(lesion)

    split_of = {}
    for dx in sorted(by_dx):
        lesions = by_dx[dx]
        rng.shuffle(lesions)
        n_test = max(1, round(len(lesions) * TEST_FRAC))
        n_val = max(1, round(len(lesions) * VAL_FRAC))
        for i, lesion in enumerate(lesions):
            if i < n_test:
                split_of[lesion] = 'test'
            elif i < n_test + n_val:
                split_of[lesion] = 'val'
            else:
                split_of[lesion] = 'train'
    return split_of


def main():
    rows = load_rows()
    labels = lesion_labels(rows)
    images = find_images('data')

    missing = [r['image_id'] for r in rows if r['image_id'] not in images]
    if missing:
        raise SystemExit(f'{len(missing)} images not found, for example {missing[:3]}')

    split_of = split_lesions(labels)
    buckets = {s: [] for s in SPLITS}
    for r in rows:
        buckets[split_of[r['lesion_id']]].append({
            'image_id': r['image_id'],
            'lesion_id': r['lesion_id'],
            'dx': r['dx'],
            'binary_label': int(r['dx'] == 'mel'),
            'path': images[r['image_id']],
        })

    # Check that no lesion appears in more than one split.
    owner = {}
    for split, items in buckets.items():
        for item in items:
            if owner.setdefault(item['lesion_id'], split) != split:
                raise SystemExit(f"leak: lesion {item['lesion_id']} is in two splits")

    os.makedirs(OUT_DIR, exist_ok=True)
    fields = ['image_id', 'lesion_id', 'dx', 'binary_label', 'path']
    for split in SPLITS:
        out_path = os.path.join(OUT_DIR, f'{split}.csv')
        with open(out_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(sorted(buckets[split], key=lambda x: x['image_id']))

    lesion_counts = Counter(split_of.values())
    print(f'seed={SEED}')
    print(f"{'split':8s}{'lesions':>9s}{'images':>9s}{'melanoma':>10s}")
    for split in SPLITS:
        mel = sum(1 for it in buckets[split] if it['dx'] == 'mel')
        print(f"{split:8s}{lesion_counts[split]:9d}{len(buckets[split]):9d}{mel:10d}")

    print()
    print(f"{'dx':8s}{'train':>8s}{'val':>8s}{'test':>8s}")
    for dx in sorted(set(labels.values())):
        counts = [sum(1 for it in buckets[s] if it['dx'] == dx) for s in SPLITS]
        print(f'{dx:8s}' + ''.join(f'{c:8d}' for c in counts))

    print(f'\nWrote {OUT_DIR}/train.csv, val.csv, test.csv')


if __name__ == '__main__':
    main()
