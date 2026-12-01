# SkinScan: Melanoma Detection in Dermatoscopic Images

SkinScan is a deep learning classifier that estimates the probability that a pigmented skin lesion is melanoma. It fine-tunes an ImageNet-pretrained EfficientNet-B0 on the HAM10000 dataset, evaluates it on lesion-level held-out splits, and explains predictions with Grad-CAM heatmaps.

> **Research and educational project. Not a medical device. Do not use it for diagnosis.**

## Results

Test set: 1,503 images from lesions not seen during training, including 172 melanoma images. The checkpoint was chosen by validation macro-F1 (best epoch 6), and the test set was scored once.

| Metric | Value |
|---|---|
| Macro-F1 | 0.741 |
| Melanoma recall (sensitivity) | 0.657 (113 of 172) |
| Melanoma precision | 0.477 (113 of 237 flagged) |
| Melanoma F1 | 0.553 |
| Non-melanoma recall (specificity) | 0.907 |
| Accuracy | 0.878 |

Accuracy is not the main metric here. Predicting "other" for every image scores 0.886 on this test set, because 89% of images are not melanoma. Use macro-F1 and melanoma recall to compare models.

**Confusion matrix** (rows are true labels, columns are predictions)

| | Predicted other | Predicted melanoma |
|---|---|---|
| **True other** (1,331) | 1,207 | 124 |
| **True melanoma** (172) | 59 | 113 |

At the default threshold of 0.5, the model misses about one in three melanomas (59 of 172). It also flags about 9% of benign lesions (124 of 1,331), so fewer than half of its melanoma flags are correct. The 95% confidence interval for melanoma recall is roughly 56% to 75%, because the test set has only 172 melanoma images.

Full metrics and per-epoch history: [`results/metrics.json`](results/metrics.json). Training log and confusion matrix: [`results/training_log.txt`](results/training_log.txt).

## Grad-CAM explanations

Grad-CAM highlights the image regions that most influenced the melanoma score. Each figure shows the lesion image (top) and the heatmap overlay (bottom). Examples were drawn at random from three groups using seed 42.

![Melanoma correctly detected](results/gradcam/gradcam_caught.png)

![Melanoma missed](results/gradcam/gradcam_missed.png)

![Benign lesions flagged as melanoma](results/gradcam/gradcam_false_alarm.png)

Heatmaps show where the network responded. They do not show why a lesion is malignant, and they can highlight irrelevant features such as borders or artifacts. The Grad-CAM script recomputes predictions in full precision, so its false-alarm count (125) differs by one from the mixed-precision evaluation in the training log (124).

## Dataset

[HAM10000](https://doi.org/10.7910/DVN/DBW86T) contains 10,015 dermatoscopic images from 7,470 unique lesions, across seven diagnostic categories. Melanoma accounts for 1,113 images (11%), and melanocytic nevi for 6,705 (67%). Images come from the Medical University of Vienna and a private practice in Queensland, Australia. Diagnoses were confirmed by histopathology for more than half of the cases, and by follow-up, expert consensus, or in-vivo confocal microscopy for the rest.

The task is binary: melanoma versus all other diagnoses.

**Splits.** Splits are made by lesion and stratified by diagnosis, with seed 42. All images of a lesion go into the same split, and the split script checks for overlap before writing files.

| Split | Lesions | Images | Melanoma images |
|---|---|---|---|
| Train | 5,230 | 7,027 | 777 |
| Validation | 1,120 | 1,485 | 164 |
| Test | 1,120 | 1,503 | 172 |

## Method

- **Model:** EfficientNet-B0 with ImageNet weights. The final layer is replaced with a two-class output.
- **Phase 1:** Train only the classifier head for 3 epochs (learning rate 1e-3, backbone frozen).
- **Phase 2:** Fine-tune the whole network for up to 12 epochs (learning rate 1e-4, AdamW, cosine schedule).
- **Early stopping:** Stop after 4 epochs without improvement in validation macro-F1. The run stopped after epoch 10.
- **Class imbalance:** Cross-entropy loss weighted by inverse class frequency.
- **Augmentation:** Random resized crop, horizontal and vertical flips, rotation up to 20 degrees, and color jitter.
- **Input and hardware:** 224 × 224 pixels, batch size 32, mixed precision on an NVIDIA T4 GPU in Kaggle.

Validation macro-F1 peaked at 0.719 in epoch 6 and fluctuated between 0.68 and 0.72 across epochs 5 to 10.

## Limitations

- **Melanoma misses.** About one in three melanomas was missed at the default threshold. The model must not be used to rule out melanoma.
- **Low precision.** More than half of melanoma flags are false alarms. In a screening setting, that would mean many unnecessary referrals.
- **Small melanoma test set.** With 172 melanoma images, the recall estimate is uncertain (roughly 56% to 75%).
- **Single split and run.** Results come from one split (seed 42) and one training run. Variability across seeds has not been measured.
- **Limited dataset diversity.** HAM10000 has limited demographic and skin-tone diversity and comes from two sources. Performance on other populations, skin tones, cameras, or clinical settings is unknown.
- **No clinical validation.** The model has not been tested prospectively or on external data.
- **Threshold not tuned.** Lowering the threshold would be expected to raise melanoma recall at the cost of more false alarms. This has not been tested. Any tuning should use validation data, never test data.

## Repository structure

```
model/
  split.py          Lesion-level, diagnosis-stratified split
  train.py          EfficientNet-B0 training and evaluation
  gradcam.py        Grad-CAM figures and example selection
results/
  training_log.txt  Full training log and test confusion matrix
  metrics.json      Per-epoch history and validation and test metrics
  gradcam/          Grad-CAM figures and examples.csv
```

The dataset and model weights are not included. Download HAM10000 from Kaggle, and regenerate the weights by running `train.py`.

## Reproducing the results

1. Download [HAM10000 from Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and extract it to `data/`.
2. Create the splits:

   ```
   python model/split.py
   ```

   This writes `data/splits/train.csv`, `val.csv`, and `test.csv`.

3. In a Kaggle notebook with a GPU, attach the HAM10000 dataset and the split files. Set `DATA_ROOT` and `SPLIT_DIR` at the top of `train.py` to the Kaggle input paths, then run it. It writes `best.pt` and `metrics.json`.
4. In the same notebook, with `best.pt` attached, run `gradcam.py` to generate the figures.

The code uses PyTorch, torchvision, scikit-learn, NumPy, Pillow, and Matplotlib. Versions are not pinned. The results were produced in Kaggle's default Python environment.

## Roadmap

- [ ] Decision-threshold analysis on validation data
- [ ] FastAPI backend that returns the prediction and Grad-CAM heatmap for an uploaded image
- [ ] React and TypeScript frontend
- [ ] Public deployment

## Data license and citation

HAM10000 is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Any use of the dataset must be non-commercial, and any work derived from it must be shared under the same license. Cite the dataset as:

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161

---

Author: Gunjan Khatri
