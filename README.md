# SkinScan: Melanoma Screening from Dermatoscopic Images

**Live demo:** https://skinscan-mu.vercel.app
**API documentation:** https://skinscan-wm5g.onrender.com/docs

SkinScan is a research prototype that estimates the probability that a pigmented skin lesion is melanoma. It combines an EfficientNet-B0 classifier trained on the HAM10000 dataset, a FastAPI service that returns predictions and Grad-CAM heatmaps, and a React web interface. The model is trained in PyTorch and served with ONNX Runtime.

> **Research and educational use only.** This is not a medical device. Do not use it for diagnosis or treatment decisions.

**Status:** Model training, threshold analysis, API, web interface, and deployment are complete.

## Screenshots
![Analysis result for a melanoma from the test set (ISIC_0031023)](results/screenshots/webapp_result.png)

The result above is ISIC_0031023, a melanoma from the test set. The model estimates 94.1% and flags it at both thresholds. The PyTorch model gives the same probability for this image, which confirms the ONNX export matches the training model for this case.

## Live deployment

| Component | Host | Address |
|---|---|---|
| Web interface | Vercel | https://skinscan-mu.vercel.app |
| API | Render (free tier) | https://skinscan-wm5g.onrender.com |

API endpoints:

- `GET /health` returns the service status and whether the model is loaded.
- `POST /predict?heatmap=true` takes an image and returns the melanoma probability, the flags at both thresholds, and a Grad-CAM overlay.
- `GET /docs` opens the interactive API documentation.

The free API instance sleeps after about 15 minutes without traffic. The first request after that can take up to a minute.

## Results

The held-out test set contains 1,503 images from 1,120 lesions, including 172 melanomas. Results are reported at two thresholds: 0.50 (the default) and 0.23 (selected on validation data, as described below).

| Threshold | Melanoma sensitivity | Melanoma precision | Benign lesions flagged | Macro-F1 |
|---|---|---|---|---|
| 0.50 (default) | 65.7% (113 of 172) | 47.5% (113 of 238 flagged) | 9.4% (125 of 1,331) | 0.740 |
| 0.23 (screening) | 87.2% (150 of 172) | 33.6% (150 of 447 flagged) | 22.3% (297 of 1,331) | 0.676 |

Notes:

- At 0.50, the confusion matrix is: 1,206 benign lesions correctly classified and 125 flagged; 113 melanomas detected and 59 missed.
- Accuracy at 0.50 is 87.8%. It is not a useful headline metric here, because classifying every image as benign would score 88.6%.
- The training log reports 124 benign false alarms at 0.50. That figure comes from the mixed-precision evaluation during training. The table uses the full-precision evaluation in `threshold.py`, which gives 125. The difference is one image.
- At 0.23, the 95% confidence interval for melanoma sensitivity is roughly 81% to 91%.

Full training history and metrics are in `results/metrics.json`, the training log in `results/training_log.txt`, and the complete threshold sweep in `results/threshold_results.json`.

## Threshold selection

The screening threshold was chosen on the validation set, before the test set was scored, using this rule: choose the highest threshold whose validation melanoma sensitivity is at least 0.85. The 0.85 target is a project choice, not a clinical standard.

| Threshold | Validation sensitivity | Validation precision | Benign lesions flagged |
|---|---|---|---|
| 0.50 | 0.622 | 0.438 | 9.9% |
| 0.24 | 0.829 | 0.317 | 22.2% |
| 0.23 | 0.854 | 0.317 | 22.9% |

Sensitivity changes by 2.5 percentage points between 0.23 and 0.24. The selected value therefore depends on the validation split, and a different split could select a different threshold.

## Grad-CAM explanations

Grad-CAM is computed from EfficientNet-B0's final convolutional block. For a 224 × 224 input, this block produces a 7 × 7 map, so each cell of the heatmap covers about 32 × 32 pixels.

The figures below show three randomly selected test images per group (seed 42).

![Correctly flagged melanomas](results/gradcam/gradcam_caught.png)

![Missed melanomas](results/gradcam/gradcam_missed.png)

![Benign lesions flagged as melanoma](results/gradcam/gradcam_false_alarm.png)

**Location of the strongest response on the first five melanomas in the metadata file**

| Image | Probability | Flagged at 0.23 | Location of strongest response |
|---|---|---|---|
| ISIC_0025964 | 66.4% | Yes | Off the lesion, lower-right corner |
| ISIC_0027190 | 56.7% | Yes | Off the lesion, just outside the left border |
| ISIC_0028086 | 67.3% | Yes | On the lesion, along the right border |
| ISIC_0030623 | 78.6% | Yes | On a separate small red lesion in the same image |
| ISIC_0031023 | 94.1% | Yes | On the lesion |

In three of these five examples, the strongest response lies off the main lesion. These five images are the first five melanomas in the metadata file, not a random sample, so they do not estimate how often this occurs.

Grad-CAM shows where the network responded most strongly. It does not establish which features determine the score. At this resolution, the map highlights broad areas, which can include surrounding skin, so it does not outline the lesion.

## Dataset

[HAM10000](https://doi.org/10.7910/DVN/DBW86T) contains 10,015 dermatoscopic images from 7,470 lesions across seven diagnostic categories. Melanoma accounts for 1,113 images (11%) and melanocytic nevi for 6,705 (67%). The images were collected at the Medical University of Vienna and a private practice in Queensland, Australia. Diagnoses were confirmed histopathologically for more than half of the cases, and by follow-up, expert consensus, or in vivo confocal microscopy for the remainder.

The classification task is binary: melanoma versus all other categories.

Splits are assigned by lesion and stratified by diagnosis, with seed 42. All images of a lesion are placed in the same split, and `model/split.py` checks for overlap before writing the split files.

| Split | Lesions | Images | Melanoma images |
|---|---|---|---|
| Train | 5,230 | 7,027 | 777 |
| Validation | 1,120 | 1,485 | 164 |
| Test | 1,120 | 1,503 | 172 |

## Model and training

- **Architecture:** EfficientNet-B0 with ImageNet weights. The final layer is replaced with a two-class output.
- **Phase 1:** Classifier head only, 3 epochs, learning rate 1e-3.
- **Phase 2:** Full network, up to 12 epochs, learning rate 1e-4, AdamW, cosine schedule.
- **Early stopping:** Training stops after 4 epochs without improvement in validation macro-F1. The run stopped after epoch 10.
- **Model selection:** Epoch 6, with validation macro-F1 of 0.719.
- **Loss:** Cross-entropy weighted by inverse class frequency.
- **Augmentation:** Random resized crop (scale 0.75 to 1.0), horizontal and vertical flips, rotation up to 20 degrees, and colour jitter.
- **Input and hardware:** 224 × 224 pixels, batch size 32, mixed precision, NVIDIA T4 GPU on Kaggle.

The validation and test sets were not used for training.

## System architecture

```
Browser (Vercel)                          API (Render)
React + TypeScript + Vite   ── POST ──▶   FastAPI
  upload, results, Grad-CAM               ONNX Runtime (api/model.onnx)
                              ◀── JSON ──   probability, flags, heatmap
```

- **Model export:** `model/export_onnx.py` converts the trained PyTorch model to ONNX. The exported graph also returns the Grad-CAM map, so the API needs no PyTorch. The export checks the ONNX outputs against the PyTorch model before it is used.
- **API:** FastAPI with ONNX Runtime, hosted on Render's free tier. Six tests cover the endpoints, input validation, and threshold flags.
- **Web interface:** React 18, TypeScript, and Vite, hosted on Vercel. The production build reads the API address from `VITE_API_URL`.

The deployed heatmap uses an approximate colour map and PIL resizing, so its colours can differ slightly from the matplotlib figures in `results/gradcam/`.

## Limitations

- **Missed melanomas.** At 0.50, about one in three melanomas (34%) is missed. At 0.23, about one in eight (13%) is missed.
- **Low precision.** At 0.23, about two in three melanoma flags are false alarms. Any screening use would require clinician review of every flag.
- **Small melanoma test set.** With 172 melanomas, estimates are uncertain. The 95% interval for sensitivity at 0.23 is roughly 81% to 91%.
- **Threshold sensitivity.** Validation sensitivity changes by 2.5 percentage points between thresholds 0.23 and 0.24.
- **Single split, seed, and run.** Results come from one split and one training run. Variation across seeds has not been measured.
- **Dataset scope.** HAM10000 comes from two sources and has limited demographic and skin-tone diversity. Performance on other populations, imaging devices, or clinical settings has not been measured.
- **Image artefacts.** Some images contain black borders and hair. The model has not been tested for its sensitivity to these features.
- **Localisation.** Grad-CAM at 7 × 7 gives coarse localisation. In three of five melanoma examples, the strongest response lies off the main lesion.
- **Hosting.** The API runs on a free tier with limited memory and sleeps when idle.
- **No external or prospective validation.** The model has not been evaluated on an independent dataset or in a clinical study.

## Repository structure

```
api/
  app.py                  FastAPI service: /health and /predict (ONNX Runtime)
  test_api.py             API tests
  requirements.txt        API dependencies
  model.onnx              Exported model with Grad-CAM output
model/
  split.py                Lesion-level, diagnosis-stratified split
  train.py                EfficientNet-B0 training and evaluation (run on Kaggle)
  gradcam.py              Grad-CAM figures and example selection (run on Kaggle)
  threshold.py            Validation-based threshold selection and test scoring (run on Kaggle)
  export_onnx.py          PyTorch to ONNX export with parity check
results/
  metrics.json            Per-epoch history and validation and test metrics
  training_log.txt        Training log and test confusion matrix
  threshold_results.json  Validation sweep and threshold test results
  gradcam/                Grad-CAM figures and examples.csv
  screenshots/            Web interface screenshots used in this README
web/
  src/                    React and TypeScript interface
```

The dataset and the PyTorch weights (`best.pt`) are not included. The ONNX model is included so the API can run without them.

## Running locally

Start the API:

```bash
cd api
pip install -r requirements.txt
uvicorn app:app --port 8000
```

In a second terminal, start the web interface:

```bash
cd web
npm install
npm run dev
```

Open http://localhost:5173. The development server forwards `/api` requests to the local API, so no further configuration is needed.

To run the API tests:

```bash
cd api
pip install pytest httpx
pytest -q
```

## Reproducing the results

1. Download [HAM10000 from Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and extract it to `data/`.
2. Create the splits: `python model/split.py`
3. In a Kaggle notebook with a GPU, attach the HAM10000 dataset and the split files. Set `DATA_ROOT` and `SPLIT_DIR` at the top of `train.py`, then run it. It writes `best.pt` and `metrics.json`.
4. In the same notebook, run `gradcam.py` and `threshold.py`.
5. To regenerate the ONNX model, place `best.pt` at `model/weights/best.pt` and run `python model/export_onnx.py model/weights/best.pt`. This requires PyTorch.

The code uses PyTorch, torchvision, scikit-learn, NumPy, Pillow, and Matplotlib for training, and FastAPI and ONNX Runtime for serving. Python package versions are not pinned for the training code, which ran in Kaggle's default environment. The web interface's dependencies are pinned in `web/package-lock.json`.

## Roadmap

- [x] Lesion-level splits and EfficientNet-B0 training
- [x] Grad-CAM figures
- [x] Validation-based threshold analysis
- [x] FastAPI service with tests
- [x] React web interface
- [x] Public deployment (Render API and Vercel web interface)
- [ ] Review of Grad-CAM localisation across a random sample of melanomas
- [ ] Evaluation on an independent dataset

## Data license and citation

HAM10000 is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Any use of the dataset must be non-commercial, and any derived work must be shared under the same license. Cite the dataset as:

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161

---

Author: Gunjan Khatri
Last updated: December 2026
