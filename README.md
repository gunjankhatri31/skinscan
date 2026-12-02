SkinScan: Melanoma Screening from Dermatoscopic Images

SkinScan is a research prototype that estimates the probability that a pigmented skin lesion is melanoma. It combines an EfficientNet-B0 classifier trained on the HAM10000 dataset, a FastAPI service that returns predictions and Grad-CAM heatmaps, and a React web interface.

Research and educational use only. This is not a medical device. Do not use it for diagnosis or treatment decisions.

Status: Model training, threshold analysis, the API, and the web interface are complete. Public deployment is pending.

Results

The held-out test set contains 1,503 images from 1,120 lesions, including 172 melanomas. Results are reported at two thresholds: 0.50 (the default) and 0.23 (selected on validation data, as described below).

Threshold	Melanoma sensitivity	Melanoma precision	Benign lesions flagged	Macro-F1
0.50 (default)	65.7% (113 of 172)	47.5% (113 of 238 flagged)	9.4% (125 of 1,331)	0.740
0.23 (screening)	87.2% (150 of 172)	33.6% (150 of 447 flagged)	22.3% (297 of 1,331)	0.676

Notes:

At 0.50, the confusion matrix is: 1,206 benign lesions correctly classified and 125 flagged; 113 melanomas detected and 59 missed.
Accuracy at 0.50 is 87.8%. It is not a useful headline metric here, because classifying every image as benign would score 88.6%.
The training log reports 124 benign false alarms at 0.50. That figure comes from the mixed-precision evaluation during training. The table uses the full-precision evaluation in threshold.py, which gives 125. The difference is one image.
At 0.23, the 95% confidence interval for melanoma sensitivity is roughly 81% to 91%.

Full training history and metrics are in results/metrics.json, the training log in results/training_log.txt, and the complete threshold sweep in results/threshold_results.json.

Threshold selection

The screening threshold was chosen on the validation set, before the test set was scored, using this rule: choose the highest threshold whose validation melanoma sensitivity is at least 0.85. The 0.85 target is a project choice, not a clinical standard.

Threshold	Validation sensitivity	Validation precision	Benign lesions flagged
0.50	0.622	0.438	9.9%
0.24	0.829	0.317	22.2%
0.23	0.854	0.317	22.9%

Sensitivity changes by 2.5 percentage points between 0.23 and 0.24. The selected value therefore depends on the validation split, and a different split could select a different threshold.

Grad-CAM explanations

Grad-CAM is computed from EfficientNet-B0's final convolutional block. For a 224 × 224 input, this block produces a 7 × 7 map, so each cell of the heatmap covers about 32 × 32 pixels.

The figures below show three randomly selected test images per group (seed 42).

Correctly flagged melanomas

Missed melanomas

Benign lesions flagged as melanoma

Location of the strongest response on the first five melanomas in the metadata file

Image	Probability	Flagged at 0.23	Location of strongest response
ISIC_0025964	66.4%	Yes	Off the lesion, lower-right corner
ISIC_0027190	56.7%	Yes	Off the lesion, just outside the left border
ISIC_0028086	67.3%	Yes	On the lesion, along the right border
ISIC_0030623	78.6%	Yes	On a separate small red lesion in the same image
ISIC_0031023	94.1%	Yes	On the lesion

In three of these five examples, the strongest response lies off the main lesion. These five images are the first five melanomas in the metadata file, not a random sample, so they do not estimate how often this occurs.

Grad-CAM shows where the network responded most strongly. It does not establish which features determine the score.

Dataset

HAM10000 contains 10,015 dermatoscopic images from 7,470 lesions across seven diagnostic categories. Melanoma accounts for 1,113 images (11%) and melanocytic nevi for 6,705 (67%). The images were collected at the Medical University of Vienna and a private practice in Queensland, Australia. Diagnoses were confirmed histopathologically for more than half of the cases, and by follow-up, expert consensus, or in vivo confocal microscopy for the remainder.

The classification task is binary: melanoma versus all other categories.

Splits are assigned by lesion and stratified by diagnosis, with seed 42. All images of a lesion are placed in the same split, and model/split.py checks for overlap before writing the split files.

Split	Lesions	Images	Melanoma images
Train	5,230	7,027	777
Validation	1,120	1,485	164
Test	1,120	1,503	172
Model and training
Architecture: EfficientNet-B0 with ImageNet weights. The final layer is replaced with a two-class output.
Phase 1: Classifier head only, 3 epochs, learning rate 1e-3.
Phase 2: Full network, up to 12 epochs, learning rate 1e-4, AdamW, cosine schedule.
Early stopping: Training stops after 4 epochs without improvement in validation macro-F1. The run stopped after epoch 10.
Model selection: Epoch 6, with validation macro-F1 of 0.719.
Loss: Cross-entropy weighted by inverse class frequency.
Augmentation: Random resized crop (scale 0.75 to 1.0), horizontal and vertical flips, rotation up to 20 degrees, and colour jitter.
Input and hardware: 224 × 224 pixels, batch size 32, mixed precision, NVIDIA T4 GPU on Kaggle.

The validation and test sets were not used for training.

Application
API (api/)

A FastAPI service with two endpoints:

GET /health returns the service status and whether the model is loaded.
POST /predict?heatmap=true accepts a JPEG, PNG, or WebP image of up to 10 MB. It returns the melanoma probability, flags at 0.50 and 0.23, and a Grad-CAM overlay as a base64-encoded PNG.

Errors: 415 for an unsupported file type, 413 for a file over 10 MB, and 400 for a file that cannot be read as an image.

The test suite (api/test_api.py) contains six tests, all passing. The tests use a randomly initialised model, so they do not require the trained weights.

Web interface (web/)

Built with React 18, TypeScript, and Vite. The interface supports:

Image upload by drag and drop or file selection, with type and size checks
Display of the uploaded image and the Grad-CAM overlay
The probability, with markers at 0.23 and 0.50
The outcome at each threshold and the test-set performance figures

In development, requests to /api are forwarded to the local API. Production builds read the API address from the VITE_API_URL environment variable.

Limitations
Missed melanomas. At 0.50, about one in three melanomas (34%) is missed. At 0.23, about one in eight (13%) is missed.
Low precision. At 0.23, about two in three melanoma flags are false alarms. Any screening use would require clinician review of every flag.
Small melanoma test set. With 172 melanomas, estimates are uncertain. The 95% interval for sensitivity at 0.23 is roughly 81% to 91%.
Threshold sensitivity. Validation sensitivity changes by 2.5 percentage points between thresholds 0.23 and 0.24.
Single split, seed, and run. Results come from one split and one training run. Variation across seeds has not been measured.
Dataset scope. HAM10000 comes from two sources and has limited demographic and skin-tone diversity. Performance on other populations, imaging devices, or clinical settings has not been measured.
Image artefacts. Some images contain black borders and hair. The model has not been tested for its sensitivity to these features.
Localisation. Grad-CAM at 7 × 7 gives coarse localisation. In three of five melanoma examples, the strongest response lies off the main lesion.
No external or prospective validation. The model has not been evaluated on an independent dataset or in a clinical study.
Repository structure
api/
  app.py                  FastAPI service: /health and /predict
  test_api.py             API tests
model/
  split.py                Lesion-level, diagnosis-stratified split
  train.py                EfficientNet-B0 training and evaluation (run on Kaggle)
  gradcam.py              Grad-CAM figures and example selection (run on Kaggle)
  threshold.py            Validation-based threshold selection and test scoring (run on Kaggle)
results/
  metrics.json            Per-epoch history and validation and test metrics
  training_log.txt        Training log and test confusion matrix
  threshold_results.json  Validation sweep and threshold test results
  gradcam/                Grad-CAM figures and examples.csv
web/
  src/                    React and TypeScript interface

The dataset and model weights are not included. The API expects the trained weights at model/weights/best.pt.

Reproducing the results
Download HAM10000 from Kaggle and extract it to data/.
Create the splits: python model/split.py
In a Kaggle notebook with a GPU, attach the HAM10000 dataset and the split files. Set DATA_ROOT and SPLIT_DIR at the top of train.py, then run it. It writes best.pt and metrics.json.
In the same notebook, run gradcam.py and threshold.py.
Place best.pt at model/weights/best.pt.
Start the API: cd api && uvicorn app:app --port 8000
Start the web interface: cd web && npm install && npm run dev

Python package versions are not pinned for the training code, which ran in Kaggle's default environment. The web interface's dependencies are pinned in web/package-lock.json.

Roadmap
[x] Lesion-level splits and EfficientNet-B0 training
[x] Grad-CAM figures
[x] Validation-based threshold analysis
[x] FastAPI service with tests
[x] React web interface
[ ] Public deployment of the API and web interface
[ ] Review of Grad-CAM localisation across a random sample of melanomas
[ ] Evaluation on an independent dataset
Data license and citation

HAM10000 is licensed under CC BY-NC-SA 4.0. Any use of the dataset must be non-commercial, and any derived work must be shared under the same license. Cite the dataset as:

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161. https://doi.org/10.1038/sdata.2018.161

Author: Gunjan Khatri Last updated: December 2026