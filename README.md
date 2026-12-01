SkinScan: Melanoma Detection in Dermatoscopic Images

SkinScan is a deep learning classifier that estimates the probability that a pigmented skin lesion is melanoma. It fine-tunes an ImageNet-pretrained EfficientNet-B0 on the HAM10000 dataset, evaluates it on lesion-level held-out splits, explores a decision threshold chosen on validation data, and explains predictions with Grad-CAM heatmaps.

Research and educational project. Not a medical device. Do not use it for diagnosis.

Results

Test set: 1,503 images from lesions not seen during training, including 172 melanoma images. The checkpoint was chosen by validation macro-F1 (best epoch 6), and the test set was scored once for these results. The default threshold of 0.5 is reported here. A lower, high-sensitivity threshold is covered in the next section.

Metric	Value
Macro-F1	0.741
Melanoma recall (sensitivity)	0.657 (113 of 172)
Melanoma precision	0.477 (113 of 237 flagged)
Melanoma F1	0.553
Non-melanoma recall (specificity)	0.907
Accuracy	0.878

Accuracy is not the main metric here. Predicting "other" for every image scores 0.886 on this test set, because 89% of images are not melanoma. Use macro-F1 and melanoma recall to compare models.

Confusion matrix (rows are true labels, columns are predictions)

	Predicted other	Predicted melanoma
True other (1,331)	1,207	124
True melanoma (172)	59	113

At the default threshold of 0.5, the model misses about one in three melanomas (59 of 172). It also flags about 9% of benign lesions (124 of 1,331), so fewer than half of its melanoma flags are correct. The 95% confidence interval for melanoma recall is roughly 56% to 75%, because the test set has only 172 melanoma images.

Full metrics and per-epoch history: results/metrics.json. Training log and confusion matrix: results/training_log.txt.

Threshold analysis

The default threshold of 0.5 misses about a third of melanomas. To test whether a lower threshold helps, the threshold was selected on the validation set, using a rule fixed before the test set was scored: choose the highest threshold whose validation melanoma recall is at least 0.85. The 85% target is a design choice made for this project, not a clinical standard.

Threshold 0.23 met the target on validation, with recall of 0.854 (140 of 164 melanomas). Threshold 0.24 dropped to 0.829 on validation, so recall changes by several points between adjacent thresholds, and the exact value is not stable.

Validation (used to choose the threshold)

Threshold	Melanoma recall	Melanoma precision	Benign flagged	Macro-F1
0.50	0.622	0.438	9.9%	0.719
0.23	0.854	0.317	22.9%	0.662

Test (scored once at each threshold; the 0.5 column is a full-precision rerun, which differs by one benign image from the training log)

Metric	Threshold 0.5	Threshold 0.23
Melanoma recall	0.657 (113 of 172)	0.872 (150 of 172)
Melanomas missed	59	22
Benign lesions flagged	125 of 1,331 (9.4%)	297 of 1,331 (22.3%)
Melanoma precision	0.475	0.336
Macro-F1	0.740	0.676

At 0.23, the model catches 37 more melanomas but flags 172 more benign lesions. About two of every three melanoma flags are false alarms. Any screening use at this threshold would need a clinician to review every flag. The threshold results are in results/threshold_results.json, which includes the full validation sweep from 0.05 to 0.95.

Grad-CAM explanations

Grad-CAM highlights the image regions that most influenced the melanoma score. Each figure shows the lesion image (top) and the heatmap overlay (bottom). Examples were drawn at random from three groups using seed 42.

Melanoma correctly detected

Melanoma missed

Benign lesions flagged as melanoma

Heatmaps show where the network responded. They do not show why a lesion is malignant, and they can highlight irrelevant features such as borders or artifacts. The Grad-CAM script recomputes predictions in full precision, so its false-alarm count (125) differs by one from the mixed-precision evaluation in the training log (124).

Dataset

HAM10000 contains 10,015 dermatoscopic images from 7,470 unique lesions, across seven diagnostic categories. Melanoma accounts for 1,113 images (11%), and melanocytic nevi for 6,705 (67%). Images come from the Medical University of Vienna and a private practice in Queensland, Australia. Diagnoses were confirmed by histopathology for more than half of the cases, and by follow-up, expert consensus, or in-vivo confocal microscopy for the rest.

The task is binary: melanoma versus all other diagnoses.

Splits. Splits are made by lesion and stratified by diagnosis, with seed 42. All images of a lesion go into the same split, and the split script checks for overlap before writing files.

Split	Lesions	Images	Melanoma images
Train	5,230	7,027	777
Validation	1,120	1,485	164
Test	1,120	1,503	172
Method
Model: EfficientNet-B0 with ImageNet weights. The final layer is replaced with a two-class output.
Phase 1: Train only the classifier head for 3 epochs (learning rate 1e-3, backbone frozen).
Phase 2: Fine-tune the whole network for up to 12 epochs (learning rate 1e-4, AdamW, cosine schedule).
Early stopping: Stop after 4 epochs without improvement in validation macro-F1. The run stopped after epoch 10.
Class imbalance: Cross-entropy loss weighted by inverse class frequency.
Augmentation: Random resized crop, horizontal and vertical flips, rotation up to 20 degrees, and color jitter.
Input and hardware: 224 × 224 pixels, batch size 32, mixed precision on an NVIDIA T4 GPU in Kaggle.

Validation macro-F1 peaked at 0.719 in epoch 6 and fluctuated between 0.68 and 0.72 across epochs 5 to 10.

Limitations
Melanoma misses. About one in three melanomas was missed at the default threshold, and 22 of 172 (about one in eight) at threshold 0.23. The model must not be used to rule out melanoma.
Low precision. At threshold 0.23, about two of three melanoma flags are false alarms. At 0.5, more than half are. In a screening setting, either setting would mean many unnecessary referrals.
Small melanoma test set. With 172 melanoma images, the recall estimate is uncertain (roughly 56% to 75% at threshold 0.5).
Threshold depends on one split. The 0.23 threshold was selected on one validation set. Recall moves several points between adjacent thresholds, so a different split could select a different value.
Single split and run. Results come from one split (seed 42) and one training run. Variability across seeds has not been measured.
Limited dataset diversity. HAM10000 has limited demographic and skin-tone diversity and comes from two sources. Performance on other populations, skin tones, cameras, or clinical settings is unknown.
No clinical validation. The model has not been tested prospectively or on external data.
Repository structure
model/
  split.py          Lesion-level, diagnosis-stratified split
  train.py          EfficientNet-B0 training and evaluation
  gradcam.py        Grad-CAM figures and example selection
  threshold.py      Validation-based threshold selection and test scoring
results/
  training_log.txt       Full training log and test confusion matrix
  metrics.json           Per-epoch history and validation and test metrics
  threshold_results.json Validation sweep and threshold test results
  gradcam/               Grad-CAM figures and examples.csv

The dataset and model weights are not included. Download HAM10000 from Kaggle, and regenerate the weights by running train.py.

Reproducing the results
Download HAM10000 from Kaggle and extract it to data/.
Create the splits:
python model/split.py

This writes data/splits/train.csv, val.csv, and test.csv.

In a Kaggle notebook with a GPU, attach the HAM10000 dataset and the split files. Set DATA_ROOT and SPLIT_DIR at the top of train.py to the Kaggle input paths, then run it. It writes best.pt and metrics.json.
In the same notebook, with best.pt attached, run gradcam.py to generate the figures.
Run threshold.py in the same notebook to reproduce the threshold analysis.

The code uses PyTorch, torchvision, scikit-learn, NumPy, Pillow, and Matplotlib. Versions are not pinned. The results were produced in Kaggle's default Python environment.

Roadmap
[x] Decision-threshold analysis on validation data, reported on the test set
[ ] FastAPI backend that returns the prediction and Grad-CAM heatmap for an uploaded image
[ ] React and TypeScript frontend
[ ] Public deployment
Data license and citation

HAM10000 is licensed under CC BY-NC-SA 4.0. Any use of the dataset must be non-commercial, and any work derived from it must be shared under the same license. Cite the dataset as:

Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data, 5, 180161. https://doi.org/10.1038/sdata.2018.161

Author: Gunjan Khatri