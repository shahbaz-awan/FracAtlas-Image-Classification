# FracAtlas Fracture Classification

Binary bone-fracture classifier (Fractured / Non-fractured) built on frozen
NASNetMobile features, trained on the [FracAtlas](https://figshare.com/articles/dataset/The_dataset/22363012)
X-ray dataset (4,083 images, 717 fractured / 3,366 non-fractured).

## Results

Evaluated on a held-out test set (798 images, stratified split, never seen
during training) with a fixed random seed.

| Metric | Value |
|---|---|
| Accuracy | 0.8346 |
| ROC AUC | 0.8209 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Non-fractured | 0.8897 | 0.9115 | 0.9005 | 655 |
| **Fractured** | **0.5433** | **0.4825** | **0.5111** | **143** |

Confusion matrix (rows = actual, columns = predicted):

|  | Pred: Non-fractured | Pred: Fractured |
|---|---|---|
| **Actual: Non-fractured** | 597 | 58 |
| **Actual: Fractured** | 74 | 69 |

![Confusion Matrix](assets/confusion_matrix.png)
![ROC Curve](assets/roc_curve.png)

### Why this is the honest result, not the flattering one

An earlier attempt (preserved in `notebooks/exploration.ipynb`, before this
cleanup) reported 82.5% test accuracy - but its validation accuracy was
frozen at 0.8240 from epoch 2 onward, identical to the dataset's majority-
class ratio (3,366/4,083 = 0.8244). That model had almost certainly learned
to predict "non-fractured" for every input - accurate-looking, clinically
useless. No confusion matrix was ever generated to catch it.

This run adds `class_weight='balanced'` and the result above is genuinely
different in kind: 83.46% accuracy that's only marginally above the
majority baseline, but a Fractured-class recall of 48% instead of ~0% -
the model is actually attempting to discriminate, not just guessing the
common class every time. That the accuracy barely moved while the
per-class recall moved from ~0 to 48% is exactly why accuracy alone is the
wrong headline metric for an imbalanced medical dataset.

## Sample predictions

![Sample Predictions](assets/sample_predictions.png)

## Error analysis

The model misses more fractures than it catches: 74 of 143 fractured
test images (52%) are classified as non-fractured. For a clinical
screening tool, false negatives here are the metric that matters most, and
this model's false-negative rate is too high to be useful unsupervised. Its
58 false positives out of 655 non-fractured images (8.9%) are comparatively
minor.

Looking at the borderline cases (sample predictions above): the model's
confidence tends to sit near the 0.5 threshold on its mistakes (0.29 for a
missed fracture, 0.51 for a false alarm) rather than being confidently
wrong - it's uncertain on hard cases rather than systematically fooled.
That suggests two concrete, cheap next steps rather than a bigger model:
(1) lowering the decision threshold below 0.5 would trade some precision
for recall, which is the right trade for a screening use case; (2) the
717 fractured training images is a small sample for a subtle visual signal
- more aggressive augmentation or oversampling the minority class (beyond
loss-level class weighting) is a natural next experiment.

The frozen NASNetMobile backbone (ImageNet features, never fine-tuned on
X-rays) is also a real ceiling: ImageNet features aren't selected for
subtle radiographic texture. Unfreezing and fine-tuning the last few
backbone blocks, with a low learning rate, is the most likely path to a
meaningfully better number than incremental head tuning.

---

## Setup

```bash
git clone https://github.com/shahbaz-awan/FracAtlas-Image-Classification.git
cd FracAtlas-Image-Classification
pip install -r requirements.txt
```

### Dataset

Download the FracAtlas dataset from Figshare:
**https://figshare.com/articles/dataset/The_dataset/22363012**

Extract it so the images live at `FracAtlas/images/Fractured/` and
`FracAtlas/images/Non_fractured/` (the two class folders as distributed).

Then validate/clean the images:

```bash
python -m src.data.prepare_dataset --dataset-root FracAtlas/images
```

### Train

```bash
python -m src.train --dataset-root FracAtlas/images --output-dir checkpoints
```

Trains for up to 25 epochs (early stopping on validation AUC, patience 5),
with `class_weight='balanced'` to compensate for the dataset's ~4.7:1 class
imbalance. Random seeds are fixed throughout (`--seed 42` by default) for
reproducibility - the same seed also determines the train/val/test split,
so `evaluate.py` always scores the exact same held-out test set that
`train.py` never saw. A handful of images in the dataset are truncated/
corrupt; both `train.py`'s `tf.data` pipeline and `evaluate.py`'s loader
skip them automatically rather than crashing (`ignore_errors()` and a
try/except respectively) - the exact count skipped is printed at runtime.

Real run on this machine (CPU): ~25 epochs, ~45-90s/epoch, best epoch 24.

### Evaluate

```bash
python -m src.evaluate --checkpoint checkpoints/fracatlas_nasnet.keras
```

Writes `assets/confusion_matrix.png`, `assets/roc_curve.png`,
`assets/sample_predictions.png`, and `checkpoints/metrics.json`.

---

## Architecture

```
src/
├── data/
│   ├── dataset.py           # shared, seeded train/val/test split
│   └── prepare_dataset.py   # corrupted-image cleanup + class balance report
├── models/
│   └── nasnet_classifier.py # frozen NASNetMobile + small classification head
├── train.py                 # training entrypoint
└── evaluate.py               # evaluation entrypoint (metrics, plots, samples)
notebooks/
└── exploration.ipynb         # original interactive exploration/EDA
assets/                        # committed result images
```

Frozen ImageNet-pretrained NASNetMobile backbone → GlobalAveragePooling2D →
Dense(256, relu) → Dropout(0.5) → Dense(128, relu) → Dropout(0.3) →
Dense(1, sigmoid). Only the head trains; the backbone is used purely as a
fixed feature extractor. 224×224 input, batch size 32, Adam @ 1e-4,
binary cross-entropy loss, `class_weight='balanced'`.

## What's in `archive/` (not shipped to GitHub)

This repo went through ~25 scripts while getting here - 11 near-duplicate
training script variants (differing mainly in how they loaded data: full
in-memory, `ImageDataGenerator`, `tf.data`, corrupted-image handling), a
PyTorch attempt, a scikit-learn Random Forest baseline, and several scripts
that programmatically authored a notebook through five revisions. None of
that history is deleted - it's kept locally in `archive/` - but it isn't
part of this repo's git history going forward.

Every one of those 11 training scripts crashed before completing a run
when actually executed: a missing `seaborn` import, a `flow_from_directory`
API bug, and - most commonly - `UnicodeEncodeError` from `print("✓ ...")`
hitting Windows' cp1252 console encoding the moment output was piped to a
log file (which is how all of them were run). It wasn't a set of real
architectural experiments so much as debugging iteration on getting a
pipeline to run at all; this cleanup fixes those bugs once, in one place,
and adds the class-weighting fix the imbalance actually needed.

## Honest limitations

- **717 fractured images total** is a small sample for a subtle visual
  signal; the 48% recall reported above should be read as "promising
  starting point," not "clinically ready."
- The backbone is frozen ImageNet features, never fine-tuned on X-rays -
  see "Error analysis" above for why that's likely the biggest lever left.
- No cross-validation - a single stratified 70/10/20 split. With only 143
  fractured test images, the reported metrics have real sampling variance;
  don't over-read the third decimal place.
- `SSD300-Bone-Fracture-Detection` (a separate repo) attempts fracture
  *localization* on the same dataset rather than whole-image classification
  - it's an earlier, weaker result (see that repo's README) and this
  classifier does not build on it.
