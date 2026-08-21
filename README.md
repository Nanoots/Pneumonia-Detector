# Pneumonia Detection from Chest X-rays

Binary classifier (NORMAL vs PNEUMONIA) built on an ImageNet-pretrained CNN,
plus a Streamlit app for uploading an X-ray and getting a verdict with a
Grad-CAM heat map.

## Pipeline

```bash
python cache_images.py                       # downscale originals -> cache/ (one time, ~2 min)
python split_data.py --data-dir cache        # patient-grouped 80/10/10 -> outputs/splits.csv
python train.py                              # transfer learning -> outputs/model.pt
python evaluate.py                           # held-out test metrics -> outputs/
streamlit run app.py                         # upload UI
```

## Design decisions

**Patient-grouped splitting.** Filenames encode the patient: `person1000_bacteria_2931`
and `person1000_virus_1681` are the same person. 3,875 pneumonia images come from
1,635 patients. A random split leaks patients across train and test and inflates
every score — `split_data.py` keeps each patient wholly inside one split and
asserts zero leakage.

**Imbalance via loss weight, not duplication.** 3,094 pneumonia vs 1,074 normal in
train. `BCEWithLogitsLoss(pos_weight = n_neg/n_pos)` rescales the majority class
instead of copying minority images, so no image is seen twice per epoch and the
minority class cannot be memorised.

**Two-phase transfer learning.** Two warm-up epochs with the backbone frozen let
the randomly-initialised head settle, then everything unfreezes with the backbone
on a 10x smaller LR under cosine decay. Mixed precision throughout.

**Model selection on AUC, threshold chosen separately.** AUC is threshold-free, so
the best checkpoint is not picked by a lucky 0.5 cut-off. The operating threshold
is then chosen on the *validation* split as the most specific point that still
reaches 95% sensitivity — missing pneumonia costs more than a false alarm. The
test split is touched exactly once, at the end.

**Gentle augmentation.** Chest films are upright and centred. Rotation is capped at
10 degrees with 5% translation and mild brightness/contrast jitter; anything more
invents anatomy that does not occur in practice.

## Metrics that matter

The classes are 74/26, so accuracy alone is misleading — always predicting
"pneumonia" already scores 74%. Read **sensitivity** (pneumonia caught),
**specificity** (normal films not falsely flagged) and **ROC-AUC** instead.

## Tuning

```bash
python train.py --arch densenet121 --batch-size 16     # stronger backbone, less VRAM per step
python train.py --arch resnet50 --batch-size 16
python train.py --min-sensitivity 0.98                 # miss fewer cases, accept more false alarms
python train.py --epochs 25 --patience 8
```

On a 4 GB GPU keep `--batch-size 32` for resnet18 and drop to 16 for resnet50 /
densenet121.

## Results

Internal test split (517 images, 285 patients, none seen in training):

| metric | @0.50 | @0.979 (tuned on val) |
|---|---|---|
| accuracy | 0.928 | **0.973** |
| sensitivity | 1.000 | 0.987 |
| specificity | 0.724 | 0.933 |
| ROC-AUC | 0.996 | 0.996 |

## External validation — THIS IS THE IMPORTANT PART

`external_validate.py` scored the same model on 10 de-identified adult films
from a local hospital (`deid/`, 5 pneumonia / 5 normal):

| metric | internal test | hospital films |
|---|---|---|
| ROC-AUC | 0.996 | **0.60** |
| sensitivity @ tuned threshold | 0.987 | **0/5** |
| accuracy | 0.973 | 0.30 |

**The model does not transfer.** Two *normal* adult films score 98–99%
"pneumonia" under every preprocessing variant tried (resize+crop, border-trim,
lung-field crop — see the framing sweep in the project history: AUC stayed
0.60–0.72). Grad-CAM shows the model attending to the mediastinum and
diaphragm rather than lung parenchyma, which is what you would expect from a
network that learned paediatric thoracic proportions.

Causes, in order of likely weight:
1. **Population shift** — training data is paediatric (Guangzhou Women and
   Children's Medical Center); the hospital films are adults aged 38–47.
   Adult and child chests differ in cardiothoracic ratio, lung field shape and
   bone density.
2. **Acquisition shift** — different detector, different post-processing curve,
   portrait framing that includes shoulders and upper abdomen. Near-black pixel
   fraction is 0.25 in the hospital films vs 0.04–0.09 in training.
3. **Threshold miscalibration** — 0.979 was tuned on paediatric validation data
   and is meaningless on this domain. This is the *smallest* of the three
   problems; recalibrating alone does not fix a 0.60 AUC.

10 images cannot validate or invalidate a model — the 95% CI on sensitivity
here is [0%, 43%]. What it does establish is that transfer cannot be assumed.

## If this is intended for clinical use

A model that informs patient care is a regulated medical device in essentially
every jurisdiction (FDA SaMD / EU MDR / local equivalent). Software of this kind
requires prospective clinical validation, a named clinical owner, and reporting
that keeps a clinician in the loop — a trained checkpoint is not the deliverable.
Before then this repository is a research prototype, and no output of it should
reach a patient chart.

The technical path to a model that could *earn* local validation:

1. **Collect local data.** For the *test set alone*, ±5% precision on a
   sensitivity near 0.90 needs ~140 pneumonia and ~140 normal cases
   (`n = z²p(1-p)/e²`). For fine-tuning, budget several hundred to a few
   thousand more, radiologist-labelled, with the report as ground truth.
2. **Split by time, not at random.** Train on older studies, test on the most
   recent months. This is the only split that catches scanner drift and
   protocol change.
3. **Fine-tune rather than restart** — keep the ImageNet + paediatric weights as
   initialisation, then adapt on local adult films at a low LR.
4. **Match preprocessing to the local films.** Trim the collimation border,
   crop to the lung field, and re-check that Grad-CAM lands on parenchyma.
5. **Re-calibrate the threshold on local data,** and report sensitivity /
   specificity with confidence intervals, per subgroup (age, sex, scanner).
6. **Keep a "cannot assess" band.** Films landing near the threshold should be
   routed to a human rather than assigned a label.

## Privacy

The hospital exports carry burned-in patient identifiers — accession number,
initials, **date of birth**, sex and age — plus accession and exam timestamp in
the filename. `deidentify.py` masks the pixels and renames the files;
`outputs/deid_mapping.csv` holds the link back and is confidential. Do not send
the originals, or the mapping, to any external service. Confirm you have ethics
approval and a data-use agreement covering this dataset.
