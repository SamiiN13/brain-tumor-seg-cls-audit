# Brain Tumour MRI: Multi-Task Segmentation + Classification, Audited

A U-Net with a shared ResNet-34 encoder that **segments** the tumour and **classifies** the slice
(glioma, meningioma, pituitary, no tumour) on **BRISC 2025**. The model is the easy part; the project
asks whether the usual ~99% accuracy on this kind of benchmark can be trusted:

1. **Duplicate audit.** How many BRISC *test* images have an exact or near-identical copy in *train*?
   The model is scored separately on the **clean** and **contaminated** parts of the test set.
2. **External test.** The model is trained on BRISC only, then tested on **BDNeuro-MRI**, brain MRI
   described as coming from a hospital in Bangladesh, with images that also occur in BRISC removed
   (it turns out 40% of BDNeuro is pixel-identical to BRISC training images).
3. **Does multi-task learning help?** The same network and training code, run three ways:
   multi-task, classification-only and segmentation-only.

Every number comes with a 95% bootstrap confidence interval, and class probabilities are calibrated
(temperature scaling on the validation split).

> Research and portfolio project. Not a medical device and not for diagnosis.

## Results

Single training run (seed 42) per model, BRISC 2025 official split (1,000 test images), external test on BDNeuro-MRI. Full tables: [`results/RESULTS.md`](results/RESULTS.md).

### 1. About 1 in 10 BRISC test images is already in the training set

| | Test images | Share |
|---|---|---|
| Exact pixel-for-pixel copies of a training image | **101** | **10.1%** |
| Exact or near-identical copies (NCC ≥ 0.97) | 108 | 10.8% |
| ...of which meningioma | 99 of 306 meningioma test images | 32% |
| Copied pairs with conflicting labels | 0 | |

The rate barely moves with the threshold (10.3–10.8% for NCC 0.97–0.995), so it is not an artefact of the
detector. The borderline pairs (NCC ≈ 0.97) are neighbouring slices of the same scan, not exact copies.

### 2. The leak inflates scores, but much less than a naive comparison suggests

Segmentation (Dice on tumour images, 95% CI):

| Model | All test | Clean test (892) | Leaked test (108) |
|---|---|---|---|
| Multi-task | 0.876 (0.865–0.888) | 0.864 (0.852–0.876) | 0.959 (0.955–0.964) |
| Segmentation-only | 0.875 (0.864–0.887) | 0.864 (0.851–0.876) | 0.956 (0.949–0.962) |

Leaked images score about 0.09 Dice higher than clean ones, but almost all of them are meningiomas,
which are easier to segment (Dice 0.94 vs 0.77 for glioma). Re-weighting the clean images to the same
tumour mix, the leaked images score only **+0.023 Dice** higher (0.956 vs 0.933, segmentation-only model).
Leakage inflates whole-test Dice by about 0.01.

### 3. Classification is saturated; multi-task learning is free

| Model | Accuracy | Macro-F1 (95% CI) | Dice |
|---|---|---|---|
| Multi-task | **0.997** | 0.997 (0.994–1.000) | **0.876** |
| Classification-only | 0.996 | 0.997 (0.992–0.999) | n/a |
| Segmentation-only | n/a | n/a | 0.875 |

3 errors in 1,000 (two pituitary and one glioma predicted as meningioma); all 140 no-tumour slices correct,
and no false tumour regions on them. One shared network does both tasks as well as two specialised ones.

### 4. The "external" dataset overlaps the training set too

BDNeuro-MRI (5,941 brain MRI images, described as from a hospital in Bangladesh) was meant as an independent test.
The audit found:

| | BDNeuro images |
|---|---|
| Pixel-for-pixel identical to a BRISC **training** image | **2,381 (40.1%)** |
| Identical or near-identical (NCC ≥ 0.99) | 2,748 |
| Any copy in BRISC train (NCC ≥ 0.97) | 2,772 (46.7%) |
| ...of which in BDNeuro's own test split | 397 |
| Same class label on both copies | 99.9% |

Both datasets appear to draw on the same public image collections. Without the audit, "external" accuracy
looks better than it is:

| Model | BRISC test | BDNeuro test (all) | **BDNeuro test, overlap removed** |
|---|---|---|---|
| Multi-task | 0.997 | 0.958 | **0.929** |
| Classification-only | 0.996 | 0.944 | **0.900** |

Macro-F1 on the overlap-free BDNeuro test: multi-task 0.920 (0.895–0.944), classification-only 0.895 (0.866–0.922).

On genuinely unseen images accuracy falls by about 7 points, and the multi-task model holds up about 3 points
better than the classification-only model, although both scored the same on BRISC. This is a single
training run and the confidence intervals overlap, so it is a lead to confirm with more seeds, not a result.

| Predictions (worst, median and best Dice; misclassified) | Train/test duplicates found by the audit |
|---|---|
| ![examples](results/figures/examples_brisc_test.png) | ![duplicates](results/figures/train_test_duplicate_examples.png) |

## What is different from a standard BRISC project

- **Masks are linked by image content, not file name.** BRISC's `classification_task/` and
  `segmentation_task/` folders are numbered independently, so matching by file name silently drops
  most masks. `brainmri.indexing` links them by exact pixel hash, then by a strict perceptual-hash +
  correlation check, and reports how many links each method made.
- **No-tumour slices supervise segmentation too.** Their mask is known to be empty, which teaches the
  model not to hallucinate tumours. The false-detection rate on no-tumour slices is reported.
- **Official split, duplicate-aware validation.** Training uses BRISC's own train/test split; the
  validation split is carved from train so that no duplicate group sits on both sides.
- **Honest evaluation.** Bootstrap confidence intervals, calibration (ECE, reliability diagrams),
  tumour-vs-no-tumour sensitivity and specificity, clean/contaminated test subsets and an external test set.

## How it works

```mermaid
flowchart LR
    A[BRISC 2025<br/>classification_task + segmentation_task] --> B[indexing<br/>link masks by content]
    B --> C[audit<br/>pHash + dHash + NCC<br/>duplicate groups]
    X[BDNeuro-MRI] --> C
    C --> D[train x3<br/>multi-task / cls-only / seg-only]
    D --> E[evaluate<br/>test all / clean / contaminated / external]
    E --> F[results/RESULTS.md<br/>figures, demo model]
```

| Component | Choice |
|---|---|
| Network | U-Net, ResNet-34 encoder (ImageNet), classification head on the deepest features (`segmentation_models_pytorch`) |
| Loss | BCE + soft Dice (segmentation), cross-entropy with label smoothing 0.05 (classification), equal weights |
| Training | 256×256, AdamW, warm-up + cosine schedule, mixed precision, early stopping on validation (macro-F1 + Dice)/2 |
| Augmentation | flips, ±15° rotation, scale/shift, brightness/contrast, light noise |
| Evaluation | flip test-time augmentation, temperature scaling fitted on validation, 1,000-sample bootstrap CIs |

## Run it

### On Google Colab (free GPU, no account verification)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SamiiN13/brain-tumor-seg-cls-audit/blob/main/notebooks/colab_run.ipynb)

Choose a T4 GPU runtime, then *Run all*. BRISC is downloaded automatically, and results are saved to
Google Drive, so a disconnected session can be resumed by running again.

### On Kaggle

Open [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb) on Kaggle, turn on GPU and Internet,
attach the `brisc2025` dataset (and BDNeuro-MRI, uploaded as a private dataset), then *Run all*.
It downloads `results.zip` with the tables, figures and the exported model.

### Locally or step by step

```bash
pip install -e .

python -m brainmri.indexing --data-root /path/to/brisc2025 --out outputs/index.csv
python -m brainmri.external --root /path/to/BDNeuro-MRI --name bdneuro --out outputs/bdneuro_index.csv
python -m brainmri.audit --index outputs/index.csv --external-index outputs/bdneuro_index.csv --out outputs/audit

python -m brainmri.train --config configs/multitask.yaml --audit-dir outputs/audit --out runs/multitask
python -m brainmri.evaluate --run runs/multitask --audit-dir outputs/audit --tta \
    --external bdneuro=outputs/bdneuro_index.csv --external-groups outputs/audit/external_groups.csv

python -m brainmri.report --runs runs/multitask runs/cls_only runs/seg_only --audit-dir outputs/audit
```

### Demo app

```bash
python -m brainmri.export --run runs/multitask --out app/model.pt
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Online: upload `model.pt` to a Hugging Face model repo, deploy `app/streamlit_app.py` on Streamlit
Community Cloud (Python 3.12), and add the secret `HF_REPO_ID = "<user>/<repo>"`. The app installs
CPU-only PyTorch from `app/requirements.txt`.

### Repeated runs

```bash
python -m brainmri.seeds --runs-dir runs --out results
```

Combines runs named `<config>_s<seed>`: mean ± SD across seeds, a paired multi-task vs
classification-only comparison (McNemar per seed, bootstrap CI of the seed-averaged difference) and a
class-stratified bootstrap CI for the leakage effect.

### Tests

```bash
pytest -q
```

The tests build a small synthetic dataset with BRISC's quirks (independently numbered task folders,
re-encoded copies, planted train/test leaks, an external set with overlapping images) and run the whole
pipeline on CPU: linking, audit, all three training modes, evaluation, report, export and the demo's inference.

## Repository layout

```
src/brainmri/
  indexing.py    scan BRISC, link classification images to masks by content
  hashing.py     file/pixel hashes, perceptual hashes, thumbnails
  audit.py       duplicate pairs, groups, clean/contaminated flags, figures
  external.py    index any folder-per-class dataset (BDNeuro-MRI, Kaggle-style sets)
  data.py        dataset, augmentations, duplicate-aware validation split
  model.py       multi-task U-Net
  losses.py      BCE + Dice + cross-entropy, with switches for single-task baselines
  train.py       training loop
  evaluate.py    metrics on every test set, calibration, figures
  metrics.py     Dice/IoU, macro-F1, AUROC, ECE, bootstrap CIs, temperature scaling
  report.py      results/RESULTS.md across runs
  seeds.py       statistics across repeated runs (seeds)
  export.py      slim fp16 checkpoint for the app
  demo.py        single-image inference used by the app
configs/         multitask.yaml, cls_only.yaml, seg_only.yaml
notebooks/       kaggle_run.ipynb
app/             Streamlit demo
tests/           synthetic end-to-end tests
```

## Data

- **BRISC 2025**: 6,000 contrast-enhanced T1 MRI slices with radiologist-reviewed masks (5,000 train / 1,000 test).
  Fateh et al., *Scientific Data* (2026), doi:10.1038/s41597-026-06753-y. Kaggle: `briscdataset/brisc2025`.
- **BDNeuro-MRI**: 5,941 T1 contrast-enhanced brain MRI images from a hospital in Bangladesh, same four classes.
  Mendeley Data, doi:10.17632/zwr4ntf94j.

Datasets are not included in this repository; follow each dataset's licence.

## Limitations

- Duplicates are detected on 2D slices by image similarity. Without patient IDs, two different slices
  from the same patient can still sit in train and test; the clean subset is an upper bound on cleanliness.
- The audit thresholds trade missed copies against false matches. The summary reports results at
  several thresholds, and `borderline_pairs_check_by_eye.png` shows the closest calls for manual checking.
- BDNeuro-MRI has no masks, so segmentation is only evaluated on BRISC.
- One training run per model so far. Differences between models smaller than their confidence intervals
  (e.g. multi-task vs classification-only on BDNeuro) need repeated runs with different seeds.
- Single 2D slices, single sequence (T1 contrast-enhanced). No 3D context.

## Acknowledgements

Inspired by CSE428 (Image Processing) course projects at BRAC University. Built with
[segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch),
[Albumentations](https://albumentations.ai) and [ImageHash](https://github.com/JohannesBuchner/imagehash).

## Licence

MIT, see [LICENSE](LICENSE). Author: Samiha Nowshin.
