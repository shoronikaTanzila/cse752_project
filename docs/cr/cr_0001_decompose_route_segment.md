# CR 0001: Decompose, Route, Segment

Source: `docs/Capstone plan - Decompose, Route, Segment.pdf`

## 1. Goal

Build one notebook that trains and evaluates M0 to M6 on BRISC and answers this question: does **routing** the helper-task answers into the decoder (M3) beat using them as **extra practice only** (M2)?

**Deliverable:** `notebooks/decompose_route_segment.ipynb`. All code lives in it, with no `.py` modules. This is a deliberate exception to the module convention in `CLAUDE.md`.

**Not in this CR:** the paper, the slides, other datasets, 3D data.

## 2. Facts that shape the work

Checked in the BRISC manifest and the pre-read papers:

| Finding | What we do about it |
|---|---|
| The segmentation folders hold only tumor images (3,933 train, 860 test). The 1,067 train and 140 test healthy images are only in `classification_task` | Load all images from `classification_task`, join masks by filename, use an all-zero mask for healthy images |
| 7 test images have exact copies in train, although the BRISC paper says duplicates were removed | Remove the train copies. Keep the official test set |
| 46 groups of exact duplicates in total | Keep each group on one side of the train/validation split |
| Native size gives away the class. All glioma images are 512 × 512, but 67% of healthy train images and 84% of healthy test images are not | T1 may learn image size or padding instead of tumors. Report T1 and false positives separately for 512 × 512 and other sizes |
| Meningioma shifts between splits: 10% of train images are not 512 × 512, against 39% of test | Report meningioma Dice by native size too |
| Healthy images use the code `no` in filenames, not `nt` as the README says | Take labels from `manifest.csv` |

Two claims to correct before they reach the paper:

- **Baseline score.** The Capstone plan quotes 82.3% IoU. The BRISC version in `docs/pre-reads` (v5) gives a best weighted mIoU of 80.6% (SaberNet) and 75.7% for U-Net.
- **The 2026 auxiliary-learning study.** It reports that its auxiliary-learning method *does* improve segmentation. Only its test of *adding more tasks* showed marginal gains. Cite it for that narrower point.

## 3. Notebook structure

| # | Section | Output |
|---|---|---|
| 0 | Setup and config | Environment, paths, seeds, run switches |
| 1 | Data index and checks | Clean index, duplicate report, count tables |
| 2 | Split and image cache | Fixed train/validation split, 256 × 256 arrays |
| 3 | Six targets and augmentation | Batch function, visual check |
| 4 | Model | One class covering M0 to M5 |
| 5 | Losses | Masked multi-task loss |
| 6 | Metrics | Metric functions with small tests |
| 7 | Training loop | Checkpoints, resume, logs |
| 8 | Smoke test | Every variant runs end to end |
| 9 | Experiments | All runs |
| 10 | Final test evaluation | Per-image and summary tables |
| 11 | Figures and result tables | Files for the paper |

The config cell has `RUN_IDS` (which model and seed to train), `SMOKE_TEST` and `RUN_TEST`. `RUN_TEST` stays `False` until every run is finished.

## 4. Work items

### 4.0 Setup

- [x] Create a local `.venv` with a CUDA build of PyTorch, `segmentation_models_pytorch`, pandas, scikit-learn, SciPy, imagehash, matplotlib and Jupyter.
- [x] The first cell detects local or Kaggle and sets the paths. Local data: `dataset/brisc2025/brisc2025`. Kaggle data: `briscdataset/brisc2025`.
- [x] Set the Python, NumPy and PyTorch seeds. Save seed, config and package versions with every run.
- [x] Write everything to `outputs/` (gitignored).

### 4.1 Data index and checks

- [x] Build one row per image from `manifest.csv`: path, mask path, split, type, plane, native size, SHA-256.
- [x] Assert 5,000 train and 1,000 test images, and that every tumor image has a non-empty mask.
- [x] Find near-duplicates with perceptual hashing. Choose the distance threshold by looking at sample pairs.
- [x] Remove train images that duplicate a test image, exactly or nearly. Report how many.
- [x] Print class × plane × split and class × native size tables.

### 4.2 Split and cache

- [x] Hold out 15% of train for validation, stratified by class × plane and grouped by duplicate group. Save it once and use it for every model and seed.
- [x] Pad images to square with black, then resize to 256 × 256: bilinear for images, **nearest-neighbor for masks**.
- [x] Cache as `uint8` arrays in memory and use `num_workers=0`. Windows data workers cannot load classes defined in a notebook.

### 4.3 Six targets

| Target | Definition | Healthy images |
|---|---|---|
| T1 tumor? | 0 = no tumor, 1 = any tumor | 0 |
| T2 type | 4 classes | "no tumor" class |
| T3 plane | 3 classes | Normal label |
| T4 location | Gaussian blob at the mask center, sigma 16 px | Loss off |
| T5 size | Small, medium, large by mask area. Cut points are the tertiles of **training** tumors only | Loss off |
| T6 edges | Mask minus eroded mask | Empty edge map |

- [x] Augment on the GPU: horizontal flip, rotation up to ±15°, brightness and contrast. No zoom, because it would change the T5 label.
- [x] Compute T4 and T6 **after** augmentation, so they match the transformed mask.
- [x] Plot one example per class and plane with all six targets and check them by eye.

### 4.4 Model

One class with switches, so all variants share the same code.

- **Encoder:** ResNet34, ImageNet weights, from `segmentation_models_pytorch`.
- **Decoder:** standard 5-stage U-Net decoder written in the notebook, so routing can be inserted between stages. Identical in every variant.
- **T1, T2, T3, T5 heads:** global average pooling on the deepest features, then a small classifier.
- **T4 and T6 heads:** small convolution heads on encoder features. T4 must be ready before the decoder runs.

Routing, used in M3 and M4:

- [x] **FiLM:** join the T2, T3 and T5 probabilities (4 + 3 + 3 = 10 values). A small network turns them into a scale and a shift per channel at each decoder stage. Initialize it to change nothing.
- [x] **Attention:** multiply decoder features by `1 + a × heat map` at each stage, with `a` learned and starting at 0.
- [x] **Gate:** at inference, empty the mask when T1 is below a threshold. Choose the threshold on validation so that at least 99% of tumor images pass.
- [x] **T6 is never routed.**

Three design choices the Capstone plan leaves open:

1. **Routed answers are detached from the gradient.** The segmentation loss then cannot reshape the heads through the routing path. M2 and M3 heads are trained by the same losses, and M3 and M4 differ only in where the routed values come from.
2. **Report every model with and without the gate where it has T1.** A gate can be added to M2 as well, so a lower false-positive rate in M3 alone would not prove that routing works. The main M3 vs M2 comparison is **ungated**.
3. **M4 on healthy images** gets an all-zero heat map and equal size probabilities (1/3 each). M4 uses true labels at test time too, including a location taken from the true mask. It is an upper bound, not a usable model.

### 4.5 Losses

- [x] Segmentation: Dice + binary cross-entropy, with Dice computed over the batch so empty masks are safe.
- [x] T1: binary cross-entropy. T2, T3, T5: cross-entropy. T4: binary cross-entropy against the soft blob. T6: Dice + binary cross-entropy.
- [x] Multiply T4 and T5 losses by 0 on healthy images and average over tumor images only.
- [x] Start every weight at 0.2. Check the loss sizes in a short M2 run on validation, adjust once, then freeze the weights for all models.

### 4.6 Metrics

| Metric | Rule |
|---|---|
| Dice, IoU | Mean per image, tumor images only |
| HD95 | Pixels at 256 × 256, tumor images only. An empty prediction scores the image diagonal (362 px). Report the number of misses |
| False-positive rate | Share of healthy images with any predicted tumor pixel. Also report mean false area |
| Heads T1, T2, T3, T5 | Accuracy, macro-F1, ROC-AUC (one-vs-rest for multi-class). T5 on tumor images only |
| Breakdowns | Dice by plane, tumor size, tumor type and native size |

- [x] Test the metrics on hand-made masks: perfect match, no overlap, empty prediction, empty truth.

### 4.7 Training

- [x] Same for every model: AdamW, cosine schedule, mixed precision, batch size 16, same epoch count.
- [x] Time one M0 run first, then fix the epoch count for all models.
- [x] Keep the checkpoint with the best validation tumor Dice.
- [x] Save a resumable checkpoint every epoch, because Kaggle sessions can stop.
- [x] Give each run its own folder, `outputs/runs/<model>_s<seed>/`, with config, epoch log and checkpoint. Kaggle runs are merged by copying folders. The notebook skips finished runs and builds the results table from the folders.

### 4.8 Smoke test

- [x] Run every variant for a few batches: shapes, finite losses, save and resume.
- [x] Overfit 16 images with M0 and M3. Dice should approach 1.
- [x] Confirm that M3 at initialization gives the same mask output as M2 with the same weights.
- [x] Confirm that an all-healthy batch gives finite losses.

### 4.9 Experiments

| Order | Model | Change | Seeds | Training runs |
|---|---|---|---|---|
| 1 | M0 | Plain U-Net | 3 | 3 |
| 2 | M2 | Six heads, no routing | 3 | 3 |
| 3 | M3 | Six heads, predicted answers routed | 3 | 3 |
| 4 | M4 | Six heads, true answers routed | 3 | 3 |
| 5 | M1 | M0 + type head | 1 | 1 |
| 6 | M6 | M3 with routed answers shuffled between test images | Uses M3 | 0 |
| - | M5 | M3 without one routed head (T1 to T5 in turn) | - | Moved to CR 0002 |

- Required: 13 training runs (M0 to M4).
- **M5 moved.** It now runs at the end of `cr_0002_better_hints_and_ablation.md`, on the final model and with three seeds.
- M2, M3 and M0 come first because they answer the main question.
- **Do M6 even though the Capstone plan calls it a bonus.** It needs no training, and it shows whether M3 uses the answers or only benefits from extra parameters. Shuffle among tumor images, compare ungated Dice.
- M1 has one seed here, so treat its difference as an indication only.
- [x] During M2, log the similarity between each pair of head gradients on the shared encoder, for the bonus figure.

### 4.10 Final test evaluation

**On hold.** `cr_0002_better_hints_and_ablation.md` moves this step to the end of its own experiments, so the test set is used once for both CRs.

- [ ] Freeze the checkpoints, loss weights and gate thresholds, then set `RUN_TEST=True` and run once.
- [ ] Save one row per test image and run: all metrics, head probabilities, true area and position.
- [ ] Report mean ± standard deviation over seeds.
- [ ] For M3 − M2, M4 − M3, M2 − M0 and M3 − M6, average Dice over seeds per image and compute a paired bootstrap 95% interval.

| Result | Conclusion |
|---|---|
| M3 − M2 interval above 0 | Routing helps |
| M3 − M2 interval includes 0 | No measurable gain from routing |
| M3 − M2 interval below 0 | Routing hurts |
| M4 clearly above M3 | Routing can work, but head mistakes limit it |
| M3 about equal to M6 | The decoder ignores the routed answers |
| M2 − M0 interval includes 0 | No measurable gain from extra practice |

### 4.11 Figures and tables

Saved to `outputs/figures/` and `outputs/tables/`:

- [ ] **Required:** ROC curves for T1, T2, T3 and T5.
- [ ] **Required:** confusion matrices for type (4 × 4), plane (3 × 3) and size (3 × 3).
- [ ] **Required:** Spearman correlation matrix of head outputs, tumor area, tumor position and Dice, on tumor images.
- [ ] Main results table for M0 to M4, plus M6. M5 follows in CR 0002.
- [ ] Dice by plane and by tumor size.
- [ ] Example predictions: good, typical and failed cases, and false positives on healthy images.
- [ ] Bonus: gradient similarity between heads.

## 5. Risks

| Risk | Response |
|---|---|
| M3's heads are more accurate on training images than on new ones, so the decoder trusts them too much | Compare head accuracy on train and validation, and report the gap |
| 8 GB of GPU memory is not enough | Lower the batch size for **all** models, never for one |
| The gate removes real tumors | Report the number of tumor images it wrongly empties |
| BRISC has no patient IDs, so one patient may appear in both train and test | State it as a limitation |
| Scores are not directly comparable with the BRISC paper | We also train on healthy images. Use M0 as the baseline and cite the paper as context |

## 6. Done when

- [ ] The notebook runs top to bottom from a fresh kernel, locally and on Kaggle, with `SMOKE_TEST=True`.
- [ ] All 13 required runs and M6 are finished, with saved configs, seeds and logs.
- [ ] The test set was evaluated only after everything was frozen.
- [ ] The results table and the three required figures are produced from saved run files, without retraining.
- [ ] `lat.md/` describes the implemented pipeline and `lat check` passes.
