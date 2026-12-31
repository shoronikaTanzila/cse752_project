# CR 0002: Better hints on hard images, and full ablation data

Follows `cr_0001_decompose_route_segment.md`.

## 1. Goal

1. Test whether four changes improve the hints and the segmentation on hard images, mainly gliomas:
   - **A.** higher input resolution
   - **B.** a stronger location head
   - **C.** showing hard images more often
   - **D.** looking twice: a rough mask first, then a refined one
2. **Collect all the data needed to write proper ablation studies.** This is a deliverable in its own right. Every run counts, including the ideas that fail.

**Deliverables**

- New sections in `notebooks/decompose_route_segment.ipynb`. It stays one notebook.
- A complete ablation data package in `outputs/ablation/` (section 6).
- One final test evaluation, covering CR 0001 and CR 0002 together.

**Not in this CR:** predicting size as a number, pre-training on BraTS, CLAHE, N4, making the decoder trust unsure hints less, and writing the paper.

## 2. The test set stays closed

This replaces the timing in CR 0001, section 4.10.

- `RUN_TEST` stays `False` until every run in this CR is finished and the final model list is written down.
- All choices are made on validation.
- The test set is then used **once**, for all models of both CRs. No model, threshold or setting changes after that.

**Change of plan, 31 Dec 2026, decided before the test set was opened.** Training stopped at 58 finished runs and the test evaluation runs now. The combined model (5.6) had only one seed, so it is not a candidate and is not tested. M5 (5.7) has not been run. Either can still be trained later, but would be reported on validation only and cannot replace the final model.

- **Final model:** D-zoom, pointed by the hints of B-both. Best usable validation result with the fewest missed tumors.
- **Also tested, all with seeds 0, 1 and 2:** M0 to M4, M6, every A, B, C, D and R model, and D-zoom or D-detail with other pointers.
- **Main question:** M3 against M2, as planned in CR 0001.
- The list is `FINAL_RUNS`, `FINAL_PIPES` and `HEADLINE` in the notebook. Checkpoint fingerprints are in `outputs/tables/frozen_before_test.txt`.

## 3. Why these four changes

Validation results from CR 0001 so far (559 tumor images, 159 healthy). M0 has three seeds, the others two:

| Model | Mean Dice |
|---|---|
| M0 plain U-Net | 0.849 |
| M2 helper tasks, no routing | 0.856 |
| M3 predicted hints routed | 0.852 |
| M4 true hints routed (upper bound) | 0.910 |

What goes wrong in M3 (seeds 0 and 1):

| Finding | Value |
|---|---|
| Location more than 8 px off | 13% of tumor images, holding about 63% of M4's advantage over M3 |
| Size group wrong | 18%, nearly always a neighboring group |
| Plane wrong / type wrong | 0.3% / 0.9% |
| Glioma Dice, M3 against M4 | 0.746 against 0.872, about 66% of M4's advantage |

All glioma images are 512 × 512, and we shrink them to 256 × 256.

## 4. Rules for every experiment

- **One change at a time.** Everything else stays as in CR 0001: split, seeds, augmentation, optimizer, epochs, and loss weights unless stated.
- **Screen with seed 0, confirm with seeds 0, 1 and 2.** Seeds alone move Dice by about 0.01, so one seed never supports a claim.
- **Failed ideas also get three seeds.** Screening decides what enters the combined model and what runs first. It does not decide what gets reported.
- **Same change for the comparison model.** A general change that enters the combined model goes into M0, M2, M3 and M4 alike. Otherwise a gain could come from the change and not from routing.

**Screening rule**, fixed before any run. A change enters the combined model when, on seed 0 validation against its own baseline:

- tumor Dice rises by at least 0.005, **or** glioma Dice rises by at least 0.01; **and**
- false positives on healthy images rise by no more than 1 percentage point; **and**
- the number of missed tumors does not rise.

After three seeds, a change that no longer meets the rule on the seed average is dropped from the combined model.

**Main measures:** tumor Dice, glioma Dice, missed tumors, false-positive rate, and share of tumor images with location more than 8 px off.

## 5. Experiments

### 5.1 Step 0: finish the CR 0001 ablations

M1 has one seed. The three seeds of M5 move to section 5.7, so that it describes the final model.

| ID | What | New training runs |
|---|---|---|
| M1 | Add seeds 1 and 2 | 2 |
| R-film | All six heads trained, only type, plane and size routed | 3 |
| R-loc | All six heads trained, only location routed | 3 |
| O-k | M3 with **one** predicted hint replaced by the true one, for type, plane, location and size in turn | 0 |
| M6 | M3 with shuffled hints, as in CR 0001 | 0 |
| Gate | Every model with a T1 head, with and without the gate | 0 |

- O-k shows which hint is worth improving. Like M4 it uses true answers, so label it an **upper bound**. M3 never trained with perfect hints, so its gains may be smaller than M4's.

### 5.2 A: higher resolution

Uses plain M0, so hints play no part.

| ID | Input | New training runs |
|---|---|---|
| A-256 | 256 × 256, the existing M0 | 0 |
| A-512 | 512 × 512, full detail | 3 |
| A-blur | Shrunk to 256, then enlarged to 512 | 3 |

| Result | Conclusion |
|---|---|
| A-512 above A-blur | Extra **detail** helps |
| A-blur equal to A-512, both above A-256 | A larger **input** helps, not the detail |
| Neither above A-256 | Resolution is not the problem |

- [ ] First measure GPU memory for a few steps. The laptop has 8 GB. If batch 16 does not fit at 512, use batch 8 for A-512 and A-blur and **retrain A-256 with batch 8 too** (3 more runs), so that only the resolution differs. Use 384 only if batch 8 does not fit either.
- [ ] Build a second image cache per size. Keep it in RAM or on disk if it does not fit on the GPU.
- [ ] Scale the location blob and the edge width with the input size, so the targets mean the same thing.
- [ ] Score all three against the same 512 × 512 masks, with A-256 predictions enlarged. Also report the 256 × 256 score, to compare with CR 0001.
- [ ] Report location error and HD95 in 256-pixel units everywhere.
- [ ] Report by native size. Images that were not 512 × 512 should gain less.

### 5.3 B: stronger location head

Today the head combines three encoder levels into a 32 × 32 map, trained with plain cross-entropy that is dominated by background.

| ID | Model | Focal-style loss | Finer head | New training runs |
|---|---|---|---|---|
| M3 | M3 | No | No | 0 |
| B-loss | M3 | Yes | No | 3 |
| B-head | M3 | No | Yes | 3 |
| B-both | M3 | Yes | Yes | 3 |
| B-M2 | M2 | Yes | Yes | 3 |

- [ ] **Focal-style loss:** the heat-map loss used in center-point detectors, which gives easy background little weight.
- [ ] **Finer head:** a small top-down path of its own that adds the 64 × 64 encoder level and predicts a 64 × 64 map. It cannot read the main decoder, because the decoder needs the location **before** it runs.
- [ ] The new loss has a different size, so recalibrate the T4 weight once, on validation, with the CR 0001 procedure. Leave the other weights frozen.
- [ ] Check both links: does the location get better, **and** does Dice follow? Better location without better Dice is also a finding.
- [ ] Compare B-both with B-M2. This is the routing question again, with better hints.

### 5.4 C: more hard images

| ID | Model | Sampling | New training runs |
|---|---|---|---|
| M0, M3 | M0, M3 | Normal | 0 |
| C-hard | M0 and M3 | More weight on images with a high recent training loss | 6 |
| C-type | M0 | More gliomas, whatever their loss | 3 |

- [ ] Start after 5 normal epochs. Use a running average of each image's segmentation loss, and cap the weight at 3 times the normal rate.
- [ ] Keep the share of healthy images and the number of steps per epoch unchanged.
- [ ] Use training loss only. Never use validation errors to choose images.
- [ ] Save how often each image was drawn. Look at the 50 most-drawn images, because some may have poor masks and not be truly hard.
- [ ] C-hard against C-type shows whether difficulty matters, or only the tumor type.

### 5.5 D: look twice

The first pass gives a rough position. A second network then sees a crop around it, resized to 256 × 256, and draws the final mask.

| ID | Second network trained on | New training runs |
|---|---|---|
| D-detail | Crops from the 512 × 512 image | 3 |
| D-zoom | The same crops from the 256 × 256 image | 3 |

Each one is tested with three crop sources, with no extra training:

| Crop source | Meaning |
|---|---|
| Rough mask from M0 | Plain two-step segmentation |
| Location and size hints from M3 | The hints decide where to look, a stronger form of routing |
| True mask | **Upper bound** |

- [ ] Train on true boxes with random shifts and size changes that match the first pass's errors on validation. First-pass masks on training images are too good to be realistic.
- [ ] Include healthy images with random crops, so the second network can also answer "no tumor".
- [ ] If the rough mask is empty, the final mask stays empty. Report how many tumors are lost this way, and how many the hint-based crop recovers.
- [ ] Paste the result back into the full image and score it on the same masks as all other models.
- [ ] D-detail against D-zoom shows whether detail or focus helps.

### 5.6 Combined model

Only changes that pass the screening rule after three seeds go in.

| ID | What | New training runs |
|---|---|---|
| F | All kept changes together, for M0, M2, M3 and M4 | up to 12 |
| F-minus-k | The combined M3 without one kept change, in turn | up to 12 |

**Setup after screening.** Passed: B-both, C-hard, zoom (D-zoom) and the enlarged input (A-blur). D-detail and A-512 add nothing over D-zoom and A-blur, so the simpler versions go in. C-hard is used instead of C-type because it scores the same and does not need the tumor type.

| Part | Uses |
|---|---|
| First pass, F-M0 to F-M4 | B-both (not for M0), C-hard, A-blur |
| First pass without A-blur, Fs-M2 to Fs-M4 | B-both, C-hard. Fs-M0 is C-hard-M0 |
| Second look, D-zoom-hard | D-zoom, C-hard. Shared by all first passes with the same seed |

- The first pass points with its hints. M0 has none, so it points with its rough mask. Report the rough-mask pointer for the others too.
- The versions without A-blur run first. They are its leave-one-out and take about a quarter of the time.

- F-minus-k is the leave-one-out ablation. Changes can overlap, so separate gains do not simply add up.
- F for M2 and M3 answers the main question again: **with better hints, does routing beat extra practice?**
- If no change passes, skip this step and report that.
- If only one passes, F-minus-k is the CR 0001 model and needs no new runs.

### 5.7 M5: which helper task matters in the final model?

M5 moved here from CR 0001. Run on the old M3, it would describe a model we may not use.

| ID | What | New training runs |
|---|---|---|
| M5-T1 to T5 | The final M3 without one helper task, in turn, seeds 0, 1 and 2 | 15 |

- The final M3 is the combined F-M3. If no change passes, it is the M3 of CR 0001.
- M5 removes a head *and* its routing together, so it cannot say which one mattered. R-film and R-loc help separate the two.
- M5 runs only on the final model, so we cannot say whether the importance of a helper *changed* because of this CR.

### 5.8 Order and run count

| Order | Step | New training runs |
|---|---|---|
| 1 | Finish the 13 runs of CR 0001 (M0 to M4) | already running |
| 2 | Screening with seed 0: A, B, C, D | 11 |
| 3 | Seeds 1 and 2 for A, B, C, D | 22 |
| 4 | Step 0: remaining CR 0001 ablations | 8 |
| 5 | Combined model and leave-one-out | up to 24 |
| 6 | M5 on the final model | 15 |
| 7 | Freeze the model list, then the single test evaluation | 0 |

Total: 56 new training runs (33 + 8 + 15), plus up to 24 for the combined model, plus 3 if resolution needs batch 8.

## 6. Ablation data package

**At the end of this CR, all the data needed for the ablation studies must exist, so that any table or figure can be made without retraining.**

### 6.1 Saved for every run

| Data | Status |
|---|---|
| Config, seed, loss weights, package versions | Saved now |
| Loss and validation scores per epoch | Saved now |
| Best checkpoint | Saved now |
| One row per validation image: Dice, IoU, HD95, areas, head probabilities, location error, tumor type, plane, size, native size | Saved now |
| **Predicted mask of every image** | **To add** |
| **Precision and recall per image** | **To add** |
| **Predicted location map and routed answers** | **To add** |
| **Learned routing strength:** attention weight per decoder stage, size of the FiLM scale and shift | **To add** |
| **Cost:** parameters, operations per image, inference time, peak GPU memory, training minutes | **To add**, only minutes are saved now |
| **What changed** against the baseline, and which step it belongs to | **To add** |

- [ ] Fill in the missing items for the 13 CR 0001 runs from their checkpoints. Peak training memory was not recorded for them, so measure it in a short separate run.
- [ ] Measure inference time for all models on the same machine, with nothing else running.
- [ ] Keep one table of all runs, `outputs/ablation/runs.csv`, including failed, stopped and dropped runs with the reason.
- [ ] Keep one long table of all per-image results, `outputs/ablation/images.csv`, with columns for model, seed and split.
- [ ] Save the same data for the test set in the final evaluation.
- [ ] Check free disk space first. Each run takes about 100 MB for its checkpoint alone.

### 6.2 Ablation tables to produce

Each table reports mean ± standard deviation over three seeds: tumor Dice, IoU, HD95, missed tumors, false-positive rate, and Dice per tumor type. Each comparison gets a paired bootstrap 95% interval and its per-seed differences.

| # | Question | Rows |
|---|---|---|
| 1 | Do helper tasks and routing help? | M0, M1, M2, M3, M4 |
| 2 | Which helper task matters? | Final M3, M5-T1 to M5-T5 |
| 3 | Which routing path matters? | M2, R-film, R-loc, M3 |
| 4 | Does the decoder use the hints? | M3, M6 |
| 5 | Which hint is worth improving? | M3, O-k for each hint, M4 |
| 6 | Does the tumor gate help? | Every model with T1, with and without |
| 7 | Does resolution help, and why? | A-256, A-blur, A-512 |
| 8 | What makes the location head better? | M3, B-loss, B-head, B-both, B-M2 |
| 9 | Do hard images help? | M0, C-type, C-hard; M3, C-hard |
| 10 | Does looking twice help, and why? | M0, D-zoom, D-detail, each crop source |
| 11 | What does each part add to the final model? | F, F-minus-k |
| 12 | What does it cost? | Parameters, operations, inference time, memory for all models |

- [ ] Break down every table by tumor type, size, plane and native size.
- [ ] Repeat the hint-error analysis of section 3 for every routed model.
- [ ] Figures: gain per change with intervals, Dice against location error, Dice against cost, and the same hard images across all models.
- [ ] Mark every row that uses true answers as an upper bound.

## 7. Code changes

- [ ] Add config options for input size, blur, location loss, location head, sampling and routed hints. The defaults must reproduce CR 0001 exactly.
- [ ] Check that: with the defaults, a rebuilt M0 and M3 load the old checkpoints and give the same validation scores.
- [ ] Extend the smoke test to every new variant: shapes, finite losses, save and resume.
- [ ] Give the test evaluation a fixed list of models, and make it stop if any run on the list is missing.
- [ ] Do not edit or run heavy checks beside training. The laptop has run out of memory before.

## 8. Risks

| Risk | Response |
|---|---|
| Many choices on the same 559 validation tumors make some gains look real by luck | Fixed screening rule, three seeds, one final test |
| Twelve tables contain many comparisons | Name M3 against M2 and F-M3 against F-M2 as the main ones. Call the rest exploratory |
| 512 does not fit in 8 GB | Fall back as in 5.2, with the same size and batch inside each comparison |
| Image size gives away the tumor type (all gliomas are 512 × 512), and high resolution may make that easier to see | Report by native size. A-blur is part of the check |
| Hard-image sampling learns from wrong masks | Weight cap and a manual look at the most-drawn images |
| Some gliomas may not show clearly in one T1c slice | Report it as a possible limit of the data |

## 9. Done when

- [ ] Every run in section 5 is finished with three seeds, or listed in `runs.csv` with the reason it was not run.
- [ ] The final model list was frozen before the test set was opened, and the test set was used once.
- [ ] The data package in section 6.1 is complete for every run of both CRs.
- [ ] All ablation tables and figures in section 6.2 are made from saved files, without retraining.
- [ ] Results that show no gain are reported next to those that do.
- [ ] `lat.md/` describes what was built and `lat check` passes.
