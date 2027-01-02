# Results report: Decompose, Route, Segment

**31 December 2026.** Training is stopped and the one-time test evaluation is done. All test numbers below are final.

## 1. Summary

**Question:** a model can answer small helper questions about a brain scan (is there a tumor, what type, where, how big). Does feeding those answers into the part that draws the tumor mask (**routing**) beat using them only as extra training?

**Answer: no measurable gain.** The test difference is +0.03 points of Dice (95% interval −0.38 to +0.42).

**What does work is using the answers to decide where to zoom in.** Our final pipeline has two steps:

1. A first network (B-both) predicts the tumor's location and size.
2. A second network (D-zoom) enlarges that area and draws the mask.

| Test set, mean of 3 seeds | Baseline U-Net (M0) | Final pipeline | Change (95% interval) |
|---|---|---|---|
| Tumor Dice | 84.65% | **86.40%** | **+1.75 points** (1.06 to 2.47) |
| Tumor IoU | 77.69% | **79.71%** | **+2.02 points** (1.29 to 2.75) |
| Glioma Dice (the hardest type) | 75.39% | **77.97%** | **+2.58 points** (1.28 to 3.92) |
| Missed tumors, of 860 | 18.7 | **8.3** | 10.3 fewer |
| Boundary error (HD95, pixels) | 15.2 | **11.0** | 4.2 lower |

The Dice gain is positive on all three seeds (+1.75, +1.43 and +2.08).

![Validation and test Dice for the main models](results/figures/dice_validation_and_test.png)

*Figure 1. Dice on validation (open) and test (filled). Upper bounds use the true answers, so they are not usable models.*

## 2. Setup

| | |
|---|---|
| Data | BRISC 2025, MRI slices with glioma, meningioma, pituitary tumor or no tumor |
| Validation | 559 tumor and 159 healthy images, held out from the training set. Used for all choices |
| Test | Official test set: 860 tumor and 140 healthy images. Used once |
| Network | U-Net with an ImageNet-pretrained ResNet34 encoder, 256 × 256 input unless noted, 30 epochs |
| Seeds | 0, 1 and 2 for every model |
| Scores | Dice and IoU are averages per tumor image. HD95 is in 256 × 256 pixels, lower is better |
| Intervals | 95% bootstrap over images. They do **not** cover variation between training seeds |

The model list, the final pipeline and all checkpoints were fixed before the test set was opened. Their checksums are in [frozen_before_test.txt](results/tables/frozen_before_test.txt).

![Validation Dice during training](results/figures/validation_curves.png)

*Figure 2. Validation Dice during training. The curves are flat by the last epochs.*

## 3. Test results

| Model | Tumor Dice (± SD) | IoU | Glioma Dice | HD95 | Missed, of 860 | False alarms on healthy |
|---|---|---|---|---|---|---|
| M0, baseline | 84.65 ± 0.09% | 77.69% | 75.39% | 15.2 | 18.7 | 0.24% |
| M1, + tumor type task | 84.35 ± 0.13% | 77.40% | 72.90% | 17.0 | 23.0 | 0% |
| M2, six helper tasks | 85.29 ± 0.27% | 78.29% | 74.78% | 14.2 | 15.7 | 0.24% |
| M3, M2 with routing | 85.32 ± 0.52% | 78.43% | 74.89% | 14.0 | 15.3 | 0% |
| B-both, M3 with better location | 85.83 ± 0.62% | 78.86% | 76.03% | 12.4 | 11.3 | 0% |
| B-M2, M2 with better location | 85.93 ± 0.42% | 78.97% | 75.61% | 12.1 | 11.3 | 0% |
| Zoom where M0's mask is | 85.65 ± 0.20% | 79.17% | 77.08% | 15.1 | 19.3 | 0% |
| Zoom where M3 points | 85.85 ± 0.33% | 79.10% | 77.46% | 11.5 | 9.0 | 0% |
| Zoom where B-M2 points | 86.37 ± 0.14% | 79.71% | 77.74% | 10.9 | 8.3 | 0% |
| **Final: zoom where B-both points** | **86.40 ± 0.27%** | **79.71%** | **77.97%** | **11.0** | **8.3** | **0%** |
| Zoom where B-both's mask is | 86.47 ± 0.64% | 79.96% | 77.21% | 12.2 | 12.3 | 0% |
| *M4, true answers routed (upper bound)* | *90.21 ± 0.18%* | *83.68%* | *84.08%* | *5.3* | *0.3* | *0%* |
| *Zoom at the true place (upper bound)* | *91.10 ± 0.11%* | *85.06%* | *86.13%* | *4.3* | *0.3* | *0%* |

- The three pipelines around 86.4% are tied. We report the one we chose before the test, not the highest number.
- All 27 models are in [summary.csv](results/tables/summary.csv), and each seed is in [per_run.csv](results/tables/per_run.csv).

![Gains on the test set](results/figures/test_gains.png)

*Figure 3. Each row compares two models on the same test images.*

## 4. Does routing help?

We tested it in three settings. None shows a gain.

| Routing against no routing | Validation | Test (95% interval) |
|---|---|---|
| Plain (M3 − M2) | −0.16 | +0.03 (−0.38 to +0.42) |
| With better location answers (B-both − B-M2) | +0.04 | −0.11 (−0.62 to +0.39) |
| Answers used to choose the zoom (M3 − M2 as the pointer) | −0.21 | 0.00 (−0.47 to +0.46) |

**Why not?**

- **The network does listen to the answers.** Giving it the answers of a different image (M6) lowers Dice by 3.51 points.
- **Correct answers would help a lot.** True answers (M4) add 4.89 points over predicted ones.
- **The predicted answers seem to add little that the network does not already know.** They come from the same encoder that the mask is drawn from.

So the helper tasks are useful as extra training (M2 − M0: +0.64, interval 0.04 to 1.29) and as a pointer for zooming. The final pipeline does not depend on routing, because B-M2, which has none, points equally well.

## 5. Which ideas worked?

Changes are in points of Dice against the model each idea was added to.

| Idea | Compared with | Validation | Test (95% interval) | Held up on test? |
|---|---|---|---|---|
| **Final pipeline** | M0 | +2.43 | **+1.75** (1.06 to 2.47) | **Yes** |
| **Zoom in (D-zoom)** | M0 | +1.52 | **+1.00** (0.66 to 1.36) | **Yes** |
| **Zoom in, sharper image (D-detail)** | M0 | +1.61 | **+0.99** (0.63 to 1.34) | **Yes** |
| **512 × 512 input (A-512)** | M0 | +0.63 | **+0.66** (0.08 to 1.25) | **Yes** |
| **Better location, no routing (B-M2)** | M2 | +0.61 | **+0.64** (0.17 to 1.14) | **Yes** |
| **Better location, with routing (B-both)** | M3 | +0.80 | **+0.50** (0.01 to 1.03) | **Barely** |
| 512 × 512, enlarged only (A-blur) | M0 | +1.06 | +0.54 (−0.07 to 1.16) | Unclear |
| Hard images more often (C-hard-M0) | M0 | +0.51 | +0.23 (−0.23 to 0.70) | No |
| Gliomas more often (C-type) | M0 | +0.54 | +0.10 (−0.34 to 0.55) | No |
| Hard images more often (C-hard-M3) | M3 | +0.78 | +0.03 (−0.48 to 0.58) | No |
| Better location loss only (B-loss) | M3 | +0.47 | +0.06 (−0.44 to 0.58) | No |
| Finer location head only (B-head) | M3 | −0.28 | −0.12 (−0.47 to 0.23) | No |

- **The gain from zooming comes from focus, not detail.** D-zoom and D-detail score the same.
- **Showing hard images more often looked good on validation and then failed on test.** This is why the test set was kept closed.
- **The tumor type task alone did not help.** It lowered glioma Dice by 2.49 points (interval 1.43 to 3.59).

## 6. Where the gains are

![Dice by tumor type, size and plane](results/figures/test_dice_by_group.png)

*Figure 4. Test Dice by group, mean of 3 seeds.*

| Group | M0 | Final | Change |
|---|---|---|---|
| Small tumors | 80.37% | 83.31% | **+2.94** |
| Medium tumors | 88.45% | 88.52% | +0.07 |
| Large tumors | 86.34% | 88.08% | +1.74 |
| Glioma | 75.39% | 77.97% | **+2.58** |
| Meningioma | 89.62% | 91.27% | +1.65 |
| Pituitary | 87.42% | 88.58% | +1.16 |

**Weak spot:** nearly all tumors the final pipeline still misses are meningiomas whose original image was not 512 × 512. These are 10% of the meningioma training images but 39% of the test ones. On them the pipeline reaches 86.41%, better than M0 (82.51%) but **worse than M2 (89.79%)**.

![Example test predictions](results/figures/test_examples.png)

*Figure 5. Test examples from seed 0, chosen by a fixed rule: the four largest gains over M0, the four closest to the median, and the four largest losses. Percentages are Dice. Scans: BRISC 2025, Fateh et al., CC BY 4.0, outlines added.*

When the first network points to the wrong place, the second one cannot recover (bottom row).

## 7. How good are the helper answers?

| Task (test, mean of 3 seeds) | M3 accuracy | B-both accuracy |
|---|---|---|
| Tumor or not | 99.13% | 99.30% |
| Tumor type | 98.00% | 97.63% |
| Scan plane | 99.00% | 99.03% |
| Tumor size (small, medium, large) | 85.47% | 85.74% |
| Location error, median | 4.0 pixels | **2.8 pixels** |
| Location off by more than 8 pixels | 12.8% of tumors | **9.4% of tumors** |

![ROC curves](results/figures/roc_curves.png)

*Figure 6. ROC curves of M3's helper tasks on the test set.*

![Confusion matrices](results/figures/confusion_matrices.png)

*Figure 7. Confusion matrices of M3 on the test set. Size is the only class task with many mistakes, mostly between neighboring sizes.*

![Correlation of helper answers and Dice](results/figures/feature_correlation.png)

*Figure 8. Rank correlation on test tumor images (M3). Dice falls as the location error grows (−0.38).*

![Gradient similarity between tasks](results/figures/gradient_similarity.png)

*Figure 9. How far each task pulls the shared encoder in the same direction (M2). Location (0.21) and size (0.17) agree most with drawing the mask. Scan plane does not (−0.01).*

## 8. Against published results

| Source | IoU on the BRISC test set |
|---|---|
| BRISC paper, U-Net | 75.7% |
| BRISC paper, best model (SaberNet) | 80.6% |
| Our baseline, M0 | 77.7% |
| Our final pipeline | 79.7% |

**We do not claim to beat published work.** The setups also differ: we train on healthy images too, and the paper reports a weighted average. The fair comparison is with our own baseline. A 2026 paper, [Cao et al.](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1999080/full), reports higher Dice than ours: 87.39% for its model and 86.95% for a plain U-Net. It tests on a random half of the official test set, uses the other half for validation, and trains each model once. Details are in [the discussion](results/DISCUSSION.md#3-comparison-with-published-work).

## 9. Limits

- **Many ideas were tried on one validation set.** The chosen pipeline's validation score (87.37%) was therefore optimistic. The test score is 0.97 points lower.
- **The final pipeline uses two networks,** so it costs more: twice the parameters and 2.6 times M0's time per image. The gain is not just from having two networks. On validation it beats two averaged baselines by 2.00 points (1.12 to 2.96).
- **BRISC has no patient IDs,** so the same patient may appear in training and test.
- **D-zoom was trained with location errors copied from M0's validation mistakes,** which may flatter its validation scores slightly.
- **One dataset and one network type only.** All models are a U-Net with a ResNet34 encoder on 2D slices. Gains on stronger networks are untested.

## 10. Not done

| Item | Status |
|---|---|
| Combined model with several ideas at once | Stopped after seed 0, validation only. Its first network reached 86.66% on its own; the full version with zoom was not evaluated |
| More seeds for M5, leaving out one helper task at a time | Only seed 0 was run. Location was the only task whose removal clearly lowered Dice (−0.76 points on validation), see [the ablation study](results/ABLATION.md#2-which-helper-task-matters) |
| Removing parts of the final pipeline one by one | Only partly covered, by comparing it with its simpler versions |
| Run on Kaggle | Not tested |

The test set is now used. **Any further experiment should be reported on validation only.**

## 11. Files

| Path | Content |
|---|---|
| [`results/ABLATION.md`](results/ABLATION.md) | Ablation study: what each part adds, costs and breakdowns |
| [`results/DISCUSSION.md`](results/DISCUSSION.md) | Draft results, discussion and limits for the paper |
| [`results/tables/`](results/tables) | Test tables. Files starting with `validation_` are the same tables on validation |
| [`results/figures/`](results/figures) | All figures in this report |
| [`results/make_figures.py`](results/make_figures.py) | Redraws figures 1 to 5 from saved results |
| [`results/measure_models.py`](results/measure_models.py), [`results/make_ablation.py`](results/make_ablation.py) | Measure cost and extra validation checks, and build the ablation study |
| [`notebooks/decompose_route_segment.ipynb`](notebooks/decompose_route_segment.ipynb) | All training and evaluation code |
| [`docs/cr/`](docs/cr) | The two plans, including the change of plan before the test |

**Data credit:** Fateh et al., *BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification*, [arXiv:2506.14318](https://arxiv.org/abs/2506.14318), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in its [Zenodo release](https://zenodo.org/records/17524350).
