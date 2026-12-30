# Status report

**30 December 2026.** 40 of the 54 runs in the current queue are finished. Training is paused.

> All numbers are on the **validation set** (559 tumor and 159 healthy images). The test set has not been used. These are not final results.

## Summary

1. **Helper tasks help a little.** Used as extra training, they raise tumor Dice from .8493 to .8557.
2. **Routing the answers into the decoder adds nothing measurable,** even with better location hints.
3. **Three kinds of change passed our check, averaged over three seeds:** a better location head, practicing more on hard images, and practicing more on gliomas.
4. **Looking twice is the strongest idea so far:** about .870 when M3's hints choose where to zoom in. It has two of its three seeds.
5. **There is a lot of room left.** With perfect answers (M4), Dice reaches .9101.

## Main models

Mean over three seeds, except M1. HD95 is the boundary error in pixels, lower is better. False alarms are healthy images with any predicted tumor.

| Model | Tumor Dice (± SD) | IoU | Glioma Dice | HD95 | Missed tumors (of 559) | False alarms |
|---|---|---|---|---|---|---|
| M0, baseline | .8493 ± .0049 | .7764 | .7374 | 12.5 | 8.3 | 2.7% |
| M1, type task (1 seed) | .8502 | .7772 | .7352 | 14.3 | 12 | 1.3% |
| M2, helper tasks, no routing | .8557 ± .0024 | .7831 | .7522 | 13.2 | 9.7 | 0.2% |
| M3, helper tasks and routing | .8541 ± .0050 | .7817 | .7493 | 12.3 | 8.7 | 0.2% |
| *M4, true answers (upper bound)* | *.9101 ± .0005* | *.8439* | *.8705* | *4.4* | *0* | *0.2%* |

### Does routing help?

| Comparison | Dice change | 95% interval |
|---|---|---|
| Helper tasks against none (M2 − M0) | **+.0064** | .0003 to .0129 |
| Routing against no routing (M3 − M2) | −.0016 | −.0062 to .0029 |
| The same with better location hints (B-both − B-M2) | +.0004 | −.0033 to .0041 |
| True against predicted answers (M4 − M3) | +.0560 | .0439 to .0684 |

The intervals cover variation between images, not between training seeds.

## Improvement ideas

**Pass rule, set before the results:** averaged over three seeds, tumor Dice up by at least .005 **or** glioma Dice up by at least .01, with no more missed tumors and at most 1 point more false alarms.

| Idea | Compared with | Tumor Dice | Change | Glioma change | Missed tumors | Result |
|---|---|---|---|---|---|---|
| **B-both**, better location loss and head | M3 | .8621 | **+.0080** | +.0074 | 8.7 → 4.3 | **Pass** |
| **C-hard-M3**, more hard images | M3 | .8619 | **+.0078** | +.0148 | 8.7 → 5.7 | **Pass** |
| **B-M2**, B-both without routing | M2 | .8618 | **+.0061** | +.0060 | 9.7 → 6.0 | **Pass** |
| **C-type**, more gliomas | M0 | .8548 | **+.0054** | +.0240 | 8.3 → 6.3 | **Pass** |
| **C-hard-M0**, more hard images | M0 | .8545 | **+.0051** | +.0143 | 8.3 → 5.3 | **Pass** |
| B-loss, location loss only | M3 | .8588 | +.0047 | +.0039 | 8.7 → 5.3 | Narrow fail |
| B-head, finer location head only | M3 | .8513 | −.0028 | −.0090 | 8.7 → 10.3 | Fail |

The 512 x 512 models (A-512, A-blur) have one seed each and did not pass on it.

### Looking twice (seeds 0 and 1 only)

| Model | What picks the zoom area | Tumor Dice | Change from M0 | IoU | Missed tumors | False alarms |
|---|---|---|---|---|---|---|
| M0, same two seeds | – | .8499 | – | .7774 | 8 | 2.5% |
| D-zoom | M0's rough mask | .8633 | +.0133 | .7964 | 8 | 0.6% |
| D-detail | M0's rough mask | .8638 | +.0139 | .7969 | 8 | 0.6% |
| **D-zoom** | **M3's hints** | **.8701** | **+.0202** | **.7999** | **1.5** | **0%** |
| **D-detail** | **M3's hints** | **.8682** | **+.0183** | **.7979** | **1.5** | **0%** |
| *D-zoom* | *True mask (upper bound)* | *.9164* | *+.0665* | *.8554* | *0* | *0%* |

- The gain comes from **zooming in**, not from the sharper 512 image. The two versions score about the same.
- We still need to check whether M2's hints point just as well. That decides whether the credit goes to the helper tasks alone.

## Against the BRISC paper

The paper reports 80.6% IoU for its best model (SaberNet) and 75.7% for U-Net. Our best so far is about 80.0% on validation. **This is not a fair comparison yet:** theirs is on the test set, and we also train on healthy images. We cannot claim to beat the paper.

## What is left

| Step | New runs |
|---|---|
| 1. Look twice, seed 2 (D-detail, D-zoom) | 2 |
| 2. Comparison runs: M1 seeds 1 and 2, R-film and R-loc | 8 |
| 3. 512 x 512 models, seeds 1 and 2 | 4 |
| 4. Combined model from the ideas that passed, and the same model without each idea | up to 24 |
| 5. M5: the final model without each helper task | 15 |
| 6. Checks without training: shuffled answers (M6), one true answer at a time, tumor gate, zooming with M2's hints | 0 |
| 7. Ablation data package: all tables and figures for the paper | 0 |
| 8. Write down the final models, then **one** test evaluation | 0 |

Steps 1 to 3 need about 5.5 hours on the RTX 4060. Steps 4 to 7 still need code.

**To decide before step 4:** C-hard and C-type both change how often images are shown, and the plan does not say what to do when both pass. Suggestion: use C-hard, because it improved Dice on every seed and was also tested on M3.

## Limits to keep in mind

- The gains are small, and some intervals only just clear zero or include it (C-hard-M0: −.0004 to .0111).
- We tried many ideas on the same validation set, so the best scores are probably a little optimistic.
- The training boxes for looking twice copy the errors M0 makes on validation, which may also flatter those scores slightly.
- BRISC has no patient IDs, so the same patient may appear in both training and validation.
