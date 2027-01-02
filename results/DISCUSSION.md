# Results, discussion and limits (draft text for the paper)

Numbers are test means over three seeds unless noted. Differences are in points of Dice, with 95% bootstrap intervals over images. All tables are in [ABLATION.md](ABLATION.md) and figures in [STATUS.md](../STATUS.md).

**The three points to make**

1. The final pipeline beats our baseline by 1.75 points and misses fewer than half as many tumors.
2. Routing helper answers into the decoder adds nothing measurable.
3. The same answers are useful for deciding where to zoom in, mainly because fewer tumors are missed.

## 1. Results

### 1.1 Helper tasks and routing

The plain U-Net (M0) reached 84.65% Dice. Training it with six helper tasks (M2) raised this to 85.29%, a gain of 0.64 points (0.04 to 1.29). The tumor type task alone (M1) did not help (−0.30, −0.90 to 0.31).

Routing the predicted answers into the decoder (M3) gave 85.32%. The difference from M2 was 0.03 points (−0.38 to 0.42), and its sign changed between seeds. Routing only the class answers (−0.11) or only the location (+0.37, −0.04 to 0.79) gave no measurable gain either.

Two checks help explain this:

- **The decoder does use the answers.** Giving M3 the answers of another tumor lowered Dice from 85.32% to 81.82%.
- **Correct answers would help.** Training and testing with true answers (M4) gave 90.21%. This is an upper bound and not a usable model, because its location comes from the true mask.

### 1.2 Which answer matters

On validation, we replaced one predicted answer at a time in M3 with the truth. Location gave the largest gain (+0.62, 0.39 to 0.95), then size (+0.20, 0.10 to 0.31). Type (+0.08) and plane (0.00) changed almost nothing.

Training M3 without one helper task at a time pointed the same way (one seed, validation only). Removing location lowered Dice by 0.76 points (0.04 to 1.52) and raised missed tumors from 6 to 15 of 559. Removing size (−0.07), plane (−0.02), type (+0.36) or tumor yes/no (+0.61) made no measurable difference.

We therefore improved the location task with a new loss and a finer output. Together they cut the median location error from 4.0 to 2.8 pixels and raised Dice by 0.50 points over M3 (0.01 to 1.03). The gain was similar without routing (+0.64 over M2, 0.17 to 1.14).

### 1.3 Looking twice

Cropping around a first rough mask and segmenting again (D-zoom) raised Dice by 1.00 point over M0 (0.66 to 1.36). Cutting the crop from the 512 × 512 image instead of the 256 × 256 one made no difference (85.64% against 85.65%).

The final pipeline places the crop using the improved network's tumor, location and size answers.

| | M0 | Final pipeline |
|---|---|---|
| Dice | 84.65 ± 0.09% | **86.40 ± 0.27%** |
| IoU | 77.69% | **79.71%** |
| Glioma Dice | 75.39% | **77.97%** |
| HD95, pixels | 15.2 | **11.0** |
| Missed tumors, of 860 | 18.7 | **8.3** |
| Parameters | 24.4 M | 49.5 M |
| Network time per image | 4.7 ms | 12.3 ms |

The gain over M0 was 1.75 points (1.06 to 2.47) and was positive for every seed (1.75, 1.43, 2.08). Small tumors gained most (+2.94).

### 1.4 Is it only because there are two networks?

On validation, averaging two M0 networks gave 85.37%, only 0.44 points above one. The final pipeline gave 87.37%, which is 2.00 points above the averaged pair (1.12 to 2.96). It was also 1.00 point above two averaged copies of its own first network (0.38 to 1.67). We ran this check after the test set was used, so it is reported on validation only.

### 1.5 What did not hold up

Showing hard images more often gained 0.78 points over M3 on validation but 0.03 on test (−0.48 to 0.58). Showing gliomas more often went from 0.54 to 0.10 points over M0. Emptying the mask when the tumor answer says "healthy" slightly lowered Dice, because there were almost no false alarms to remove.

## 2. Discussion

**Why does routing not help?** A likely reason is that the answers and the mask come from the same image features. If the features are unclear, both go wrong together, so a routed answer brings little new information. Our results fit this: on test, M3 reaches 89.8% Dice when its location is within 8 pixels and 55.1% when it is not. We did not test this explanation directly.

**Why do the same answers help with zooming?** A crop changes the input, not only the features. The second network sees the tumor larger and with less background. Because extra image detail made no difference, the benefit seems to come from focus. Helper answers can also point to a tumor whose first mask is empty. Missed tumors fell from 19.3 with crops from M0's mask to 12.3 with crops from the better network's mask, and to 8.3 with crops from its answers. Mean Dice was the same for the last two (86.47% and 86.40%), so the answers reduce misses but do not raise the average.

**How much room is left?** With a perfect crop, the same second network reaches 91.10%. Better pointing could therefore add up to 4.7 points. The rest is the difficulty of drawing the outline itself.

**Where does it still fail?** Nearly all remaining misses are meningiomas whose original image was not 512 × 512. They are 10% of the meningioma training images and 39% of the test ones. The final pipeline reaches 86.41% on them, better than M0 (82.51%) but worse than M2 (89.79%). When the first network points to the wrong place, the second cannot recover.

**What would we recommend?** Use helper answers to choose where to look, not as extra decoder input. The simpler version without any routing (D-zoom with B-M2) scores the same as the final pipeline on test (86.37% against 86.40%).

## 3. Comparison with published work

Suggested wording for the baseline: "We use U-Net as a simple, widely used baseline to isolate the effect of our changes." U-Net was not the best model in the BRISC paper. It ranked ninth of twelve by IoU (75.7%), and the best was SaberNet (80.6%).

**We do not claim state of the art.** Cao et al. (2026) report higher Dice on BRISC, but their test images are not the same as ours:

| | Cao et al. | This work |
|---|---|---|
| Best model, Dice | 87.39% | 86.40% |
| Plain U-Net, Dice | 86.95% | 84.65% |
| Gain over own U-Net | 0.44 points | 1.75 points |
| Test images | Random half of the official test set. The other half was used for validation | Full official test set |
| Validation images | From the official test set | From the training set |
| Training runs | One per model, no intervals | Three seeds, with intervals |
| Healthy images | Not in the test set | 140 in the test set, used for false alarms |

Do not use the two gains to rank the methods, because the baselines, training and test images differ. Their IoU (90.20%) includes the background, so it cannot be compared with our tumor-only IoU.

## 4. Limits

- **One network type.** All models are a U-Net with a ResNet34 encoder. Whether the gains carry over to stronger networks is untested.
- **One dataset, 2D slices only.** BRISC has no patient IDs, so the same patient may appear in training and test.
- **Many ideas, one validation set.** The chosen pipeline's validation score (87.37%) was optimistic. Its test score is 0.97 points lower.
- **Three seeds.** The intervals describe variation between images, not between training runs.
- **Close results.** The location improvement over M3 is barely above zero on test (lower bound 0.01).
- **Crop training.** The second network was trained with location errors copied from M0's validation mistakes, which may slightly flatter its validation scores.
- **Cost.** The final pipeline has twice the parameters and takes 2.6 times as long as M0.
- **Leave-one-out runs (M5)** use one seed and validation only.

## 5. Conclusion

On BRISC 2025, predicted helper answers gave no measurable gain as extra decoder input. Used to place a zoomed second look, they were part of a pipeline that raised Dice from 84.65% to 86.40% and cut missed tumors from 18.7 to 8.3 of 860. The clearest room for improvement is pointing to the right place.
