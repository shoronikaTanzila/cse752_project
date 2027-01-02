# Pipeline

The Decompose, Route, Segment experiment on BRISC: does routing helper-task answers into a segmentation decoder beat using those tasks only as extra training?

All code lives in one notebook, [[notebooks/decompose_route_segment.ipynb]], by project decision. The plans it implements are [[docs/cr/cr_0001_decompose_route_segment.md]] and [[docs/cr/cr_0002_better_hints_and_ablation.md]]. Outputs go to `outputs/`, which is not committed.

## Data

The notebook indexes BRISC from its manifest and keeps the official test set. Healthy images come from the classification folders and get an empty mask.

Images are padded to square, resized to 256 x 256 and held on the GPU as `uint8`, so no data workers are needed. A 512 x 512 copy stays on disk and is read batch by batch, for the resolution and crop variants and for scoring against full-detail masks.

### Leakage control

Train images that match a test image are removed, and duplicate groups never cross the train/validation split.

A pair counts as a duplicate when it is byte-identical, or when its perceptual hash distance is at most 10 bits and its 64 x 64 pixel correlation is at least 0.95. The hash alone matched many different heads. BRISC has no patient IDs, so subject-level leakage cannot be excluded.

### Native size confound

Native image size is related to the class: all glioma images are 512 x 512, while most healthy images are not. Tumor detection and false-positive results are therefore also reported by native size.

### Targets

Six targets are derived from labels and masks: tumor yes/no, type, plane, location blob, size tertile and edges.

Location and edge targets are computed after augmentation. Augmentation has no zoom, because that would change the size label. Location and size losses are off for healthy images. Size cut points come from training tumors only.

## Model

One ResNet34 U-Net class covers every variant, with switches for the active heads and the source of the routed answers.

- M0: segmentation only. M1: adds the type head.
- M2: all six heads, nothing routed.
- M3: predicted answers routed. M4: true labels routed, an upper bound.
- M5: M3 without one head. M6: M3 with routed answers shuffled at test time.

### Routing

Type, plane and size probabilities scale and shift decoder features (FiLM), and the location map multiplies them. Edges are never routed.

Routing starts as "change nothing" and its layers are created last, so M2 and M3 share starting weights for a given seed. Routed answers are detached, so the segmentation loss cannot reshape the heads and M3 and M4 differ only in the routed values.

### Variants for hard images

Each variant changes one option of a base model. The defaults reproduce the base models exactly.

- B-loss, B-head, B-both, B-M2: a center-point loss and a finer 64 x 64 location head with its own top-down path. The head cannot read the decoder, which needs the location first.
- C-hard, C-type: draw tumor images with a high recent training loss, or gliomas, more often. At most 3 times the normal rate, with healthy images and epoch length unchanged.
- A-512, A-blur: 512 input with full detail, or the 256 image enlarged, which separates detail from input size.
- R-film, R-loc: route only the class answers or only the location.
- F-M0, F-M2, F-M3, F-M4: every change that passed screening together, namely B-both, C-hard and A-blur. `Fs-` leaves out the enlarged input. M0 has no location head, so it takes no B change, and `Fs-M0` is C-hard-M0.

### Second look

D-detail and D-zoom train a plain network on a square box around the tumor, cut from the 512 or the 256 image.

Training boxes are true boxes moved by errors that M0 really makes on validation, because its masks on training images are too good. At evaluation the box comes from M0's rough mask, M3's location and size answers, or the true mask as an upper bound. Without a box the final mask is empty.

D-zoom-hard adds hard-image sampling and is the second look of the combined model. Any finished first pass can point it, with its hints or its rough mask, without retraining. M4 points with true labels, so it stays an upper bound.

### Tumor gate

The tumor yes/no answer can empty the predicted mask at inference. Model comparisons use ungated masks, because the gate could be added to M2 as well.

The threshold is the largest value up to 0.5 that passes at least 99% of validation tumors.

## Training

Every variant uses the same optimizer, schedule, epoch count, batch order and augmentation for a given seed.

Loss weights are calibrated once from a short M2 run on validation, then frozen for all models. The center-point loss gets its own T4 weight, measured the same way per head and input size. The checkpoint with the best validation tumor Dice is kept. Each run has its own folder with config, log and results; finished runs are skipped and interrupted ones resume from the last epoch.

## Evaluation

The test set is used only when `RUN_TEST` is on, `FINAL_RUNS` is written down and every run in it is finished.

Scores use the 256 x 256 frame whatever the input size. Dice against the 512 x 512 masks is saved beside them, so resolution variants compare fairly.

Dice, IoU and HD95 cover tumor images only, and an empty prediction scores the image diagonal for HD95. The false-positive rate is the share of healthy images with any predicted pixel. Paired differences use an image bootstrap on seed-averaged Dice, with per-seed differences listed beside it.

`FINAL_PIPES` lists the two-pass pipelines by second look and pointer, and `HEADLINE` names the final model: D-zoom pointed by the hints of B-both. Predicted masks are saved beside each per-image table. `DRS_EVAL_SPLIT=val` rehearses the same evaluation on validation in a separate folder.

### Report figures

[[results/make_figures.py]] draws the report's result figures from tracked copies of the evaluation tables, without running a model.

Training curves and example predictions also need the untracked run outputs. Examples follow a fixed rule: largest gains, median cases and largest losses of the final pipeline against M0 on seed 0.

### Ablation report

[[results/make_ablation.py]] builds the ablation report from saved tables and a text template, without running a model. It lists unfinished leave-one-out runs as such.

[[results/measure_models.py]] supplies the parts that need the GPU: model cost, learned routing strength, and two validation-only checks. [[results/measure_models.py#true_hints]] replaces one predicted answer at a time with the truth, and [[results/measure_models.py#two_networks]] compares the final pipeline with two averaged networks.

### Project guide

The illustrated PDF guide explains the data, each experiment and the final pipeline to the team. Its experiment scores come from the saved tables.

[[results/guide/images.py]] runs saved models on validation images to draw the example panels. [[results/guide/draw.py#net]] draws every network variant from the same switches, with new parts highlighted. [[results/guide/text.py#chapters]] holds the text, and [[results/guide/build.py]] prints the pages to `results/PROJECT_GUIDE.pdf` with headless Edge.

The followed examples are validation images, so the guide adds no new use of the test set.

### Encoder maps

Heat maps compare where the encoders of M0 and the final pipeline respond, on validation images only.

[[results/guide/cams.py#measure]] scores every validation tumor over three seeds, and [[results/guide/cams.py#panel]] draws examples picked by rule or at random. Maps explain each network's own strongest tumor pixels, so the true mask never guides them.

[[results/guide/cams.py#cams]] gives three maps. Grad-CAM is measured but not drawn: it averages gradients over the image, so its hot spots can fall far from the pixels that matter. HiResCAM keeps position, and plain feature strength needs no gradient.

### Gradient similarity

Cosine similarity between task gradients shows whether tasks pull the shared encoder in similar directions.

The figure uses the best M2 checkpoints and encoder stage 2, the deepest stage every task shares, because the edge head reads no deeper features. The per-epoch logs in the M2 run folders use the last stage and therefore hold zeros for edges.
