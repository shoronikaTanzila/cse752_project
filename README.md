# Decompose, Route, Segment

CSE752 research project (MSCSE, BRAC University) on brain tumor segmentation in MRI slices.

![Dataset](https://img.shields.io/badge/dataset-BRISC%202025-257de0) ![PyTorch](https://img.shields.io/badge/PyTorch-2.11-f47230) ![Test Dice](https://img.shields.io/badge/test%20Dice-86.40%25-00b894)

![Example predictions on test images](results/figures/test_examples.png)

*Test images: true outline (green), baseline (blue dots) and our final pipeline (orange dashes). Rows show its largest gains, typical cases and largest failures. Scans: [BRISC 2025](https://arxiv.org/abs/2506.14318), CC BY 4.0, outlines added.*

**Question:** a model can answer small helper questions about a scan, such as "is there a tumor?", "what type?" and "where?". Does feeding those answers into the part that draws the mask (**routing**) beat using the questions only as extra training?

**Answer:** no, routing adds nothing measurable. Using the answers to decide **where to zoom in** does help.

**Start here: [Project guide (PDF)](results/PROJECT_GUIDE.pdf)** · [Status report](STATUS.md) · [Ablation study](results/ABLATION.md) · [Draft discussion](results/DISCUSSION.md)

## How the final pipeline works

```mermaid
flowchart LR
    A[MRI slice] --> B[Network 1<br>B-both]
    B --> C[Tumor? Where?<br>How big?]
    C --> D[Zoom into<br>that area]
    A --> D
    D --> E[Network 2<br>D-zoom]
    E --> F[Tumor mask]
```

## Results

Test set, 860 tumor and 140 healthy images, mean of 3 seeds:

| Model | Dice | IoU | Glioma Dice | Missed tumors |
|---|---|---|---|---|
| Baseline U-Net (M0) | 84.65% | 77.69% | 75.39% | 18.7 |
| + six helper tasks (M2) | 85.29% | 78.29% | 74.78% | 15.7 |
| + routing (M3) | 85.32% | 78.43% | 74.89% | 15.3 |
| **Final pipeline** | **86.40%** | **79.71%** | **77.97%** | **8.3** |
| *True answers routed (M4, upper bound)* | *90.21%* | *83.68%* | *84.08%* | *0.3* |

The final pipeline beats the baseline by 1.75 points of Dice (95% interval 1.06 to 2.47). We do not claim to beat published work, see [the comparison](STATUS.md#8-against-published-results).

![What helped on the test set](results/figures/test_gains.png)

| Dice by tumor type, size and plane | Training curves |
|---|---|
| ![Dice by group](results/figures/test_dice_by_group.png) | ![Validation Dice during training](results/figures/validation_curves.png) |

| Helper tasks: ROC curves | Helper tasks: confusion matrices |
|---|---|
| ![ROC curves](results/figures/roc_curves.png) | ![Confusion matrices](results/figures/confusion_matrices.png) |

## What is in the repo

| Path | Content |
|---|---|
| `notebooks/decompose_route_segment.ipynb` | All the code: data, models, training, evaluation, figures |
| `docs/cr/cr_0001_decompose_route_segment.md` | Plan 1: the main models, M0 to M6 |
| `docs/cr/cr_0002_better_hints_and_ablation.md` | Plan 2: improvements for hard images, and the ablation studies |
| `lat.md/pipeline.md` | How the current code works, and why |
| `STATUS.md` | Results report |
| `results/PROJECT_GUIDE.pdf` | Illustrated walk through the data, every experiment and the final pipeline |
| `results/ABLATION.md` | Ablation study |
| `results/DISCUSSION.md` | Draft results, discussion and limits for the paper |
| `results/` | Result tables, figures and the scripts that make them |

The dataset, trained weights and raw run outputs are **not** in git.

## Models

All use the same U-Net with an ImageNet-pretrained ResNet34 encoder and 256 x 256 input, unless noted.

| Model | What it does |
|---|---|
| M0 | Segmentation only, the baseline |
| M1 | M0 plus the tumor type question |
| M2 | All six helper tasks, as extra training only |
| M3 | M2, with the predicted answers routed into the decoder |
| M4 | M3 with the **true** answers. An upper bound, not a usable model |
| M5 | M3 without one helper task (one seed, validation only) |
| M6 | M3 with the answers shuffled between images |
| A-512, A-blur | 512 x 512 input, with real detail or just enlarged |
| B-loss, B-head, B-both | M3 with a better location loss, a finer location head, or both |
| B-M2 | B-both without routing |
| C-hard, C-type | Show hard images, or gliomas, more often |
| D-detail, D-zoom | Look twice: find the tumor, zoom in, draw it again |
| **D-zoom@B-both-hints** | **Final pipeline:** B-both says where to look, D-zoom draws the mask there |
| R-film, R-loc | Route only the class answers, or only the location |

The six helper tasks are tumor yes/no, tumor type, scan plane, location, size and edges.

## Setup

1. Create a virtual environment. The results so far used Python 3.13, PyTorch 2.11 (CUDA 12.8) and an 8 GB RTX 4060.
2. Install a CUDA build of PyTorch, then:
   ```bash
   pip install segmentation-models-pytorch imagehash opencv-python-headless pandas scikit-learn scipy matplotlib jupyter
   ```
3. Download [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025) so that `manifest.csv` is at `dataset/brisc2025/brisc2025/manifest.csv`.

The notebook also has Kaggle paths built in, but it has not been run there yet.

## Running

Open the notebook and run all cells, or run it from the repo root:

```bash
python -m nbconvert --to notebook --execute notebooks/decompose_route_segment.ipynb --output train_pass.ipynb --output-dir outputs --ExecutePreprocessor.timeout=-1
```

This trains every run in `RUN_IDS`. Finished runs are skipped and an interrupted run resumes from its last epoch, but only if its folder is in `outputs/runs/`. **On a new machine without those folders, it starts all 54 runs from the beginning.**

| Environment variable | Effect |
|---|---|
| `DRS_SMOKE_TEST=1` | Short check of every variant |
| `DRS_RUN_IDS="M3:1,M2:1"` | Train only these runs, as `model:seed` |
| `DRS_RUN_TEST=1` | Final evaluation on the test set. **Already done once**, so do not use it to choose models |
| `DRS_EVAL_SPLIT=val` | With `DRS_RUN_TEST=1`: runs the same evaluation on validation images instead |

## Rules we follow

- **The test set was used once,** on 31 December 2026, after the final model list was written down. New experiments are reported on validation only.
- All choices are made on the validation set.
- Every reported result records its seed. The main results use seeds 0, 1 and 2.
- Ideas that fail are reported too.
