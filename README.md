# Decompose, Route, Segment

CSE752 research project (MSCSE, BRAC University) on brain tumor segmentation in MRI slices.

**Question:** a model can answer small helper questions about a scan, such as "is there a tumor?", "what type?" and "where?". Does feeding those answers into the part that draws the mask (**routing**) beat using the questions only as extra training?

**Current results and remaining work: [STATUS.md](STATUS.md)**

## What is in the repo

| Path | Content |
|---|---|
| `notebooks/decompose_route_segment.ipynb` | All the code: data, models, training, evaluation, figures |
| `docs/cr/cr_0001_decompose_route_segment.md` | Plan 1: the main models, M0 to M6 |
| `docs/cr/cr_0002_better_hints_and_ablation.md` | Plan 2: improvements for hard images, and the ablation studies |
| `lat.md/pipeline.md` | How the current code works, and why |
| `STATUS.md` | Results so far and what is left |

The dataset, trained weights and run outputs are **not** in git.

## Models

All use the same U-Net with an ImageNet-pretrained ResNet34 encoder and 256 x 256 input, unless noted.

| Model | What it does |
|---|---|
| M0 | Segmentation only, the baseline |
| M1 | M0 plus the tumor type question |
| M2 | All six helper tasks, as extra training only |
| M3 | M2, with the predicted answers routed into the decoder |
| M4 | M3 with the **true** answers. An upper bound, not a usable model |
| M5 | The final M3 without one helper task |
| M6 | M3 with the answers shuffled between images |
| A-512, A-blur | 512 x 512 input, with real detail or just enlarged |
| B-loss, B-head, B-both | M3 with a better location loss, a finer location head, or both |
| B-M2 | B-both without routing |
| C-hard, C-type | Show hard images, or gliomas, more often |
| D-detail, D-zoom | Look twice: find the tumor, zoom in, draw it again |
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
| `DRS_RUN_TEST=1` | Opens the test set. **Do not use yet** |

## Rules we follow

- **The test set stays closed** until every run is finished and the final model list is written down. It is then used once.
- All choices are made on the validation set.
- Every reported result records its seed. The main results use seeds 0, 1 and 2.
- Ideas that fail are reported too.
