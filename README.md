# Benchmarking Calibration of Text-Prompted Segmentation

You ask for a brain structure by name ("segment Right-Thalamus") and the model returns a mask for an OASIS brain MRI. The model is a 2D UNet with a ResNet-34 encoder. It is conditioned on BioBERT prompt embeddings through text-guided cross-attention, and a laterality-aware module keeps left and right mirror structures apart.

We benchmark five calibration methods on two models: a **4-region model** (left/right cerebral white matter, left/right thalamus) and a **2-region model** (left/right cerebral white matter). This README explains how to reproduce every number in the paper from our trained checkpoints. Training the models yourself is optional and comes at the end (section 5).

## Contents

1. [What you need](#1-what-you-need)
2. [Set up the environment](#2-set-up-the-environment)
3. [Download the test data and checkpoints](#3-download-the-test-data-and-checkpoints)
4. [Reproduce the results](#4-reproduce-the-results)
5. [Train the models (optional)](#5-train-the-models-optional)
6. [Repository layout](#6-repository-layout)

## 1. What you need

| | Testing (reproduce the results) | Training (optional) |
|---|---|---|
| **GPU** | Recommended, not required. The code uses a GPU automatically if PyTorch can see one, and otherwise runs on the CPU, more slowly. | Required. |
| **Disk** | About 41 GB: 27 GB (4-region data) + 13 GB (2-region data) + 1 GB (checkpoints). | Same. |
| **Internet** | On the first run, BioBERT (`dmis-lab/biobert-base-cased-v1.1`) and the ImageNet ResNet-34 weights download automatically. | Same. |

- **Supported GPUs.** The CUDA 11.8 build of PyTorch below runs on the standard GPUs (A100, A6000, A40, RTX 3090, RTX 2080) but not on Blackwell GPUs (B200, RTX PRO 6000). On a Slurm cluster, request a specific GPU type, for example `--gres=gpu:a100:1`.
- **PyTorch 2.6 or newer is required.** BioBERT ships only `pytorch_model.bin`, and recent `transformers` versions refuse to load `.bin` weights with older PyTorch.

## 2. Set up the environment

```bash
git clone https://github.com/Rishov-MIA/PML_project.git
cd PML_project

conda create --name genai-project-env python=3.10 -y
conda activate genai-project-env
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

To check whether PyTorch sees a GPU, run `python -c "import torch; print(torch.cuda.is_available())"`. It prints `True` when the GPU will be used.

## 3. Download the test data and checkpoints

The data and the trained checkpoints are in the **[PML Project OneDrive folder](https://myuva-my.sharepoint.com/:f:/g/personal/vst2hb_virginia_edu/IgBqHdQLA-2qRbYRQ-OlXfi4AcQySFe5tFCGyw-fGCz1KOo)**. Download its three folders and put them inside the repository folder, next to the scripts. Keep the folder names unchanged:

```
PML_project/
├── oasis-redefined/            # data for the 4-region model
│   ├── train/    (900 files)
│   ├── val/      (128 files)
│   └── test-4/   (260 files)   <- test set of the 4-region model
├── oasis-redefined-2/          # data for the 2-region model
│   ├── train/    (450 files)
│   ├── val/      (64 files)
│   └── test-2/   (130 files)   <- test set of the 2-region model
├── checkpoints/
│   ├── checkpoint_4_lat_sd_base/   # 4-region baseline
│   ├── checkpoint_4_lat_sd_ls/     # 4-region, label smoothing
│   ├── checkpoint_2_lat_sd_base/   # 2-region baseline
│   ├── checkpoint_2_lat_sd_ls/     # 2-region, label smoothing
│   └── ...                         # older models, see "Other checkpoints" below
└── ...
```

### The data

| Folder | Model | Structures | Train / val / test files |
|---|---|---|---|
| `oasis-redefined/` | 4-region | Left/Right Cerebral White Matter, Left/Right Thalamus | 900 / 128 / 260 |
| `oasis-redefined-2/` | 2-region | Left/Right Cerebral White Matter | 450 / 64 / 130 |

- **Test sets.** `test-4/` and `test-2/` hold the same **65 test subjects**, with one file per subject and structure (65 × 4 = 260 and 65 × 2 = 130). All results in the paper are on these test sets.
- **Validation sets.** `val/` (32 subjects) is used only to fit the temperatures for temperature scaling, and for early stopping during training.
- **Split.** The data are split by subject: 225 / 32 / 65 subjects for train / val / test, and no subject is in more than one split.
- **What a file holds.** Each `.npy` file has one subject's T1 volume (`voxal_video`, 160 × 192 × 224), one structure's mask (`filtered_mask`) and the prompt (`text_prompt`, e.g. `"segment Left-Thalamus"`). The data loader uses the 40 central slices (indices 80–119).

### The checkpoints

Each checkpoint folder holds `best_model.pth` (the weights), `temperature.json` (the fitted temperatures) and `log.txt` (the training log). The folder names encode how each model was trained:

- `_lat`: laterality-aware conditioning, from `laterality.py`.
- `_sd`: the differentiable (soft) Dice loss.
- `_base` / `_ls`: trained without / with label smoothing (alpha = 0.1).

**Other checkpoints.** The OneDrive `checkpoints/` folder also holds older models. They are needed only for the ablation table (section 4.4):

- `checkpoint_4_sd_base`: 4-region model with the differentiable Dice loss but without the laterality module ("Dice fix only" in the ablation table).
- `checkpoint_4`: our initial 4-region model, without either fix ("Initial" in the ablation table).
- `checkpoint_2`, `checkpoint_4_ls`: initial models that are not used in the paper.

## 4. Reproduce the results

Run the Python commands below from the repository folder, in order. Step 4.3 reproduces the main results (step 4.2 is optional), step 4.4 reproduces the ablation table, and section 4.5 says where to find each number of the paper in the output files.

### 4.1 Which checkpoint each method uses

The five methods need only two trained models per model size: the baseline and the label-smoothing (LS) model. The temperature-scaling methods reuse the baseline's predictions and only rescale them.

| Method | Name in the result files | Checkpoint (4-region; for 2-region replace `4` with `2`) | Temperature |
|---|---|---|---|
| Uncalibrated | `uncalibrated` | `checkpoint_4_lat_sd_base` | T = 1 |
| Temperature scaling (TS) | `temperature_scaling` | `checkpoint_4_lat_sd_base` | one global T from its `temperature.json` |
| Per-structure TS (TS-ps) | `ts_per_structure` | `checkpoint_4_lat_sd_base` | one T per structure from its `temperature.json` |
| Label smoothing (LS) | `label_smoothing` | `checkpoint_4_lat_sd_ls` | T = 1 |
| LS + TS | `label_smoothing+ts` | `checkpoint_4_lat_sd_ls` | one global T from its own `temperature.json` |

### 4.2 Fit the temperatures (validation split, optional)

The downloaded checkpoint folders already contain the `temperature.json` files we used, so you can skip this step. Rerun it to check them, or after training your own models. It overwrites `temperature.json` next to the checkpoint.

```bash
# 4-region model
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined \
    --checkpoint checkpoints/checkpoint_4_lat_sd_base/best_model.pth
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined \
    --checkpoint checkpoints/checkpoint_4_lat_sd_ls/best_model.pth

# 2-region model
python temperature_scaling.py --num-brain-parts 2 --data-dir oasis-redefined-2 \
    --checkpoint checkpoints/checkpoint_2_lat_sd_base/best_model.pth
python temperature_scaling.py --num-brain-parts 2 --data-dir oasis-redefined-2 \
    --checkpoint checkpoints/checkpoint_2_lat_sd_ls/best_model.pth
```

### 4.3 Test all five methods (test split)

One command per model evaluates all five methods on the test split (`test-4/` or `test-2/`):

```bash
# 4-region model, test set oasis-redefined/test-4
python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined \
    --baseline-ckpt checkpoints/checkpoint_4_lat_sd_base/best_model.pth \
    --temperature-file checkpoints/checkpoint_4_lat_sd_base/temperature.json \
    --ls-ckpt checkpoints/checkpoint_4_lat_sd_ls/best_model.pth \
    --ls-temperature-file checkpoints/checkpoint_4_lat_sd_ls/temperature.json
python paired_differences.py calibration_results/comparison-4-per-volume.csv

# 2-region model, test set oasis-redefined-2/test-2
python compare_calibration.py --num-brain-parts 2 --data-dir oasis-redefined-2 \
    --baseline-ckpt checkpoints/checkpoint_2_lat_sd_base/best_model.pth \
    --temperature-file checkpoints/checkpoint_2_lat_sd_base/temperature.json \
    --ls-ckpt checkpoints/checkpoint_2_lat_sd_ls/best_model.pth \
    --ls-temperature-file checkpoints/checkpoint_2_lat_sd_ls/temperature.json
python paired_differences.py calibration_results/comparison-2-per-volume.csv
```

`compare_calibration.py` prints the segmentation, coverage and calibration tables to the screen and writes them to `calibration_results/` (change this with `--out-dir`). `paired_differences.py` adds the differences between methods.

The results are deterministic: the bootstrap uses fixed seeds (0 for the intervals, 1 for the paired differences). Small differences in the last decimal place can occur on different GPUs.

**Testing only some methods.** A method whose checkpoint or temperature file does not exist is skipped with a warning. For example, to test only the baseline methods (uncalibrated, TS and TS-ps), give a path that does not exist to `--ls-ckpt`:

```bash
python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined \
    --baseline-ckpt checkpoints/checkpoint_4_lat_sd_base/best_model.pth \
    --temperature-file checkpoints/checkpoint_4_lat_sd_base/temperature.json \
    --ls-ckpt none --out-dir calibration_results/baseline_only
```

### 4.4 Ablation table (4-region model)

The ablation table compares three models. Read the rows with `method = uncalibrated` in each `comparison-segmentation-4.csv`:

| Ablation row | Checkpoint | Results |
|---|---|---|
| Initial | `checkpoint_4` | `calibration_results_ablation/initial/` |
| Dice fix only | `checkpoint_4_sd_base` | `calibration_results_ablation/dice_fix_only/` |
| Ours | `checkpoint_4_lat_sd_base` | `calibration_results/` (section 4.3) |

```bash
python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined \
    --baseline-ckpt checkpoints/checkpoint_4/best_model.pth \
    --temperature-file checkpoints/checkpoint_4/temperature.json \
    --ls-ckpt none --out-dir calibration_results_ablation/initial

python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined \
    --baseline-ckpt checkpoints/checkpoint_4_sd_base/best_model.pth \
    --temperature-file checkpoints/checkpoint_4_sd_base/temperature.json \
    --ls-ckpt none --out-dir calibration_results_ablation/dice_fix_only
```

The ablation's "Cross-side Dice" and "WSC" columns are the `cross_dice` and `wrong_side_conf` values of the `Right-Thalamus` row.

### 4.5 Where each number in the paper comes from

All files are in `calibration_results/`. `{n}` is `4` or `2`. Each file has a `method` column (`uncalibrated`, `temperature_scaling`, `ts_per_structure`, `label_smoothing`, `label_smoothing+ts`) and a `region` column (a structure name, or `ALL` for all structures together).

| Paper table | File | What to read |
|---|---|---|
| Segmentation (Dice, cross-side Dice, RSC, WSC) | `comparison-segmentation-{n}.csv` | Rows with `method = uncalibrated`: columns `dice`, `cross_dice`, `right_side_conf` (RSC), `wrong_side_conf` (WSC). The "Dice (LS)" column comes from the rows with `method = label_smoothing`. Pred/GT is the sum of `pred_vox` divided by the sum of `vox` in `comparison-{n}-per-volume.csv`. |
| Calibration benchmark (ECE, Brier, ROI-ECE, ROI-Brier) | `comparison-calibration-{n}.csv` | Rows with `region = ALL`: columns `all_ece`, `all_brier`, `roi_ece`, `roi_brier`. The temperatures T are in `checkpoints/checkpoint_{n}_lat_sd_{base,ls}/temperature.json`. |
| Per-structure calibration | `comparison-calibration-4.csv` | Rows for each structure. The per-structure temperatures are under `per_structure` in `checkpoints/checkpoint_4_lat_sd_base/temperature.json`. |
| Pooled coverage | `comparison-coverage-{n}.csv` | Rows with `region = ALL`: columns `coverage`, `ci95_lo`, `ci95_hi` at each `nominal_level` (50, 80, 90, 95). |
| Per-structure coverage | `comparison-coverage-4.csv` | Rows for each structure. |
| Differences between methods | `comparison-{n}-paired-differences.csv` | ECE (`d_ece`) and Brier (`d_brier`) differences between pairs of methods, with 95% intervals. |
| Ablation | see section 4.4 | |

`comparison-{n}-per-volume.csv` holds the per-volume sums behind all of the above. All intervals are 95% Bayesian-bootstrap intervals over test subjects: 4000 draws, or 2000 for paired differences.

## 5. Train the models (optional)

You need this only to train the four models yourself instead of using the downloaded checkpoints. Training needs a GPU.

`train_label_smoothing.py` trains all four models. The ResNet-34 encoder and BioBERT stay frozen; the cross-attention, laterality module and decoder are trained with Adam (learning rate and weight decay 1e-5). Early stopping uses patience 3, and the seed is 42. `--alpha 0` trains the baseline and `--alpha 0.1` the label-smoothing model.

```bash
# 4-region
python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined   --laterality --alpha 0    # -> checkpoints/checkpoint_4_lat_sd_base/
python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined   --laterality --alpha 0.1  # -> checkpoints/checkpoint_4_lat_sd_ls/
# 2-region
python train_label_smoothing.py --num-brain-parts 2 --data-dir oasis-redefined-2 --laterality --alpha 0    # -> checkpoints/checkpoint_2_lat_sd_base/
python train_label_smoothing.py --num-brain-parts 2 --data-dir oasis-redefined-2 --laterality --alpha 0.1  # -> checkpoints/checkpoint_2_lat_sd_ls/
```

Training writes into the same folders as the downloaded checkpoints. To keep the downloaded ones, move them first or pass `--checkpoint-dir` with a different folder.

- **Saved files.** Each run writes `checkpoint_{epoch}.pth`, `best_model.pth` (lowest validation loss) and `log.txt` into its folder.
- **Resuming.** An interrupted run resumes from its latest epoch checkpoint.
- **Run time.** The 4-region baseline stopped after 23 epochs, about 45 minutes on our GPU.
- **Ablation models.** Without `--laterality`, the same script trains the "Dice fix only" model (`--num-brain-parts 4 --alpha 0` -> `checkpoints/checkpoint_4_sd_base/`).

When training finishes, fit the temperatures for the new models (section 4.2, no longer optional) and test them (section 4.3).

## 6. Repository layout

| File | Purpose |
|---|---|
| `temperature_scaling.py` | Fits global and per-structure temperatures on the validation split (section 4.2) |
| `compare_calibration.py` | Tests the five methods on the test split (section 4.3) |
| `paired_differences.py` | Paired bootstrap differences between methods |
| `train_label_smoothing.py` | Trains the models (section 5) |
| `laterality.py` | Laterality-aware conditioning: a left/right token and coordinate-aware cross-attention on the stride-16 and stride-8 features |
| `calib_common.py` | Shared code: model loading, metrics, bootstrap, checkpoint paths |
| `left_right_confusion.py` | Left/right confusion metrics for a single checkpoint (also included in `compare_calibration.py`) |
| `data_loader.py` | `OASISDataset`: one volume, mask and prompt per `.npy` file |
| `finetune_with_bert_updated.py`, `test_with_bert_updated.py` | Original training and test scripts, without the laterality module. `train_label_smoothing.py` reuses their cross-attention module, decoder and Dice loss |
| `report/make_figures.py` | Draws the report figures into `report/images/` (not needed for the results) |
