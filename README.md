# Benchmarking Calibration of Text-Prompted Segmentation

A text-prompted brain MRI segmentation model: a 2D UNet-ResNet34 with BioBERT prompts and text-guided cross-attention, trained on OASIS. This repo benchmarks how well calibration methods fix its voxel-wise confidence, especially for left/right mirror structures. You ask for a structure by name ("segment Right-Thalamus") and the model returns a mask.

## 1. Environment

Use a CUDA 11.8 build of PyTorch. It runs on the standard GPUs (A100, A6000, A40, RTX 3090, RTX 2080) but **not** on the Blackwell GPUs (B200, RTX PRO 6000).

```bash
conda create --name genai-project-env python=3.10 -y
conda activate genai-project-env

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

PyTorch must be 2.6 or newer: BioBERT only ships `pytorch_model.bin`, and recent `transformers` refuses to load `.bin` weights with older PyTorch. The older scripts (`3DUNet*.py`, `swinUnet.py`, `finetune.py`, `finetune_new.py`, `finetune_with_bert.py`, `test_with_bert.py`, `misc.py`, `datasets_natops.py`) need some extra packages. Uncomment them at the bottom of `requirements.txt`.

BioBERT (`dmis-lab/biobert-base-cased-v1.1`) and the ImageNet ResNet34 weights download automatically on first use, so the first run needs internet access.

## 2. Data

Download the dataset from here https://myuva-my.sharepoint.com/:u:/r/personal/swd9tc_virginia_edu/Documents/GENAI/oasis-redefined.tar.zst?d=w62e3f07270cb4db684f0051d3f047a4c&csf=1&web=1&e=N73kC5

Put `oasis-redefined.tar.zst` in the repo folder and extract it (about 25 GB once extracted; needs `zstd`):

```bash
tar -I zstd -xf oasis-redefined.tar.zst
```

This creates two folders. **Keep them side by side**: `oasis-redefined-2` contains only links into `oasis-redefined`.

| Folder | Model | Structures | Train / val / test volumes |
|---|---|---|---|
| `oasis-redefined/` (`train`, `val`, `test-4`) | 4-region | Left/Right Cerebral White Matter, Left/Right Thalamus | 900 / 128 / 260 |
| `oasis-redefined-2/` (`train`, `val`, `test-2`) | 2-region | Left/Right Cerebral White Matter | 450 / 64 / 130 |

Each `.npy` file holds one subject's T1 volume (`voxal_video`, 160 × 192 × 224), one structure's mask (`filtered_mask`) and the prompt (`text_prompt`, e.g. `"segment Left-Thalamus"`). The split is by subject: 225 / 32 / 65 subjects, with no subject in more than one split. The data loader uses slices 80–120 of each volume.

## 3. Checkpoints

The checkpoints are in https://myuva-my.sharepoint.com/:f:/r/personal/swd9tc_virginia_edu/Documents/GENAI/checkpoints?d=w54da5e5eda844bc8b86bd2fc836a48f2&csf=1&web=1&e=domCuq

Place them so the folder looks like this. The scripts create the files marked "created by":

```
checkpoints/
├── checkpoint_2/best_model.pth      # 2-region baseline (download)
├── checkpoint_4/best_model.pth      # 4-region baseline (download)
├── checkpoint_4/temperature.json    # created by temperature_scaling.py
└── checkpoint_4_ls/best_model.pth   # created by train_label_smoothing.py
```

Every script also accepts `--checkpoint` / `--baseline-ckpt` / `--ls-ckpt` if your files are elsewhere.

## 4. Commands

Run everything from the repo folder. Training needs a GPU. Evaluation also runs on CPU (a few minutes per script with about 8 cores), but a GPU is faster.

### Baseline model

```bash
# train (writes to checkpoints-{n}/; move best_model.pth to checkpoints/checkpoint_{n}/ afterwards)
python finetune_with_bert_updated.py --num-brain-parts 4 --data-dir oasis-redefined
python finetune_with_bert_updated.py --num-brain-parts 2 --data-dir oasis-redefined-2

# test: Dice and losses per structure, plus GIFs/plots, in test_results-{n}/
python test_with_bert_updated.py --num-brain-parts 4 --data-dir oasis-redefined
python test_with_bert_updated.py --num-brain-parts 2 --data-dir oasis-redefined-2

# calibration of the baseline: prediction-set coverage at 50/80/90/95%
python mask_coverage.py --num-brain-parts 4 --data-dir oasis-redefined
python mask_coverage.py --num-brain-parts 2 --data-dir oasis-redefined-2
```

### Calibration benchmark (4-region model)

Run these in order. Steps 2 and 3 are independent of each other.

```bash
# 1. left-right confusion: does the "Right-Thalamus" prediction land on the left thalamus?
python left_right_confusion.py --num-brain-parts 4 --data-dir oasis-redefined

# 2. temperature scaling (post-hoc): fit T on the validation set
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined

# 3. label smoothing (training-time): retrain with alpha = 0.1  (GPU, several hours)
python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined --alpha 0.1

# 4. compare uncalibrated vs temperature scaling vs label smoothing
python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined
```

`compare_calibration.py` skips any method whose checkpoint or temperature file doesn't exist yet, so you can run it before label smoothing has finished.

### Outputs (`calibration_results/`)

| File | Contents |
|---|---|
| `mask-coverage-{n}.csv` | Coverage of the baseline model per structure and level, with 95% intervals |
| `left-right-confusion-{n}-uncalibrated.csv` | Per structure: Dice, cross-side Dice (prediction vs the mirror structure), confidence on the correct and wrong side |
| `comparison-segmentation-4.csv` | The same metrics for each calibration method |
| `comparison-coverage-4.csv` | Randomized coverage for each method, structure and level, with the gap to the nominal level |
| `*-per-volume.csv` | The per-volume values behind each table |

All intervals are 95% Bayesian-bootstrap intervals over test volumes (4000 draws).

## 5. Main files

| File | Purpose |
|---|---|
| `data_loader.py` | `OASISDataset`: loads one volume, mask and prompt per `.npy` file |
| `finetune_with_bert_updated.py` | Trains the baseline (frozen ResNet34 encoder and BioBERT, trained cross-attention and decoder) |
| `test_with_bert_updated.py` | Tests the baseline; also defines the cross-attention module used everywhere |
| `mask_coverage.py` | Prediction-set coverage of the baseline |
| `calib_common.py` | Shared code for the benchmark scripts: model loading, metrics, bootstrap, checkpoint paths |
| `left_right_confusion.py`, `temperature_scaling.py`, `train_label_smoothing.py`, `compare_calibration.py` | Calibration benchmark (section 4) |
