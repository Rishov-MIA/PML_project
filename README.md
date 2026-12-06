# Benchmarking Calibration of Text-Prompted Segmentation

You ask for a brain structure by name ("segment Right-Thalamus") and the model returns a mask for an OASIS brain MRI. The model is a 2D UNet with a ResNet-34 encoder. It is conditioned on BioBERT prompt embeddings through text-guided cross-attention, and a laterality-aware module keeps left and right mirror structures apart. This repository trains the model and benchmarks how well five calibration methods fix its voxel-wise confidence:

- uncalibrated
- temperature scaling (TS)
- per-structure TS
- label smoothing (LS)
- LS + TS

## Quick start

To reproduce all results from the trained checkpoints, without training:

```bash
conda create --name genai-project-env python=3.10 -y && conda activate genai-project-env
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# download the dataset and the checkpoints (sections 2 and 3), then:
tar -I zstd -xf oasis-redefined.tar.zst
bash run_benchmark.sh
```

The results go to `calibration_results/` (CSV tables) and `report/images/` (figures). See [section 4](#4-reproduce-the-results-no-training) for what each step does, and [section 5](#5-train-the-models-from-scratch) to train the models yourself.

## 1. Environment

```bash
conda create --name genai-project-env python=3.10 -y
conda activate genai-project-env
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

- **PyTorch 2.6 or newer is required.** BioBERT ships only `pytorch_model.bin`, and recent `transformers` versions refuse to load `.bin` weights with older PyTorch.
- **GPU.** The CUDA 11.8 build runs on the standard GPUs (A100, A6000, A40, RTX 3090, RTX 2080) but not on Blackwell GPUs (B200, RTX PRO 6000). On Slurm, request a specific GPU type.
- **No GPU?** Evaluation (section 4) also runs on CPU, only more slowly. Training needs a GPU.
- **Internet on the first run.** BioBERT (`dmis-lab/biobert-base-cased-v1.1`) and the ImageNet ResNet-34 weights download automatically.

## 2. Data

Download `oasis-redefined.tar.zst` from [SharePoint](https://myuva-my.sharepoint.com/:u:/r/personal/swd9tc_virginia_edu/Documents/GENAI/oasis-redefined.tar.zst?d=w62e3f07270cb4db684f0051d3f047a4c&csf=1&web=1&e=N73kC5). Put it in the repository folder and extract it. It needs `zstd` and takes about 25 GB once extracted:

```bash
tar -I zstd -xf oasis-redefined.tar.zst
```

This creates two folders. **Keep them side by side**, because `oasis-redefined-2` contains only links into `oasis-redefined`.

| Folder | Model | Structures | Train / val / test samples |
|---|---|---|---|
| `oasis-redefined/` (`train`, `val`, `test-4`) | 4-region | Left/Right Cerebral White Matter, Left/Right Thalamus | 900 / 128 / 260 |
| `oasis-redefined-2/` (`train`, `val`, `test-2`) | 2-region | Left/Right Cerebral White Matter | 450 / 64 / 130 |

- **What a file holds.** Each `.npy` file has one subject's T1 volume (`voxal_video`, 160 × 192 × 224), one structure's mask (`filtered_mask`) and the prompt (`text_prompt`, e.g. `"segment Left-Thalamus"`).
- **Split.** The data are split by subject: 225 / 32 / 65 subjects for train / val / test, and no subject is in more than one split.
- **Slices.** The data loader uses the 40 central slices (indices 80–119).

## 3. Checkpoints

Download the checkpoint folders from [SharePoint](https://myuva-my.sharepoint.com/:f:/r/personal/swd9tc_virginia_edu/Documents/GENAI/checkpoints?d=w54da5e5eda844bc8b86bd2fc836a48f2&csf=1&web=1&e=domCuq) and place them like this:

```
checkpoints/
├── checkpoint_4_lat_sd_base/best_model.pth   # 4-region baseline
├── checkpoint_4_lat_sd_ls/best_model.pth     # 4-region, label smoothing (alpha = 0.1)
├── checkpoint_2_lat_sd_base/best_model.pth   # 2-region baseline
└── checkpoint_2_lat_sd_ls/best_model.pth     # 2-region, label smoothing (alpha = 0.1)
```

The folder names encode how each model was trained:

- `_lat`: laterality-aware conditioning, from `laterality.py`.
- `_sd`: the differentiable (soft) Dice loss.
- `_base` / `_ls`: trained without / with label smoothing.

`temperature_scaling.py` writes a `temperature.json` into each folder. Folders without `_lat_sd` (`checkpoint_4`, `checkpoint_2`, `checkpoint_4_ls`) hold our initial models, which predate both fixes, and are not used in our results.

## 4. Reproduce the results (no training)

`bash run_benchmark.sh` runs the steps below for both models. Use `bash run_benchmark.sh 4` for the 4-region model only. To run the steps by hand for the 4-region model (for the 2-region model, use `2` and `oasis-redefined-2`):

```bash
# 1. temperature scaling: fit a global T and one T per structure on the validation split,
#    for the baseline and for the LS model (writes temperature.json next to each checkpoint)
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined \
    --checkpoint checkpoints/checkpoint_4_lat_sd_base/best_model.pth
python temperature_scaling.py --num-brain-parts 4 --data-dir oasis-redefined \
    --checkpoint checkpoints/checkpoint_4_lat_sd_ls/best_model.pth

# 2. benchmark all five methods on the test split
python compare_calibration.py --num-brain-parts 4 --data-dir oasis-redefined \
    --baseline-ckpt checkpoints/checkpoint_4_lat_sd_base/best_model.pth \
    --temperature-file checkpoints/checkpoint_4_lat_sd_base/temperature.json \
    --ls-ckpt checkpoints/checkpoint_4_lat_sd_ls/best_model.pth \
    --ls-temperature-file checkpoints/checkpoint_4_lat_sd_ls/temperature.json

# 3. paired differences between methods, with 95% intervals
python paired_differences.py calibration_results/comparison-4-per-volume.csv

# 4. figures (after steps 1-3 have been run for both models)
python report/make_figures.py reliability
python report/make_figures.py qualitative
```

`compare_calibration.py` skips, with a warning, any method whose checkpoint or temperature file is missing.

### Outputs

| File | Contents |
|---|---|
| `checkpoints/*/temperature.json` | Global and per-structure temperatures, validation NLL before and after |
| `calibration_results/comparison-segmentation-{n}.csv` | Per method and structure: Dice, cross-side Dice (prediction vs the mirror structure), mean probability on the correct and on the wrong side |
| `calibration_results/comparison-calibration-{n}.csv` | ECE and Brier score over all voxels and over the ROI (ground truth ∪ prediction ∪ mirror structure), overall (`ALL`) and per structure |
| `calibration_results/comparison-coverage-{n}.csv` | Structure-restricted randomized prediction-set coverage at 50/80/90/95%, with the gap to the nominal level |
| `calibration_results/comparison-{n}-paired-differences.csv` | ECE and Brier differences between pairs of methods, with 95% intervals |
| `calibration_results/comparison-{n}-per-volume.csv` | Per-volume sums behind all of the above |
| `report/images/reliability.pdf`, `qualitative_thalamus.pdf` | Reliability diagrams; thalamus predictions on three test subjects |

All intervals are 95% Bayesian-bootstrap intervals over test subjects: 4000 draws, or 2000 for paired differences.

## 5. Train the models from scratch

`train_label_smoothing.py` trains all four models. It uses the frozen ResNet-34 encoder and frozen BioBERT, and trains the cross-attention, laterality module and decoder with Adam (learning rate and weight decay 1e-5). Early stopping uses patience 3, and the seed is 42. With `--alpha 0` it trains the baseline.

```bash
# 4-region
python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined   --laterality --alpha 0    # -> checkpoints/checkpoint_4_lat_sd_base/
python train_label_smoothing.py --num-brain-parts 4 --data-dir oasis-redefined   --laterality --alpha 0.1  # -> checkpoints/checkpoint_4_lat_sd_ls/
# 2-region
python train_label_smoothing.py --num-brain-parts 2 --data-dir oasis-redefined-2 --laterality --alpha 0    # -> checkpoints/checkpoint_2_lat_sd_base/
python train_label_smoothing.py --num-brain-parts 2 --data-dir oasis-redefined-2 --laterality --alpha 0.1  # -> checkpoints/checkpoint_2_lat_sd_ls/
```

- **Saved files.** Each run writes `checkpoint_{epoch}.pth`, `best_model.pth` (lowest validation loss) and `log.txt` into its folder.
- **Resuming.** An interrupted run resumes from its latest epoch checkpoint.
- **Run time.** The 4-region baseline stopped after 23 epochs, about 45 minutes on our GPU. When training finishes, continue with section 4.

## 6. Repository layout

| File | Purpose |
|---|---|
| `run_benchmark.sh` | Runs the whole evaluation (section 4) |
| `train_label_smoothing.py` | Trains the models (section 5) |
| `laterality.py` | Laterality-aware conditioning: a left/right token and coordinate-aware cross-attention on the stride-16 and stride-8 features |
| `temperature_scaling.py` | Fits global and per-structure temperatures on the validation split |
| `compare_calibration.py` | Benchmarks the five methods on the test split |
| `paired_differences.py` | Paired bootstrap differences between methods |
| `calib_common.py` | Shared code: model loading, metrics, bootstrap, checkpoint paths |
| `left_right_confusion.py` | Left/right confusion metrics for a single checkpoint (also included in `compare_calibration.py`) |
| `data_loader.py` | `OASISDataset`: one volume, mask and prompt per `.npy` file |
| `finetune_with_bert_updated.py`, `test_with_bert_updated.py` | Original training and test scripts, without the laterality module. `train_label_smoothing.py` reuses their cross-attention module, decoder and Dice loss |
| `report/make_figures.py` | Draws the reliability diagrams and the thalamus figure into `report/images/` |

The remaining scripts come from earlier experiments and are not needed to reproduce our results. `mask_coverage.py` evaluates only the initial `checkpoint_{n}` models. `3DUNet*.py`, `swinUnet.py`, `finetune*.py`, `test_with_bert.py`, `misc.py` and `datasets_natops.py` need the optional packages listed at the bottom of `requirements.txt`.
