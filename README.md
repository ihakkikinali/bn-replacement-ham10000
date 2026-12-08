# Replacing Batch Normalization in BN-Pretrained CNNs under Small-Batch Fine-Tuning (HAM10000)

Code, split, per-run results, per-epoch logs and test-set predictions for the paper
"Replacing Batch Normalization in BN-Pretrained CNNs under Small-Batch Fine-Tuning:
A Two-Protocol Study on HAM10000 Skin-Lesion Classification".

## Contents

| Path | What it holds |
| --- | --- |
| `code/run.py` | Training and evaluation of one job (arm, backbone, batch size, seed). All arms are defined in `ARMS`. |
| `code/kaggle_revision_notebook.ipynb` | Kaggle notebook that ran block 2 on two T4 GPUs (image cache, job queue, resume). |
| `code/kaggle_block1_P2_notebook.ipynb` | Kaggle notebook that ran block 1 (BN and Protocol P2). |
| `data/split.csv` | Lesion-level split (`SPLIT_SEED` = 42): image id, lesion id, diagnosis, label, split. |
| `runs/block1_P2_and_BN/` | 96 runs: BN and Protocol P2 (default init); `results/*.json` and `curves/*.json`. |
| `runs/block2_P1_and_revision/` | 174 runs: Protocol P1 grid with its BN reference and all revision arms; `results/`, `curves/`, `preds/` (test probabilities, `.npz`), `logs/`. |
| `analysis/` | Scripts that build every table and figure of the paper, and the CSV outputs they produce. |

## Setup used in the paper

- Data: HAM10000 (Kaggle dataset `kmader/skin-cancer-mnist-ham10000`), 10,015 images, 7,470 lesions; train/val/test 7,002 / 1,532 / 1,481 images.
- Backbones: torchvision `ResNet50_Weights.IMAGENET1K_V2` (`resnet50-11ad3fa6.pth`) and `EfficientNet_B0_Weights.IMAGENET1K_V1` (`efficientnet_b0_rwightman-7f5810bc.pth`).
- Recipe: AdamW, lr 1e-4, weight decay 1e-4, cosine schedule (T_max = 30 epochs), at most 30 epochs, early stopping on validation macro-F1 (patience 5), best-validation checkpoint restored before testing, 224 x 224, flip / rotation 15 deg / colour jitter 0.1, `WeightedRandomSampler` (weight 1/n_y, with replacement, 7,002 samples per epoch, seeded generator), fp16 autocast unless stated.
- Replacement: every `BatchNorm2d` replaced by `GroupNorm(1, C)` (LN), `GroupNorm(8, C)` (GN) or `InstanceNorm2d(C, affine=True)` (IN); P1 copies the pretrained BN gamma/beta, P2 keeps the default init.
- Hardware and software: Kaggle Notebooks, NVIDIA Tesla T4; block 1 PyTorch 2.10, block 2 PyTorch 2.11.

## Reproducing

1. Run `code/kaggle_revision_notebook.ipynb` on Kaggle (GPU T4 x2, Internet on, input `kmader/skin-cancer-mnist-ham10000`). Finished jobs are skipped when a previous output is attached as input.
2. Run `python analysis/build_assets.py runs/block2_P1_and_revision` and `python analysis/analyze_revision.py runs/block2_P1_and_revision` to rebuild the tables and figures. The paths to block 1 at the top of `build_assets.py` must point to `runs/block1_P2_and_BN`.

## Result file fields

`results/<key>.json`: configuration (arm, norm, init, bn_mode, lr, sampler, amp, backbone, batch_size, seed), `epochs_run`, `best_epoch`, `optimizer_steps`, `best_val_f1`, `test_accuracy`, `test_macro_f1`, `test_auroc`, `test_ece` (top-label, 15 equal-mass bins), `test_n_pred_classes`, `total_nonfinite_steps`, `bn_stat_divergence` (BN arms), software and GPU.
`curves/<key>.json`: per epoch, training loss, validation loss / accuracy / macro-F1 / AUROC, gradient-norm mean and max, AMP loss scale, learning rate, non-finite steps.
