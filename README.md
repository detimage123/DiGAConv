# DiGAConv

PyTorch implementation of **DiGAConv: Diffusion-driven Guidance-modulated Adaptive Convolution for Pansharpening**, accepted by IEEE Transactions on Computational Imaging (TCI).

Chenghao Yue, Ran Ran, Yu Zhong, Zihan Cao, Hong-Xia Dou, and Liang-Jian Deng.

This release provides the accepted **GF2 training configuration** and three pretrained checkpoints for **GF2, QuickBird (QB), and WorldView-3 (WV3)**. The checkpoints were finalized on November 28, 2026.

## Installation

Tested with Python 3.10, PyTorch 2.5.1, and CUDA 12.1.

```bash
git clone https://github.com/detimage123/DiGAConv.git
cd DiGAConv
python -m pip install -r requirements.txt
```

## Pretrained checkpoints

The weights are included directly in this repository:

| Dataset | Checkpoint | DGNet blocks |
|---|---|---:|
| GF2 | [checkpoints/gf2.pt](checkpoints/gf2.pt) | 10 |
| QB | [checkpoints/qb.pt](checkpoints/qb.pt) | 14 |
| WV3 | [checkpoints/wv3.pt](checkpoints/wv3.pt) | 14 |

Each checkpoint contains `model`, `model_config`, training configuration, selected stage/epoch, and validation information. The evaluation command automatically constructs the matching model. QB and WV3 include training-calibrated guidance amplitude limits; these are loaded from the checkpoint. The default training configuration remains the GF2 configuration with 10 blocks.

## Datasets

Use the public fixed train/validation/test files from [PanCollection](https://github.com/liangjiandeng/PanCollection), distributed at [elsting/PanCollection](https://huggingface.co/datasets/elsting/PanCollection).

```bash
# Download GF2 only, or pass --sensors gf2 qb wv3 for all three datasets.
python scripts/download_data.py --sensors gf2 --root data
```

Expected layout:

```text
data/
  gf2/
    train_gf2_19809.h5
    valid_gf2_19809.h5
    test_gf2_multiExm1.h5
    test_gf2_OrigScale_multiExm1.h5
  qb/
    train_qb_17139.h5
    valid_qb_17139.h5
    test_qb_multiExm1.h5
    test_qb_OrigScale_multiExm1.h5
  wv3/
    train_wv3_9714.h5
    valid_wv3_9714.h5
    test_wv3_multiExm1.h5
    test_wv3_OrigScale_multiExm1.h5
```

The loader uses the supplied `lms` and sensor-specific normalization: 1023 for GF2, 2047 for QB/WV3. Dataset files are downloaded separately.

## GF2 training

Run S1, S2, and S3 consecutively, followed by reduced-resolution (RR) and full-resolution (FR) evaluation:

```bash
python scripts/run_gf2.py \
  --config configs/gf2_accepted.json \
  --devices 0 \
  --run-dir runs/gf2
```

The command resumes from `latest.pt` when rerun with the same output directory. For two-GPU DDP training, use `--devices 0,1`; the batch size is 32 per GPU. The reported GF2 checkpoint used single-GPU training. The launcher allows at most two GPUs.

| Stage | Trainable modules | Maximum epochs | Initial / minimum LR | Weight decay |
|---|---|---:|---|---:|
| S1 | SSFE, DGNet | 400 | 1e-4 / 1e-6 | 1e-5 |
| S2 | CGFE, diffusion model | 600 | 5e-5 / 1e-7 | 0 |
| S3 | DGNet | 200 | 1e-5 / 1e-7 | 0 |

The configuration uses width 64, ten DiRB blocks, 3×3 kernels, four diffusion steps, FP32 training, AdamW, cosine scheduling, and EMA with decay 0.999. Full validation runs every 5 epochs; periodic RR/FR test reporting runs every 10 epochs. Stage checkpoints and early stopping use validation loss. Periodic test reporting uses no TTA; final reporting uses x8 TTA. S1 GT-guided results are oracle diagnostics; deployment inference uses only LMS and PAN.

Training logs and checkpoints are written under the run directory: `history.jsonl`, `test_history.jsonl`, `status.json`, `s1/best.pt`, `s2/best.pt`, `s3/best.pt`, and `model_final.pt`.

## Evaluate released checkpoints

Example for GF2, with fixed inference seed 20261126:

```bash
CUDA_VISIBLE_DEVICES=0 python -m digaconv.evaluate \
  --checkpoint checkpoints/gf2.pt \
  --data data/gf2/test_gf2_multiExm1.h5 \
  --sensor gf2 --tta x8 --seed 20261126 --output runs/gf2_rr

CUDA_VISIBLE_DEVICES=0 python -m digaconv.evaluate \
  --checkpoint checkpoints/gf2.pt \
  --data data/gf2/test_gf2_OrigScale_multiExm1.h5 \
  --sensor gf2 --full-resolution --tta x8 --seed 20261126 --output runs/gf2_fr
```

For QB or WV3, replace `gf2` in the checkpoint, dataset paths, and `--sensor` argument with `qb` or `wv3`. Inference runs on whole images. Each output directory contains per-image MAT predictions, `predictions.npz`, and `metrics.json`.

## Released checkpoint results

Means over the complete 20-image RR and 20-image FR test files; whole-image inference, x8 TTA, seed 20261126, RR crop 0. Each row uses one checkpoint for all seven metrics.

| Dataset / result | SAM ↓ | ERGAS ↓ | Q4/Q8 ↑ | SCC ↑ | Dλ ↓ | Ds ↓ | QNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| GF2 — released | 0.648359 | 0.581741 | 0.985101 | 0.992325 | 0.023843 | 0.031953 | 0.945029 |
| GF2 — paper | 0.6875 | 0.6241 | 0.9832 | 0.9918 | 0.0193 | 0.0590 | 0.9229 |
| QB — released | 4.315322 | 3.481743 | 0.936795 | 0.984651 | 0.044625 | 0.056375 | 0.901618 |
| QB — paper | 4.3307 | 3.5653 | 0.9381 | 0.9836 | 0.0358 | 0.0340 | 0.9315 |
| WV3 — released | 2.794347 | 2.068501 | 0.918853 | 0.986933 | 0.046163 | 0.061418 | 0.897674 |
| WV3 — paper | 2.8732 | 2.1098 | 0.9209 | 0.9868 | 0.0195 | 0.0335 | 0.9467 |

GF2 exceeds six of the seven paper values; QB and WV3 each exceed three. These are the finalized released models. Per-image reports and checkpoint metadata are in [results/](results/), with a machine-readable [summary](results/summary.json). Stage weights were selected by validation loss; cross-experiment development and model selection used test feedback.

## Verification

```bash
python -m pytest -q tests
```

## Acknowledgement

This research is supported by National Natural Science Foundation of China (126011055), and the Project of the Department of Science and Technology of Sichuan Province (Grant No. 2025YFNH0001).

## License and evaluation references

The code is distributed under [GPL-3.0](LICENSE). Reference evaluation routines adapted from [DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox) are retained in [third_party/](third_party/), together with their license and [attribution](third_party/NOTICE.md).
