[Back to MoonNet](../README.md)

# YOLC + MoonNet

This folder adds the MoonNet attention arrangement to the HRNet backbone of [YOLC](https://github.com/dawn-ech/YOLC) (Liu et al., IEEE T-ITS 2024). It contains only the files that differ from or are added to YOLC, so it must be copied into a checkout of the original YOLC repository. These files produced the VisDrone results in Table 7 of the paper.

## Files

| Path | Role |
|:--|:--|
| [`backbones/hrnet_with_serial_attn.py`](backbones/hrnet_with_serial_attn.py) | `HRNetWithAltAttn` with identity-safe `1 + tanh` gates (imported by default) |
| [`backbones/hrnet_with_serial_attn_org.py`](backbones/hrnet_with_serial_attn_org.py) | The same backbone with standard sigmoid gates |
| [`backbones/__init__.py`](backbones/__init__.py) | Registers `HRNetWithAltAttn` with MMDetection |
| [`backbones/vit.py`](backbones/vit.py) | ViT backbone; not imported by default |
| [`configs/yolc.py`](configs/yolc.py) | YOLC baseline config (HRNet-W48) |
| [`configs/yolc_moonnet.py`](configs/yolc_moonnet.py) | YOLC config with `HRNetWithAltAttn` |
| [`eval_yolc.py`](eval_yolc.py) | Evaluation with crop refinement, also saves images with predicted boxes |
| `pred_vis_yolc_hrnet/`, `pred_vis_yolc_moonnet/` | Predicted boxes (score ≥ 0.30) on the 548 VisDrone val images, saved by `eval_yolc.py` for the two models |

## How MoonNet is applied

The attention is not placed inside HRNet's convolution blocks. One gate is added to each of the four branch outputs of the final HRNet stage, alternating SE and CBAM (`attn_kind='alternate'`, `attn_start='se'`), so the branches get SE, CBAM, SE, CBAM from the highest to the lowest resolution. The gates do not change tensor shapes, so the YOLC neck and head are unchanged.

Both backbone files register the same class name, `HRNetWithAltAttn`. `backbones/__init__.py` imports the `1 + tanh` version; to use the sigmoid version, change that import to `hrnet_with_serial_attn_org`.

## Environment

The paper used one NVIDIA A40 with PyTorch 2.1.0, Python 3.10 and CUDA 11.8.0 on Ubuntu 22.04. The code uses the MMDetection 2.x API; YOLC itself lists Python ≥ 3.8, PyTorch ≥ 1.7.0, mmdetection 2.26.0 (≥ 2.17.0, < 3.0.0) and kornia 0.6.9. The exact MMCV version used for the paper is not recorded, so follow the [MMDetection 2.26.0 installation guide](https://github.com/open-mmlab/mmdetection/blob/v2.26.0/docs/en/get_started.md).

## Setup

1. Clone [YOLC](https://github.com/dawn-ech/YOLC) and install it as described in its README.
2. Copy `backbones/` into the YOLC root and `configs/yolc_moonnet.py` into `YOLC/configs/`. The `backbones` package must be imported before the model is built so that MMDetection knows `HRNetWithAltAttn`. The files in this folder do not show where the original runs imported it; adding `from backbones import *` next to `from models import *` in `train.py` and `eval_yolc.py` is one way.
3. Prepare VisDrone with YOLC's `gen_crop.py` (training crops) and its val annotation file.
4. Download the ImageNet-pretrained HRNet-W48 weights referenced by the config (`hrnetv2_w48-d2186c55.pth`).

## Paths to edit

The configs and `eval_yolc.py` contain absolute paths from the original cloud machine (`/workspace/...`). Replace them before running:

| File | Settings |
|:--|:--|
| `configs/yolc.py`, `configs/yolc_moonnet.py` | `data_root`, every `ann_file` and `img_prefix`, the HRNet `checkpoint`, `work_dir` |
| `eval_yolc.py` | `dataset_anno`, `dataset_root`, `config_file1`, `config_file2`, `checkpoint_file` |

## Training and evaluation

```bash
python train.py configs/yolc_moonnet.py
python eval_yolc.py
```

Training runs for 50 epochs with SGD (`lr` 0.0025). `eval_yolc.py` writes images with boxes to `pred_vis/` and prints the COCO-style bbox metrics.

> [!WARNING]
> The paper reports YOLC with k = 1. In `eval_yolc.py` the variable `saved_crop` is set to 1, but the call to `inference()` passes `saved_crop = 2`, which keeps up to two crop regions. Check which value was used for Table 7 before reproducing it.

## Checkpoints

The trained YOLC and YOLC + MoonNet weights are not published yet.

## License

The files in this folder are modified from YOLC, which is released under the Apache-2.0 license.
