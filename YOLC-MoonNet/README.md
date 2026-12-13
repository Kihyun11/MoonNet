[Back to MoonNet](../README.md)

# YOLC + MoonNet

This folder adds the MoonNet attention arrangement to the HRNet backbone of [YOLC](https://github.com/dawn-ech/YOLC) (Liu et al., IEEE T-ITS 2024). It contains only the files that differ from or are added to YOLC, so it must be copied into a checkout of the original YOLC repository. These files produced the VisDrone results in Table 7 of the paper.

## Files

| Path | Role |
|:--|:--|
| [`backbones/hrnet_with_serial_attn.py`](backbones/hrnet_with_serial_attn.py) | `HRNetWithAltAttn`: MoonNet gates with identity-safe `1 + tanh` gating |
| [`backbones/hrnet_with_serial_attn_org.py`](backbones/hrnet_with_serial_attn_org.py) | `HRNetWithAltAttn_org`: the same backbone with standard sigmoid gates |
| [`backbones/__init__.py`](backbones/__init__.py) | Registers both backbones with MMDetection |
| [`backbones/vit.py`](backbones/vit.py) | ViT backbone; not imported by default |
| [`configs/yolc.py`](configs/yolc.py) | YOLC baseline config (HRNet-W48) |
| [`configs/yolc_moonnet.py`](configs/yolc_moonnet.py) | YOLC + MoonNet, `1 + tanh` gates (`HRNetWithAltAttn`) |
| [`configs/yolc_moonnet_sigmoid.py`](configs/yolc_moonnet_sigmoid.py) | YOLC + MoonNet, sigmoid gates (`HRNetWithAltAttn_org`) |
| [`eval_yolc.py`](eval_yolc.py) | Evaluation with crop refinement, also saves images with predicted boxes |
| `pred_vis_yolc_hrnet/`, `pred_vis_yolc_moonnet/` | Predicted boxes (score ≥ 0.30) on the 548 VisDrone val images, saved by `eval_yolc.py` for the two models |

## How MoonNet is applied

The attention is not placed inside HRNet's convolution blocks. One gate is added to each of the four branch outputs of the final HRNet stage, alternating SE and CBAM (`attn_kind='alternate'`, `attn_start='se'`), so the branches get SE, CBAM, SE, CBAM from the highest to the lowest resolution. The gates do not change tensor shapes, so the YOLC neck and head are unchanged.

The two gate types are registered under different names, so the gate is chosen by the config alone: `configs/yolc_moonnet.py` (`1 + tanh`) or `configs/yolc_moonnet_sigmoid.py` (sigmoid).

## Environment

The paper used one NVIDIA A40 with PyTorch 2.1.0, Python 3.10 and CUDA 11.8.0 on Ubuntu 22.04. The code uses the MMDetection 2.x API; YOLC itself lists Python ≥ 3.8, PyTorch ≥ 1.7.0, mmdetection 2.26.0 (≥ 2.17.0, < 3.0.0) and kornia 0.6.9. The exact MMCV version used for the paper is not recorded, so follow the [MMDetection 2.26.0 installation guide](https://github.com/open-mmlab/mmdetection/blob/v2.26.0/docs/en/get_started.md).

## Setup

1. Clone [YOLC](https://github.com/dawn-ech/YOLC) and install it as described in its README.
2. Copy the files in `backbones/` into `YOLC/models/backbones/` (replacing its `__init__.py`), the two `yolc_moonnet*.py` configs into `YOLC/configs/` and `eval_yolc.py` into the YOLC root.
3. In `YOLC/models/__init__.py`, uncomment `from .backbones import *`. `train.py` and `eval_yolc.py` already run `from models import *`, which then registers both backbones with MMDetection.
4. Prepare VisDrone with YOLC's `gen_crop.py` (training crops) and its val annotation file.
5. Download the ImageNet-pretrained HRNet-W48 weights referenced by the config (`hrnetv2_w48-d2186c55.pth`).

## Paths to edit

The configs and `eval_yolc.py` contain absolute paths from the original cloud machine (`/workspace/...`). Replace them before running:

| File | Settings |
|:--|:--|
| `configs/yolc.py`, `configs/yolc_moonnet.py`, `configs/yolc_moonnet_sigmoid.py` | `data_root`, every `ann_file` and `img_prefix`, the HRNet `checkpoint`, `work_dir` |
| `eval_yolc.py` | `dataset_anno`, `dataset_root`, `config_file1`, `config_file2`, `checkpoint_file` |

## Training and evaluation

```bash
python train.py configs/yolc_moonnet.py          # 1 + tanh gates
python train.py configs/yolc_moonnet_sigmoid.py  # sigmoid gates
python eval_yolc.py
```

Training runs for 50 epochs with SGD (`lr` 0.0025). `eval_yolc.py` writes images with boxes to `pred_vis/` and prints the COCO-style bbox metrics.

`saved_crop` in `eval_yolc.py` is the number k of dense regions that are cropped and re-detected (0 disables the refinement). It is set to 2, the YOLC default that the original script passed to `inference()`. The paper labels its YOLC rows k = 1; see the [results page](../results/README.md#comparison-on-visdrone-table-7) for how each row was actually measured.

## Checkpoints

The YOLC + MoonNet model with 1 + tanh gates (32.9 AP<sub>50:95</sub> on VisDrone2019-DET val) is on the Hugging Face Hub: [Kihyun11/YOLC-MoonNet-VisDrone](https://huggingface.co/Kihyun11/YOLC-MoonNet-VisDrone). It contains the checkpoint (optimizer state removed), the config and the backbone file. The YOLC baseline and the sigmoid-gate model are not published.

## License

The files in this folder are modified from or added to [YOLC](https://github.com/dawn-ech/YOLC) and are distributed under the Apache License 2.0; see [LICENSE](LICENSE). The modifications are the MoonNet backbones in `backbones/`, the `yolc_moonnet*.py` configs and the visualisation and crop-count changes in `eval_yolc.py`.
