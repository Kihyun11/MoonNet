[Back to MoonNet](../README.md)

# Training configs

Each YAML file in this folder is a complete Ultralytics training configuration for one experiment of the paper. The `data` and `model` entries contain `path/to/your/...` placeholders; pass the real paths on the command line.

## Running a config

```bash
python tools/train.py --cfg cfg/final_config/final_config_method4.yaml data=/data/moonnet/dota-obb/data.yaml model=backbones/design3.yaml
```

Any other setting can be overridden the same way, for example `device=0,1`, `batch=8` or `epochs=1` for a quick test. Results are written to `<project>/<name>/` as set in the config, with the weights in `weights/best.pt` and `weights/last.pt`.

Shared settings, unless noted: AdamW, `lr0` 0.01, batch 4, `device: 0`. Configs whose `model` is `yolov8n-obb.pt` start from the pretrained Ultralytics YOLOv8n-OBB checkpoint, which Ultralytics downloads on first use; `pretrained: false` does not change this for a `.pt` model. Configs whose `model` is a YAML file train from random initialisation.

## Experiments

### Input resolution (paper Table 2) · Modified DOTA · OBB · 50 epochs

| Config | `model` | Input |
|:--|:--|--:|
| [`img_res/640x640.yaml`](img_res/640x640.yaml) | `yolov8n-obb.pt` | 640 |
| [`img_res/800x800.yaml`](img_res/800x800.yaml) | `yolov8n-obb.pt` | 800 |
| [`img_res/928x928.yaml`](img_res/928x928.yaml) | `yolov8n-obb.pt` | 928 |

### Data augmentation (paper Table 3) · Modified DOTA · OBB · 640 · 50 epochs

| Config | Package | Differences from the default |
|:--|:--|:--|
| [`data_aug/data_aug_ver1_default.yaml`](data_aug/data_aug_ver1_default.yaml) | Ver 1, Default | Ultralytics defaults |
| [`data_aug/data_aug_ver2_geo.yaml`](data_aug/data_aug_ver2_geo.yaml) | Ver 2, Geo | `degrees` 45, `translate` 0.25, `scale` 0.7, `shear` 10, `perspective` 0.001, `flipud` 0.5 |
| [`data_aug/data_aug_ver3_color.yaml`](data_aug/data_aug_ver3_color.yaml) | Ver 3, Color | `hsv_h` 0.25, `hsv_s` 1.0, `hsv_v` 0.8 |

### Backbone designs (paper Table 4) · 640 · 50 epochs

| Config | Dataset | Task | `model` |
|:--|:--|:--|:--|
| [`attention_backbone/modified_DOTA/design1.yaml`](attention_backbone/modified_DOTA/design1.yaml) … [`design6.yaml`](attention_backbone/modified_DOTA/design6.yaml) | Modified DOTA | obb | `backbones/design1.yaml` … `design6.yaml` |
| [`attention_backbone/VisDrone2019/design1_visdrone.yaml`](attention_backbone/VisDrone2019/design1_visdrone.yaml) … [`design3_visdrone.yaml`](attention_backbone/VisDrone2019/design3_visdrone.yaml) | VisDrone2019 | detect | [`backbones/visdrone/design1_visdrone.yaml`](../backbones/visdrone/) … `design3_visdrone.yaml` |

The VisDrone runs use horizontal boxes (`task: detect`), so their model files are the same designs with a `Detect` head instead of the `OBB` head:

```bash
python tools/train.py --cfg cfg/attention_backbone/VisDrone2019/design3_visdrone.yaml data=/data/moonnet/visdrone/data.yaml model=backbones/visdrone/design3_visdrone.yaml
```

The "Default" row of Table 4 corresponds to [`backbones/yolov8-obb.yaml`](../backbones/yolov8-obb.yaml); there is no separate config for it. To train it, use any of the DOTA design configs with `model=backbones/yolov8-obb.yaml`.

### Final models (paper Tables 5 and 6) · Modified DOTA · OBB · 150 epochs

| Config | Method | `model` | Input | Augmentation |
|:--|:--|:--|--:|:--|
| [`final_config/final_config_method1.yaml`](final_config/final_config_method1.yaml) | Method 1 | `backbones/yolov8-obb.yaml` | 640 | off |
| [`final_config/final_config_method2.yaml`](final_config/final_config_method2.yaml) | Method 2 | `backbones/yolov8-obb.yaml` | 928 | off |
| [`final_config/final_config_method3.yaml`](final_config/final_config_method3.yaml) | Method 3 | `backbones/yolov8-obb.yaml` | 928 | default |
| [`final_config/final_config_method4.yaml`](final_config/final_config_method4.yaml) | Method 4 (MoonNet) | `backbones/design3.yaml` | 928 | default |

"Off" means that all augmentation values in the config, including mosaic and horizontal flip, are set to 0. Methods 3 and 4 use the Ultralytics default `close_mosaic: 10`, which turns mosaic off for the last 10 epochs.

## Early stopping

The 50-epoch screening configs set `patience: 25`, so training stops early if the validation fitness has not improved for 25 epochs. The four final configs set `patience: 0`, which disables early stopping.

## Check against the original runs

Every config was compared with the `args.yaml` that Ultralytics saved for the corresponding run of the paper, and every setting except `data`, `model`, `project`, `name` and `device` is identical. The only difference is the `pretrained` flag in `img_res/640x640.yaml`, `data_aug/data_aug_ver1_default.yaml` and `attention_backbone/modified_DOTA/design1.yaml`, which has no effect there: the first two load `yolov8n-obb.pt` either way, and a model built from a YAML file is never initialised from pretrained weights by this flag. The model files in `backbones/` and `backbones/visdrone/` load the weights of the paper's checkpoints without any missing or unexpected parameters.

## Settings not recorded in the configs

The configs do not set a random seed, so Ultralytics uses its default (`seed: 0`, `deterministic: True`). The paper does not report seeds, the number of runs or the variance between runs.
