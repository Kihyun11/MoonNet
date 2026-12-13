[Back to MoonNet](../README.md)

# Results

This page collects the result tables of the paper (arXiv:2509.17078v3, accepted at IEEE ICIP 2026). AP, recall and precision are converted from the fractions printed in the paper to percent; the only other change is the Method 1 correction marked † below. None of these numbers has been re-measured with the code in this repository yet. The final models are on the Hugging Face Hub: [MoonNet-DOTA-OBB](https://huggingface.co/Kihyun11/MoonNet-DOTA-OBB) and [YOLC-MoonNet-VisDrone](https://huggingface.co/Kihyun11/YOLC-MoonNet-VisDrone).

## Evaluation protocol

| | Modified DOTA-v2.0 | VisDrone2019-DET |
|:--|:--|:--|
| Split | val (the official server cannot score the modified classes) | val (the official server was unavailable) |
| Boxes | oriented (OBB) | horizontal |
| Classes | 5 (see the [dataset guide](../tools/README.md#class-ids)) | 10 |
| Metrics | AP<sub>50</sub>, AP<sub>50:95</sub>, recall, precision (Ultralytics) | AP<sub>50:95</sub>, AP<sub>50</sub>, AP<sub>75</sub> (MMDetection) for YOLC; AP<sub>50</sub>, AP<sub>50:95</sub>, recall, precision for YOLOv8 |

AP<sub>50</sub> and AP<sub>75</sub> use a single IoU threshold of 0.5 and 0.75; AP<sub>50:95</sub> averages over thresholds 0.5 to 0.95. All are averaged over categories.

Training hardware, as stated in the paper: YOLOv8 runs on one NVIDIA RTX 4080 SUPER (16 GB) with Ultralytics 8.3.239, Python 3.9.10 and PyTorch 2.5.1 on CUDA 12.1; YOLC runs on one NVIDIA A40 with PyTorch 2.1.0, Python 3.10 and CUDA 11.8.0 on Ubuntu 22.04.

## Object size (Table 1)

Average object area per class in Modified DOTA, in square pixels.

| Class | Average area |
|:--|--:|
| Small vehicle | ≈ 580 px² (24 × 24)<sup>‡</sup> |
| Large vehicle | ≈ 1458 px² (38 × 38)<sup>‡</sup> |
| Ship | ≈ 1199 px² (35 × 35) |
| Plane | ≈ 12407 px² (111 × 111)<sup>‡</sup> |
| Storage tank | ≈ 2591 px² (51 × 51) |
| **Modified DOTA, all retained objects** | **≈ 2214 px² (47 × 47)** |
| COCO "small" threshold, for reference | 1024 px² (32 × 32) |

Computed with [`tools/avg_pixel_size.py`](../tools/avg_pixel_size.py) on the training split (84,247 objects). ‡ The paper prints the same five values in class-ID order (large vehicle, plane, ship, small vehicle, storage tank) next to the class names in a different order, so its small-vehicle, large-vehicle and plane rows are swapped; the rows above follow the output of the script on the dataset.

## Input resolution (Table 2)

Modified DOTA · val · OBB · YOLOv8n-obb (pretrained) · 50 epochs · configs in [`cfg/img_res/`](../cfg/img_res/).

| Input | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|--:|--:|--:|--:|
| 640 × 640 | 62.1 | 43.6 | 53.9 | 79.6 |
| 800 × 800 | 66.5 | 48.9 | 58.3 | **82.1** |
| 928 × 928 | **69.6** | **52.5** | **61.3** | 81.9 |

## Data augmentation (Table 3)

Modified DOTA · val · OBB · YOLOv8n-obb (pretrained) · 640 · 50 epochs · configs in [`cfg/data_aug/`](../cfg/data_aug/).

| Package | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|--:|--:|--:|--:|
| Ver 1: Default | **62.1** | **43.6** | **53.9** | **79.6** |
| Ver 2: Default + Geo | 60.4 | 41.6 | 53.0 | 76.3 |
| Ver 3: Default + Color | 61.6 | 42.8 | 53.6 | 78.6 |

## Backbone designs (Table 4)

640 · 50 epochs · configs in [`cfg/attention_backbone/`](../cfg/attention_backbone/). Designs are described in [`backbones/README.md`](../backbones/README.md).

**Modified DOTA · val · OBB**

| Backbone | Gate | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|:--|--:|--:|--:|--:|
| Default (no attention) | – | 48.6 | 29.9 | 42.7 | 69.0 |
| Design 1 | sigmoid | 49.1 | 30.1 | 43.7 | 68.5 |
| Design 1 | 1 + tanh | 47.1 | 28.7 | 41.7 | 70.0 |
| Design 2 | sigmoid | 48.9 | 29.9 | 43.3 | 70.2 |
| Design 2 | 1 + tanh | 46.7 | 27.9 | 41.5 | 70.2 |
| **Design 3 (MoonNet)** | sigmoid | **50.3** | **31.3** | **44.4** | 69.7 |
| Design 3 (MoonNet) | 1 + tanh | 49.0 | 30.0 | 43.0 | 70.2 |
| Design 4 | sigmoid | 48.3 | 29.4 | 44.1 | 68.1 |
| Design 4 | 1 + tanh | 47.3 | 28.9 | 42.7 | 68.0 |
| Design 5 | sigmoid | 48.3 | 29.3 | 42.5 | **70.6** |
| Design 5 | 1 + tanh | 47.2 | 28.6 | 42.4 | 68.2 |
| Design 6 | sigmoid | 48.5 | 29.7 | 43.4 | 68.5 |
| Design 6 | 1 + tanh | 47.1 | 28.2 | 42.2 | 67.7 |

**VisDrone2019-DET · val · horizontal boxes** (top three DOTA candidates, sigmoid gates only)

| Backbone | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|--:|--:|--:|--:|
| Design 1 | 29.4 | 17.0 | 30.3 | **41.4** |
| Design 2 | **29.6** | **17.2** | **30.4** | 41.2 |
| Design 3 | 29.3 | 16.9 | 30.3 | 40.9 |

Design 3 was kept as MoonNet because it scored highest on Modified DOTA, although design 2 scored highest on VisDrone.

## Final models (Tables 5 and 6)

Modified DOTA · val · OBB · YOLOv8n scale · 150 epochs · configs in [`cfg/final_config/`](../cfg/final_config/).

| Method | Backbone | Input | Augmentation | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|:--|--:|:--|--:|--:|--:|--:|
| 1 | Default | 640 | off | 49.1 | 30.8 | 38.8<sup>†</sup> | 69.0<sup>†</sup> |
| 2 | Default | 928 | off | 59.6 | 41.1 | 50.1 | 76.3 |
| 3 | Default | 928 | default | 66.4 | 48.5 | 56.5 | 84.3 |
| 4 | MoonNet | 928 | default | **66.7** | **48.6** | **56.6** | **84.9** |

† Recall and precision of Method 1 are taken from the training log (`results.csv`, best epoch 100: recall 0.388, precision 0.690). The paper prints 0.390 and 0.685; all other values in Tables 2–5 agree with the training logs to within rounding.

Cost of the same four models (Table 6). Times are in milliseconds per image as reported by the paper; it does not state the device, precision or batch size used for this measurement.

| Method | GFLOPs | Preprocess | Inference | Postprocess | End-to-end |
|:--|--:|--:|--:|--:|--:|
| Method 1 | 8.3 | 0.1 | 1.9 | 2.3 | 4.3 |
| Method 2 | 8.3 | 0.2 | 2.2 | 2.6 | 5.0 |
| Method 3 | 8.3 | 0.2 | 2.2 | 2.7 | 5.1 |
| Method 4 | 8.4 | 0.2 | 2.6 | 2.4 | 5.2 |

## Comparison on VisDrone (Table 7)

VisDrone2019-DET · val · horizontal boxes. The ClusDet and DMNet rows are taken from their publications; the YOLC rows are the authors' own runs (see below).

| Method | Backbone | AP<sub>50:95</sub> (%) | AP<sub>50</sub> (%) | AP<sub>75</sub> (%) |
|:--|:--|--:|--:|--:|
| ClusDet | ResNet101 | 26.7 | 50.4 | 25.2 |
| ClusDet | ResNeXt101 | 28.4 | 53.2 | 26.4 |
| DMNet | ResNet101 | 28.5 | 48.1 | 29.4 |
| DMNet | ResNeXt101 | 29.4 | 49.3 | 30.6 |
| YOLC, same 50-epoch schedule | HRNet | 30.3 | 51.6 | 30.7 |
| YOLC, ours | HRNet + MoonNet, sigmoid | 31.0 | 53.0 | 31.1 |
| YOLC, ours | HRNet + MoonNet, 1 + tanh | **32.9** | **55.0** | **33.6** |

<p align="center">
  <a href="../figures/readme/visdrone_yolc_vs_moonnet.jpg"><img src="../figures/readme/visdrone_yolc_vs_moonnet.jpg" width="820" alt="Two copies of a VisDrone street scene with predicted boxes: YOLC on the left, YOLC with the MoonNet attention arrangement on the right, and an enlarged view of the distant, crowded road area below each"></a>
  <br>
  <em>Predictions of YOLC (left) and YOLC + MoonNet (right) on VisDrone2019-DET val image <code>0000295_02400_d_0000033</code>, taken from <code>YOLC-MoonNet/pred_vis_*</code>. Boxes with score ≥ 0.30, colour-coded by class. The bottom row enlarges the outlined region. Ground truth is not shown.</em>
</p>

**Evaluation details.** All three YOLC rows were trained by the authors with the same 50-epoch schedule and the same data, so they differ only in the backbone attention. (The YOLC paper reports 37.7 / 61.7 / 39.0 for YOLC with k = 1 and its own 160-epoch schedule.) YOLC detects the whole image and can then re-detect the k largest dense regions found by its local scale module (LSM); `saved_crop` in `eval_yolc.py` sets k. The original logs give both measurements:

| Model | Validation logged during training, whole image only (AP<sub>50:95</sub> / AP<sub>50</sub> / AP<sub>75</sub>) | `eval_yolc.py` with crop refinement (AP<sub>50:95</sub> / AP<sub>50</sub> / AP<sub>75</sub>) |
|:--|:--|:--|
| YOLC (HRNet) | 28.4 / 49.4 / 28.2 | **30.3 / 51.6 / 30.7** |
| YOLC + MoonNet, sigmoid | **31.0 / 53.0 / 31.1** | not recorded |
| YOLC + MoonNet, 1 + tanh | 31.2 / 53.3 / 31.2 | **32.9 / 55.0 / 33.6** |

Bold values are the ones printed in Table 7. Both columns use the 548 VisDrone2019-DET val images and the same COCO-style evaluation; the training-time values are from epoch 50, and `eval_yolc.py` passes `saved_crop = 2` to the inference function. MoonNet improves YOLC under both measurements: 28.4 → 31.0 (sigmoid) and 31.2 (1 + tanh) on the whole image, and 30.3 → 32.9 (1 + tanh, +8.6 %) with crop refinement.

## Gating function (Table 8)

| Framework | Gate | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) |
|:--|:--|--:|--:|
| YOLOv8 + MoonNet, Modified DOTA | sigmoid | **50.3** | **31.3** |
| YOLOv8 + MoonNet, Modified DOTA | 1 + tanh | 49.0 | 30.0 |
| YOLC + MoonNet, VisDrone | sigmoid | 53.0 | 31.0 |
| YOLC + MoonNet, VisDrone | 1 + tanh | **55.0** | **32.9** |

> [!NOTE]
> In the paper, the two YOLC rows of Table 8 print 0.310 / 0.530 and 0.329 / 0.550 under the headings AP<sub>50</sub> / AP. Table 7 lists the same values as AP = 0.310 / 0.329 and AP<sub>50</sub> = 0.530 / 0.550, so the YOLC rows above follow Table 7.
>
> The two YOLC rows were also measured differently (see [Table 7](#comparison-on-visdrone-table-7)). Measured the same way, during training on the whole image, the gates give 31.0 / 53.0 (sigmoid) and 31.2 / 53.3 (1 + tanh) for AP<sub>50:95</sub> / AP<sub>50</sub>.

## Reproduction status

| Result | Status |
|:--|:--|
| Tables 1–8 | Copied from the paper; not re-run with this repository |
| Data conversion | Tested on small synthetic data (`tests/test_converters.py`) |
| Model definitions | All backbone files build and run a forward pass (`tests/test_models.py`), and load the weights of the paper's checkpoints without missing or unexpected parameters |
| Training configs | Match the settings saved with the paper's runs (see the [config guide](../cfg/README.md#check-against-the-original-runs)) |
| Training, evaluation, visualisation commands | Run end to end on synthetic data on CPU; this checks the commands, not the accuracy |
