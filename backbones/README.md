[Back to MoonNet](../README.md)

# Backbone designs

This folder holds the YOLOv8-OBB model definitions used in the attention study of the paper: the unmodified baseline and six SE/CBAM arrangements. Design 3 is the MoonNet backbone.

<p align="center">
  <img src="../figures/backbone_designs.png" width="760" alt="Table-style diagram of the six backbone designs, showing for each of the five strided Conv layers whether it is followed by an SEBlock or a CBAM">
  <br>
  <em>The six designs (paper Fig. 2). Designs 1–2 use one attention type; designs 3–6, right of the dashed line, mix both.</em>
</p>

## Files

Each design changes only the five strided convolutions of the YOLOv8 backbone (layers 0, 1, 3, 5 and 7). The neck and the OBB head are identical to [`yolov8-obb.yaml`](yolov8-obb.yaml).

| File | Layer 0 | Layer 1 | Layer 3 | Layer 5 | Layer 7 | Note |
|:--|:-:|:-:|:-:|:-:|:-:|:--|
| [`yolov8-obb.yaml`](yolov8-obb.yaml) | Conv | Conv | Conv | Conv | Conv | Baseline ("Default" in the paper) |
| [`design1.yaml`](design1.yaml) | SE | SE | SE | SE | SE | SE only |
| [`design2.yaml`](design2.yaml) | CBAM | CBAM | CBAM | CBAM | CBAM | CBAM only |
| [`design3.yaml`](design3.yaml) | SE | SE | SE | CBAM | CBAM | **MoonNet** |
| [`design4.yaml`](design4.yaml) | CBAM | CBAM | CBAM | SE | SE | |
| [`design5.yaml`](design5.yaml) | SE | CBAM | SE | CBAM | SE | |
| [`design6.yaml`](design6.yaml) | CBAM | SE | CBAM | SE | CBAM | |

SE = `Conv_SEBlock`, CBAM = `Conv_CBAM`. The arrangement of every file matches Fig. 2; `tests/test_models.py` checks this.

### VisDrone (horizontal boxes)

The VisDrone runs of Table 4 detect horizontal boxes. [`visdrone/design1_visdrone.yaml`](visdrone/design1_visdrone.yaml), [`design2_visdrone.yaml`](visdrone/design2_visdrone.yaml) and [`design3_visdrone.yaml`](visdrone/design3_visdrone.yaml) are identical to designs 1–3 except for the last line, which uses a `Detect` head instead of the `OBB` head.

All files contain `nc: 80` and the standard YOLOv8 `n/s/m/l/x` scales. The number of classes is taken from the dataset at training time, and without an explicit scale Ultralytics uses `n` (width factor 0.25), which is the scale used in the paper.

## Attention layers

The layers are defined in [`ultralytics/nn/modules/conv.py`](../ultralytics/nn/modules/conv.py) and registered in [`ultralytics/nn/tasks.py`](../ultralytics/nn/tasks.py). Each one is a Conv-BatchNorm-SiLU block followed by an attention gate inside the same module:

| Module | Gate | Used in |
|:--|:--|:--|
| `Conv_SEBlock` | SE, sigmoid: `x ⊙ σ(z)` | all designs |
| `Conv_CBAM` | CBAM (channel then spatial), sigmoid | all designs |
| `Conv_SEBlock_custom` | SE, identity-safe: `x ⊙ (1 + tanh(z))` | 1 + tanh rows of paper Table 4 |
| `Conv_CBAM_custom` | CBAM, identity-safe `1 + tanh` gates | 1 + tanh rows of paper Table 4 |

The `_custom` layers initialise their last projection to zero, so each gate equals 1 and the layer behaves like a plain convolution at the start of training. To train a 1 + tanh variant, replace `Conv_SEBlock` and `Conv_CBAM` with `Conv_SEBlock_custom` and `Conv_CBAM_custom` in a copy of the design file; this is how the 1 + tanh models of the paper were defined.

## Results

On Modified DOTA-v2.0, design 3 with sigmoid gates reached the highest AP<sub>50</sub> and AP<sub>50:95</sub>; on VisDrone, design 2 did. The per-design numbers are in [results/README.md](../results/README.md#backbone-designs-table-4).
