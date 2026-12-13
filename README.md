<h1 align="center">MoonNet</h1>

<p align="center">
  <strong>Enhanced Detection of Tiny Objects in Aerial Images</strong><br>
  IEEE ICIP 2026
</p>

<p align="center">
  Kihyun Kim<sup>1</sup> · Michalis Lazarou<sup>2</sup> · Tania Stathaki<sup>1</sup><br>
  <sup>1</sup>Imperial College London &nbsp; <sup>2</sup>University of Surrey
</p>

<p align="center">
  <a href="https://doi.org/10.1109/ICIP61757.2026.11630358"><img src="https://img.shields.io/badge/IEEE-ICIP%202026-00629B?style=flat" alt="Paper in the ICIP 2026 proceedings"></a>
  <a href="https://arxiv.org/abs/2509.17078"><img src="https://img.shields.io/badge/arXiv-2509.17078-B31B1B?style=flat" alt="Preprint on arXiv"></a>
  <a href="https://huggingface.co/Kihyun11/MoonNet-DOTA-OBB"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?style=flat" alt="Models on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-4C8EDA?style=flat" alt="License: AGPL-3.0"></a>
</p>

MoonNet (Mixture of Orthogonal Neural-modules Network) adds Squeeze-and-Excitation attention to the early and CBAM attention to the late strided convolutions of the YOLOv8 backbone to detect tiny objects in aerial images.

<p align="center">
  <a href="figures/readme/qualitative_fig3.jpg"><img src="figures/readme/qualitative_fig3.jpg" width="900" alt="Grid of predicted boxes on two aerial scenes per dataset: a roundabout and a marina from Modified DOTA for Methods 1 to 4, and two VisDrone street scenes for YOLC and YOLC + MoonNet"></a>
  <br>
  <em>Predictions on Modified DOTA (Methods 1–4 of Table 5; Method 4 is MoonNet) and on VisDrone (YOLC and YOLC + MoonNet). Figure 3 of the paper.</em>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#results">Results</a> · <a href="#method">Method</a> · <a href="#reproduction">Reproduction</a> · <a href="#citation">Citation</a>
</p>

## Quick Start

### Pretrained models

| Model | Dataset | Input | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Weights |
|:--|:--|--:|--:|--:|:--|
| MoonNet (YOLOv8n-obb, Method 4) | Modified DOTA-v2.0 | 928 | 66.7 | 48.6 | [Kihyun11/MoonNet-DOTA-OBB](https://huggingface.co/Kihyun11/MoonNet-DOTA-OBB) |
| YOLC + MoonNet (1 + tanh) | VisDrone2019-DET | – | 55.0 | 32.9 | [Kihyun11/YOLC-MoonNet-VisDrone](https://huggingface.co/Kihyun11/YOLC-MoonNet-VisDrone) |

Both are validation-split results from the paper; the model cards describe how they were measured.

**1. Install.** The repository ships a modified copy of [Ultralytics](https://github.com/ultralytics/ultralytics) 8.3.162 in `ultralytics/` that contains the MoonNet attention layers. Do not `pip install ultralytics`; run every command from the repository root so that the local copy is imported.

```bash
git clone https://github.com/Kihyun11/MoonNet.git
cd MoonNet
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Pick the PyTorch build that matches your CUDA version at [pytorch.org](https://pytorch.org/get-started/locally/).

**2. Check the installation.** This builds the MoonNet backbone (design 3) and prints its size. It does not need data or weights.

```bash
python -c "from ultralytics import YOLO; YOLO('backbones/design3.yaml', task='obb').info()"
```

**3. Run the pretrained model.** `MoonNet.from_pretrained` downloads the weights from the Hugging Face Hub.

```python
from ultralytics import MoonNet

model = MoonNet.from_pretrained("Kihyun11/MoonNet-DOTA-OBB")
results = model.predict("path/to/image.png", imgsz=928)
results[0].save("prediction.png")
```

The original Ultralytics checkpoint is also in the model repository. `tools/vis_YOLOv8.py` draws its predictions into `vis_yolov8/method/`:

```bash
hf download Kihyun11/MoonNet-DOTA-OBB best.pt --local-dir weights/moonnet
python tools/vis_YOLOv8.py --weights weights/moonnet/best.pt --source path/to/image.png
```

## Results

All numbers below are copied from the paper ([arXiv v3](https://arxiv.org/abs/2509.17078)) and converted from fractions to percent, except where marked †. They have not been re-measured with the code in this repository. Per-experiment tables, including the six backbone designs, input resolution, augmentation, latency and gating ablations, are in [results/README.md](results/README.md).

**Modified DOTA-v2.0 · val · oriented boxes (OBB) · YOLOv8n-obb, 150 epochs** (paper Table 5)

| Method | Backbone | Input | Augmentation | AP<sub>50</sub> (%) | AP<sub>50:95</sub> (%) | Recall (%) | Precision (%) |
|:--|:--|--:|:--|--:|--:|--:|--:|
| 1 | YOLOv8 | 640 | none | 49.1 | 30.8 | 38.8<sup>†</sup> | 69.0<sup>†</sup> |
| 2 | YOLOv8 | 928 | none | 59.6 | 41.1 | 50.1 | 76.3 |
| 3 | YOLOv8 | 928 | default | 66.4 | 48.5 | 56.5 | 84.3 |
| 4 | **MoonNet** | 928 | default | **66.7** | **48.6** | **56.6** | **84.9** |

**VisDrone2019-DET · val · horizontal boxes · YOLC with HRNet, 50 epochs** (paper Table 7)

| Model | Gate | AP<sub>50:95</sub> (%) | AP<sub>50</sub> (%) | AP<sub>75</sub> (%) |
|:--|:--|--:|--:|--:|
| YOLC* | – | 30.3 | 51.6 | 30.7 |
| YOLC + MoonNet | sigmoid | 31.0 | 53.0 | 31.1 |
| YOLC + MoonNet | 1 + tanh | **32.9** | **55.0** | **33.6** |

† Taken from the training log of the original run; the paper prints recall 39.0 and precision 68.5 for Method 1. \* YOLC trained by the authors with the same 50-epoch schedule as the MoonNet rows, so the comparison isolates the effect of the MoonNet attention. Both datasets are evaluated on their validation split: the modified DOTA classes cannot be scored by the official server, and the VisDrone server was unavailable. Evaluation details and the comparison with ClusDet and DMNet are in [results/README.md](results/README.md#comparison-on-visdrone-table-7).

## Method

<p align="center">
  <a href="figures/MoonNet_backbone.png"><img src="figures/readme/MoonNet_backbone_opaque.png" width="380" alt="MoonNet backbone: five strided Conv layers, the first three followed by SE blocks and the last two by CBAM, interleaved with C2f blocks and ending in SPPF"></a>
  <br>
  <em>MoonNet backbone. Channel widths are multiplied by the width factor w (0.25 for YOLOv8n).</em>
</p>

- **Hybrid attention backbone.** SE and CBAM are fused into the five strided convolutions of the YOLOv8 backbone instead of being added as separate layers. Of six SE/CBAM arrangements, design 3 (SE in the first three, CBAM in the last two) scored highest on modified DOTA and became MoonNet. [Compare the six designs](backbones/README.md).
- **Identity-safe gating.** The sigmoid gate of SE and CBAM, `y = x ⊙ σ(z)`, can be replaced by `y = x ⊙ (1 + tanh(z))`, which starts as the identity. It lowered accuracy in YOLOv8 but raised it in the HRNet backbone of YOLC.
- **Resolution and augmentation.** A 928 × 928 input and the default Ultralytics augmentation gave the largest gains over the 640 × 640 baseline; stronger geometric or colour augmentation did not help.

## Reproduction

The full pipeline is: convert the raw datasets, train with a config from `cfg/`, then evaluate the resulting `best.pt`. Replace the `/data/...` paths with your own.

### Dataset preparation

Download [DOTA-v2.0](https://captain-whu.github.io/DOTA/) and [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) from their official pages. The converters write a YOLO dataset and its `data.yaml`; neither dataset is redistributed here.

```bash
python tools/DOTA2YOLO.py --dota_root /data/DOTA-v2.0 --out /data/moonnet/dota-obb --obb
python tools/VisDrone2YOLO_HBB.py --root /data/VisDrone2019 --out /data/moonnet/visdrone --splits train val
```

The DOTA converter keeps five classes (small vehicle, large vehicle, ship, plane, storage tank) and numbers them alphabetically. Expected folder layouts, class IDs and options are documented in the [dataset preparation guide](tools/README.md).

### Training

`tools/train.py` runs a config from `cfg/` with the local Ultralytics copy. `key=value` arguments override the config, as with the `yolo` command. For example, the final MoonNet model (Method 4):

```bash
python tools/train.py --cfg cfg/final_config/final_config_method4.yaml data=/data/moonnet/dota-obb/data.yaml model=backbones/design3.yaml
```

The VisDrone experiments of Table 4 use the same backbones with a horizontal-box head, in [`backbones/visdrone/`](backbones/visdrone/):

```bash
python tools/train.py --cfg cfg/attention_backbone/VisDrone2019/design3_visdrone.yaml data=/data/moonnet/visdrone/data.yaml model=backbones/visdrone/design3_visdrone.yaml
```

The [config guide](cfg/README.md) maps every paper experiment to its config and model file.

### Evaluation

Pass the input size used for training (928 for Methods 2–4; the default is 640). The released MoonNet checkpoint can be evaluated with `--weights weights/moonnet/best.pt` after the download above; see its [model card](https://huggingface.co/Kihyun11/MoonNet-DOTA-OBB#results) for the values this gives.

```bash
python tools/eval.py --weights runs/train/final_config/final_config_method4/weights/best.pt --data /data/moonnet/dota-obb/data.yaml --split val --imgsz 928
python tools/eval_visdrone.py --weights path/to/visdrone/best.pt --data /data/moonnet/visdrone/data.yaml --split val
```

Both scripts stop with an error if the weights are missing, are a model YAML instead of a checkpoint, or do not match the task and class list of the dataset.

### YOLC + MoonNet

The VisDrone results in Table 7 come from the YOLC framework with MoonNet attention added to its HRNet backbone. The required files and setup are described in [YOLC-MoonNet/README.md](YOLC-MoonNet/README.md).

<details>
<summary>Known limitations</summary>

- Only the final models are published (Method 4 and YOLC + MoonNet with 1 + tanh gates); the other checkpoints of the paper are not.
- The paper's models were trained with Ultralytics 8.3.239 (as recorded in the checkpoints); the copy in `ultralytics/` reports version 8.3.162. The model definitions load the paper's checkpoints without changes, but training results may differ slightly between the two versions.

</details>

## Citation

If you use this code, please cite the paper ([IEEE Xplore](https://doi.org/10.1109/ICIP61757.2026.11630358) · [arXiv](https://arxiv.org/abs/2509.17078)):

```bibtex
@inproceedings{kim2026enhanced,
  title     = {Enhanced Detection of Tiny Objects in Aerial Images},
  author    = {Kim, Kihyun and Lazarou, Michalis and Stathaki, Tania},
  booktitle = {2026 IEEE International Conference on Image Processing (ICIP)},
  pages     = {1--6},
  year      = {2026},
  doi       = {10.1109/ICIP61757.2026.11630358},
}
```

GitHub's "Cite this repository" button uses the same entry from [CITATION.cff](CITATION.cff).

## License and Acknowledgements

This repository is released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), the license of the Ultralytics code it builds on:

- `ultralytics/` is a modified copy of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- `YOLC-MoonNet/` modifies files from [YOLC](https://github.com/dawn-ech/YOLC) and stays under the [Apache License 2.0](YOLC-MoonNet/LICENSE).
- DOTA and VisDrone are subject to their own terms of use; obtain them from the official sources linked above.

We thank Hyesoon Kim and Seonhwan Kim for funding and support. For questions or problems, please open a [GitHub issue](https://github.com/Kihyun11/MoonNet/issues).
