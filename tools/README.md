[Back to MoonNet](../README.md)

# Tools: dataset preparation, training, evaluation and visualisation

These scripts convert DOTA-v2.0 and VisDrone2019-DET into YOLO datasets, compute object-size statistics, and train, evaluate and visualise models with the Ultralytics copy in this repository. Run them from the repository root after following the installation steps in the main README.

| Script | Purpose |
|:--|:--|
| [`DOTA2YOLO.py`](DOTA2YOLO.py) | DOTA-v2.0 → Modified DOTA (5 classes), YOLO OBB or HBB labels |
| [`VisDrone2YOLO_HBB.py`](VisDrone2YOLO_HBB.py) | VisDrone2019-DET → YOLO HBB labels (10 classes) |
| [`avg_pixel_size.py`](avg_pixel_size.py) | Average object area per class (paper Table 1) |
| [`train.py`](train.py) | Train from a `cfg/*.yaml` file with the local Ultralytics copy |
| [`eval.py`](eval.py) | Evaluate an OBB checkpoint on Modified DOTA |
| [`eval_visdrone.py`](eval_visdrone.py) | Evaluate a detection checkpoint on VisDrone |
| [`vis_YOLOv8.py`](vis_YOLOv8.py) | Draw predictions of a checkpoint on images |
| [`screening_train.py`](screening_train.py), [`custom_backbones_train.py`](custom_backbones_train.py) | Original Python training snippets with placeholder paths, kept for reference; `train.py` with the configs in `cfg/` is the documented path |

Every script prints its options with `--help`.

## Modified DOTA-v2.0

<p align="center">
  <img src="../figures/DOTA_modification.png" width="640" alt="Grid of aerial image crops, four per class, for small vehicle, large vehicle, ship, plane and storage tank">
  <br>
  <em>The five DOTA-v2.0 categories kept in Modified DOTA, four example crops per class.</em>
</p>

### Input layout

Download DOTA-v2.0 from the [official page](https://captain-whu.github.io/DOTA/) and arrange the train and val splits as below. The label folder may be called `labelTxt/` (the official name) or `labels/`.

```text
DOTA-v2.0/
├── train/
│   ├── images/      P0000.png, ...
│   └── labelTxt/    P0000.txt, ...
└── val/
    ├── images/      P0003.png, ...
    └── labelTxt/    P0003.txt, ...
```

### Convert

```bash
python tools/DOTA2YOLO.py --dota_root /data/DOTA-v2.0 --out /data/moonnet/dota-obb --obb
```

| Option | Effect |
|:--|:--|
| `--obb` | Write oriented boxes: `class x1 y1 x2 y2 x3 y3 x4 y4` (9 columns). Used for all DOTA experiments in the paper. |
| *(no `--obb`)* | Write horizontal boxes: `class xc yc w h` (5 columns), the bounding rectangle of each polygon. |
| `--export_coco` | Also write `annotations/instances_{train,val}.json`. Only applies to horizontal boxes; ignored with `--obb`. |
| `--copy` | Copy images. By default the script tries a symbolic link and falls back to copying (copying is usual on Windows). |
| `--keep_empty` | Keep images with no remaining objects and write an empty label file. By default they are skipped. |

What the converter does:

- Reads each DOTA line `x1 y1 ... x4 y4 class difficulty`; header lines such as `imagesource:` and `gsd:` are skipped. The difficulty flag is ignored, so difficult objects are kept.
- Keeps `small-vehicle`, `large-vehicle`, `plane`, `ship` and `storage-tank` and drops every other class.
- Normalises coordinates by the image width and height. OBB polygons are reordered clockwise, starting from the corner nearest the top-left. Boxes are not clipped, so objects that cross the image border can have coordinates slightly outside 0–1; only zero-area boxes are dropped.
- Writes `train/` and `val/` with `images/` and `labels/`, image lists in `splits/`, and an Ultralytics `data.yaml` (with `task: obb` when `--obb` is set). Label files keep the image file name with a `.txt` extension.

### Class IDs

Class IDs follow the alphabetical order of the original DOTA names, not the order in which the classes are listed in the paper:

| ID | DOTA name | Name in `data.yaml` |
|--:|:--|:--|
| 0 | large-vehicle | large_vehicle |
| 1 | plane | plane |
| 2 | ship | ship |
| 3 | small-vehicle | small_vehicle |
| 4 | storage-tank | storage_tank |

### Object size statistics

`avg_pixel_size.py` reads the converted dataset and prints the average box area per class in square pixels of the original image. OBB areas are polygon areas; HBB areas are width × height. Run it once per split:

```bash
python tools/avg_pixel_size.py --root /data/moonnet/dota-obb --split train
python tools/avg_pixel_size.py --root /data/moonnet/dota-obb --split val
```

The paper (Table 1) reports an average of about 2214 px² (47 × 47) for the retained objects. It does not state which split this was computed on.

## VisDrone2019-DET

### Input layout

Download VisDrone2019-DET from the [official repository](https://github.com/VisDrone/VisDrone-Dataset):

```text
VisDrone2019/
├── VisDrone2019-DET-train/
│   ├── images/        0000002_00005_d_0000014.jpg, ...
│   └── annotations/   0000002_00005_d_0000014.txt, ...
└── VisDrone2019-DET-val/
    ├── images/        0000001_02999_d_0000005.jpg, ...
    └── annotations/   0000001_02999_d_0000005.txt, ...
```

### Convert

```bash
python tools/VisDrone2YOLO_HBB.py --root /data/VisDrone2019 --out /data/moonnet/visdrone --splits train val
```

`--splits` defaults to `train val test-dev`; pass `train val` unless you also have the test-dev folder. `--copy` and `--keep_empty` behave as for DOTA.

What the converter does:

- Reads each annotation line `x, y, w, h, score, category, truncation, occlusion`; only the box and category are used.
- Drops ignored regions (category 0) and "others" (category 11), and maps categories 1–10 to IDs 0–9: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
- Writes `class xc yc w h` labels (5 columns) normalised by the image size, and a `data.yaml` without a `task` line (detection).

## Training

```bash
python tools/train.py --cfg cfg/final_config/final_config_method4.yaml data=/data/moonnet/dota-obb/data.yaml model=backbones/design3.yaml
```

`train.py` behaves like `yolo train cfg=...` but always imports the Ultralytics copy in this repository. It refuses to start while a config value still contains the `path/to/your/...` placeholder; pass the real path as `key=value`. Outputs go to the `project`/`name` folder set in the config, for example `runs/train/final_config/final_config_method4/weights/best.pt`. See the [config guide](../cfg/README.md) for every experiment.

## Evaluation

```bash
python tools/eval.py --weights runs/train/final_config/final_config_method4/weights/best.pt --data /data/moonnet/dota-obb/data.yaml --split val --imgsz 928
python tools/eval_visdrone.py --weights path/to/visdrone/best.pt --data /data/moonnet/visdrone/data.yaml --split val
```

The defaults are those of the original scripts: `--split val --imgsz 640 --conf 0.001 --iou 0.7`, with `predictions.json` saved (`--no-save-json` turns it off). The final DOTA models were trained at 928 × 928, so pass `--imgsz 928` for them. The scripts print the Ultralytics metrics dictionary: `metrics/mAP50(B)` corresponds to AP<sub>50</sub> and `metrics/mAP50-95(B)` to AP<sub>50:95</sub> in the paper.

The scripts exit with an error before evaluating if:

- `--weights` does not exist or is a model YAML instead of a `.pt`/`.pth` checkpoint;
- the checkpoint task is wrong (`eval.py` expects `obb`, `eval_visdrone.py` expects `detect`);
- the class names stored in the checkpoint differ from those in `data.yaml`.

## Visualisation

```bash
python tools/vis_YOLOv8.py --weights path/to/best.pt --source path/to/image.png
```

`--source` accepts an image, a folder or a glob pattern. Images with boxes are written to `vis_yolov8/method/` (change with `--project` and `--name`). The defaults reproduce the original script: confidence 0.35, line width 3, no class names or scores (add `--show-labels` and `--show-conf`).
