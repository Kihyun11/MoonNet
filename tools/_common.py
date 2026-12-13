"""Shared helpers for the MoonNet command-line tools.

The scripts in ``tools/`` must import the Ultralytics fork vendored in this
repository (``<repo>/ultralytics``), because it defines the MoonNet attention
modules (``Conv_SEBlock``, ``Conv_CBAM`` and their ``*_custom`` 1+tanh variants).
Running ``python tools/<script>.py`` puts ``tools/`` (not the repository root) on
``sys.path``, so the root is added explicitly before Ultralytics is imported.

Heavy imports (torch, ultralytics) happen inside functions so that ``--help``
and argument validation never load a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SUFFIXES = {".pt", ".pth"}


def use_local_ultralytics() -> None:
    """Put the repository root first on ``sys.path`` so ``import ultralytics`` resolves to the fork."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def check_weights_path(path: str) -> Path:
    """Fail early unless ``path`` is an existing trained checkpoint (.pt/.pth).

    An architecture YAML builds a randomly initialised network; evaluating it
    would report meaningless numbers, so it is rejected here.
    """
    p = Path(path)
    if p.suffix.lower() in {".yaml", ".yml"}:
        raise SystemExit(
            f"error: --weights {path} is a model definition (YAML), not trained weights. "
            "Pass the checkpoint produced by training, e.g. runs/.../weights/best.pt"
        )
    if p.suffix.lower() not in WEIGHT_SUFFIXES:
        raise SystemExit(f"error: --weights must be a .pt or .pth checkpoint, got: {path}")
    if not p.is_file():
        raise SystemExit(f"error: weights file not found: {path}")
    return p


def check_file(path: str, flag: str) -> Path:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"error: {flag} file not found: {path}")
    return p


def read_data_names(data_yaml: Path) -> list[str]:
    """Return the class names listed in an Ultralytics data.yaml (list or {id: name} dict)."""
    import yaml

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    if not isinstance(names, list) or not names:
        raise SystemExit(f"error: could not read class names from {data_yaml}")
    return [str(n) for n in names]


def build_val_parser(description: str, weights_example: str, data_example: str):
    """Argument parser shared by eval.py and eval_visdrone.py.

    Defaults reproduce the values hard-coded in the original scripts
    (split=val, imgsz=640, conf=0.001, iou=0.7, save_json=True). Note that the
    final DOTA models (Methods 2-4) were trained at 928x928; pass --imgsz 928
    to evaluate them at their training resolution.
    """
    import argparse

    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--weights", required=True, help=f"trained checkpoint, e.g. {weights_example}")
    ap.add_argument("--data", required=True, help=f"Ultralytics data.yaml, e.g. {data_example}")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"], help="dataset split (default: val)")
    ap.add_argument("--imgsz", type=int, default=640, help="inference size in pixels (default: 640)")
    ap.add_argument("--conf", type=float, default=0.001, help="confidence threshold (default: 0.001)")
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold (default: 0.7)")
    ap.add_argument("--batch", type=int, default=16, help="batch size (default: 16, Ultralytics default)")
    ap.add_argument("--device", default=None, help="device, e.g. 0 or cpu (default: auto)")
    ap.add_argument("--project", default=None, help="output root (default: Ultralytics runs/<task>/val)")
    ap.add_argument("--name", default=None, help="output sub-folder name")
    ap.add_argument("--no-save-json", dest="save_json", action="store_false", help="do not write predictions.json")
    return ap


def run_val(args, expected_task: str) -> dict:
    """Validate inputs, load the checkpoint with the local fork and run Ultralytics validation."""
    weights = check_weights_path(args.weights)
    data = check_file(args.data, "--data")
    data_names = read_data_names(data)

    use_local_ultralytics()
    from ultralytics import YOLO

    model = YOLO(str(weights))
    check_model_matches(model.task, model.names, expected_task, data_names)

    kwargs = dict(
        data=str(data),
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        batch=args.batch,
        save_json=args.save_json,
    )
    for key in ("device", "project", "name"):
        if getattr(args, key) is not None:
            kwargs[key] = getattr(args, key)
    metrics = model.val(**kwargs)
    print(metrics.results_dict)
    return metrics.results_dict


def check_model_matches(model_task: str, model_names, expected_task: str, data_names: list[str] | None = None) -> None:
    """Raise SystemExit if a loaded model has the wrong task or a class list that differs from the data."""
    if model_task != expected_task:
        raise SystemExit(
            f"error: checkpoint task is '{model_task}', but this script evaluates '{expected_task}' models"
        )
    if data_names is None:
        return
    if isinstance(model_names, dict):
        model_names = [model_names[k] for k in sorted(model_names)]
    model_names = [str(n) for n in model_names]
    if model_names != data_names:
        raise SystemExit(
            "error: class mismatch between checkpoint and data.yaml\n"
            f"  checkpoint: {model_names}\n"
            f"  data.yaml : {data_names}"
        )
