# MoonNet: YOLOv8 with SE/CBAM attention in the backbone, with Hugging Face Hub support.
# Licensed under AGPL-3.0, like the Ultralytics code it builds on.

import copy
from pathlib import Path
from typing import List, Optional

from huggingface_hub import PyTorchModelHubMixin

from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.nn.tasks import yaml_model_load

from .model import YOLO

DEFAULT_MODEL_CFG = Path(__file__).resolve().parents[3] / "backbones" / "design3.yaml"


class MoonNet(
    YOLO,
    PyTorchModelHubMixin,
    library_name="ultralytics",
    repo_url="https://github.com/Kihyun11/MoonNet",
    tags=["object-detection", "oriented-object-detection", "aerial-imagery", "tiny-object-detection", "yolov8"],
    license="agpl-3.0",
):
    """
    YOLO model that can be saved to and loaded from the Hugging Face Hub.

    The model architecture is stored in the Hub repository's ``config.json``; the weights are stored as safetensors.

    Examples:
        >>> from ultralytics import MoonNet
        >>> model = MoonNet.from_pretrained("Kihyun11/MoonNet-DOTA-OBB")
        >>> results = model.predict("image.png", imgsz=928)
    """

    def __init__(
        self,
        cfg: Optional[dict] = None,
        names: Optional[List[str]] = None,
        task: str = "obb",
        verbose: bool = False,
    ):
        """
        Build a MoonNet model.

        Args:
            cfg (dict, optional): Model definition, as in a backbone YAML file. Defaults to backbones/design3.yaml.
            names (list[str], optional): Class names, in class-ID order. Sets the number of classes.
            task (str): Ultralytics task, "obb" for oriented boxes or "detect" for horizontal boxes.
            verbose (bool): Print the model summary.
        """
        super().__init__(model=str(DEFAULT_MODEL_CFG), task=task, verbose=False)
        cfg = copy.deepcopy(cfg) if cfg is not None else yaml_model_load(DEFAULT_MODEL_CFG)
        if names:
            cfg["nc"] = len(names)
        if cfg.get("scales") and not cfg.get("scale"):
            # Ultralytics falls back to the first key of `scales` ("n" in the YAML files), but config.json stores the
            # keys sorted alphabetically, so pin the YOLOv8n scale used in the paper explicitly.
            cfg["scale"] = "n"
        self.model = self._smart_load("model")(cfg, nc=cfg["nc"], verbose=verbose)
        if names:
            self.model.names = dict(enumerate(names))
        self.model.args = {**DEFAULT_CFG_DICT, **self.overrides}
        self.model.task = self.task
