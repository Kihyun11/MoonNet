"""Train with a config from cfg/ using the Ultralytics fork vendored in this repository.

This is equivalent to ``yolo train cfg=<config>`` but guarantees that the local
fork (which defines the MoonNet attention modules) is imported instead of a
pip-installed ``ultralytics`` package. Extra ``key=value`` arguments override
the config, exactly as with the ``yolo`` command.

Examples:
    python tools/train.py --cfg cfg/final_config/final_config_method4.yaml \
        data=/data/moonnet/dota-obb/data.yaml model=backbones/design3.yaml
    python tools/train.py --cfg cfg/img_res/928x928.yaml data=/data/moonnet/dota-obb/data.yaml epochs=1
"""

import argparse
import sys
from pathlib import Path

from _common import check_file, use_local_ultralytics

PLACEHOLDER = "path/to/your"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Train a YOLOv8 / MoonNet model from a cfg/*.yaml file with the local Ultralytics fork.",
        epilog="Any trailing key=value pairs (e.g. data=..., model=..., device=cpu, epochs=1) override the config.",
    )
    ap.add_argument("--cfg", required=True, help="training config, e.g. cfg/final_config/final_config_method4.yaml")
    ap.add_argument("overrides", nargs="*", metavar="key=value", help="Ultralytics argument overrides")
    args = ap.parse_args(argv)
    for item in args.overrides:
        if "=" not in item:
            ap.error(f"override must look like key=value, got: {item}")
    return args


def unresolved_placeholders(cfg_path: Path, overrides) -> list:
    """Return the config keys that still point to the 'path/to/your/...' placeholders."""
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    overridden = {item.split("=", 1)[0] for item in overrides}
    return [
        key
        for key, value in cfg.items()
        if isinstance(value, str) and PLACEHOLDER in value and key not in overridden
    ]


def main(argv=None):
    args = parse_args(argv)
    cfg = check_file(args.cfg, "--cfg")
    missing = unresolved_placeholders(cfg, args.overrides)
    if missing:
        raise SystemExit(
            "error: these config values are still placeholders: "
            + ", ".join(missing)
            + "\nPass them on the command line, e.g. "
            + " ".join(f"{k}=/your/{k}" for k in missing)
        )

    # Ultralytics reads sys.argv at import time, so set it before importing.
    sys.argv = ["yolo", "train", f"cfg={cfg}", *args.overrides]
    use_local_ultralytics()
    from ultralytics.cfg import entrypoint

    entrypoint()


if __name__ == "__main__":
    main()
