"""Evaluate a trained MoonNet / YOLOv8-OBB checkpoint on the Modified DOTA-v2.0 dataset.

Example:
    python tools/eval.py --weights runs/train/final_config/final_config_method4/weights/best.pt \
        --data /data/moonnet/dota-obb/data.yaml --split val --imgsz 928
"""

from _common import build_val_parser, run_val


def main(argv=None):
    parser = build_val_parser(
        description="Evaluate an oriented-box (OBB) checkpoint on Modified DOTA-v2.0.",
        weights_example="weights/dota/best.pt",
        data_example="/data/moonnet/dota-obb/data.yaml",
    )
    args = parser.parse_args(argv)
    return run_val(args, expected_task="obb")


if __name__ == "__main__":
    main()
