"""Evaluate a trained YOLOv8 detection checkpoint (horizontal boxes) on VisDrone2019-DET.

Example:
    python tools/eval_visdrone.py --weights weights/visdrone/best.pt \
        --data /data/moonnet/visdrone/data.yaml --split val
"""

from _common import build_val_parser, run_val


def main(argv=None):
    parser = build_val_parser(
        description="Evaluate a horizontal-box (detect) checkpoint on VisDrone2019-DET.",
        weights_example="weights/visdrone/best.pt",
        data_example="/data/moonnet/visdrone/data.yaml",
    )
    args = parser.parse_args(argv)
    return run_val(args, expected_task="detect")


if __name__ == "__main__":
    main()
