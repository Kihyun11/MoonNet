"""Draw predictions of a trained YOLOv8 / MoonNet checkpoint on images.

Defaults reproduce the original hard-coded settings: conf=0.35, line_width=3,
labels and confidences hidden, no label .txt files, output under
vis_yolov8/<name>/.

Example:
    python tools/vis_YOLOv8.py --weights weights/dota/best.pt --source examples/sample.png
"""

import argparse

from _common import check_weights_path, use_local_ultralytics


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Save images with predicted boxes drawn by a trained checkpoint.")
    ap.add_argument("--weights", required=True, help="trained checkpoint (.pt), e.g. weights/dota/best.pt")
    ap.add_argument("--source", required=True, help="image file, folder or glob pattern")
    ap.add_argument("--conf", type=float, default=0.35, help="confidence threshold (default: 0.35)")
    ap.add_argument("--imgsz", type=int, default=None, help="inference size (default: the checkpoint's training size)")
    ap.add_argument("--line-width", type=int, default=3, help="box line width in pixels (default: 3)")
    ap.add_argument("--show-labels", action="store_true", help="draw class names")
    ap.add_argument("--show-conf", action="store_true", help="draw confidence values")
    ap.add_argument("--save-txt", action="store_true", help="also save predictions as label .txt files")
    ap.add_argument("--project", default="vis_yolov8", help="output root folder (default: vis_yolov8)")
    ap.add_argument("--name", default="method", help="output sub-folder (default: method)")
    ap.add_argument("--device", default=None, help="device, e.g. 0 or cpu (default: auto)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    weights = check_weights_path(args.weights)

    use_local_ultralytics()
    from ultralytics import YOLO

    model = YOLO(str(weights))
    kwargs = dict(
        source=args.source,
        conf=args.conf,
        save=True,
        save_txt=args.save_txt,
        save_conf=False,
        show_labels=args.show_labels,
        show_conf=args.show_conf,
        line_width=args.line_width,
        project=args.project,
        name=args.name,
    )
    if args.imgsz is not None:
        kwargs["imgsz"] = args.imgsz
    if args.device is not None:
        kwargs["device"] = args.device
    results = model.predict(**kwargs)
    if results:
        print(f"Saved {len(results)} image(s) to {results[0].save_dir}")
    return results


if __name__ == "__main__":
    main()
