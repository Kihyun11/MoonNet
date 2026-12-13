"""Small synthetic-data tests for the DOTA and VisDrone converters (no real dataset needed)."""

import subprocess
import sys

import pytest
import yaml
from PIL import Image

from conftest import REPO_ROOT

DOTA_EXPECTED_CLASSES = ["large_vehicle", "plane", "ship", "small_vehicle", "storage_tank"]


def _img(path, w=200, h=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (w, h), (90, 90, 90)).save(path)


def make_dota(root):
    """train: P0001 (kept + excluded objects), P0002 (only excluded -> empty); val: P0003 (ship)."""
    header = "imagesource:GoogleEarth\ngsd:0.1\n"
    _img(root / "train/images/P0001.png")
    (root / "train/labelTxt").mkdir(parents=True)
    (root / "train/labelTxt/P0001.txt").write_text(
        header
        # small-vehicle, counter-clockwise polygon
        + "10 10 10 30 50 30 50 10 small-vehicle 0\n"
        # plane, clockwise polygon
        + "100 20 140 20 140 60 100 60 plane 1\n"
        # excluded classes
        + "0 0 5 0 5 5 0 5 harbor 0\n"
        + "0 0 5 0 5 5 0 5 helicopter 0\n"
    )
    _img(root / "train/images/P0002.png")
    (root / "train/labelTxt/P0002.txt").write_text(header + "0 0 5 0 5 5 0 5 bridge 0\n")
    _img(root / "val/images/P0003.png")
    (root / "val/labelTxt").mkdir(parents=True)
    (root / "val/labelTxt/P0003.txt").write_text(header + "20 20 60 20 60 40 20 40 ship 0\n")


def run_tool(script, *args):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / script), *map(str, args)],
        capture_output=True, text=True, check=True,
    )


def read_labels(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip()]


def test_dota_class_order_is_sorted_raw_names(tool):
    mod = tool("DOTA2YOLO")
    assert mod.CLASSES == DOTA_EXPECTED_CLASSES
    assert mod.CLASS_TO_ID == {n: i for i, n in enumerate(DOTA_EXPECTED_CLASSES)}


@pytest.mark.parametrize("obb", [False, True])
def test_dota_conversion(tmp_path, obb):
    src, out = tmp_path / "dota", tmp_path / "out"
    make_dota(src)
    args = ["--dota_root", src, "--out", out, "--copy"] + (["--obb"] if obb else [])
    run_tool("DOTA2YOLO.py", *args)

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"] == DOTA_EXPECTED_CLASSES
    assert data.get("task") == ("obb" if obb else None)

    # P0002 has only excluded objects -> dropped without --keep_empty
    assert sorted(p.name for p in (out / "train/images").iterdir()) == ["P0001.png"]
    rows = read_labels(out / "train/labels/P0001.txt")
    assert len(rows) == 2  # harbor and helicopter removed
    ncols = 9 if obb else 5
    assert all(len(r) == ncols for r in rows)
    ids = sorted(int(r[0]) for r in rows)
    assert ids == [DOTA_EXPECTED_CLASSES.index("plane"), DOTA_EXPECTED_CLASSES.index("small_vehicle")]
    for r in rows:
        assert all(0.0 <= float(v) <= 1.0 for v in r[1:])

    if not obb:
        sv = next(r for r in rows if int(r[0]) == DOTA_EXPECTED_CLASSES.index("small_vehicle"))
        # box 10..50 x 10..30 in a 200x100 image
        assert [float(v) for v in sv[1:]] == pytest.approx([0.15, 0.2, 0.2, 0.2])

    # no image shared between train and val
    train = set((out / "splits/train.txt").read_text().split())
    val = set((out / "splits/val.txt").read_text().split())
    assert train and val and not (train & val)


def test_dota_keep_empty_writes_empty_label(tmp_path):
    src, out = tmp_path / "dota", tmp_path / "out"
    make_dota(src)
    run_tool("DOTA2YOLO.py", "--dota_root", src, "--out", out, "--copy", "--keep_empty")
    assert (out / "train/images/P0002.png").exists()
    assert (out / "train/labels/P0002.txt").read_text() == ""


def test_dota_obb_polygon_is_clockwise_from_top_left(tool):
    mod = tool("DOTA2YOLO")
    xs, ys = [0.1, 0.1, 0.5, 0.5], [0.1, 0.3, 0.3, 0.1]  # counter-clockwise in image coords? check via area
    xs, ys = mod._to_clockwise(xs, ys)
    xs, ys = mod._start_from_topleft(xs, ys)
    assert mod._signed_area(xs, ys) <= 0
    assert (xs[0], ys[0]) == (0.1, 0.1)


def test_dota_export_coco_hbb(tmp_path):
    import json

    src, out = tmp_path / "dota", tmp_path / "out"
    make_dota(src)
    run_tool("DOTA2YOLO.py", "--dota_root", src, "--out", out, "--copy", "--export_coco")
    coco = json.loads((out / "annotations/instances_train.json").read_text())
    assert [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])] == DOTA_EXPECTED_CLASSES
    assert len(coco["annotations"]) == 2


def make_visdrone(root):
    for split, name in (("train", "0000002_00005_d_0000014"), ("val", "0000001_02999_d_0000005")):
        d = root / f"VisDrone2019-DET-{split}"
        _img(d / "images" / f"{name}.jpg")
        (d / "annotations").mkdir(parents=True)
        (d / "annotations" / f"{name}.txt").write_text(
            "10,20,40,20,1,4,0,0\n"   # car (category 4) -> id 3
            "0,0,30,30,0,0,0,0\n"     # ignored region (category 0) -> dropped
            "50,50,10,10,1,11,0,0\n"  # others (category 11) -> dropped
            "60,10,20,40,1,1,0,0\n"   # pedestrian (category 1) -> id 0
        )


def test_visdrone_conversion(tmp_path):
    src, out = tmp_path / "vis", tmp_path / "out"
    make_visdrone(src)
    run_tool("VisDrone2YOLO_HBB.py", "--root", src, "--out", out, "--splits", "train", "val", "--copy")
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert len(data["names"]) == 10 and data["names"][3] == "car"
    rows = read_labels(out / "train/labels/0000002_00005_d_0000014.txt")
    assert sorted(int(r[0]) for r in rows) == [0, 3]
    assert all(len(r) == 5 for r in rows)
    car = next(r for r in rows if r[0] == "3")
    assert [float(v) for v in car[1:]] == pytest.approx([0.15, 0.3, 0.2, 0.2])
    assert (out / "val/labels/0000001_02999_d_0000005.txt").exists()


def test_visdrone_missing_split_fails(tmp_path):
    src = tmp_path / "vis"
    make_visdrone(src)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools/VisDrone2YOLO_HBB.py"), "--root", str(src),
         "--out", str(tmp_path / "out"), "--splits", "test-dev"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0 and "Missing" in proc.stderr


def test_avg_pixel_size_reports_obb_area(tmp_path):
    src, out = tmp_path / "dota", tmp_path / "out"
    make_dota(src)
    run_tool("DOTA2YOLO.py", "--dota_root", src, "--out", out, "--copy", "--obb")
    res = run_tool("avg_pixel_size.py", "--root", out, "--split", "train")
    # small vehicle 40x20 = 800 px^2, plane 40x40 = 1600 px^2
    assert "small_vehicle  : average pixel size = 800 px" in res.stdout
    assert "plane          : average pixel size = 1600 px" in res.stdout
