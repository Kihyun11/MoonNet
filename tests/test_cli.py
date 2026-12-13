"""Command-line behaviour of the evaluation, visualisation and training wrappers (no trained weights needed)."""

import subprocess
import sys

import pytest

from conftest import REPO_ROOT

SCRIPTS = ["eval.py", "eval_visdrone.py", "vis_YOLOv8.py", "train.py"]


def run(script, *args):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / script), *map(str, args)],
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_does_not_import_ultralytics(script):
    code = (
        "import runpy, sys; sys.argv=[{s!r}, '--help']\n"
        "try:\n    runpy.run_path({s!r}, run_name='__main__')\n"
        "except SystemExit:\n    pass\n"
        "print('ULTRA_LOADED' if 'ultralytics' in sys.modules or 'torch' in sys.modules else 'CLEAN')"
    ).format(s=str(REPO_ROOT / "tools" / script))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(REPO_ROOT / "tools"))
    assert "usage:" in proc.stdout
    assert proc.stdout.strip().endswith("CLEAN")


@pytest.mark.parametrize("script", ["eval.py", "eval_visdrone.py"])
def test_eval_rejects_missing_weights(script, tmp_path):
    data = tmp_path / "data.yaml"
    data.write_text("names: [a]\n")
    proc = run(script, "--weights", tmp_path / "missing.pt", "--data", data)
    assert proc.returncode != 0 and "weights file not found" in proc.stderr


@pytest.mark.parametrize("script", ["eval.py", "eval_visdrone.py", "vis_YOLOv8.py"])
def test_rejects_architecture_yaml_as_weights(script, tmp_path):
    extra = ["--source", tmp_path] if script == "vis_YOLOv8.py" else ["--data", tmp_path / "d.yaml"]
    proc = run(script, "--weights", REPO_ROOT / "backbones/design3.yaml", *extra)
    assert proc.returncode != 0 and "not trained weights" in proc.stderr


def test_eval_rejects_missing_data(tmp_path):
    w = tmp_path / "best.pt"
    w.write_bytes(b"")
    proc = run("eval.py", "--weights", w, "--data", tmp_path / "nope.yaml")
    assert proc.returncode != 0 and "--data file not found" in proc.stderr


def test_train_rejects_placeholder_paths():
    proc = run("train.py", "--cfg", REPO_ROOT / "cfg/final_config/final_config_method4.yaml")
    assert proc.returncode != 0
    assert "placeholders: data, model" in proc.stderr


def test_train_rejects_bad_override():
    proc = run("train.py", "--cfg", REPO_ROOT / "cfg/img_res/640x640.yaml", "epochs")
    assert proc.returncode != 0 and "key=value" in proc.stderr


def test_check_model_matches():
    from _common import check_model_matches

    check_model_matches("obb", {0: "a", 1: "b"}, "obb", ["a", "b"])
    with pytest.raises(SystemExit, match="task is 'detect'"):
        check_model_matches("detect", {0: "a"}, "obb", ["a"])
    with pytest.raises(SystemExit, match="class mismatch"):
        check_model_matches("obb", {0: "a", 1: "b"}, "obb", ["b", "a"])
