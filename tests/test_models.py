"""Build every backbone definition with the vendored Ultralytics fork and run one CPU forward pass."""

import pytest

from conftest import REPO_ROOT

torch = pytest.importorskip("torch")

DESIGNS = [f"design{i}.yaml" for i in range(1, 7)] + ["yolov8-obb.yaml"]

# Attention type of backbone layers 0, 1, 3, 5, 7 (the strided convolutions), as drawn in Fig. 2 of the paper.
FIG2_LAYOUT = {
    "design1.yaml": ["SE", "SE", "SE", "SE", "SE"],
    "design2.yaml": ["CBAM", "CBAM", "CBAM", "CBAM", "CBAM"],
    "design3.yaml": ["SE", "SE", "SE", "CBAM", "CBAM"],
    "design4.yaml": ["CBAM", "CBAM", "CBAM", "SE", "SE"],
    "design5.yaml": ["SE", "CBAM", "SE", "CBAM", "SE"],
    "design6.yaml": ["CBAM", "SE", "CBAM", "SE", "CBAM"],
    "yolov8-obb.yaml": ["-", "-", "-", "-", "-"],
}
SHORT = {"Conv_SEBlock": "SE", "Conv_CBAM": "CBAM", "Conv": "-"}


def test_local_fork_is_imported():
    import ultralytics

    assert ultralytics.__file__.startswith(str(REPO_ROOT))
    assert ultralytics.__version__ == "8.3.162"


@pytest.mark.parametrize("name", DESIGNS)
def test_backbone_builds_and_matches_fig2(name):
    from ultralytics.nn.tasks import OBBModel

    model = OBBModel(str(REPO_ROOT / "backbones" / name), nc=5, verbose=False)
    layout = [SHORT[type(model.model[i]).__name__] for i in (0, 1, 3, 5, 7)]
    assert layout == FIG2_LAYOUT[name]

    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 64))
    assert out is not None


@pytest.mark.parametrize("i", [1, 2, 3])
def test_visdrone_detect_variant_matches_obb_backbone(i):
    """The VisDrone files differ from the DOTA files only in the head: Detect instead of OBB."""
    import yaml
    from ultralytics.nn.modules import Detect
    from ultralytics.nn.modules.head import OBB
    from ultralytics.nn.tasks import DetectionModel

    obb_cfg = yaml.safe_load((REPO_ROOT / "backbones" / f"design{i}.yaml").read_text(encoding="utf-8"))
    det_path = REPO_ROOT / "backbones" / "visdrone" / f"design{i}_visdrone.yaml"
    det_cfg = yaml.safe_load(det_path.read_text(encoding="utf-8"))
    assert det_cfg["backbone"] == obb_cfg["backbone"]
    assert det_cfg["head"][:-1] == obb_cfg["head"][:-1]
    assert det_cfg["head"][-1] == [[15, 18, 21], 1, "Detect", ["nc"]]

    model = DetectionModel(str(det_path), nc=10, verbose=False)
    assert type(model.model[-1]) is Detect and not isinstance(model.model[-1], OBB)
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)) is not None


@pytest.mark.parametrize("cls_name", ["Conv_SEBlock_custom", "Conv_CBAM_custom"])
def test_tanh_gates_are_identity_at_init(cls_name):
    from ultralytics.nn import modules

    m = getattr(modules, cls_name)(8, 16, 3, 1).eval()
    x = torch.randn(2, 8, 12, 12)
    with torch.no_grad():
        stem = m.act(m.bn(m.conv(x)))
        assert torch.allclose(m(x), stem)  # 1 + tanh(0) == 1


def test_moonnet_hub_round_trip(tmp_path):
    """MoonNet.save_pretrained / from_pretrained restore the architecture, class names and weights."""
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("safetensors")
    from ultralytics import MoonNet

    names = ["large_vehicle", "plane", "ship", "small_vehicle", "storage_tank"]
    model = MoonNet(names=names)
    layout = [SHORT[type(model.model.model[i]).__name__] for i in (0, 1, 3, 5, 7)]
    assert layout == FIG2_LAYOUT["design3.yaml"]
    model.save_pretrained(tmp_path)

    loaded = MoonNet.from_pretrained(str(tmp_path))
    assert loaded.task == "obb"
    assert loaded.names == dict(enumerate(names))
    a, b = model.model.state_dict(), loaded.model.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
