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


@pytest.mark.parametrize("cls_name", ["Conv_SEBlock_custom", "Conv_CBAM_custom"])
def test_tanh_gates_are_identity_at_init(cls_name):
    from ultralytics.nn import modules

    m = getattr(modules, cls_name)(8, 16, 3, 1).eval()
    x = torch.randn(2, 8, 12, 12)
    with torch.no_grad():
        stem = m.act(m.bn(m.conv(x)))
        assert torch.allclose(m(x), stem)  # 1 + tanh(0) == 1
