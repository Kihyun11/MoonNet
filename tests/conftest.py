import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS = REPO_ROOT / "tools"

# Make tools/_common.py importable and prefer the vendored Ultralytics fork.
for p in (str(TOOLS), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_tool(name):
    """Import tools/<name>.py as a module without running its main()."""
    spec = importlib.util.spec_from_file_location(f"tool_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tool():
    return load_tool
