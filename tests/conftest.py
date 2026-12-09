import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LLMLAB_OFFLINE", "1")          # tests use the simulator: repeatable and free
os.environ.setdefault("LLMLAB_NO_LAUNCH", "1")


def pytest_configure(config):
    import tempfile
    os.environ["WKLAB_HOME"] = tempfile.mkdtemp(prefix="wklab-test-")
