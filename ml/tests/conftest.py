import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so tests can import the files in ml/

from dataset import PATHS_FILE, mvtec_root


@pytest.fixture(scope="session")
def root():
    """The dataset folder; tests that use it are skipped on a PC without the dataset."""
    if not PATHS_FILE.is_file():
        pytest.skip("ml/config/paths.yaml is missing, so the MVTec AD dataset cannot be found")
    folder = mvtec_root()
    if not folder.is_dir():
        pytest.skip("MVTec AD dataset not found at mvtec_root")
    return folder
