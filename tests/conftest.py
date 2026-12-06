import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # for legacy_reference


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    from waveform_cnn.synthetic import write_synthetic_dataset
    return write_synthetic_dataset(tmp_path_factory.mktemp("data"), n_train=400, n_test=300, seed=0)
