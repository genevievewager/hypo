import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture
def fake_root(tmp_path):
    """A tiny session folder in the preprocessed format."""
    root = tmp_path / "data"
    s = root / "sess_01"
    s.mkdir(parents=True)
    ts = np.round(50 + 0.05 * np.arange(200), 2)
    pd.DataFrame({"timestamp": ts, "X": 1.0, "Y": 2.0, "V": 0.0, "HD": 0.0, "valid": True, "room": "A"}).to_csv(s / "postions_dataset.csv", index=False)
    pd.DataFrame({"timestamp": ts, "Cell_2": 1.0, "Cell_8": 0.0, "X": 1.0}).to_csv(s / "dataset.csv", index=False)
    rows = [(c, t, float(c == 2), 0.0, 0.0) for c in (2, 8) for t in ts]
    pd.DataFrame(rows, columns=["cell", "timestamp", "spike_count_bin", "spike_count_rect", "spike_rate"]).to_csv(s / "spike_rate_dataset.csv", index=False)
    pd.DataFrame({"cell": [2, 8], "timestamp": ["50.1,50.2,51.0", ""], "spike": [3, 0], "BClabel": ["GOOD", "MUA"]}).to_csv(s / "clusters_dataset.csv", index=False)
    (s / "Clusters.mat").write_bytes(b"MATLAB")
    (s / "config.yaml").write_text(yaml.safe_dump({"project_info": {"animal": "0001", "date": "01012024"}}))
    return root
