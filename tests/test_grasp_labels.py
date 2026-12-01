"""Grasp-state label rule (aiku_hands.policies.act_grasp.labels). Pure numpy/pandas: no lerobot needed."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Load labels.py directly so the test does not import the package __init__ (which needs lerobot).
_LABELS = Path(__file__).resolve().parents[1] / "src" / "aiku_hands" / "policies" / "act_grasp" / "labels.py"
_spec = importlib.util.spec_from_file_location("act_grasp_labels", _LABELS)
labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(labels)


def test_holding_label_rule():
    action = np.array([60.0, 2.0, 2.0, 2.0, 30.0, 24.9])
    state = np.array([60.0, 33.0, 3.0, 12.5, 45.0, 35.0])
    #           open,  stalled on orange, empty close, gap 10.5, cmd not closed, closed + gap 10.1
    assert labels.holding_label(action, state).tolist() == [False, True, False, True, False, True]


def test_thresholds_are_configurable():
    a, s = np.array([20.0]), np.array([28.0])  # gap 8
    assert not labels.holding_label(a, s)[0]
    assert labels.holding_label(a, s, gap_min=5.0)[0]
    assert not labels.holding_label(a, s, close_cmd_max=15.0, gap_min=5.0)[0]


def _write_parquet(path: Path, index: list[int], act_g: list[float], st_g: list[float]) -> None:
    def vec(g):
        return [np.array([0, 0, 0, 0, 0, x], dtype=np.float32) for x in g]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"index": index, "action": vec(act_g), "observation.state": vec(st_g)}).to_parquet(path)


def test_build_label_table_indexes_by_global_index(tmp_path):
    _write_parquet(tmp_path / "data" / "chunk-000" / "file-001.parquet", [3, 4], [2.0, 60.0], [33.0, 60.0])
    _write_parquet(tmp_path / "data" / "chunk-000" / "file-000.parquet", [0, 1, 2], [2.0, 2.0, 50.0],
                   [3.0, 30.0, 50.0])
    table = labels.build_label_table(tmp_path)
    assert table.dtype == bool
    assert table.tolist() == [False, True, False, True, False]


def test_build_label_table_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        labels.build_label_table(tmp_path / "nope")
