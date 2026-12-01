"""Per-frame "holding an orange" labels computed from a LeRobot v3 dataset's parquet files.

The gripper is commanded closed (action < close_cmd_max) and the measured gripper position stays well above
the command (state - action > gap_min) because an orange blocks the jaws. An empty close reaches the command.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np

GRIPPER = 5  # index of gripper.pos in action / observation.state


def holding_label(action_gripper: np.ndarray, state_gripper: np.ndarray,
                  close_cmd_max: float = 25.0, gap_min: float = 10.0) -> np.ndarray:
    """Boolean label per frame (raw lerobot units)."""
    a = np.asarray(action_gripper, dtype=np.float32)
    s = np.asarray(state_gripper, dtype=np.float32)
    return (a < close_cmd_max) & (s - a > gap_min)


def build_label_table(root: str | os.PathLike, close_cmd_max: float = 25.0, gap_min: float = 10.0) -> np.ndarray:
    """Array indexed by the dataset's global frame ``index`` column -> bool label.

    Frames whose index is missing from the parquet files (should not happen) are False.
    """
    import pandas as pd

    root = Path(os.path.expandvars(os.path.expanduser(str(root))))
    files = sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'} (set --policy.grasp_label_root)")
    df = pd.concat([pd.read_parquet(f, columns=["index", "action", "observation.state"]) for f in files])
    idx = df["index"].to_numpy(dtype=np.int64)
    act = np.stack(df["action"].to_numpy())[:, GRIPPER]
    st = np.stack(df["observation.state"].to_numpy())[:, GRIPPER]
    table = np.zeros(int(idx.max()) + 1, dtype=bool)
    table[idx] = holding_label(act, st, close_cmd_max, gap_min)
    return table
