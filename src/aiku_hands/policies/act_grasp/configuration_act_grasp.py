from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_grasp")
@dataclass
class ACTGraspConfig(ACTConfig):
    """ACTConfig + grasp-state auxiliary loss. Every ACT field keeps its meaning and default.

    Holding label for frame i (raw lerobot units, gripper 0..100):
        action_gripper[i] < grasp_close_cmd_max  and  state_gripper[i] - action_gripper[i] > grasp_gap_min
    Measured on cohab_orange (100 ep): holding closes stall at a median state of 33.0 (gap 27.7),
    empty closes reach 3.0 (gap 0.0); 33.9% of frames are positive.
    """

    # weight of the BCE term added to L1 + kl_weight * KL
    grasp_loss_weight: float = 1.0
    # dataset root holding data/chunk-*/file-*.parquet; labels are built from it once, at the first
    # training forward. Not used at inference.
    grasp_label_root: str | None = None
    grasp_close_cmd_max: float = 25.0
    grasp_gap_min: float = 10.0

    def __post_init__(self):
        super().__post_init__()
        if self.grasp_loss_weight < 0:
            raise ValueError(f"grasp_loss_weight must be >= 0, got {self.grasp_loss_weight}")
