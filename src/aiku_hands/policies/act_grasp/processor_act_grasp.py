"""Same pre/post-processing as ACT (normalization of state, action, images; device placement)."""

from __future__ import annotations

from lerobot.policies.act.processor_act import make_act_pre_post_processors

from .configuration_act_grasp import ACTGraspConfig


def make_act_grasp_pre_post_processors(config: ACTGraspConfig, dataset_stats=None):
    return make_act_pre_post_processors(config, dataset_stats=dataset_stats)
