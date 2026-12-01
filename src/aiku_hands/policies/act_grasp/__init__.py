"""ACT + grasp-state auxiliary head ("act_grasp").

ACT predicts, for every step of its action chunk, whether the gripper will be holding an orange. The label
comes from the dataset itself (gripper commanded closed but stalled open, see ``labels.py``), so no data,
split, or evaluation change is needed. At inference the head is ignored and the policy answers exactly like
ACT (chunk_size x 6).

Use with lerobot-train:
    --policy.discover_packages_path=aiku_hands.policies.act_grasp --policy.type=act_grasp
"""

from .configuration_act_grasp import ACTGraspConfig
from .modeling_act_grasp import ACTGraspPolicy
from .processor_act_grasp import make_act_grasp_pre_post_processors

__all__ = ["ACTGraspConfig", "ACTGraspPolicy", "make_act_grasp_pre_post_processors"]
