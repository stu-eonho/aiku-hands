"""ACTPolicy + a linear head on the decoder output that predicts "holding" for every chunk step.

Nothing inside lerobot's ACT is copied or changed: the decoder output is read with a forward hook, and the
extra loss is added on top of ``ACTPolicy.forward``. ``predict_action_chunk`` / ``select_action`` are
inherited unchanged, so inference returns exactly the same (B, chunk_size, 6) tensor shape as ACT.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACTPolicy

from .configuration_act_grasp import ACTGraspConfig
from .labels import build_label_table


class ACTGraspPolicy(ACTPolicy):
    config_class = ACTGraspConfig
    name = "act_grasp"

    def __init__(self, config: ACTGraspConfig, **kwargs: Any):
        super().__init__(config, **kwargs)
        self.grasp_head = nn.Linear(config.dim_model, 1)
        self._decoder_out: Tensor | None = None
        self.model.decoder.register_forward_hook(self._keep_decoder_out)
        # Label source: explicit config path, else the training dataset's local root (make_policy passes
        # dataset_meta). Labels are only needed for forward(); inference never touches them.
        meta = kwargs.get("dataset_meta")
        self._label_root = config.grasp_label_root or (str(meta.root) if getattr(meta, "root", None) else None)
        self.register_buffer("_labels", torch.zeros(0, dtype=torch.bool), persistent=False)

    def _keep_decoder_out(self, _module: nn.Module, _inputs: Any, output: Tensor) -> None:
        self._decoder_out = output  # (chunk_size, B, dim_model)

    def _label_table(self, device: torch.device) -> Tensor:
        if self._labels.numel() == 0:
            if self._label_root is None:
                raise RuntimeError("act_grasp needs labels: set --policy.grasp_label_root=<dataset root>")
            table = build_label_table(self._label_root, self.config.grasp_close_cmd_max, self.config.grasp_gap_min)
            self._labels = torch.from_numpy(table).to(device)
            logging.info("act_grasp: %d frame labels from %s, positive rate %.3f",
                         table.size, self._label_root, float(table.mean()))
        return self._labels

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        loss, loss_dict = super().forward(batch)
        dec = self._decoder_out
        self._decoder_out = None
        if dec is None or self.config.grasp_loss_weight == 0:
            return loss, loss_dict

        logits = self.grasp_head(dec.transpose(0, 1)).squeeze(-1)  # (B, chunk_size)
        table = self._label_table(logits.device)
        idx = batch["index"].to(logits.device).long().view(-1, 1)
        steps = torch.arange(logits.shape[1], device=logits.device).view(1, -1)
        # padded steps (past the episode end) may index into the next episode; they are masked out below
        target = table[(idx + steps).clamp(max=table.numel() - 1)].float()
        valid = ~batch["action_is_pad"].to(logits.device)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        n_valid = valid.sum().clamp_min(1)
        bce = (bce * valid).sum() / n_valid
        with torch.no_grad():
            acc = (((logits > 0).float() == target).float() * valid).sum() / n_valid

        loss_dict["grasp_bce"] = bce.item()
        loss_dict["grasp_acc"] = acc.item()
        return loss + self.config.grasp_loss_weight * bce, loss_dict

    @torch.no_grad()
    def predict_grasp(self, batch: dict[str, Tensor]) -> Tensor:
        """Holding probability for every chunk step, (B, chunk_size). Diagnostics only; not used by the sim."""
        self.predict_action_chunk(batch)
        dec, self._decoder_out = self._decoder_out, None
        return torch.sigmoid(self.grasp_head(dec.transpose(0, 1)).squeeze(-1))
