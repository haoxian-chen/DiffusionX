from algorithms.common.dpo_style import DPOStyleTrainer
from algorithms.d3po.config import D3POConfig
from registry import register_algo
from typing import Dict, Any, List
import torch
import torch.nn.functional as F


@register_algo("refl")
class ReFLTrainer(DPOStyleTrainer):
    """Reference-Free DPO: like DPO but without reference policy correction."""

    ConfigClass = D3POConfig

    def _compute_dpo_loss(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        prompts = [item["prompt"] for item in batch]
        _, preferred_traces = self.policy.generate(
            prompts=prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.height,
            width=self.config.width,
            return_traces=True,
            requires_grad=True,
        )
        _, rejected_traces = self.policy.generate(
            prompts=prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.height,
            width=self.config.width,
            return_traces=True,
            requires_grad=True,
        )

        p_logs = preferred_traces.get("log_probs", [])
        r_logs = rejected_traces.get("log_probs", [])

        step_losses = []
        accuracies = []
        beta = getattr(self.config, 'beta', 0.1)

        for p_step, r_step in zip(p_logs, r_logs):
            logits = beta * (p_step - r_step)
            step_losses.append(-F.logsigmoid(logits).mean())
            accuracies.append((logits > 0).float().mean())

        total_loss = torch.stack(step_losses).mean()
        accuracy = torch.stack(accuracies).mean()
        return {"total_loss": total_loss, "refl_loss": total_loss, "accuracy": accuracy}
