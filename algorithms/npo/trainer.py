from typing import Any, Dict, List

from algorithms.common.dpo_style import DPOStyleTrainer
from algorithms.d3po.config import D3POConfig
from registry import register_algo


@register_algo("npo")
class NPOTrainer(DPOStyleTrainer):
    """Negative Preference Optimization via preference inversion."""

    ConfigClass = D3POConfig

    def train_step(self, step: int) -> Dict[str, float]:
        """Invert pairwise preferences before invoking the DPO update."""
        original_judge = self.judge_fn

        def inverted_judge(images_a, images_b, prompts):
            base_results = original_judge(images_a, images_b, prompts)
            return [1 - int(res) for res in base_results]

        self.judge_fn = inverted_judge
        metrics = super().train_step(step)
        self.judge_fn = original_judge

        if "dpo_loss" in metrics:
            metrics["npo_loss"] = metrics.pop("dpo_loss")
        if "accuracy" in metrics:
            metrics["npo_accuracy"] = metrics.pop("accuracy")
        return metrics

    def _compute_dpo_loss(self, batch: List[Dict[str, Any]]) -> Dict[str, float]:
        loss_info = super()._compute_dpo_loss(batch)
        if "dpo_loss" in loss_info:
            loss_info["npo_loss"] = loss_info.pop("dpo_loss")
        if "accuracy" in loss_info:
            loss_info["npo_accuracy"] = loss_info.pop("accuracy")
        return loss_info
