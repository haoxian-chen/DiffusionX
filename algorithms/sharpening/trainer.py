from algorithms.common.diff_reward import DifferentiableRewardTrainer, DiffRewardConfig
from registry import register_algo
from typing import Dict
import torch


@register_algo("sharpening")
class SharpeningTrainer(DifferentiableRewardTrainer):
    ConfigClass = DiffRewardConfig

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        prompts = self.prompt_fn(self.config.batch_size)

        images, _ = self.policy.generate(
            prompts=prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.height,
            width=self.config.width,
            return_traces=False,
            requires_grad=True,
            grad_last_n=max(0, int(self.config.grad_last_n)),
        )

        rewards_t = self._differentiable_reward(images, prompts)
        tv = self._tv_measure(images)
        tv_norm = (tv - tv.min()) / (tv.max() - tv.min() + 1e-8)
        sharpen_w = float(self.config.sharpen_weight)

        # Maximize reward and penalize smoothness (encourage detail)
        objective = rewards_t.mean() + sharpen_w * tv_norm.mean()
        loss = -objective

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics["sharpen_loss"] = float(loss.detach().item())
        metrics["reward_mean"] = float(rewards_t.mean().detach().item())
        metrics["tv_mean"] = float(tv.mean().detach().item())
        return metrics
