from algorithms.common.diff_reward import DifferentiableRewardTrainer, DiffRewardConfig
from registry import register_algo
from typing import Dict
import torch


@register_algo("draft")
class DRaFTTrainer(DifferentiableRewardTrainer):
    ConfigClass = DiffRewardConfig

    def train_step(self, step: int) -> Dict[str, float]:
        # As base, but with running baseline for variance reduction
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
        # Update baseline
        m = float(rewards_t.mean().detach().item())
        self.running_baseline = self.config.baseline_momentum * self.running_baseline + (1 - self.config.baseline_momentum) * m
        advantages = rewards_t - self.running_baseline

        loss = - self.config.reward_weight * advantages.mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics["draft_loss"] = float(loss.detach().item())
        metrics["draft_reward"] = float(rewards_t.mean().detach().item())
        metrics["draft_baseline"] = float(self.running_baseline)
        return metrics
