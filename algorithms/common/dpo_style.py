"""Generic DPO-style trainer for pairwise/preference diffusion algorithms.

Algorithms mapped here (wrappers register with unique names):
 - d3po/sdpo/prdp/dspo/npo/inpo/capo/smpo/refl/raft/comat/dfusion

This consolidates a DPO-like step that compares preferred vs rejected
trajectories using per-step log-probabilities, with an optional reference
policy correction.
"""

from typing import Dict, Any, List
import torch
import torch.nn.functional as F

from algorithms.base import BaseTrainer
from algorithms.d3po.config import D3POConfig


class DPOStyleTrainer(BaseTrainer):
    """Generic pairwise DPO-style trainer."""

    ConfigClass = D3POConfig

    def __init__(
        self,
        config: D3POConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        judge_fn=None,
        callbacks=None,
    ):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: D3POConfig = config
        self.judge_fn = judge_fn or self._default_judge
        self.buffer: List[Dict[str, Any]] = []

    def _default_judge(self, images_a, images_b, prompts):
        if self.reward_fn is None:
            # Random fallback
            batch_size = len(prompts)
            return torch.randint(0, 2, (batch_size,)).tolist()
        rewards_a = self.reward_fn(images_a, prompts)
        rewards_b = self.reward_fn(images_b, prompts)
        return [1 if ra > rb else 0 for ra, rb in zip(rewards_a, rewards_b)]

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}

        prompts = self.prompt_fn(self.config.batch_size)

        with torch.no_grad():
            images_a, traces_a = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=getattr(self.config, 'eta', 0.0),
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )
            init_latents = None
            # Share initial noise across A/B for visual consistency if enabled
            if getattr(self.config, 'share_noise', False) and isinstance(traces_a.get("latents"), list) and len(traces_a["latents"]) > 0:
                init_latents = traces_a["latents"][0]
            images_b, traces_b = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=getattr(self.config, 'eta', 0.0),
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
                initial_latents=init_latents,
            )

        preferences = self.judge_fn(images_a, images_b, prompts)

        # Accumulate into a simple buffer
        for i in range(len(prompts)):
            self.buffer.append({
                "prompt": prompts[i],
                "preferred": traces_a if preferences[i] == 1 else traces_b,
                "rejected": traces_b if preferences[i] == 1 else traces_a,
            })
            if len(self.buffer) > self.config.buffer_size:
                self.buffer.pop(0)

        if len(self.buffer) >= self.config.min_buffer_size:
            batch = self.buffer[-self.config.batch_size:]
            loss_info = self._compute_dpo_loss(batch)

            total_loss = loss_info["total_loss"]
            self.optimizer.zero_grad()
            total_loss.backward()
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.get_trainable_params(),
                    self.config.max_grad_norm,
                )
            self.optimizer.step()

            metrics.update({k: (float(v.detach().item()) if torch.is_tensor(v) else v)
                            for k, v in loss_info.items() if k != "total_loss"})

        metrics["buffer_size"] = float(len(self.buffer))
        return metrics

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

        if self.config.use_reference and self.reference_policy is not None:
            with torch.no_grad():
                ref_p_logs = self.reference_policy.log_prob(preferred_traces)
                ref_r_logs = self.reference_policy.log_prob(rejected_traces)
            if ref_p_logs.dim() == 1:
                ref_p_steps = [ref_p_logs / len(p_logs)] * len(p_logs)
                ref_r_steps = [ref_r_logs / len(r_logs)] * len(r_logs)
            else:
                ref_p_steps, ref_r_steps = ref_p_logs, ref_r_logs
        else:
            ref_p_steps = [0 for _ in p_logs]
            ref_r_steps = [0 for _ in r_logs]

        step_losses = []
        accuracies = []
        beta = getattr(self.config, 'beta', 0.1)

        for p_step, r_step, rp_step, rr_step in zip(p_logs, r_logs, ref_p_steps, ref_r_steps):
            if torch.is_tensor(rp_step):
                logits = beta * ((p_step - r_step) - (rp_step - rr_step))
            else:
                logits = beta * (p_step - r_step)
            step_losses.append(-F.logsigmoid(logits).mean())
            accuracies.append((logits > 0).float().mean())

        total_loss = torch.stack(step_losses).mean()
        accuracy = torch.stack(accuracies).mean()
        return {"total_loss": total_loss, "dpo_loss": total_loss, "accuracy": accuracy}
