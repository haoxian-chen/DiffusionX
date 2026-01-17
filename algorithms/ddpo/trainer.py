"""DDPO (Denoising Diffusion Policy Optimization) trainer."""

import torch
from typing import Dict, Any, List
from algorithms.base import BaseTrainer
from algorithms.ddpo.config import DDPOConfig
from core.kl import KLController, compute_kl_penalty
from core.rollout import RolloutBuffer
from registry import register_algo


@register_algo("ddpo")
class DDPOTrainer(BaseTrainer):
    """Trainer for Denoising Diffusion Policy Optimization."""

    ConfigClass = DDPOConfig

    def __init__(
        self,
        config: DDPOConfig,
        policy,
        reference_policy=None,
        prompt_fn=None,
        reward_fn=None,
        callbacks=None,
    ):
        """Initialize DDPO trainer.

        Args:
            config: DDPO configuration
            policy: Policy to train
            reference_policy: Reference policy for KL
            prompt_fn: Function to get prompts
            reward_fn: Function to compute rewards
            callbacks: List of callbacks
        """
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)

        self.config: DDPOConfig = config

        # Initialize components
        self.rollout_buffer = RolloutBuffer(
            buffer_size=config.buffer_size,
            device=config.device,
        )

        self.kl_controller = KLController(
            init_kl_coeff=config.kl_coeff,
            target_kl=config.kl_target,
        ) if config.adaptive_kl else None

        # Running baseline for variance reduction
        self.running_baseline = 0.0

    def train_step(self, step: int) -> Dict[str, float]:
        """Execute a single training step.

        Args:
            step: Current training step

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Sample prompts
        prompts = self.prompt_fn(self.config.batch_size)

        # Generate images and traces
        with torch.no_grad():
            images, traces = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )

        # Compute rewards
        rewards = self.reward_fn(images, prompts)
        rewards_tensor = torch.tensor(rewards, device=self.device)

        # Compute advantages
        if self.config.use_baseline:
            # Update running baseline
            self.running_baseline = (
                self.config.baseline_momentum * self.running_baseline
                + (1 - self.config.baseline_momentum) * rewards_tensor.mean().item()
            )
            advantages = rewards_tensor - self.running_baseline
        else:
            advantages = rewards_tensor

        if self.config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Store in buffer
        self.rollout_buffer.add(
            prompts=prompts,
            images=images,
            traces=traces,
            rewards=rewards,
            advantages=advantages,
        )

        # Policy update (if buffer has enough samples)
        if self.rollout_buffer.size >= self.config.batch_size:
            # Sample from buffer
            batch = self.rollout_buffer.sample(self.config.batch_size)

            # Multiple epochs of updates
            for _ in range(self.config.num_inner_epochs):
                loss_info = self._compute_loss(batch)
                total_loss = loss_info["total_loss"]

                # Backward pass
                self.optimizer.zero_grad()
                # Ensure tensor for backward
                if not isinstance(total_loss, torch.Tensor):
                    total_loss = torch.tensor(total_loss, device=self.device, requires_grad=True)
                total_loss.backward()

                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.get_trainable_params(),
                        self.config.max_grad_norm,
                    )

                self.optimizer.step()

                # Update metrics
                metrics.update(loss_info)

        # Update KL controller
        if self.kl_controller and "kl_divergence" in metrics:
            new_kl_coeff = self.kl_controller.update(metrics["kl_divergence"])
            metrics["kl_coeff"] = new_kl_coeff

        # Add additional metrics
        metrics["mean_reward"] = rewards_tensor.mean().item()
        metrics["std_reward"] = rewards_tensor.std().item()
        metrics["running_baseline"] = self.running_baseline

        # Callbacks
        self._run_callbacks("on_sample", step=step, images=images, prompts=prompts)
        self._run_callbacks("on_reward", step=step, rewards=rewards)

        return metrics

    def _compute_loss(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """Compute DDPO loss using stored transitions per timestep.

        Args:
            batch: Batch of data from buffer

        Returns:
            Dictionary with loss components
        """
        prompts = batch["prompts"]
        advantages = batch["advantages"]  # (B,)
        traces = batch["traces"]

        # Encode prompts for CFG
        embeds = self.policy._encode_prompts(prompts)

        # Determine train timesteps
        total_T = self.config.num_inference_steps
        train_T = max(1, int(total_T * float(self.config.timestep_fraction)))

        # Collect per-step losses and metrics
        step_losses: List[torch.Tensor] = []
        step_approx_kls: List[torch.Tensor] = []
        step_clipfracs: List[torch.Tensor] = []
        step_ratios: List[torch.Tensor] = []

        # Iterate timesteps j = 0..train_T-1
        timesteps = self.policy.pipeline.scheduler.timesteps
        for j in range(train_T):
            # Gather step tensors
            x_t = traces["latents"][j].to(self.device)
            x_tm1 = traces["prev_samples"][j].to(self.device)
            # Use scheduler timestep index j
            t = timesteps[j]

            # Current model noise prediction with CFG
            latent_model_input = torch.cat([x_t] * 2)
            noise_pred = self.policy.unet(
                latent_model_input,
                t,
                encoder_hidden_states=embeds,
            ).sample
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + self.config.guidance_scale * (noise_text - noise_uncond)

            # New log prob for stored transition (x_t -> x_{t-1})
            log_prob_new = self.policy._compute_log_prob(
                x_t, noise_pred, int(t.item() if torch.is_tensor(t) else int(t)), x_t_prev=x_tm1
            )  # (B,)
            log_prob_old = traces["log_probs"][j].to(self.device).detach()  # (B,)

            # PPO ratio and clipping
            ratio = torch.exp(log_prob_new - log_prob_old)
            if self.config.adv_clip_max and self.config.adv_clip_max > 0:
                adv = torch.clamp(advantages, -self.config.adv_clip_max, self.config.adv_clip_max)
            else:
                adv = advantages
            unclipped = -adv * ratio
            clipped = -adv * torch.clamp(ratio, 1.0 - self.config.clip_range, 1.0 + self.config.clip_range)
            loss_j = torch.max(unclipped, clipped).mean()

            # Metrics
            approx_kl_j = 0.5 * torch.mean((log_prob_new - log_prob_old) ** 2)
            clipfrac_j = torch.mean((torch.abs(ratio - 1.0) > self.config.clip_range).float())

            step_losses.append(loss_j)
            step_approx_kls.append(approx_kl_j)
            step_clipfracs.append(clipfrac_j)
            step_ratios.append(ratio.mean())

        # Aggregate across steps
        pg_loss = torch.stack(step_losses).mean()

        # Optional KL penalty (disabled by default for DDPO)
        kl_penalty = torch.tensor(0.0, device=self.device)
        kl_divergence = torch.stack(step_approx_kls).mean()  # report approx KL
        if self.kl_controller or (self.config.kl_coeff and self.config.kl_coeff > 0):
            kl_coeff = self.kl_controller.get_coefficient() if self.kl_controller else self.config.kl_coeff
            kl_penalty = compute_kl_penalty(kl_divergence, kl_coeff, self.config.kl_penalty_type)

        total_loss = pg_loss + kl_penalty

        return {
            "total_loss": total_loss,
            "pg_loss": float(pg_loss.detach().item()),
            "approx_kl": float(kl_divergence.detach().item()),
            "clipfrac": float(torch.stack(step_clipfracs).mean().detach().item()),
            "mean_ratio": float(torch.stack(step_ratios).mean().detach().item()),
            "kl_penalty": float(kl_penalty.detach().item()),
        }
