"""D3PO (Direct Preference for Denoising Diffusion Policy Optimization) trainer."""

import torch
import torch.nn.functional as F
from typing import Dict, Any, List
from algorithms.base import BaseTrainer
from algorithms.d3po.config import D3POConfig
from registry import register_algo


@register_algo("d3po")
class D3POTrainer(BaseTrainer):
    """Trainer for Direct Preference Denoising Diffusion Policy Optimization."""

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
        """Initialize D3PO trainer.

        Args:
            config: D3PO configuration
            policy: Policy to train
            reference_policy: Optional reference policy
            prompt_fn: Function to get prompts
            reward_fn: Optional reward function (not used in D3PO)
            judge_fn: Pairwise judge function for preferences
            callbacks: List of callbacks
        """
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)

        self.config: D3POConfig = config
        self.judge_fn = judge_fn or self._default_judge

        # Pair buffer: each item stores both trajectories for a prompt
        # [{"prompt": str, "traces_a": Dict, "traces_b": Dict, "pref": int, "images_a": Tensor, "images_b": Tensor}]
        self.pair_buffer: List[Dict[str, Any]] = []

    def _default_judge(self, images_a, images_b, prompts):
        """Default judge using reward function if available."""
        if self.reward_fn is None:
            # Random preferences as fallback
            batch_size = len(prompts)
            return torch.randint(0, 2, (batch_size,)).tolist()

        # Use reward function to determine preferences
        rewards_a = self.reward_fn(images_a, prompts)
        rewards_b = self.reward_fn(images_b, prompts)

        preferences = []
        for r_a, r_b in zip(rewards_a, rewards_b):
            preferences.append(1 if r_a > r_b else 0)

        return preferences

    def train_step(self, step: int) -> Dict[str, float]:
        """Execute a single D3PO training step.

        Args:
            step: Current training step

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Sample prompts
        prompts = self.prompt_fn(self.config.batch_size)

        # Generate pairs of images/trajectories for comparison
        with torch.no_grad():
            # Generate first set
            images_a, traces_a = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
            )

            # Generate second set (with different noise)
            init_latents = traces_a["latents"][0] if (self.config.share_noise and isinstance(traces_a.get("latents"), list) and len(traces_a["latents"]) > 0) else None
            images_b, traces_b = self.policy.generate(
                prompts=prompts,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                eta=self.config.eta,
                height=self.config.height,
                width=self.config.width,
                return_traces=True,
                requires_grad=False,
                initial_latents=init_latents,
            )

        # Get preferences from judge
        preferences = self.judge_fn(images_a, images_b, prompts)
        preferences_tensor = torch.tensor(preferences, device=self.device, dtype=torch.float32)

        # Apply label smoothing if specified
        if self.config.label_smoothing > 0:
            preferences_tensor = (
                preferences_tensor * (1 - self.config.label_smoothing)
                + 0.5 * self.config.label_smoothing
            )

        # Store preference pairs in local buffer
        for i in range(len(prompts)):
            self.pair_buffer.append({
                "prompt": prompts[i],
                "traces_a": {k: (v if not isinstance(v, list) else [vv[i:i+1] if torch.is_tensor(vv) else vv for vv in v]) if torch.is_tensor(v) or isinstance(v, list) else v for k, v in traces_a.items()},
                "traces_b": {k: (v if not isinstance(v, list) else [vv[i:i+1] if torch.is_tensor(vv) else vv for vv in v]) if torch.is_tensor(v) or isinstance(v, list) else v for k, v in traces_b.items()},
                "pref": int(preferences[i]),  # 1 if A preferred else 0
                "images_a": images_a[i:i+1],
                "images_b": images_b[i:i+1],
            })
            if len(self.pair_buffer) > self.config.buffer_size:
                self.pair_buffer.pop(0)

        # Train if buffer has enough samples
        if len(self.pair_buffer) >= self.config.min_buffer_size:
            # Simple recent minibatch
            batch_pairs = self.pair_buffer[-min(self.config.batch_size, len(self.pair_buffer)):]
            loss_info = self._compute_d3po_loss(batch_pairs)

            # Backward pass
            total_loss = loss_info["total_loss"]
            self.optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.get_trainable_params(),
                    self.config.max_grad_norm,
                )

            self.optimizer.step()

            # Update metrics
            # Detach scalars for logging
            metrics.update({k: (v.detach().item() if torch.is_tensor(v) else v) for k, v in loss_info.items() if k != "total_loss"})

        # Additional metrics
        metrics["mean_preference"] = preferences_tensor.mean().item()
        metrics["buffer_size"] = float(len(self.pair_buffer))

        # Callbacks
        self._run_callbacks("on_sample", step=step, images=torch.cat([images_a, images_b]), prompts=prompts * 2)

        return metrics

    def _compute_d3po_loss(self, batch_pairs: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute D3PO loss using stored trajectories and reference correction.

        This follows the methodology in existing_codes/d3po: per-timestep logistic
        loss using current vs. reference step log-likelihood ratios on paired
        trajectories.
        """
        device = self.device
        prompts = [bp["prompt"] for bp in batch_pairs]

        # Encode prompts for classifier-free guidance
        embeds = self.policy._encode_prompts(prompts)

        # Determine number of train timesteps
        total_T = self.config.num_inference_steps
        train_T = max(1, int(total_T * float(self.config.timestep_fraction)))

        # Collect per-step tensors for A and B
        # Each traces_* dict contains lists: latents[t], prev_samples[t], timesteps[t]
        losses = []
        accuracies = []

        # Helper to fetch ref UNet if present
        ref_unet = None
        if self.config.use_reference and self.reference_policy is not None:
            ref_unet = getattr(self.reference_policy, 'unet', None)
            if ref_unet is None and hasattr(self.reference_policy, 'policy'):
                ref_unet = getattr(self.reference_policy.policy, 'unet', None)

        for j in range(train_T):
            # Gather x_t and x_{t-1} for step j across the batch
            lat_a = torch.cat([bp["traces_a"]["latents"][j].to(device) for bp in batch_pairs], dim=0)
            nxt_a = torch.cat([bp["traces_a"]["prev_samples"][j].to(device) for bp in batch_pairs], dim=0)
            t_a = batch_pairs[0]["traces_a"]["timesteps"][j]
            if torch.is_tensor(t_a):
                t_rep = t_a
            else:
                t_rep = torch.tensor(t_a, device=device)
            t_a_full = t_rep

            lat_b = torch.cat([bp["traces_b"]["latents"][j].to(device) for bp in batch_pairs], dim=0)
            nxt_b = torch.cat([bp["traces_b"]["prev_samples"][j].to(device) for bp in batch_pairs], dim=0)
            t_b_full = t_a_full  # same scheduler timesteps across both samples

            # Current model noise preds (with CFG)
            lat_in_a = torch.cat([lat_a] * 2)
            npred_a = self.policy.unet(lat_in_a, t_a_full, encoder_hidden_states=embeds).sample
            npred_uncond_a, npred_text_a = npred_a.chunk(2)
            npred_a = npred_uncond_a + self.config.guidance_scale * (npred_text_a - npred_uncond_a)

            lat_in_b = torch.cat([lat_b] * 2)
            npred_b = self.policy.unet(lat_in_b, t_b_full, encoder_hidden_states=embeds).sample
            npred_uncond_b, npred_text_b = npred_b.chunk(2)
            npred_b = npred_uncond_b + self.config.guidance_scale * (npred_text_b - npred_uncond_b)

            # Step log-probs under current model
            lp_a = self.policy._compute_log_prob(lat_a, npred_a, int(t_a_full.item() if torch.is_tensor(t_a_full) else int(t_a_full)), x_t_prev=nxt_a)
            lp_b = self.policy._compute_log_prob(lat_b, npred_b, int(t_b_full.item() if torch.is_tensor(t_b_full) else int(t_b_full)), x_t_prev=nxt_b)

            # Reference correction
            if ref_unet is not None:
                npred_ref_a = ref_unet(lat_in_a, t_a_full, encoder_hidden_states=embeds).sample
                nru_a, nrt_a = npred_ref_a.chunk(2)
                npred_ref_a = nru_a + self.config.guidance_scale * (nrt_a - nru_a)
                lp_ref_a = self.policy._compute_log_prob(lat_a, npred_ref_a, int(t_a_full.item() if torch.is_tensor(t_a_full) else int(t_a_full)), x_t_prev=nxt_a)

                npred_ref_b = ref_unet(lat_in_b, t_b_full, encoder_hidden_states=embeds).sample
                nru_b, nrt_b = npred_ref_b.chunk(2)
                npred_ref_b = nru_b + self.config.guidance_scale * (nrt_b - nru_b)
                lp_ref_b = self.policy._compute_log_prob(lat_b, npred_ref_b, int(t_b_full.item() if torch.is_tensor(t_b_full) else int(t_b_full)), x_t_prev=nxt_b)
            else:
                lp_ref_a = torch.zeros_like(lp_a)
                lp_ref_b = torch.zeros_like(lp_b)

            # Log-ratios (current - reference)
            log_ratio_a = lp_a - lp_ref_a
            log_ratio_b = lp_b - lp_ref_b

            # Optional clamp in ratio space
            if self.config.ratio_clip_eps and self.config.ratio_clip_eps > 0:
                eps = float(self.config.ratio_clip_eps)
                ratio_a = torch.clamp(torch.exp(log_ratio_a), 1.0 - eps, 1.0 + eps)
                ratio_b = torch.clamp(torch.exp(log_ratio_b), 1.0 - eps, 1.0 + eps)
                log_ratio_a = torch.log(ratio_a)
                log_ratio_b = torch.log(ratio_b)

            # Build logits per pair according to preference
            # pref=1 means A preferred; pref=0 means B preferred
            pref = torch.tensor([bp["pref"] for bp in batch_pairs], device=device, dtype=torch.float32)
            # Select per pair: d = (log_ratio_pref - log_ratio_rej)
            d = pref * (log_ratio_a - log_ratio_b) + (1.0 - pref) * (log_ratio_b - log_ratio_a)
            logits = self.config.beta * d

            losses.append(-F.logsigmoid(logits).mean())
            accuracies.append((logits > 0).float().mean())

        total_loss = torch.stack(losses).mean()
        accuracy = torch.stack(accuracies).mean()
        return {"total_loss": total_loss, "d3po_loss": total_loss, "accuracy": accuracy}
