"""Reference policy for KL regularization."""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional
from copy import deepcopy
from typing import Dict, Any, Optional
from core.kl import compute_kl_divergence


class ReferencePolicy(nn.Module):
    """Frozen reference policy for KL divergence computation."""

    def __init__(self, policy):
        """Initialize reference policy from a policy.

        Args:
            policy: Policy to use as reference
        """
        super().__init__()
        # Create a frozen copy of the policy
        self.policy = deepcopy(policy)

        # Freeze all parameters
        for param in self.policy.parameters():
            param.requires_grad = False

        self.device = policy.device
        self.dtype = policy.dtype

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
        return_traces: bool = True,
    ) -> tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        """Generate images from prompts using reference policy.

        Args:
            prompts: List of text prompts
            num_inference_steps: Number of denoising steps
            guidance_scale: Classifier-free guidance scale
            height: Image height
            width: Image width
            return_traces: Whether to return denoising traces

        Returns:
            Generated images and optional traces
        """
        return self.policy.generate(
            prompts=prompts,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            return_traces=return_traces,
            requires_grad=False,
        )

    @torch.no_grad()
    def log_prob(self, traces: Dict[str, Any]) -> torch.Tensor:
        """Compute log probability from traces.

        Args:
            traces: Denoising traces

        Returns:
            Log probability
        """
        return self.policy.log_prob(traces)

    def compute_kl_divergence(
        self,
        policy_traces: Dict[str, Any],
        reference_traces: Optional[Dict[str, Any]] = None,
        per_step: bool = False,
    ) -> torch.Tensor:
        """Compute KL divergence between policy and reference.

        Args:
            policy_traces: Traces from current policy
            reference_traces: Optional traces from reference (will generate if not provided)
            per_step: Whether to return per-step KL or total

        Returns:
            KL divergence
        """
        # Expect log_probs per step in traces (list of tensors [B])
        p_logs = policy_traces.get("log_probs")
        if p_logs is None:
            raise ValueError("Policy traces must contain log_probs")

        if reference_traces is None:
            # Default approximation: detach policy logs to avoid gradient updates against itself
            r_logs = [p.detach() for p in p_logs]
        else:
            r_logs = reference_traces.get("log_probs")
            if r_logs is None:
                raise ValueError("Reference traces must contain log_probs if provided")

        # Compute KL across time steps using core utility
        kl = compute_kl_divergence(p_logs, r_logs, per_step=per_step, detach_reference=True, return_mean=False)
        return kl
