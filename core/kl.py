"""KL divergence utilities and controllers with correct mathematical formulation."""

from typing import Optional, Union, List, Dict
import numpy as np
import warnings

# Handle optional dependencies
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    F = None
    warnings.warn(
        "PyTorch not installed. KL divergence computation will be limited. "
        "Install with: pip install torch",
        ImportWarning
    )


class KLController:
    """Adaptive KL controller for balancing exploration and exploitation."""

    def __init__(
        self,
        init_kl_coeff: float = 0.01,
        target_kl: float = 0.1,
        horizon: int = 10000,
        adaptation_rate: float = 1.01,
    ):
        """Initialize KL controller.

        Args:
            init_kl_coeff: Initial KL coefficient
            target_kl: Target KL divergence
            horizon: Horizon for exponential decay
            adaptation_rate: Rate of adaptation for adaptive controller
        """
        self.init_kl_coeff = init_kl_coeff
        self.target_kl = target_kl
        self.horizon = horizon
        self.adaptation_rate = adaptation_rate

        self.kl_coeff = init_kl_coeff
        self.history = []

    def update(self, current_kl: float) -> float:
        """Update KL coefficient based on current KL divergence.

        Args:
            current_kl: Current KL divergence

        Returns:
            Updated KL coefficient
        """
        self.history.append(current_kl)

        # Adaptive update
        if current_kl > self.target_kl * 1.5:
            # KL too high, increase coefficient
            self.kl_coeff *= self.adaptation_rate
        elif current_kl < self.target_kl * 0.5:
            # KL too low, decrease coefficient
            self.kl_coeff /= self.adaptation_rate

        # Clamp to reasonable range
        self.kl_coeff = max(0.0001, min(1.0, self.kl_coeff))

        return self.kl_coeff

    def get_coefficient(self, step: Optional[int] = None) -> float:
        """Get current KL coefficient.

        Args:
            step: Optional step for scheduled decay

        Returns:
            KL coefficient
        """
        if step is not None:
            # Exponential decay schedule
            decay_factor = 1.0 - (step / self.horizon)
            return self.init_kl_coeff * max(0.1, decay_factor)

        return self.kl_coeff


def compute_kl_divergence(
    policy_log_probs: Union['torch.Tensor', List['torch.Tensor'], np.ndarray, List[np.ndarray]],
    reference_log_probs: Union['torch.Tensor', List['torch.Tensor'], np.ndarray, List[np.ndarray]],
    per_step: bool = False,
    detach_reference: bool = True,
    return_mean: Optional[bool] = None,
) -> 'torch.Tensor':
    """Compute KL divergence between policy and reference distributions.

    Computes KL(policy || reference) using the proper formula:
    For continuous distributions with Gaussian assumption:
        KL(P||Q) = E_P[log(P/Q)] = E_P[log P - log Q]

    For diffusion models, we typically work with log probabilities
    and compute: mean(log_policy - log_reference)

    Args:
        policy_log_probs: Log probabilities from policy
        reference_log_probs: Log probabilities from reference
        per_step: Whether to return per-step KL
        detach_reference: Whether to detach reference log probs
        return_mean: Whether to return mean KL (scalar) or per-sample KL

    Returns:
        KL divergence (scalar if return_mean=True, otherwise per-sample)
    """
    # Check if we're working with numpy arrays
    is_numpy = isinstance(policy_log_probs, np.ndarray) or (
        isinstance(policy_log_probs, list) and
        len(policy_log_probs) > 0 and
        isinstance(policy_log_probs[0], np.ndarray)
    )

    if not TORCH_AVAILABLE or is_numpy:
        # Numpy implementation
        if isinstance(policy_log_probs, list):
            policy_log_probs = np.stack(policy_log_probs)
        if isinstance(reference_log_probs, list):
            reference_log_probs = np.stack(reference_log_probs)

        # If inputs are 1D distributions, compute exact categorical KL
        if policy_log_probs.ndim == 1 and reference_log_probs.ndim == 1:
            p = np.exp(policy_log_probs)
            q = np.exp(reference_log_probs)
            p = p / (p.sum() + 1e-12)
            q = q / (q.sum() + 1e-12)
            return float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))

        # Otherwise treat as sample-based logs; compute differences
        log_ratio = policy_log_probs - reference_log_probs
        if per_step:
            return log_ratio
        # If 2D (T, B), return per-sample vector by default
        if log_ratio.ndim > 1:
            kl_per_sample = log_ratio.mean(axis=0)
            if return_mean is True:
                return float(kl_per_sample.mean())
            return kl_per_sample
        # 1D fallback: scalar
        return float(log_ratio.mean())

    # PyTorch implementation
    if isinstance(policy_log_probs, list):
        policy_log_probs = torch.stack(policy_log_probs)
    if isinstance(reference_log_probs, list):
        reference_log_probs = torch.stack(reference_log_probs)

    if detach_reference:
        reference_log_probs = reference_log_probs.detach()

    # If inputs are 1D distributions, compute categorical KL exactly
    if policy_log_probs.dim() == 1 and reference_log_probs.dim() == 1:
        p = torch.exp(policy_log_probs)
        q = torch.exp(reference_log_probs)
        p = p / (torch.sum(p) + 1e-12)
        q = q / (torch.sum(q) + 1e-12)
        return torch.sum(p * (torch.log(p + 1e-12) - torch.log(q + 1e-12)))

    # Otherwise treat as sample-based logs; compute log ratio integrand
    log_ratio = policy_log_probs - reference_log_probs

    # For proper KL divergence of Gaussian distributions:
    # We need to ensure we're computing the expectation correctly
    # In practice, for RLHF with diffusion models, we use:
    # KL = mean(log_policy - log_reference) over the trajectory

    if per_step:
        # Return per-step KL values
        return log_ratio
    else:
        # Sum over trajectory dimension (if exists)
        if len(log_ratio.shape) > 1:
            # Shape is (trajectory_length, batch_size) or similar
            kl_per_sample = log_ratio.mean(dim=0)  # Average over trajectory
        else:
            # Shape is (batch_size,) - already reduced
            kl_per_sample = log_ratio

        # Default behavior: if 2D inputs were given earlier, return per-sample vector.
        # If user forces return_mean=True, return scalar.
        if return_mean is True:
            return kl_per_sample.mean()
        return kl_per_sample


def compute_kl_penalty(
    kl_divergence: torch.Tensor,
    kl_coeff: float,
    penalty_type: str = "linear",
    clamp_max: Optional[float] = None,
) -> torch.Tensor:
    """Compute KL penalty for loss function.

    Args:
        kl_divergence: KL divergence values
        kl_coeff: KL coefficient
        penalty_type: Type of penalty (linear, quadratic, exponential)
        clamp_max: Optional maximum value to clamp KL divergence

    Returns:
        KL penalty
    """
    # Optionally clamp KL divergence to prevent explosion
    if clamp_max is not None:
        kl_divergence = torch.clamp(kl_divergence, max=clamp_max)

    if penalty_type == "linear":
        penalty = kl_coeff * kl_divergence
    elif penalty_type == "quadratic":
        penalty = kl_coeff * (kl_divergence ** 2)
    elif penalty_type == "exponential":
        # Exponential penalty for large KL values
        penalty = kl_coeff * (torch.exp(kl_divergence) - 1)
    elif penalty_type == "hinge":
        # Hinge loss: only penalize if KL exceeds threshold
        threshold = 0.1  # Can be parameterized
        penalty = kl_coeff * torch.relu(kl_divergence - threshold)
    else:
        raise ValueError(f"Unknown penalty type: {penalty_type}")

    return penalty


def compute_reverse_kl_divergence(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    policy_probs: Optional[torch.Tensor] = None,
    reference_probs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute reverse KL divergence KL(reference || policy).

    Args:
        policy_log_probs: Log probabilities from policy
        reference_log_probs: Log probabilities from reference
        policy_probs: Optional probabilities from policy
        reference_probs: Optional probabilities from reference

    Returns:
        Reverse KL divergence
    """
    # Reverse KL: KL(Q||P) = E_Q[log(Q/P)] = E_Q[log Q - log P]
    # This requires probabilities from the reference distribution

    if reference_probs is None:
        # Approximate using log probs
        reference_probs = torch.exp(reference_log_probs)

    # Compute reverse KL
    reverse_kl = reference_probs * (reference_log_probs - policy_log_probs)

    return reverse_kl.sum()


def compute_js_divergence(
    policy_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute Jensen-Shannon divergence (symmetric KL).

    JS(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
    where M = 0.5 * (P + Q)

    Args:
        policy_log_probs: Log probabilities from policy
        reference_log_probs: Log probabilities from reference

    Returns:
        JS divergence
    """
    # Convert to probabilities
    policy_probs = torch.exp(policy_log_probs)
    reference_probs = torch.exp(reference_log_probs)

    # Compute mixture
    mixture_probs = 0.5 * (policy_probs + reference_probs)
    mixture_log_probs = torch.log(mixture_probs + 1e-10)

    # Compute KL divergences
    kl_p_m = compute_kl_divergence(policy_log_probs, mixture_log_probs)
    kl_r_m = compute_kl_divergence(reference_log_probs, mixture_log_probs)

    # JS divergence
    js_div = 0.5 * (kl_p_m + kl_r_m)

    return js_div


def compute_trajectory_kl(
    policy_traces: Dict,
    reference_traces: Dict,
    reduction: str = "mean",
    use_gaussian_kl: bool = True,
) -> 'torch.Tensor':
    """Compute KL divergence over entire denoising trajectory.

    Args:
        policy_traces: Traces from policy
        reference_traces: Traces from reference
        reduction: Reduction method (mean, sum, none)
        use_gaussian_kl: Whether to use Gaussian KL approximation

    Returns:
        Trajectory KL divergence
    """
    # Check for required keys
    if "latents" not in policy_traces or "latents" not in reference_traces:
        raise ValueError("Traces must contain latents")

    policy_latents = torch.stack(policy_traces["latents"])  # [T, B, C, H, W]
    reference_latents = torch.stack(reference_traces["latents"])  # [T, B, C, H, W]

    if use_gaussian_kl:
        # Prefer exact diagonal-Gaussian KL if posterior means/vars are present
        has_exact = (
            "posterior_means" in policy_traces and "posterior_vars" in policy_traces and
            "posterior_means" in reference_traces and "posterior_vars" in reference_traces
        )

        if has_exact:
            p_means = policy_traces["posterior_means"]
            p_vars = policy_traces["posterior_vars"]
            r_means = reference_traces["posterior_means"]
            r_vars = reference_traces["posterior_vars"]

            per_step = []
            for mu_p, var_p, mu_r, var_r in zip(p_means, p_vars, r_means, r_vars):
                # Broadcast variances to mean shape
                if var_p.shape != mu_p.shape:
                    var_p = var_p.expand_as(mu_p)
                if var_r.shape != mu_r.shape:
                    var_r = var_r.expand_as(mu_r)

                # KL(N_p || N_r) with diagonal covariances
                # 0.5 * sum[ log(σ_r^2/σ_p^2) + (σ_p^2 + (μ_p-μ_r)^2)/σ_r^2 - 1 ]
                log_ratio = torch.log((var_r + 1e-12) / (var_p + 1e-12))
                quad = (var_p + (mu_p - mu_r) ** 2) / (var_r + 1e-12)
                elem = 0.5 * (log_ratio + quad - 1.0)
                kl_b = elem.view(elem.shape[0], -1).sum(dim=1)  # (B,)
                per_step.append(kl_b)

            kl_per_step = torch.stack(per_step)  # (T, B)

        else:
            # Fallback L2 proxy (unit variance assumption)
            diff = policy_latents - reference_latents
            kl_per_step = 0.5 * (diff ** 2).view(diff.shape[0], diff.shape[1], -1).sum(dim=-1)

    else:
        # Use log probability based KL if available
        if "log_probs" in policy_traces and "log_probs" in reference_traces:
            policy_log_probs = torch.stack(policy_traces["log_probs"])
            reference_log_probs = torch.stack(reference_traces["log_probs"])
            kl_per_step = compute_kl_divergence(
                policy_log_probs,
                reference_log_probs,
                per_step=True
            )
        else:
            # Fallback to L2 distance
            diff = policy_latents - reference_latents
            kl_per_step = 0.5 * (diff ** 2).view(diff.shape[0], diff.shape[1], -1).sum(dim=-1)

    # Apply reduction
    if reduction == "mean":
        return kl_per_step.mean()
    elif reduction == "sum":
        return kl_per_step.sum()
    elif reduction == "none":
        return kl_per_step
    else:
        raise ValueError(f"Unknown reduction: {reduction}")


def estimate_kl_with_samples(
    policy_samples: torch.Tensor,
    reference_samples: torch.Tensor,
    method: str = "nce",
) -> torch.Tensor:
    """Estimate KL divergence using samples (for implicit distributions).

    Args:
        policy_samples: Samples from policy distribution
        reference_samples: Samples from reference distribution
        method: Estimation method (nce, ratio, kde)

    Returns:
        Estimated KL divergence
    """
    if method == "nce":
        # Noise Contrastive Estimation based KL estimation
        # Train a classifier to distinguish policy from reference
        batch_size = policy_samples.shape[0]

        # Create labels
        policy_labels = torch.ones(batch_size, 1, device=policy_samples.device)
        reference_labels = torch.zeros(batch_size, 1, device=reference_samples.device)

        # Simple linear classifier
        features_dim = policy_samples.view(batch_size, -1).shape[1]
        classifier = nn.Linear(features_dim, 1).to(policy_samples.device)

        # Train classifier (simplified - in practice use more iterations)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=0.01)
        for _ in range(10):
            # Forward pass
            policy_logits = classifier(policy_samples.view(batch_size, -1))
            reference_logits = classifier(reference_samples.view(batch_size, -1))

            # Binary cross entropy loss
            loss = (
                F.binary_cross_entropy_with_logits(policy_logits, policy_labels) +
                F.binary_cross_entropy_with_logits(reference_logits, reference_labels)
            ) / 2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Estimate KL using classifier outputs
        with torch.no_grad():
            policy_logits = classifier(policy_samples.view(batch_size, -1))
            log_ratio = policy_logits  # log(p/q) approximation

        kl_estimate = log_ratio.mean()

    elif method == "ratio":
        # Direct ratio estimation
        # Simplified version - in practice use density ratio estimation
        kl_estimate = torch.tensor(0.0)  # Placeholder

    elif method == "kde":
        # Kernel Density Estimation
        # Would require scipy or similar for full implementation
        kl_estimate = torch.tensor(0.0)  # Placeholder

    else:
        raise ValueError(f"Unknown method: {method}")

    return kl_estimate


class AdaptiveKLController(KLController):
    """Adaptive KL controller with multiple strategies."""

    def __init__(
        self,
        init_kl_coeff: float = 0.01,
        target_kl: float = 0.1,
        strategy: str = "adaptive",  # adaptive, linear_decay, cosine_decay, constant
        **kwargs,
    ):
        """Initialize adaptive KL controller.

        Args:
            init_kl_coeff: Initial KL coefficient
            target_kl: Target KL divergence
            strategy: Control strategy
            **kwargs: Additional strategy-specific arguments
        """
        super().__init__(init_kl_coeff, target_kl, **kwargs)
        self.strategy = strategy
        self.total_steps = kwargs.get("total_steps", 10000)
        self.warmup_steps = kwargs.get("warmup_steps", 1000)
        self.min_kl_coeff = kwargs.get("min_kl_coeff", 0.0001)
        self.max_kl_coeff = kwargs.get("max_kl_coeff", 1.0)
        self.decay_rate = kwargs.get("decay_rate", 0.999)

    def get_coefficient(self, step: int) -> float:
        """Get KL coefficient based on strategy.

        Args:
            step: Current training step

        Returns:
            KL coefficient
        """
        if self.strategy == "constant":
            return self.init_kl_coeff

        elif self.strategy == "linear_decay":
            if step < self.warmup_steps:
                return self.init_kl_coeff
            decay_steps = self.total_steps - self.warmup_steps
            current_step = step - self.warmup_steps
            decay_factor = 1.0 - (current_step / decay_steps)
            coeff = self.init_kl_coeff * max(0.1, decay_factor)

        elif self.strategy == "cosine_decay":
            if step < self.warmup_steps:
                return self.init_kl_coeff
            current_step = step - self.warmup_steps
            decay_steps = self.total_steps - self.warmup_steps
            cosine_decay = 0.5 * (1 + np.cos(np.pi * current_step / decay_steps))
            coeff = self.init_kl_coeff * (0.1 + 0.9 * cosine_decay)

        elif self.strategy == "adaptive":
            coeff = self.kl_coeff

        elif self.strategy == "exponential_decay":
            coeff = self.init_kl_coeff * (self.decay_rate ** step)

        else:
            coeff = super().get_coefficient(step)

        # Clamp to valid range
        return max(self.min_kl_coeff, min(self.max_kl_coeff, coeff))

    def reset(self):
        """Reset the controller state."""
        self.kl_coeff = self.init_kl_coeff
        self.history = []
