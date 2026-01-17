from algorithms.common.dpo_style import DPOStyleTrainer
from algorithms.dfusion.config import DFusionConfig
from registry import register_algo
from typing import Dict, Any, List
import torch
import torch.nn.functional as F


@register_algo("dfusion")
class DFusionTrainer(DPOStyleTrainer):
    """D-Fusion-inspired trainer: consistency-weighted DPO.

    Instead of implementing attention fusion, we approximate "visual
    consistency" by computing per-step proximity between preferred and
    rejected trajectories and weighting the DPO loss accordingly.
    """

    ConfigClass = DFusionConfig

    def _compute_dpo_loss(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Use stored paired trajectories from buffer to preserve visual consistency
        # and share-noise sampling performed during collection.
        # prompts left for potential future use (e.g., prompt-conditional weighting)
        # prompts = [item["prompt"] for item in batch]
        preferred_traces_list = [item["preferred"] for item in batch]
        rejected_traces_list = [item["rejected"] for item in batch]

        # Stack per-step logs across batch: expect traces["log_probs"] as list[T] of tensors [B]
        # Compose synthetic traces dicts with lists per step
        def collate_steps(traces_list: List[Dict[str, Any]]) -> Dict[str, Any]:
            keys = traces_list[0].keys()
            out: Dict[str, Any] = {}
            for k in keys:
                vals = [tr[k] for tr in traces_list]
                if isinstance(vals[0], list):
                    # list over steps; concatenate across batch for each step
                    out[k] = [torch.cat([v[i] for v in vals], dim=0) for i in range(len(vals[0]))]
                else:
                    out[k] = torch.cat(vals, dim=0) if torch.is_tensor(vals[0]) else vals
            return out

        preferred_traces = collate_steps(preferred_traces_list)
        rejected_traces = collate_steps(rejected_traces_list)

        p_logs = preferred_traces.get("log_probs", [])
        r_logs = rejected_traces.get("log_probs", [])

        # Consistency estimate per step: smaller distance -> higher weight
        with torch.no_grad():
            use_pm = bool(getattr(self.config, 'use_posterior_means', True))
            # Build list of per-step distances [T_steps x B]
            dist_steps: List[torch.Tensor] = []
            key = "posterior_means" if (use_pm and "posterior_means" in preferred_traces and "posterior_means" in rejected_traces) else "latents"
            for p_t, r_t in zip(preferred_traces[key], rejected_traces[key]):
                # L2 norm per sample
                d = (p_t - r_t).view(p_t.shape[0], -1).norm(dim=1)  # [B]
                dist_steps.append(d)

            # Convert distances to consistency weights per step [T x B]
            weights_steps: List[torch.Tensor] = []
            per_step_norm = bool(getattr(self.config, 'per_step_normalize', True))
            w_min = float(getattr(self.config, 'weight_min', 0.1))
            w_max = float(getattr(self.config, 'weight_max', 1.0))
            pwr = float(getattr(self.config, 'consistency_power', 1.0))

            for d in dist_steps:
                if per_step_norm and d.numel() > 0:
                    dmin = d.min()
                    dmax = d.max()
                    # Normalize distance to [0,1]; higher d -> lower consistency
                    d_norm = (d - dmin) / (dmax - dmin + 1e-8)
                else:
                    # Scale by mean to avoid blow-ups
                    d_norm = d / (d.mean() + 1e-8)
                    d_norm = torch.clamp(d_norm, 0.0, 2.0)
                cons = 1.0 - d_norm  # higher is better (more consistent)
                cons = torch.clamp(cons, 0.0, 1.0)
                if pwr != 1.0:
                    cons = cons.pow(pwr)
                cons = cons * (w_max - w_min) + w_min
                weights_steps.append(cons)  # [B]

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
        beta = getattr(self.config, 'beta', 0.1)
        for idx, (p_step, r_step, rp_step, rr_step) in enumerate(zip(p_logs, r_logs, ref_p_steps, ref_r_steps)):
            logits = beta * ((p_step - r_step) - (rp_step - rr_step) if torch.is_tensor(rp_step) else (p_step - r_step))
            w = weights_steps[idx] if idx < len(weights_steps) else weights_steps[-1]
            step_losses.append((-F.logsigmoid(logits) * w).mean())

        total_loss = torch.stack(step_losses).mean()
        # Aggregate metrics
        with torch.no_grad():
            mean_weight = torch.stack([w.mean() for w in weights_steps]).mean() if len(weights_steps) > 0 else torch.tensor(1.0)
        return {"total_loss": total_loss, "dfusion_loss": float(total_loss.detach().item()), "mean_weight": float(mean_weight.item())}
