from algorithms.d3po.config import D3POConfig
from algorithms.base import BaseTrainer
from registry import register_algo
from typing import Dict, Any, List
import torch
import torch.nn.functional as F


@register_algo("raft")
class RAFTTrainer(BaseTrainer):
    """RAFT: Rank k candidates by reward, fine-tune on top responses via diffusion MSE."""

    ConfigClass = D3POConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.reward_fn is None:
            raise RuntimeError("RAFT requires a reward function to rank candidates.")

    def _score_candidates(
        self,
        prompts: List[str],
        k: int,
    ) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        with torch.no_grad():
            for _ in range(k):
                images, traces = self.policy.generate(
                    prompts=prompts,
                    num_inference_steps=self.config.num_inference_steps,
                    guidance_scale=self.config.guidance_scale,
                    height=self.config.height,
                    width=self.config.width,
                    return_traces=True,
                    requires_grad=False,
                )
                rewards = self.reward_fn(images, prompts)
                if torch.is_tensor(rewards):
                    rewards_list = rewards.detach().cpu().tolist()
                else:
                    rewards_list = [float(r) for r in rewards]
                candidates.append({"images": images, "rewards": rewards_list})
        return {"candidates": candidates}

    def _select_top_indices(
        self,
        candidates: List[Dict[str, Any]],
        top_m: int,
    ) -> List[List[int]]:
        k = len(candidates)
        num_prompts = len(candidates[0]["rewards"]) if candidates else 0
        top_indices: List[List[int]] = []
        for i in range(num_prompts):
            idx_scores = [(idx, candidates[idx]["rewards"][i]) for idx in range(k)]
            idx_scores.sort(key=lambda x: x[1], reverse=True)
            chosen = [idx for idx, _ in idx_scores[:top_m]]
            top_indices.append(chosen)
        return top_indices

    def _gather_selected(
        self,
        prompts: List[str],
        candidates: List[Dict[str, Any]],
        top_indices_per_prompt: List[List[int]],
    ):
        selected_images: List[torch.Tensor] = []
        selected_prompts: List[str] = []
        selected_rewards: List[float] = []

        for prompt_idx, prompt in enumerate(prompts):
            chosen = top_indices_per_prompt[prompt_idx]
            for cand_idx in chosen:
                img = candidates[cand_idx]["images"][prompt_idx].unsqueeze(0)
                selected_images.append(img)
                selected_prompts.append(prompt)
                selected_rewards.append(float(candidates[cand_idx]["rewards"][prompt_idx]))

        if not selected_images:
            return None, None, []

        batch_images = torch.cat(selected_images, dim=0)
        return batch_images, selected_prompts, selected_rewards

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}

        prompts = self.prompt_fn(self.config.batch_size)
        k = max(1, getattr(self.config, "k_candidates", 4))
        top_m = max(1, min(getattr(self.config, "top_m", 1), k))

        scoring = self._score_candidates(prompts, k)
        candidates = scoring["candidates"]
        if not candidates:
            return {"raft_skipped": 1.0}

        top_indices_per_prompt = self._select_top_indices(candidates, top_m)
        images_tensor, selected_prompts, selected_rewards = self._gather_selected(
            prompts,
            candidates,
            top_indices_per_prompt,
        )

        if images_tensor is None or len(selected_prompts) == 0:
            return {"raft_skipped": 1.0}

        params = self.policy.get_trainable_params()
        if not params:
            raise RuntimeError("Policy has no trainable parameters for optimization.")
        first_param = params[0]
        policy_device = first_param.device
        weight_dtype = first_param.dtype
        images_tensor = images_tensor.to(policy_device, dtype=self.policy.dtype)

        latents = self.policy._encode_images(images_tensor, sample=False).to(dtype=weight_dtype)
        noise = torch.randn_like(latents)

        scheduler = self.policy.pipeline.scheduler
        num_train_timesteps = getattr(scheduler.config, "num_train_timesteps", 1000)
        timesteps = torch.randint(
            0,
            num_train_timesteps,
            (latents.shape[0],),
            device=latents.device,
            dtype=torch.long,
        )
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        prompt_embeds_full = self.policy._encode_prompts(selected_prompts)
        cond_embeds = prompt_embeds_full[len(selected_prompts):].to(device=policy_device, dtype=weight_dtype)

        model_pred = self.policy.unet(
            noisy_latents.to(dtype=weight_dtype),
            timesteps,
            encoder_hidden_states=cond_embeds,
        ).sample

        prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
        if prediction_type == "epsilon":
            target = noise
        elif prediction_type == "v_prediction":
            target = scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unsupported prediction type '{prediction_type}' for RAFT training.")

        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics["raft_loss"] = float(loss.detach().item())
        if selected_rewards:
            metrics["raft_reward_mean"] = float(sum(selected_rewards) / len(selected_rewards))
        metrics["raft_selected"] = float(len(selected_prompts))
        return metrics
