from typing import Dict, List, Optional
import torch
import torch.nn.functional as F

from algorithms.comat.config import CoMatConfig
from algorithms.base import BaseTrainer
from registry import register_algo


@register_algo("comat")
class CoMatTrainer(BaseTrainer):
    """CoMat trainer aligned with the original methodology.

    - Uses a differentiable caption reward (BLIP) to compute loss = -reward
    - Selects K training timesteps uniformly each step (if k_steps > 0)
    - Backpropagates through only those steps via per-step grad enabling
    """

    ConfigClass = CoMatConfig

    def __init__(self, config: CoMatConfig, policy, reference_policy=None, prompt_fn=None, reward_fn=None, callbacks=None):
        super().__init__(config, policy, reference_policy, prompt_fn, reward_fn, callbacks)
        self.config: CoMatConfig = config

        # Init BLIP caption model and tokenizer
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor
        except Exception as e:
            raise ImportError(
                "CoMat requires transformers (BLIP) to compute caption reward. Install transformers."
            ) from e

        self.blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        ).to(self.device)
        # Freeze caption model parameters; we only need gradients through images
        for p in self.blip_model.parameters():
            p.requires_grad = False
        self.blip_model.eval()

        # Use processor solely for tokenizer and pad token id; we will supply pixel_values ourselves
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        self.prompt_prefix = "a photography of"
        self.prompt_prefix_len = len(self.blip_processor.tokenizer(self.prompt_prefix).input_ids) - 1

        # Normalization to match CLIP/BLIP preprocessing
        self.norm_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        self.norm_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
        self.target_size = 384

    def _random_near_full_crop(self, images: torch.Tensor) -> torch.Tensor:
        # Follow original logic: near full-size random crop
        B, C, H, W = images.shape
        base = min(H, W)
        offset_range = max(1, base // 224)
        size = base - offset_range
        if size <= 0:
            return images
        ox = 0 if (base - size) <= 0 else int(torch.randint(0, base - size + 1, (1,)).item())
        oy = 0 if (base - size) <= 0 else int(torch.randint(0, base - size + 1, (1,)).item())
        # center-crop into square region based on min dimension window
        x0 = ox
        y0 = oy
        x1 = x0 + size
        y1 = y0 + size
        x1 = min(x1, H)
        y1 = min(y1, W)
        x0 = max(0, x1 - size)
        y0 = max(0, y1 - size)
        return images[:, :, x0:x1, y0:y1]

    def _blip_reward(self, images: torch.Tensor, prompts: List[str]) -> torch.Tensor:
        # images: [B,3,H,W] in [0,1]
        x = images.clamp(0.0, 1.0)
        # resize to 384x384 via bilinear, differentiable
        x = F.interpolate(x, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False)
        x = (x - self.norm_mean) / self.norm_std

        texts = [f"{self.prompt_prefix} {p.lower()}" for p in prompts]
        tok = self.blip_processor.tokenizer(
            text=texts, padding="longest", truncation=True, return_tensors="pt"
        )
        tok = {k: v.to(self.device) for k, v in tok.items()}

        labels = tok["input_ids"].clone()
        pad_id = self.blip_processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100
        labels[:, : self.prompt_prefix_len] = -100

        with torch.autocast(device_type="cuda", enabled=(self.device.type == "cuda")):
            outputs = self.blip_model(
                pixel_values=x,
                input_ids=tok["input_ids"],
                attention_mask=tok.get("attention_mask", None),
                labels=labels,
            )
            # reward = -loss; use scalar batch loss like original
            reward = -outputs.loss
        # Return reward tensor (scalar); training uses mean over batch
        return reward if isinstance(reward, torch.Tensor) else torch.tensor(reward, device=self.device)

    def _select_training_indices(self, total_steps: int, K: int) -> List[int]:
        if K <= 0 or K >= total_steps:
            return list(range(total_steps))
        interval = max(1, total_steps // K)
        max_start = max(0, total_steps - interval * (K - 1) - 1)
        start = int(torch.randint(0, max_start + 1, (1,)).item())
        return list(range(start, total_steps, interval))

    def train_step(self, step: int) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        prompts = self.prompt_fn(self.config.batch_size)

        # Choose training timesteps (indices over [0..T-1]) if K specified
        train_indices: Optional[List[int]] = None
        K = int(getattr(self.config, "k_steps", 0) or 0)
        if K > 0:
            train_indices = self._select_training_indices(int(self.config.num_inference_steps), K)

        # Generate with per-step grad selection
        images, _ = self.policy.generate(
            prompts=prompts,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.height,
            width=self.config.width,
            return_traces=False,
            requires_grad=True,
            grad_last_n=max(0, int(self.config.grad_last_n)),
            train_indices=train_indices,
        )

        # Apply near-full random crop like the reference prior to caption scoring
        images_c = self._random_near_full_crop(images)
        reward = self._blip_reward(images_c, prompts)
        loss = -reward.mean()

        self.optimizer.zero_grad()
        loss.backward()
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.policy.get_trainable_params(),
                self.config.max_grad_norm,
            )
        self.optimizer.step()

        metrics["comat_loss"] = float(loss.detach().item())
        metrics["comat_reward"] = float((-loss).detach().item())
        if train_indices is not None:
            metrics["k_steps"] = len(train_indices)
        return metrics
