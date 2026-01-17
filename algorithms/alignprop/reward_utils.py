"""Utility modules for AlignProp differentiable reward functions."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.transforms.functional as VF
    import torchvision.transforms as T
    _TORCHVISION_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    VF = None
    T = None
    _TORCHVISION_AVAILABLE = False


class _AestheticMLP(nn.Module):
    """MLP head used by the original AlignProp aesthetic scorer."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, embed: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.layers(embed)


class AestheticScorer(nn.Module):
    """Differentiable aesthetic scorer mirroring AlignProp implementation."""

    def __init__(
        self,
        device: torch.device,
        weights_path: Path,
        torch_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        try:
            from transformers import CLIPModel  # Local import to keep dependency optional
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "transformers is required for AlignProp aesthetic reward. "
                "Install with `pip install transformers`."
            ) from exc

        if not _TORCHVISION_AVAILABLE:  # pragma: no cover - optional dependency
            raise ImportError(
                "torchvision is required for AlignProp aesthetic reward. "
                "Install with `pip install torchvision`."
            )

        if not weights_path.exists():
            raise FileNotFoundError(
                f"Aesthetic MLP weights not found at {weights_path}. "
                "Provide `aesthetic_weights_path` in the config pointing to "
                "the AlignProp checkpoint (sac+logos+ava1-l14-linearMSE.pth)."
            )

        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        self.clip = self.clip.to(device, dtype=torch_dtype)
        # We only need gradients w.r.t. inputs, not the parameters
        self.clip.requires_grad_(False)

        self.mlp = _AestheticMLP().to(device, dtype=torch_dtype)
        state_dict = torch.load(weights_path, map_location="cpu")
        self.mlp.load_state_dict(state_dict)
        self.mlp.requires_grad_(False)

        self.normalize = T.Normalize(  # type: ignore[arg-type]
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        )
        self.target_size = 224
        self.torch_dtype = torch_dtype
        self.device = device

    def forward(
        self,
        images: torch.Tensor,
        prompts: Optional[List[str]] = None,
        aesthetic_target: Optional[float] = None,
        grad_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if images.dim() != 4:
            raise ValueError("Images must be a 4D tensor with shape [B, C, H, W]")

        x = images.to(self.device, dtype=self.torch_dtype)
        x = x.clamp(0.0, 1.0)

        if x.shape[-1] != self.target_size or x.shape[-2] != self.target_size:
            x = VF.resize(x, [self.target_size, self.target_size], antialias=True)  # type: ignore[arg-type]
        x = self.normalize(x)

        embed = self.clip.get_image_features(pixel_values=x)
        embed = F.normalize(embed, dim=-1)
        scores = self.mlp(embed).squeeze(-1)

        if aesthetic_target is None:
            loss = -scores
        else:
            target_tensor = torch.tensor(
                aesthetic_target, device=scores.device, dtype=scores.dtype
            )
            loss = torch.abs(scores - target_tensor)

        return loss * grad_scale, scores


class HPSLoss(nn.Module):
    """Differentiable HPSv2 loss mirroring AlignProp logic."""

    def __init__(
        self,
        device: torch.device,
        torch_dtype: torch.dtype,
        model_name: str,
        pretrained: str,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        if not _TORCHVISION_AVAILABLE:  # pragma: no cover - optional dependency
            raise ImportError(
                "torchvision is required for AlignProp HPS reward. "
                "Install with `pip install torchvision`."
            )

        try:
            import hpsv2  # type: ignore
            from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "hpsv2 with open_clip is required for reward_type='hps'. "
                "Install with `pip install hpsv2`."
            ) from exc

        self.model, _, _ = create_model_and_transforms(
            model_name,
            pretrained,
            precision=torch_dtype,
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )
        self.model.eval()
        self.model = self.model.to(device, dtype=torch_dtype)
        self.tokenizer = get_tokenizer(model_name)

        # Trigger download of default checkpoint if not provided
        if checkpoint_path is None:
            home_cache = Path.home() / ".cache" / "hpsv2"
            home_cache.mkdir(parents=True, exist_ok=True)
            checkpoint_path = home_cache / "HPS_v2_compressed.pt"

        if not checkpoint_path.exists():
            # Force download via the hpsv2 helper to mimic original behaviour
            hpsv2.score([], "")  # type: ignore[attr-defined]
            if not checkpoint_path.exists():  # pragma: no cover - network side effect
                raise FileNotFoundError(
                    f"HPS checkpoint not found at {checkpoint_path}. "
                    "Ensure hpsv2 assets are downloaded or set `hps_checkpoint_path`."
                )

        state_dict = torch.load(checkpoint_path, map_location=device)
        model_state = state_dict.get("state_dict", state_dict)
        self.model.load_state_dict(model_state, strict=True)

        self.normalize = T.Normalize(  # type: ignore[arg-type]
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        )
        self.target_size = 224
        self.device = device
        self.torch_dtype = torch_dtype

    def forward(
        self,
        images: torch.Tensor,
        prompts: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(prompts) != images.shape[0]:
            raise ValueError("Number of prompts must match batch size for HPS loss.")

        x = images.to(self.device, dtype=self.torch_dtype)
        x = x.clamp(0.0, 1.0)
        if x.shape[-1] != self.target_size or x.shape[-2] != self.target_size:
            x = VF.resize(x, [self.target_size, self.target_size], antialias=True)  # type: ignore[arg-type]
        x = self.normalize(x)

        captions = self.tokenizer(prompts).to(self.device)
        outputs = self.model(x, captions)

        image_features = outputs["image_features"]
        text_features = outputs["text_features"]
        logits = (image_features @ text_features.T).diagonal()

        loss = 1.0 - logits
        return loss, logits



def build_loss_function(
    reward_type: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    *,
    aesthetic_weights_path: Optional[str] = None,
    aesthetic_target: Optional[float] = None,
    grad_scale: float = 1.0,
    hps_model_name: str = "ViT-H-14",
    hps_pretrained: str = "laion2B-s32B-b79K",
    hps_checkpoint_path: Optional[str] = None,
) -> Callable[[torch.Tensor, List[str]], Tuple[torch.Tensor, torch.Tensor]]:
    """Construct a differentiable loss callable for AlignProp."""

    normalized_type = reward_type.lower()
    if normalized_type in {"aesthetic", "aes"}:
        if not aesthetic_weights_path:
            raise FileNotFoundError(
                "AlignProp aesthetic reward requires `aesthetic_weights_path` to be set to the CLIP MLP checkpoint."
            )
        weights = Path(aesthetic_weights_path).expanduser()
        scorer = AestheticScorer(device=device, weights_path=weights, torch_dtype=torch_dtype)

        def aesthetic_loss(images: torch.Tensor, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
            del prompts  # prompts not used for the aesthetic scorer
            return scorer(images, None, aesthetic_target=aesthetic_target, grad_scale=grad_scale)

        return aesthetic_loss

    if normalized_type == "hps":
        checkpoint = Path(hps_checkpoint_path).expanduser() if hps_checkpoint_path else None
        scorer = HPSLoss(
            device=device,
            torch_dtype=torch_dtype,
            model_name=hps_model_name,
            pretrained=hps_pretrained,
            checkpoint_path=checkpoint,
        )

        def hps_loss(images: torch.Tensor, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
            return scorer(images, prompts)

        return hps_loss

    raise ValueError(f"Unsupported AlignProp reward_type '{reward_type}'.")
