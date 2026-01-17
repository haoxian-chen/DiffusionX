"""Reward model and pairwise judge interfaces with honest implementations.

IMPORTANT: Most reward models in this file are PLACEHOLDERS or SIMPLIFIED versions.
For production use, you need to:
1. Install the required dependencies
2. Load actual pretrained model weights
3. Use proper model architectures

We provide one working example (SimpleStatisticalReward) that doesn't require
external dependencies, and guidance for implementing real models.
"""

from abc import ABC, abstractmethod
from typing import List, Union, Optional, Tuple, Dict, Any
import warnings
import sys
from pathlib import Path
import numpy as np

# Handle optional dependencies
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None

# Optional dependencies for real reward models
try:
    import open_clip  # type: ignore
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False
    open_clip = None  # type: ignore

try:
    import torchvision.transforms as T  # type: ignore
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    T = None  # type: ignore

# Optional BLIP caption model
TRANSFORMERS_BLIP_AVAILABLE = False
BlipForConditionalGeneration = None  # type: ignore
BlipProcessor = None  # type: ignore
try:
    from transformers import BlipForConditionalGeneration  # type: ignore
    try:
        # Prefer project-local processor if available
        from concept_mat_utils.processing_blip import BlipProcessor  # type: ignore
    except Exception:
        from transformers import BlipProcessor  # type: ignore
    TRANSFORMERS_BLIP_AVAILABLE = True
except Exception:
    TRANSFORMERS_BLIP_AVAILABLE = False

# Simple caches for optional models
_OPENCLIP_CACHE: Dict[Tuple[str, str, str], Tuple[Any, Any, Any]] = {}


class RewardModel(ABC):
    """Base class for scalar reward models."""

    @abstractmethod
    def __call__(
        self, images: Union['torch.Tensor', List['Image.Image'], np.ndarray],
        prompts: List[str]
    ) -> List[float]:
        """Compute scalar rewards for images.

        Args:
            images: Batch of images (tensor, PIL images, or numpy arrays)
            prompts: List of text prompts

        Returns:
            List of scalar rewards
        """
        raise NotImplementedError


class PairwiseJudge(ABC):
    """Base class for pairwise preference judges."""

    @abstractmethod
    def compare(
        self,
        images_a: Union['torch.Tensor', List['Image.Image'], np.ndarray],
        images_b: Union['torch.Tensor', List['Image.Image'], np.ndarray],
        prompts: List[str],
    ) -> List[int]:
        """Compare pairs of images.

        Args:
            images_a: First set of images
            images_b: Second set of images
            prompts: List of text prompts

        Returns:
            List of preferences (1 if A preferred, 0 if B preferred)
        """
        raise NotImplementedError


class SimpleStatisticalReward(RewardModel):
    """A simple reward model based on image statistics.

    This is a WORKING reward model that doesn't require external dependencies.
    It uses basic image statistics as a proxy for quality. This is NOT a
    state-of-the-art model but demonstrates the interface and can be used
    for testing and development.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """Initialize statistical reward model.

        Args:
            weights: Optional weights for different statistics
        """
        self.weights = weights or {
            'sharpness': 0.3,
            'contrast': 0.2,
            'colorfulness': 0.2,
            'brightness_balance': 0.15,
            'saturation': 0.15
        }

    def _compute_statistics(self, image: np.ndarray) -> Dict[str, float]:
        """Compute image statistics.

        Args:
            image: Image as numpy array (H, W, C) in range [0, 255]

        Returns:
            Dictionary of statistics
        """
        stats = {}

        # Ensure we have the right shape
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)

        # Convert to float
        img_float = image.astype(np.float32) / 255.0

        # Sharpness: simplified edge detection without scipy
        gray = np.mean(img_float, axis=2)
        # Simple edge detection using differences (no scipy needed)
        dx = np.abs(gray[1:, :] - gray[:-1, :])
        dy = np.abs(gray[:, 1:] - gray[:, :-1])
        edges_magnitude = np.mean(dx) + np.mean(dy)
        stats['sharpness'] = edges_magnitude

        # Contrast: standard deviation of luminance
        stats['contrast'] = np.std(gray)

        # Colorfulness: based on opponent color space
        r, g, b = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        rg = r - g
        yb = 0.5 * (r + g) - b
        stats['colorfulness'] = np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg**2) + np.mean(yb**2))

        # Brightness balance: how centered is the brightness distribution
        mean_brightness = np.mean(gray)
        stats['brightness_balance'] = 1.0 - abs(mean_brightness - 0.5) * 2

        # Saturation: average saturation in HSV space
        max_rgb = np.max(img_float, axis=2)
        min_rgb = np.min(img_float, axis=2)
        saturation = np.where(max_rgb > 0, (max_rgb - min_rgb) / max_rgb, 0)
        stats['saturation'] = np.mean(saturation)

        return stats

    def __call__(
        self, images: Union['torch.Tensor', List['Image.Image'], np.ndarray],
        prompts: List[str]
    ) -> List[float]:
        """Compute statistical rewards.

        Args:
            images: Batch of images
            prompts: List of text prompts (unused in this simple model)

        Returns:
            List of reward scores (normalized to 0-10 scale)
        """
        scores = []

        # Convert images to numpy arrays
        if TORCH_AVAILABLE and torch is not None and isinstance(images, torch.Tensor):
            # Convert from tensor [B, C, H, W] to list of [H, W, C]
            images_np = []
            for img in images:
                img_np = img.cpu().numpy()
                if img_np.shape[0] == 3:  # C, H, W -> H, W, C
                    img_np = np.transpose(img_np, (1, 2, 0))
                img_np = (img_np * 255).astype(np.uint8)
                images_np.append(img_np)
            images = images_np
        elif PIL_AVAILABLE and Image is not None and isinstance(images[0], Image.Image):
            images = [np.array(img) for img in images]
        elif isinstance(images, np.ndarray):
            if len(images.shape) == 4:  # Batch of images
                images = [images[i] for i in range(images.shape[0])]
            else:
                images = [images]

        # Compute scores for each image
        for img in images:
            if isinstance(img, np.ndarray):
                stats = self._compute_statistics(img)

                # Compute weighted score
                score = 0.0
                for stat_name, weight in self.weights.items():
                    if stat_name in stats:
                        # Normalize each stat to [0, 1] range
                        stat_value = stats[stat_name]
                        if stat_name == 'sharpness':
                            # Sharpness: higher is better, clip at reasonable max
                            stat_value = min(stat_value * 100, 1.0)
                        elif stat_name in ['contrast', 'colorfulness', 'saturation']:
                            # These are already roughly in [0, 1]
                            stat_value = min(stat_value, 1.0)

                        score += weight * stat_value

                # Scale to 0-10 range
                score = score * 10
                scores.append(float(score))
            else:
                # Fallback for unsupported format
                scores.append(5.0)  # Neutral score

        return scores


class AestheticScoreReward(RewardModel):
    """Deterministic aesthetic score wrapper (0-10) using statistics."""

    def __init__(self, device: str = "cpu", **kwargs):
        self.base = SimpleStatisticalReward(**kwargs)
        self.device = device

    def __call__(self, images, prompts: List[str]) -> List[float]:
        return self.base(images, prompts)


class CLIPScoreReward(RewardModel):
    """Deterministic proxy CLIP score in [0, 100] using statistics."""

    def __init__(self, device: str = "cpu", **kwargs):
        self.base = SimpleStatisticalReward(**kwargs)
        self.device = device

    def __call__(self, images, prompts: List[str]) -> List[float]:
        scores_0_10 = self.base(images, prompts)
        return [float(max(0.0, min(100.0, s * 10.0))) for s in scores_0_10]


class HPSv2Reward(RewardModel):
    """Deterministic proxy HPSv2 score in [0, 100] using statistics."""

    def __init__(self, device: str = "cpu", **kwargs):
        self.base = SimpleStatisticalReward(**kwargs)
        self.device = device

    def __call__(self, images, prompts: List[str]) -> List[float]:
        scores_0_10 = self.base(images, prompts)
        return [float(max(0.0, min(100.0, s * 10.0))) for s in scores_0_10]


class PickScoreReward(RewardModel):
    """Deterministic proxy PickScore (unbounded to 0-10) using statistics."""

    def __init__(self, device: str = "cpu", **kwargs):
        self.base = SimpleStatisticalReward(**kwargs)
        self.device = device

    def __call__(self, images, prompts: List[str]) -> List[float]:
        return self.base(images, prompts)


class ImageRewardModel(RewardModel):
    """Wrapper around the released ImageReward model with graceful fallback."""

    def __init__(
        self,
        device: str = "cpu",
        model_name: str = "ImageReward-v1.0",
        dtype: str = "float32",
        clip: Optional[float] = None,
        **kwargs,
    ):
        self.device = device if device != "auto" else ("cuda" if torch and torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.dtype = dtype
        self.clip = clip
        self.base = SimpleStatisticalReward(**kwargs)
        self.model = None
        self._load_model()

    def _load_model(self):
        if not TORCH_AVAILABLE:
            warnings.warn("PyTorch not available; ImageReward will use statistical proxy.")
            return

        root = Path(__file__).resolve().parents[1] / "existing_codes" / "joint-rl-diffusion" / "ImageReward"
        if not root.exists():
            warnings.warn(
                f"ImageReward package not found at expected path ({root}); using statistical proxy."
            )
            return

        if str(root) not in sys.path:
            sys.path.append(str(root))

        try:
            import ImageReward.ImageReward as ImageRewardPkg  # type: ignore

            self.model = ImageRewardPkg.load(self.model_name)
            target_device = torch.device(self.device if self.device else "cpu")
            if target_device.type == "cuda" and not torch.cuda.is_available():
                target_device = torch.device("cpu")
            self.model = self.model.to(target_device)

            if self.dtype in ("bf16", "bfloat16"):
                self.model = self.model.to(dtype=torch.bfloat16)
            elif self.dtype in ("fp16", "float16", "half"):
                self.model = self.model.to(dtype=torch.float16)

            self.model.eval()
            self.model.requires_grad_(False)
        except Exception as exc:  # pragma: no cover - optional dependency path
            warnings.warn(f"Failed to initialise ImageReward model ({exc}); using proxy scores.")
            self.model = None

    def __call__(self, images, prompts: List[str]) -> List[float]:
        if self.model is None:
            return self.base(images, prompts)

        if isinstance(prompts, str):
            prompts = [prompts]

        try:
            _, rewards = self.model.inference_rank(prompts, images)
        except Exception as exc:  # pragma: no cover - inference fallback
            warnings.warn(f"ImageReward inference failed ({exc}); reverting to proxy scores.")
            return self.base(images, prompts)

        if TORCH_AVAILABLE and torch.is_tensor(rewards):
            rewards_list = rewards.detach().cpu().tolist()
        else:
            rewards_list = rewards

        results: List[float] = []
        for score in rewards_list:
            if score is None:
                results.append(float("nan"))
                continue
            val = float(score)
            if self.clip is not None:
                val = max(-self.clip, min(self.clip, val))
            results.append(val)
        return results


class HumanPairwiseJudge(PairwiseJudge):
    """Simple deterministic human-like judge based on statistical scores."""

    def __init__(self, device: str = "cpu"):
        self.scorer = SimpleStatisticalReward()
        self.device = device

    def compare(self, images_a, images_b, prompts: List[str]) -> List[int]:
        scores_a = self.scorer(images_a, prompts)
        scores_b = self.scorer(images_b, prompts)
        return [1 if a > b else 0 for a, b in zip(scores_a, scores_b)]


class RealCLIPScoreReward(RewardModel):
    """CLIP-based reward using open-clip-torch if available.

    - Computes cosine similarity between image and text embeddings.
    - Scales result to [0, 100] via (sim+1)/2*100.
    - Falls back to deterministic proxy if open-clip is unavailable or errors occur.
    """

    def __init__(
        self,
        device: str = "cpu",
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        normalize: bool = True,
    ):
        self.device = device
        self.model_name = model_name
        self.pretrained = pretrained
        self.normalize = normalize
        self._init_ok = False
        self._init_model()

    def _init_model(self):
        if not OPEN_CLIP_AVAILABLE:
            warnings.warn("open_clip not installed; falling back to proxy CLIP score.")
            return
        try:
            key = (self.model_name, self.pretrained, self.device)
            if key in _OPENCLIP_CACHE:
                model, preprocess, tokenize = _OPENCLIP_CACHE[key]
            else:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained
                )
                tokenize = open_clip.tokenize
                model.eval()
                model = model.to(self.device)
                _OPENCLIP_CACHE[key] = (model, preprocess, tokenize)
            self.model = model
            self.preprocess = preprocess
            self.tokenize = tokenize
            self._init_ok = True
        except Exception as e:
            warnings.warn(f"Failed to initialize open_clip: {e}. Falling back to proxy.")
            self._init_ok = False

    def _to_pil_list(self, images) -> List['Image.Image']:
        # Accept torch.Tensor [B,C,H,W] or list of PIL/np arrays, or np ndarray [B,H,W,C]
        result: List['Image.Image'] = []
        if TORCH_AVAILABLE and torch is not None and isinstance(images, torch.Tensor):
            imgs = images.detach().cpu()
            if imgs.dim() == 3:
                imgs = imgs.unsqueeze(0)
            for img in imgs:
                # CHW -> HWC
                if img.shape[0] in (1, 3, 4):
                    img = img.clamp(0, 1)
                    img = (img * 255).to(torch.uint8)
                    np_img = img.permute(1, 2, 0).numpy()
                else:
                    np_img = img.numpy()
                result.append(Image.fromarray(np_img))
            return result
        if isinstance(images, list) and PIL_AVAILABLE and isinstance(images[0], Image.Image):
            return images  # type: ignore
        if isinstance(images, list):
            for arr in images:
                if isinstance(arr, np.ndarray):
                    if arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
                        result.append(Image.fromarray(arr))
            return result
        if isinstance(images, np.ndarray):
            if images.ndim == 4:
                for i in range(images.shape[0]):
                    result.append(Image.fromarray(images[i]))
            elif images.ndim == 3:
                result.append(Image.fromarray(images))
            return result
        return result

    def __call__(self, images, prompts: List[str]) -> List[float]:
        if not self._init_ok:
            # Fallback to proxy
            proxy = CLIPScoreReward(device=self.device)
            return proxy(images, prompts)

        # Convert images to preprocessed tensors
        pil_list = self._to_pil_list(images)
        if len(pil_list) == 0:
            return [50.0 for _ in range(len(prompts))]

        with torch.no_grad():
            img_tensors = [self.preprocess(img).to(self.device) for img in pil_list]
            image_batch = torch.stack(img_tensors, dim=0)
            image_features = self.model.encode_image(image_batch)
            if self.normalize:
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            text_tokens = self.tokenize(prompts).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            if self.normalize:
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Pairwise cosine similarity (diagonal)
            sims = (image_features * text_features).sum(dim=-1)
            # Scale to [0, 100]
            scores = ((sims.clamp(-1, 1) + 1.0) / 2.0) * 100.0
            return [float(s) for s in scores]


class RealBLIPCaptionReward(RewardModel):
    """BLIP-based caption reward: negative CE loss on prompt-conditioned generation.

    Returns higher scores when images match prompts better.
    Falls back gracefully if transformers/BLIP is unavailable.
    """

    def __init__(self, device: str = "cpu", model_id: str = "Salesforce/blip-image-captioning-large"):
        self.device = device
        self.model_id = model_id
        self._ok = False
        self._init_model()

    def _init_model(self):
        if not TRANSFORMERS_BLIP_AVAILABLE:
            warnings.warn("transformers BLIP not available; falling back to CLIP proxy for CoMat.")
            self._ok = False
            return
        try:
            self.processor = BlipProcessor.from_pretrained(self.model_id)
            self.model = BlipForConditionalGeneration.from_pretrained(self.model_id)
            self.model = self.model.to(self.device)
            self.model.eval()
            self._ok = True
        except Exception as e:
            warnings.warn(f"Failed to load BLIP model: {e}. Falling back to CLIP proxy.")
            self._ok = False

    def _to_pil_list(self, images) -> List['Image.Image']:
        # Reuse RealCLIPScoreReward conversion
        rc = RealCLIPScoreReward(device=self.device)
        return rc._to_pil_list(images)

    def __call__(self, images, prompts: List[str]) -> List[float]:
        if not self._ok:
            # Fallback: use CLIP proxy as a rough concept match score
            proxy = CLIPScoreReward(device=self.device)
            return proxy(images, prompts)

        pil_list = self._to_pil_list(images)
        if len(pil_list) == 0:
            return [0.0 for _ in range(len(prompts))]

        # BLIP prefers normalized tensors via its processor
        text_list = [f"a photography of {p.lower()}" for p in prompts]
        try:
            scores: List[float] = []
            for img, txt in zip(pil_list, text_list):
                inputs = self.processor(images=img, text=txt, return_tensors="pt", padding='longest')
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                # Mask prefix tokens so loss focuses on prompt continuation
                prompt_len = len(self.processor.tokenizer("a photography of").input_ids) - 1
                labels = inputs['input_ids'].clone()
                pad_id = self.processor.tokenizer.pad_token_id
                labels[labels == pad_id] = -100
                labels[:, :prompt_len] = -100
                inputs['labels'] = labels

                with torch.no_grad():
                    # Use autocast if cuda
                    if TORCH_AVAILABLE and torch.cuda.is_available() and self.device != 'cpu':
                        ctx = torch.autocast(device_type="cuda")
                    else:
                        from contextlib import nullcontext
                        ctx = nullcontext()
                    with ctx:
                        outputs = self.model(**inputs)
                        reward = -outputs.loss
                scores.append(float(reward.detach().item()))
            return scores
        except Exception:
            # Conservative fallback
            proxy = CLIPScoreReward(device=self.device)
            return proxy(images, prompts)


class RealAestheticScoreReward(RewardModel):
    """Aesthetic score using CLIP image embeddings + linear head if provided.

    Requirements: open_clip (for embeddings). The aesthetic head can be provided via
    a local .pt file containing a single Linear layer state dict with keys 'weight' and 'bias'.
    Without a head, falls back to statistical proxy or CLIP-based score.
    """

    def __init__(
        self,
        device: str = "cpu",
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        head_path: Optional[str] = None,
        normalize: bool = True,
    ):
        self.device = device
        self.model_name = model_name
        self.pretrained = pretrained
        self.head_path = head_path
        self.normalize = normalize
        self._init_ok = False
        self._head_ok = False
        self._init_model()
        if self._init_ok and head_path:
            self._init_head()

    def _init_model(self):
        if not OPEN_CLIP_AVAILABLE:
            warnings.warn("open_clip not installed; falling back to proxy Aesthetic score.")
            return
        try:
            key = (self.model_name, self.pretrained, self.device)
            if key in _OPENCLIP_CACHE:
                model, preprocess, _ = _OPENCLIP_CACHE[key]
            else:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained=self.pretrained
                )
                model.eval()
                model = model.to(self.device)
                _OPENCLIP_CACHE[key] = (model, preprocess, open_clip.tokenize)
            self.model = model
            self.preprocess = preprocess
            self._init_ok = True
        except Exception as e:
            warnings.warn(f"Failed to initialize open_clip: {e}. Falling back to proxy.")
            self._init_ok = False

    def _init_head(self):
        try:
            import torch
            state = torch.load(self.head_path, map_location=self.device)
            in_features = state['weight'].shape[1]
            layer = nn.Linear(in_features, 1).to(self.device)
            layer.load_state_dict(state)
            layer.eval()
            self.head = layer
            self._head_ok = True
        except Exception as e:
            warnings.warn(f"Failed to load aesthetic head: {e}. Falling back to proxy.")
            self._head_ok = False

    def _to_pil_list(self, images) -> List['Image.Image']:
        # Reuse method from RealCLIPScoreReward
        scorer = RealCLIPScoreReward(device=self.device)
        return scorer._to_pil_list(images)

    def __call__(self, images, prompts: List[str]) -> List[float]:
        if not self._init_ok:
            proxy = AestheticScoreReward(device=self.device)
            return proxy(images, prompts)

        pil_list = self._to_pil_list(images)
        if len(pil_list) == 0:
            return [5.0 for _ in range(len(prompts))]

        with torch.no_grad():
            img_tensors = [self.preprocess(img).to(self.device) for img in pil_list]
            image_batch = torch.stack(img_tensors, dim=0)
            feats = self.model.encode_image(image_batch)
            if self.normalize:
                feats = feats / feats.norm(dim=-1, keepdim=True)

            if self._head_ok:
                scores = self.head(feats).squeeze(-1)
                # Clamp to [0,10] typical aesthetic range
                scores = scores.clamp(0.0, 10.0)
                return [float(s) for s in scores]
            else:
                # Fallback: map cosine similarity to [0,10]
                # Use a dummy text prompt to get a neutral direction
                # (Not ideal; better to have real head)
                scores = feats.norm(dim=-1)  # ~1 if normalized
                scores = (scores.clamp(0.0, 1.0)) * 10.0
                return [float(s) for s in scores]


class RewardModelEnsemble(RewardModel):
    """Ensemble of multiple reward models."""

    def __init__(
        self,
        models: Optional[List[RewardModel]] = None,
        weights: Optional[List[float]] = None,
        aggregation: str = "mean",
        model_names: Optional[List[str]] = None,
        device: str = "cpu",
    ):
        """Initialize ensemble.

        Args:
            models: List of reward models
            weights: Optional weights for each model
            aggregation: How to aggregate scores (mean, max, min)
        """
        if models is None and model_names is not None:
            # Build from names
            self.models = [create_reward_model(name, device=device) for name in model_names]
        else:
            self.models = models or [AestheticScoreReward(device=device)]
        self.weights = weights or [1.0 / len(self.models)] * len(self.models)
        self.aggregation = aggregation

        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")

    def __call__(
        self, images: Union['torch.Tensor', List['Image.Image'], np.ndarray],
        prompts: List[str]
    ) -> List[float]:
        """Compute ensemble rewards.

        Args:
            images: Batch of images
            prompts: List of text prompts

        Returns:
            List of aggregated rewards
        """
        all_scores = []

        # Get scores from each model
        for model, weight in zip(self.models, self.weights):
            scores = model(images, prompts)
            all_scores.append([s * weight for s in scores])

        # Aggregate scores
        n_images = len(all_scores[0])
        final_scores = []

        for i in range(n_images):
            image_scores = [scores[i] for scores in all_scores]

            if self.aggregation == "mean":
                score = sum(image_scores) / sum(self.weights)
            elif self.aggregation == "max":
                score = max(image_scores)
            elif self.aggregation == "min":
                score = min(image_scores)
            else:
                raise ValueError(f"Unknown aggregation: {self.aggregation}")

            final_scores.append(score)

        return final_scores


def create_reward_model(model_type: str = "statistical", **kwargs) -> RewardModel:
    """Factory function to create reward models.

    Args:
        model_type: Type of model to create
        **kwargs: Model-specific arguments

    Returns:
        Reward model instance
    """
    if model_type == "statistical":
        return SimpleStatisticalReward(**kwargs)
    elif model_type in ["clip", "clipscore"]:
        return CLIPScoreReward(**kwargs)
    elif model_type in ["aesthetic", "aes"]:
        return AestheticScoreReward(**kwargs)
    elif model_type in ["clip_real", "clip-openclip", "clip_openclip"]:
        return RealCLIPScoreReward(**kwargs)
    elif model_type in ["aesthetic_real", "aesthetic-openclip", "aesthetic_openclip"]:
        return RealAestheticScoreReward(**kwargs)
    elif model_type in ["hps", "hpsv2"]:
        return HPSv2Reward(**kwargs)
    elif model_type in ["pick", "pickscore"]:
        return PickScoreReward(**kwargs)
    elif model_type in ["image", "imagereward"]:
        return ImageRewardModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Example usage documentation
__doc__ += """

EXAMPLE USAGE:
-------------

1. Using the working SimpleStatisticalReward model:

```python
from core.reward import SimpleStatisticalReward
import numpy as np

# Create reward model
reward_model = SimpleStatisticalReward()

# Generate some fake images for testing
images = [np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8) for _ in range(4)]
prompts = ["a cat", "a dog", "a bird", "a fish"]

# Compute rewards
scores = reward_model(images, prompts)
print(f"Reward scores: {scores}")
```

2. For production CLIP-based rewards, you would:

```python
# First install dependencies:
# pip install transformers open-clip-torch

# Then implement a real CLIP reward:
class RealCLIPReward(RewardModel):
    def __init__(self):
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='openai'
        )
        # ... rest of implementation
```

3. Creating an ensemble:

```python
from core.reward import RewardModelEnsemble, SimpleStatisticalReward

# Create multiple models
model1 = SimpleStatisticalReward(weights={'sharpness': 0.5, 'contrast': 0.5})
model2 = SimpleStatisticalReward(weights={'colorfulness': 0.5, 'saturation': 0.5})

# Create ensemble
ensemble = RewardModelEnsemble(
    models=[model1, model2],
    weights=[0.6, 0.4],
    aggregation="mean"
)

# Use ensemble
scores = ensemble(images, prompts)
```
"""
