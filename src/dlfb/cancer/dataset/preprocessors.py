"""PyTorch image preprocessing functions for the cancer chapter."""

import numpy as np
import torch
from torch.nn import functional as F


def _as_hwc(image) -> torch.Tensor:
  image = torch.as_tensor(np.asarray(image) if not isinstance(image, torch.Tensor) else image)
  if image.ndim == 4 and image.shape[0] == 1:
    image = image.squeeze(0)
  if image.ndim != 3:
    raise ValueError("Expected a single HWC or CHW image.")
  if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
    image = image.permute(1, 2, 0)
  return image.float()


def _resize_hwc(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
  image_nchw = image.permute(2, 0, 1).unsqueeze(0)
  resized = F.interpolate(
    image_nchw, size=size, mode="bilinear", align_corners=False
  )
  return resized.squeeze(0).permute(1, 2, 0)


def skew(
  image: torch.Tensor, size: tuple[int, int, int] = (224, 224, 3)
) -> torch.Tensor:
  """Rescale and resize an image to a fixed HWC size."""
  image = rescale_image(image)
  return _resize_hwc(image, size[:2])


def crop(image: torch.Tensor) -> torch.Tensor:
  """Rescale, preserve aspect ratio, and center-crop an image."""
  image = rescale_image(image)
  image = resize_preserve_aspect(image, 256)
  return center_crop(image, 224)


def resize_preserve_aspect(
  image: torch.Tensor, short_side: int = 256
) -> torch.Tensor:
  image = _as_hwc(image)
  height, width, _ = image.shape
  scale = short_side / min(height, width)
  new_size = (round(height * scale), round(width * scale))
  return _resize_hwc(image, new_size)


def center_crop(image: torch.Tensor, size: int = 224) -> torch.Tensor:
  image = _as_hwc(image)
  height, width, _ = image.shape
  if height < size or width < size:
    raise ValueError("Crop size cannot exceed image dimensions.")
  top = (height - size) // 2
  left = (width - size) // 2
  return image[top : top + size, left : left + size]


def rescale_image(image: torch.Tensor) -> torch.Tensor:
  """Normalize byte-valued pixels to the [0, 1] range."""
  image = _as_hwc(image)
  return image / 255.0 if image.max() > 1 else image


def resnet(image: torch.Tensor) -> torch.Tensor:
  """Apply the resize/crop/normalization used by pretrained ResNets."""
  return crop_resnet(image)


def convert_nchw_to_nhwc(image: torch.Tensor) -> torch.Tensor:
  """Convert batched NCHW tensors to NHWC."""
  return torch.as_tensor(image).permute(0, 2, 3, 1)


def skew_resnet(image: torch.Tensor) -> torch.Tensor:
  return resnet_normalize_image(skew(image))


def crop_resnet(image: torch.Tensor) -> torch.Tensor:
  return resnet_normalize_image(crop(image))


def resnet_normalize_image(image: torch.Tensor) -> torch.Tensor:
  image = _as_hwc(image)
  mean = image.new_tensor([0.485, 0.456, 0.406])
  std = image.new_tensor([0.229, 0.224, 0.225])
  return (image - mean) / std
