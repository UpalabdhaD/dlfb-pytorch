import math

import torch
from torch.nn import functional as F

from dlfb.utils.training import make_generator


def _random(generator: torch.Generator) -> float:
  return torch.rand((), generator=generator).item()


def flipping_augmentor(
  image: torch.Tensor, rng: torch.Generator | int | None = None
) -> torch.Tensor:
  """Apply independent random horizontal and vertical flips."""
  generator = make_generator(rng)
  image = torch.as_tensor(image)
  if _random(generator) < 0.5:
    image = torch.flip(image, dims=(1,))
  if _random(generator) < 0.5:
    image = torch.flip(image, dims=(0,))
  return image


def _adjust_hue(image: torch.Tensor, amount: float) -> torch.Tensor:
  """Rotate RGB hue using a tensor-only YIQ transform."""
  if image.shape[-1] != 3:
    return image
  angle = amount * 2 * math.pi
  cos_a, sin_a = math.cos(angle), math.sin(angle)
  matrix = image.new_tensor(
    [
      [
        0.299 + 0.701 * cos_a + 0.168 * sin_a,
        0.587 - 0.587 * cos_a + 0.330 * sin_a,
        0.114 - 0.114 * cos_a - 0.497 * sin_a,
      ],
      [
        0.299 - 0.299 * cos_a - 0.328 * sin_a,
        0.587 + 0.413 * cos_a + 0.035 * sin_a,
        0.114 - 0.114 * cos_a + 0.292 * sin_a,
      ],
      [
        0.299 - 0.300 * cos_a + 1.250 * sin_a,
        0.587 - 0.588 * cos_a - 1.050 * sin_a,
        0.114 + 0.886 * cos_a - 0.203 * sin_a,
      ],
    ]
  )
  return torch.matmul(image, matrix.T)


def _rotate(image: torch.Tensor, angle: float) -> torch.Tensor:
  channels_first = image.permute(2, 0, 1).unsqueeze(0)
  cos_a, sin_a = math.cos(angle), math.sin(angle)
  theta = image.new_tensor(
    [[[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]]]
  )
  grid = F.affine_grid(theta, channels_first.shape, align_corners=False)
  rotated = F.grid_sample(
    channels_first,
    grid,
    mode="bilinear",
    padding_mode="zeros",
    align_corners=False,
  )
  return rotated.squeeze(0).permute(1, 2, 0)


def rich_augmentor(
  image: torch.Tensor, rng: torch.Generator | int | None = None
) -> torch.Tensor:
  """Apply random flips, color jitter, and up to 10 degrees of rotation."""
  generator = make_generator(rng)
  image = flipping_augmentor(image, generator).float()
  image = image + (_random(generator) * 0.2 - 0.1)
  contrast = 0.9 + _random(generator) * 0.1
  mean = image.mean(dim=(0, 1), keepdim=True)
  image = (image - mean) * contrast + mean
  image = _adjust_hue(image, _random(generator) * 0.1 - 0.05)
  angle = _random(generator) * 0.349066 - 0.174533
  return _rotate(image.clamp(0, 1), angle)
