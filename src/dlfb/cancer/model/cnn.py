import torch
from torch import nn

from dlfb.cancer.model import SkinLesionClassifierHead, TrainStateWithBatchNorm
from dlfb.utils.training import create_train_state


def _channels_first(x: torch.Tensor) -> torch.Tensor:
  if x.ndim != 4:
    raise ValueError("Image input must be a four-dimensional batch.")
  if x.shape[-1] in (1, 3):
    return x.permute(0, 3, 1, 2)
  return x


class SimpleCnn(nn.Module):
  """Simple CNN with a compact backbone and classifier head."""

  def __init__(self, num_classes: int, dropout_rate: float = 0.0):
    super().__init__()
    self.backbone = CnnBackbone()
    self.head = SkinLesionClassifierHead(num_classes, dropout_rate)

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ) -> torch.Tensor:
    if is_training is not None:
      self.train(is_training)
    return self.head(self.backbone(x))

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainStateWithBatchNorm:
    return create_train_state(
      self,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
      seed=rng,
      state_cls=TrainStateWithBatchNorm,
    )


class CnnBackbone(nn.Module):
  """Compact convolutional feature extractor for image data."""

  def __init__(self):
    super().__init__()
    self.layers = nn.Sequential(
      nn.Conv2d(3, 32, kernel_size=3),
      nn.ReLU(),
      nn.AvgPool2d(2),
      nn.Conv2d(32, 64, kernel_size=3),
      nn.ReLU(),
      nn.AvgPool2d(2),
      nn.Flatten(),
      nn.LazyLinear(256),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.layers(_channels_first(x).float())
