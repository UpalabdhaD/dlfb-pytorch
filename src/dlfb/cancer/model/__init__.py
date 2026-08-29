"""Shared PyTorch components for skin-lesion classifiers."""

import torch
from torch import nn

from dlfb.utils.training import TrainState


PRETRAINED_RESNETS = {
  18: "microsoft/resnet-18",
  34: "microsoft/resnet-34",
  50: "microsoft/resnet-50",
}


class TrainStateWithBatchNorm(TrainState):
  """Backward-compatible name for cancer model training state."""


class SkinLesionClassifierHead(nn.Module):
  """Skin-lesion classification MLP head."""

  def __init__(self, num_classes: int, dropout_rate: float):
    super().__init__()
    self.layers = nn.Sequential(
      nn.LazyLinear(256),
      nn.ReLU(),
      nn.Dropout(dropout_rate),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Dropout(dropout_rate),
      nn.Linear(128, num_classes),
    )
    for layer in self.layers:
      if isinstance(layer, nn.Linear) and not isinstance(layer, nn.LazyLinear):
        nn.init.xavier_uniform_(layer.weight)

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ) -> torch.Tensor:
    if is_training is not None:
      self.train(is_training)
    return self.layers(x)
