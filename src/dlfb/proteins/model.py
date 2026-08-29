"""PyTorch model for protein function prediction."""

import torch
from torch import nn

from dlfb.utils.training import TrainState, create_train_state


class Model(nn.Module):
  """Simple MLP for protein function prediction."""

  def __init__(self, num_targets: int, dim: int = 256):
    super().__init__()
    self.layers = nn.Sequential(
      nn.LazyLinear(dim * 2),
      nn.GELU(),
      nn.Linear(dim * 2, dim),
      nn.GELU(),
      nn.Linear(dim, num_targets),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.layers(x.float())

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainState:
    """Materialize the MLP and pair it with a PyTorch optimizer."""
    return create_train_state(
      self,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
      seed=rng,
    )
