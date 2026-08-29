"""Small PyTorch training utilities shared by the chapter examples."""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer


OptimizerFactory = Callable[[Any], Optimizer]


def as_tensor(
  value,
  *,
  dtype: torch.dtype | None = None,
  device: torch.device | str | None = None,
) -> torch.Tensor:
  """Convert arrays and tensors without needlessly copying their data."""
  if isinstance(value, torch.Tensor):
    return value.to(dtype=dtype or value.dtype, device=device)
  if isinstance(value, np.ndarray) and not value.flags.writeable:
    value = value.copy()
  return torch.as_tensor(value, dtype=dtype, device=device)


def get_model_device(model: nn.Module) -> torch.device:
  """Return the device used by a model, defaulting to CPU if it has no state."""
  parameter = next(model.parameters(), None)
  if parameter is not None:
    return parameter.device
  buffer = next(model.buffers(), None)
  return buffer.device if buffer is not None else torch.device("cpu")


def make_generator(
  rng: torch.Generator | int | torch.Tensor | None = None,
) -> torch.Generator:
  """Normalize a seed-like value to a CPU ``torch.Generator``."""
  if isinstance(rng, torch.Generator):
    return rng
  if isinstance(rng, torch.Tensor):
    if rng.numel() != 1:
      raise ValueError("A tensor seed must contain exactly one value.")
    rng = int(rng.item())
  generator = torch.Generator()
  if rng is None:
    generator.seed()
  else:
    generator.manual_seed(int(rng))
  return generator


def build_optimizer(
  model: nn.Module,
  optimizer: Optimizer | OptimizerFactory | type[Optimizer] | None = None,
  learning_rate: float = 1e-3,
) -> Optimizer:
  """Create an optimizer from an instance, class, factory, or default Adam."""
  if isinstance(optimizer, Optimizer):
    return optimizer
  parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
  if optimizer is None:
    return torch.optim.Adam(parameters, lr=learning_rate)
  if isinstance(optimizer, type) and issubclass(optimizer, Optimizer):
    return optimizer(parameters, lr=learning_rate)
  if callable(optimizer):
    return optimizer(parameters)
  raise TypeError("optimizer must be an Optimizer, Optimizer class, or factory")


@dataclass
class TrainState:
  """Container pairing a PyTorch module with its optimizer and step count."""

  model: nn.Module
  optimizer: Optimizer
  step: int = 0

  @property
  def device(self) -> torch.device:
    return get_model_device(self.model)

  def state_dict(self) -> dict[str, Any]:
    return {
      "model": self.model.state_dict(),
      "optimizer": self.optimizer.state_dict(),
      "step": self.step,
    }

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    self.model.load_state_dict(state_dict["model"])
    self.optimizer.load_state_dict(state_dict["optimizer"])
    self.step = int(state_dict.get("step", 0))


def create_train_state(
  model: nn.Module,
  dummy_input=None,
  optimizer: Optimizer | OptimizerFactory | type[Optimizer] | None = None,
  *,
  learning_rate: float = 1e-3,
  device: torch.device | str | None = None,
  seed: torch.Generator | int | torch.Tensor | None = None,
  forward_kwargs: dict[str, Any] | None = None,
  state_cls: type[TrainState] = TrainState,
) -> TrainState:
  """Materialize lazy layers and construct a chapter model's train state."""
  if seed is not None:
    torch.manual_seed(make_generator(seed).initial_seed())
  if device is not None:
    model.to(device)
  if dummy_input is not None:
    model.eval()
    with torch.no_grad():
      model(
        as_tensor(dummy_input, dtype=torch.float32, device=get_model_device(model)),
        **(forward_kwargs or {}),
      )
  return state_cls(
    model=model,
    optimizer=build_optimizer(model, optimizer, learning_rate),
  )
