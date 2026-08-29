from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch


@dataclass
class Images:
  """Stores image data and size information."""

  loaded: dict[str, np.memmap]
  size: tuple[int, int, int]


@dataclass
class Dataset:
  """Dataset class storing images and corresponding metadata."""

  metadata: pd.DataFrame
  images: Images
  num_classes: int

  def get_dummy_input(self) -> torch.Tensor:
    """Returns dummy input with the correct shape for the model."""
    return torch.empty((1,) + self.images.size, dtype=torch.float32)

  def num_samples(self) -> int:
    """Returns the number of samples in the dataset."""
    return self.metadata.shape[0]

  def get_images(
    self, preprocessor: Callable, indices: torch.Tensor
  ) -> torch.Tensor:
    """Returns preprocessed images for the given indices."""
    indices = torch.as_tensor(indices, dtype=torch.long).cpu().numpy()
    return torch.as_tensor(
      np.asarray(self.images.loaded[preprocessor.__name__][indices]).copy(),
      dtype=torch.float32,
    )

  def get_labels(self, indices: list[int] | torch.Tensor) -> torch.Tensor:
    """Returns integer class labels for the given indices."""
    indices = torch.as_tensor(indices, dtype=torch.long).cpu().tolist()
    return torch.as_tensor(
      self.metadata.set_index("frame_id").loc[indices]["label"].to_numpy(),
      dtype=torch.long,
    )
