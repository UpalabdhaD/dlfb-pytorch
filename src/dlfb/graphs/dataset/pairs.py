from dataclasses import dataclass
from typing import Generator

import torch

from dlfb.utils.training import make_generator


@dataclass
class Pairs:
  """Positive and negative drug-interaction pairs."""

  pos: torch.Tensor
  neg: torch.Tensor

  def __post_init__(self):
    self.pos = torch.as_tensor(self.pos, dtype=torch.long)
    self.neg = torch.as_tensor(self.neg, dtype=torch.long)

  def get_eval_batches(
    self, batch_size: int
  ) -> Generator[dict[str, torch.Tensor], None, None]:
    """Generate aligned positive and negative evaluation batches."""
    indices = torch.arange(self._n_pairs())
    for start in range(0, self._n_pairs(), batch_size):
      batch_indices = indices[start : start + batch_size]
      if batch_indices.numel():
        yield Pairs(
          pos=self.pos[batch_indices], neg=self.neg[batch_indices]
        ).to_dict()

  def _n_batches(self, batch_size: int) -> int:
    """Return the number of batches, including a final partial batch."""
    return (self._n_pairs() + batch_size - 1) // batch_size

  def _n_pairs(self) -> int:
    return min(self.pos.shape[0], self.neg.shape[0])

  def get_train_batches(
    self,
    batch_size: int,
    rng_shuffle: torch.Generator | int | None,
    rng_sample: torch.Generator | int | None,
  ) -> Generator[dict[str, torch.Tensor], None, None]:
    """Generate shuffled batches with globally sampled negative pairs."""
    shuffle_generator = make_generator(rng_shuffle)
    n_pairs = self._n_pairs()
    indices = torch.randperm(n_pairs, generator=shuffle_generator)
    neg_sample = self._global_negative_sampling(rng_sample)
    for start in range(0, n_pairs, batch_size):
      batch_indices = indices[start : start + batch_size]
      yield Pairs(
        pos=self.pos[batch_indices], neg=neg_sample[batch_indices]
      ).to_dict()

  def _global_negative_sampling(
    self, rng_sample: torch.Generator | int | None
  ) -> torch.Tensor:
    n_pairs = self._n_pairs()
    indices = torch.randperm(
      self.neg.shape[0], generator=make_generator(rng_sample)
    )[:n_pairs]
    return self.neg[indices]

  def get_dummy_input(self) -> dict[str, torch.Tensor]:
    return Pairs(pos=self.pos[:2], neg=self.neg[:2]).to_dict()

  def to_dict(self) -> dict[str, torch.Tensor]:
    return {"pos": self.pos, "neg": self.neg}
