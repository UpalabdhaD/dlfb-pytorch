from typing import Iterator

import pandas as pd
import torch

from dlfb.utils.training import make_generator


def epoch_sampler(
  metadata: pd.DataFrame,
  batch_size: int,
  rng: torch.Generator | int | None,
) -> Iterator[torch.Tensor]:
  """Yield shuffled batches of frame IDs for one epoch."""
  frame_ids = torch.as_tensor(metadata["frame_id"].to_numpy(), dtype=torch.long)
  order = torch.randperm(len(frame_ids), generator=make_generator(rng))
  for start in range(0, len(order), batch_size):
    yield frame_ids[order[start : start + batch_size]]


def repeating_sampler(
  metadata: pd.DataFrame,
  batch_size: int,
  rng: torch.Generator | int | None,
) -> Iterator[torch.Tensor]:
  """Continuously yield random batches sampled without replacement."""
  frame_ids = torch.as_tensor(metadata["frame_id"].to_numpy(), dtype=torch.long)
  generator = make_generator(rng)
  while True:
    order = torch.randperm(len(frame_ids), generator=generator)[:batch_size]
    yield frame_ids[order]


def balanced_sampler(
  metadata: pd.DataFrame,
  batch_size: int,
  rng: torch.Generator | int | None,
) -> Iterator[torch.Tensor]:
  """Yield batches with approximately equal representation per class."""
  labels = metadata["label"].unique()
  samples_per_class = (batch_size // len(labels)) + 1
  generator = make_generator(rng)
  while True:
    batch_indices = []
    for label in labels:
      frame_ids = torch.as_tensor(
        metadata.loc[metadata["label"] == label, "frame_id"].to_numpy(),
        dtype=torch.long,
      )
      if samples_per_class > len(frame_ids):
        raise ValueError(f"Class {label} has too few examples for this batch size.")
      order = torch.randperm(len(frame_ids), generator=generator)[:samples_per_class]
      batch_indices.append(frame_ids[order])
    combined = torch.cat(batch_indices)
    shuffled = combined[
      torch.randperm(len(combined), generator=generator)
    ]
    yield shuffled[:batch_size]
