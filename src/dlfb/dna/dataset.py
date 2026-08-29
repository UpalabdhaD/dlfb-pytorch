import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from dlfb.dna.utils import dna_to_one_hot


def load_dataset_splits(
  path,
  transcription_factor,
  batch_size: int | None = None,
  generator: torch.Generator | None = None,
):
  """Load TF dataset splits as PyTorch data loaders."""
  dataset_splits = {}
  for split in ["train", "valid", "test"]:
    dataset = load_dataset(
      sequence_db=f"{path}/{transcription_factor}_{split}_sequences.csv"
    )
    ds = convert_to_dataloader(
      dataset,
      batch_size,
      is_training=(split == "train"),
      generator=generator,
    )
    dataset_splits.update({split: ds})
  return dataset_splits


class _DnaDataset(Dataset):
  def __init__(self, data: dict[str, np.ndarray]):
    self.sequences = torch.as_tensor(data["sequences"], dtype=torch.float32)
    self.labels = torch.as_tensor(data["labels"], dtype=torch.float32)

  def __len__(self) -> int:
    return self.labels.shape[0]

  def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
    return {"sequences": self.sequences[index], "labels": self.labels[index]}


def convert_to_dataloader(
  dataset,
  batch_size: int | None = None,
  is_training: bool = False,
  generator: torch.Generator | None = None,
) -> DataLoader:
  """Convert DNA sequences and labels to a PyTorch data loader."""
  batch_size = batch_size or len(dataset["labels"])
  return DataLoader(
    _DnaDataset(dataset),
    batch_size=batch_size,
    shuffle=is_training,
    generator=generator,
  )


def convert_to_tfds(*args, **kwargs) -> DataLoader:
  """Deprecated compatibility alias for :func:`convert_to_dataloader`."""
  return convert_to_dataloader(*args, **kwargs)


def load_dataset(sequence_db) -> dict[str, np.ndarray]:
  """Load sequences and labels from a CSV into numpy arrays."""
  df = pd.read_csv(sequence_db)
  return {
    "labels": df["label"].to_numpy()[:, None],
    "sequences": np.array([dna_to_one_hot(seq) for seq in df["sequence"]]),
  }
