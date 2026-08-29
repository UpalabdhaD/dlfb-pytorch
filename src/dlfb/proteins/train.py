"""PyTorch training helpers for protein function prediction."""

from itertools import cycle

import numpy as np
import pandas as pd
import torch
from sklearn import metrics
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dlfb.utils.training import TrainState, as_tensor


def _as_loader(data, batch_size: int, training: bool) -> DataLoader:
  if isinstance(data, DataLoader):
    return data
  if not isinstance(data, Dataset):
    raise TypeError("dataset splits must contain PyTorch Dataset or DataLoader objects")
  return DataLoader(
    data,
    batch_size=batch_size,
    shuffle=training,
    drop_last=training and len(data) >= batch_size,
  )


def train(
  state: TrainState,
  dataset_splits: dict[str, Dataset | DataLoader],
  batch_size: int,
  num_steps: int = 300,
  eval_every: int = 30,
):
  """Train the model and track performance metrics."""
  train_metrics, valid_metrics = [], []
  train_batches = cycle(_as_loader(dataset_splits["train"], batch_size, True))

  steps = tqdm(range(num_steps))
  for step in steps:
    steps.set_description(f"Step {step + 1}")
    state, loss = train_step(state, next(train_batches))
    train_metrics.append({"step": step, "loss": loss})

    if step % eval_every == 0:
      eval_metrics = [
        eval_step(state, batch)
        for batch in _as_loader(dataset_splits["valid"], batch_size, False)
      ]
      valid_metrics.append(
        {"step": step, **pd.DataFrame(eval_metrics).mean(axis=0).to_dict()}
      )

  return state, {"train": train_metrics, "valid": valid_metrics}


def _prepare_batch(state: TrainState, batch):
  return {
    "embedding": as_tensor(
      batch["embedding"], dtype=torch.float32, device=state.device
    ),
    "target": as_tensor(batch["target"], dtype=torch.float32, device=state.device),
  }


def train_step(state: TrainState, batch):
  """Run a single training step and update model parameters."""
  batch = _prepare_batch(state, batch)
  state.model.train()
  state.optimizer.zero_grad(set_to_none=True)
  logits = state.model(batch["embedding"])
  loss = F.binary_cross_entropy_with_logits(logits, batch["target"])
  loss.backward()
  state.optimizer.step()
  state.step += 1
  return state, loss.detach().item()


@torch.no_grad()
def eval_step(state: TrainState, batch) -> dict[str, float]:
  """Run an evaluation step and return mean metrics over examples."""
  batch = _prepare_batch(state, batch)
  state.model.eval()
  logits = state.model(batch["embedding"])
  loss = F.binary_cross_entropy_with_logits(logits, batch["target"])
  target_metrics = calculate_per_target_metrics(logits, batch["target"])
  return {
    "loss": loss.item(),
    **pd.DataFrame(target_metrics).mean(axis=0).to_dict(),
  }


def calculate_per_target_metrics(logits, targets):
  """Compute multi-label metrics for each example in a batch."""
  probs = torch.sigmoid(torch.as_tensor(logits)).detach().cpu().numpy()
  targets = torch.as_tensor(targets).detach().cpu().numpy()
  return [compute_metrics(target, prob) for target, prob in zip(targets, probs)]


def compute_metrics(
  targets: np.ndarray, probs: np.ndarray, thresh=0.5
) -> dict[str, float]:
  """Compute accuracy, recall, precision, auPRC, and auROC."""
  targets = np.asarray(targets)
  probs = np.asarray(probs)
  if np.sum(targets) == 0:
    return {
      metric: 0.0
      for metric in ["accuracy", "recall", "precision", "auprc", "auroc"]
    }
  auroc = metrics.roc_auc_score(targets, probs) if np.unique(targets).size > 1 else 0.0
  return {
    "accuracy": float(metrics.accuracy_score(targets, probs >= thresh)),
    "recall": float(metrics.recall_score(targets, probs >= thresh)),
    "precision": float(
      metrics.precision_score(targets, probs >= thresh, zero_division=0.0)
    ),
    "auprc": float(metrics.average_precision_score(targets, probs)),
    "auroc": float(auroc),
  }
