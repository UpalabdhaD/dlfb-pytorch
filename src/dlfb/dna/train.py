"""PyTorch training loop for the DNA classification models."""

from itertools import cycle
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.nn import functional as F
from tqdm.auto import tqdm

from dlfb.dna.model import TrainStateWithBatchNorm
from dlfb.utils.metrics_logger import MetricsLogger
from dlfb.utils.restore import restorable
from dlfb.utils.training import as_tensor


@restorable
def train(
  state: TrainStateWithBatchNorm,
  rng,
  dataset_splits: dict[str, Iterable],
  num_steps: int,
  eval_every: int = 100,
) -> tuple[TrainStateWithBatchNorm, Any]:
  """Train a model and log metrics over steps.

  ``rng`` is retained for source compatibility; PyTorch dropout uses the
  framework's global random state.
  """
  del rng
  metrics = MetricsLogger()
  train_batches = cycle(dataset_splits["train"])

  steps = tqdm(range(num_steps))
  for step in steps:
    steps.set_description(f"Step {step + 1}")
    state, batch_metrics = train_step(state, next(train_batches))
    metrics.log_step(split="train", **batch_metrics)

    if step % eval_every == 0:
      for eval_batch in dataset_splits["valid"]:
        metrics.log_step(split="valid", **eval_step(state, eval_batch))
      metrics.flush(step=step)

    steps.set_postfix_str(metrics.latest(["loss"]))

  return state, metrics.export()


def _prepare_batch(state, batch):
  return {
    "sequences": as_tensor(
      batch["sequences"], dtype=torch.float32, device=state.device
    ),
    "labels": as_tensor(batch["labels"], dtype=torch.float32, device=state.device),
  }


def train_step(state: TrainStateWithBatchNorm, batch, rng_dropout=None):
  """Run a training step and update parameters."""
  del rng_dropout
  batch = _prepare_batch(state, batch)
  state.model.train()
  state.optimizer.zero_grad(set_to_none=True)
  logits = state.model(batch["sequences"])
  loss = F.binary_cross_entropy_with_logits(logits, batch["labels"])
  loss.backward()
  state.optimizer.step()
  state.step += 1
  return state, {"loss": loss.detach().item()}


@torch.no_grad()
def eval_step(state: TrainStateWithBatchNorm, batch):
  """Evaluate the model on a single batch."""
  batch = _prepare_batch(state, batch)
  state.model.eval()
  logits = state.model(batch["sequences"])
  loss = F.binary_cross_entropy_with_logits(logits, batch["labels"])
  return {
    "loss": loss.item(),
    **compute_metrics(batch["labels"], logits),
  }


def compute_metrics(y_true: np.ndarray | torch.Tensor, logits):
  """Compute accuracy and auROC for model predictions."""
  y_true = torch.as_tensor(y_true).detach().cpu().numpy().reshape(-1)
  logits = torch.as_tensor(logits).detach().cpu().numpy().reshape(-1)
  probabilities = 1 / (1 + np.exp(-logits))
  auc = roc_auc_score(y_true, probabilities) if np.unique(y_true).size > 1 else 0.0
  return {
    "accuracy": float(accuracy_score(y_true, probabilities >= 0.5)),
    "auc": float(auc),
  }
