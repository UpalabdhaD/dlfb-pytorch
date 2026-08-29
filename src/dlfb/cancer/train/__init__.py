from typing import Any, Callable

import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm

from dlfb.cancer.dataset import Dataset
from dlfb.cancer.dataset.preprocessors import crop
from dlfb.cancer.model import TrainStateWithBatchNorm
from dlfb.cancer.train.handlers import BatchHandler
from dlfb.cancer.train.handlers.samplers import repeating_sampler
from dlfb.metrics.precision import precision_score
from dlfb.metrics.recall import recall_score
from dlfb.utils.metrics_logger import MetricsLogger
from dlfb.utils.restore import restorable
from dlfb.utils.training import as_tensor, make_generator


@restorable
def train(
  state: TrainStateWithBatchNorm,
  rng: torch.Generator | int | None,
  dataset_splits: dict[str, Dataset],
  num_steps: int,
  batch_size: int,
  preprocessor: Callable = crop,
  sampler: Callable = repeating_sampler,
  augmentor: Callable | None = None,
  eval_every: int = 10,
) -> tuple[TrainStateWithBatchNorm, dict]:
  """Train a skin-lesion classifier and log batch metrics."""
  num_classes = dataset_splits["train"].num_classes
  metrics = MetricsLogger()
  generator = make_generator(rng)
  train_batches = BatchHandler(preprocessor, sampler, augmentor).get_batches(
    dataset_splits["train"], batch_size, generator
  )

  steps = tqdm(range(num_steps))
  for step in steps:
    steps.set_description(f"Step {step + 1}")
    state, batch_metrics = train_step(
      state, next(train_batches), None, num_classes
    )
    metrics.log_step(split="train", **batch_metrics)

    if step % eval_every == 0:
      for batch in BatchHandler(preprocessor).get_batches(
        dataset_splits["valid"], batch_size, generator
      ):
        metrics.log_step(
          split="valid", **eval_step(state, batch, num_classes)
        )
      metrics.flush(step=step)

    steps.set_postfix_str(metrics.latest(["loss"]))
  return state, metrics.export()


def _prepare_batch(state, batch):
  return {
    "frame_ids": batch["frame_ids"],
    "images": as_tensor(batch["images"], dtype=torch.float32, device=state.device),
    "labels": as_tensor(batch["labels"], dtype=torch.long, device=state.device),
  }


def train_step(
  state: TrainStateWithBatchNorm,
  batch: dict[str, Any],
  rng_dropout,
  num_classes: int,
) -> tuple[TrainStateWithBatchNorm, dict[str, float]]:
  """Perform one classifier optimization step."""
  del rng_dropout
  batch = _prepare_batch(state, batch)
  state.model.train()
  state.optimizer.zero_grad(set_to_none=True)
  logits = state.model(batch["images"])
  loss = F.cross_entropy(logits, batch["labels"])
  loss.backward()
  state.optimizer.step()
  state.step += 1
  return state, {
    "loss": loss.detach().item(),
    **compute_metrics(batch["labels"], logits, num_classes),
  }


@torch.no_grad()
def eval_step(
  state: TrainStateWithBatchNorm, batch: dict[str, Any], num_classes: int
):
  """Evaluate classifier performance on a batch."""
  batch = _prepare_batch(state, batch)
  state.model.eval()
  logits = state.model(batch["images"])
  loss = F.cross_entropy(logits, batch["labels"])
  return {
    "loss": loss.item(),
    **compute_metrics(batch["labels"], logits, num_classes),
  }


def compute_metrics(
  y_true: torch.Tensor, logits: torch.Tensor, n_labels: int
) -> dict[str, float]:
  """Compute weighted precision and recall from logits and labels."""
  y_pred = torch.argmax(logits, dim=1)
  return {
    "recall_weighted": recall_score(
      y_true, y_pred, n_labels, average="weighted"
    ).item(),
    "precision_weighted": precision_score(
      y_true, y_pred, n_labels, average="weighted"
    ).item(),
  }


def get_predictions(
  state: TrainStateWithBatchNorm,
  dataset: Dataset,
  preprocessor: Callable,
  batch_size: int = 32,
) -> pd.DataFrame:
  """Generate predictions for an entire dataset."""
  dfs = []
  for batch in BatchHandler(preprocessor).get_batches(
    dataset, batch_size, torch.Generator().manual_seed(42)
  ):
    predictions = predict(state, batch["images"]).cpu().tolist()
    dfs.append(
      pd.DataFrame({"frame_id": batch["frame_ids"].tolist(), "pred": predictions})
    )
  return pd.concat(dfs).merge(
    dataset.metadata[["frame_id", "class", "label"]], on="frame_id"
  )


@torch.no_grad()
def predict(state: TrainStateWithBatchNorm, images) -> torch.Tensor:
  """Return predicted class labels from model logits."""
  state.model.eval()
  images = as_tensor(images, dtype=torch.float32, device=state.device)
  return torch.argmax(state.model(images), dim=-1)
