"""PyTorch training loop and losses for graph link prediction."""

from typing import Callable

import torch
from torch.nn import functional as F
from tqdm import tqdm

from dlfb.graphs.dataset import Dataset, Graph
from dlfb.graphs.model import TrainState
from dlfb.utils.metrics_logger import MetricsLogger
from dlfb.utils.restore import restorable
from dlfb.utils.training import make_generator


@restorable
def train(
  state: TrainState,
  rng: torch.Generator | int | None,
  dataset_splits: dict[str, Dataset],
  num_epochs: int,
  loss_fn: Callable,
  norm_loss: bool = False,
  eval_every: int = 10,
) -> tuple[TrainState, dict[str, dict[str, list[dict[str, float]]]]]:
  """Train the drug-drug interaction model."""
  metrics = MetricsLogger()
  batch_size = optimal_batch_size(dataset_splits)
  generator = make_generator(rng)

  epochs = tqdm(range(num_epochs))
  for epoch in epochs:
    epochs.set_description(f"Epoch {epoch + 1}")
    for pairs_batch in dataset_splits["train"].pairs.get_train_batches(
      batch_size, generator, generator
    ):
      state, batch_metrics = train_step(
        state,
        dataset_splits["train"].graph,
        pairs_batch,
        None,
        loss_fn,
        norm_loss,
      )
      metrics.log_step(split="train", **batch_metrics)

    if epoch % eval_every == 0:
      for pairs_batch in dataset_splits["valid"].pairs.get_eval_batches(
        batch_size
      ):
        metrics.log_step(
          split="valid",
          **eval_step(
            state,
            dataset_splits["valid"].graph,
            pairs_batch,
            loss_fn,
            norm_loss,
          ),
        )

    metrics.flush(epoch=epoch)
    epochs.set_postfix_str(metrics.latest(["hits@20"]))

  return state, metrics.export()


def optimal_batch_size(
  dataset_splits: dict[str, Dataset], remainder_tolerance: float = 0.125
) -> int:
  """Choose a batch size that avoids large remainders across splits."""
  lengths = [
    min(dataset.pairs.pos.shape[0], dataset.pairs.neg.shape[0])
    for dataset in dataset_splits.values()
  ]
  remainder_thresholds = [int(length * remainder_tolerance) for length in lengths]
  max_possible_batch_size = min(lengths)
  for batch_size in range(max_possible_batch_size, 0, -1):
    remainders = [length % batch_size for length in lengths]
    if all(
      remainder <= threshold
      for remainder, threshold in zip(remainders, remainder_thresholds)
    ):
      return batch_size
  return max_possible_batch_size


def binary_log_loss(scores: dict[str, torch.Tensor]) -> torch.Tensor:
  """Compute stable binary log loss for positive and negative pairs."""
  return F.softplus(-scores["pos"]).mean() + F.softplus(scores["neg"]).mean()


def auc_loss(scores: dict[str, torch.Tensor]) -> torch.Tensor:
  """Compute the pairwise squared AUC surrogate loss."""
  return torch.square(1 - (scores["pos"] - scores["neg"])).sum()


def _prepare_inputs(state: TrainState, graph: Graph, pairs):
  graph = graph.to(state.device)
  pairs = {
    name: torch.as_tensor(value, dtype=torch.long, device=state.device)
    for name, value in pairs.items()
  }
  return graph, pairs


def train_step(
  state: TrainState,
  graph: Graph,
  pairs: dict[str, torch.Tensor],
  rng_dropout=None,
  loss_fn: Callable = binary_log_loss,
  norm_loss: bool = False,
) -> tuple[TrainState, dict[str, float]]:
  """Perform a single optimization step."""
  del rng_dropout
  graph, pairs = _prepare_inputs(state, graph, pairs)
  state.model.train()
  state.optimizer.zero_grad(set_to_none=True)
  scores = state.model(graph, pairs)
  loss = loss_fn(scores)
  loss.backward()
  state.optimizer.step()
  state.step += 1
  reported_loss = loss.detach()
  if norm_loss:
    reported_loss = reported_loss / (pairs["pos"].shape[0] + pairs["neg"].shape[0])
  return state, {
    "loss": reported_loss.item(),
    "hits@20": evaluate_hits_at_20(scores).item(),
  }


@torch.no_grad()
def eval_step(
  state: TrainState,
  graph: Graph,
  pairs: dict[str, torch.Tensor],
  loss_fn: Callable = binary_log_loss,
  norm_loss: bool = False,
) -> dict[str, float]:
  """Evaluate loss and hits@20 for one pair batch."""
  graph, pairs = _prepare_inputs(state, graph, pairs)
  state.model.eval()
  scores = state.model(graph, pairs)
  loss = loss_fn(scores)
  if norm_loss:
    loss = loss / (pairs["pos"].shape[0] + pairs["neg"].shape[0])
  return {
    "loss": loss.item(),
    "hits@20": evaluate_hits_at_20(scores).item(),
  }


def evaluate_hits_at_20(scores: dict[str, torch.Tensor]) -> torch.Tensor:
  """Compute positive-edge hits at the 20th-highest negative score."""
  if scores["neg"].numel() == 0 or scores["pos"].numel() == 0:
    return torch.tensor(0.0, device=scores["pos"].device)
  k = min(20, scores["neg"].numel())
  threshold = torch.topk(scores["neg"], k).values[-1]
  return (scores["pos"] > threshold).float().mean()
