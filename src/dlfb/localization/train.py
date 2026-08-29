import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from dlfb.localization.dataset import Dataset
from dlfb.localization.model import TrainState
from dlfb.metrics import accuracy_score
from dlfb.utils.metrics_logger import MetricsLogger
from dlfb.utils.restore import restorable
from dlfb.utils.training import as_tensor, make_generator


@restorable
def train(
  state: TrainState,
  rng: torch.Generator | int | None,
  dataset_splits: dict[str, Dataset],
  num_epochs: int,
  batch_size: int,
  classification_weight: float,
  eval_every: int = 10,
) -> tuple[TrainState, dict[str, dict[str, list[dict[str, float]]]]]:
  """Train the VQ-VAE with its optional classification objective."""
  metrics = MetricsLogger()
  generator = make_generator(rng)
  epochs = tqdm(range(num_epochs))
  for epoch in epochs:
    epochs.set_description(f"Epoch {epoch + 1}")
    for batch in dataset_splits["train"].get_batches(generator, batch_size):
      state, batch_metrics = train_step(
        state, batch, None, classification_weight
      )
      metrics.log_step(split="train", **batch_metrics)

    if epoch % eval_every == 0:
      for batch in dataset_splits["valid"].get_batches(generator, batch_size):
        metrics.log_step(
          split="valid", **eval_step(state, batch, classification_weight)
        )

    metrics.flush(epoch=epoch)
    epochs.set_postfix_str(metrics.latest(["total_loss"]))
  return state, metrics.export()


def _prepare_batch(state: TrainState, batch):
  return {
    "frame_ids": batch["frame_ids"],
    "images": as_tensor(batch["images"], dtype=torch.float32, device=state.device),
    "labels": as_tensor(batch["labels"], dtype=torch.long, device=state.device),
  }


def _forward_metrics(state, batch, classification_weight):
  reconstructed, perplexity, codebook_loss, commitment_loss, logits = (
    state.model(batch["images"])
  )
  loss_components = {
    "recon_loss": F.mse_loss(reconstructed, batch["images"]),
    "codebook_loss": codebook_loss,
    "commitment_loss": commitment_loss,
    "classification_loss": classification_weight
    * F.cross_entropy(logits, batch["labels"]),
  }
  total_loss = sum_loss_components(**loss_components)
  metrics = {
    "total_loss": total_loss,
    "perplexity": perplexity,
    "accuracy": accuracy_score(batch["labels"], logits.argmax(-1)),
    **loss_components,
  }
  return total_loss, metrics


def _to_float_metrics(metrics):
  return {name: value.detach().item() for name, value in metrics.items()}


def train_step(
  state: TrainState,
  batch: dict[str, torch.Tensor],
  rng_dropout,
  classification_weight: float,
) -> tuple[TrainState, dict[str, float]]:
  """Train for a single step."""
  del rng_dropout
  batch = _prepare_batch(state, batch)
  state.model.train()
  state.optimizer.zero_grad(set_to_none=True)
  total_loss, metrics = _forward_metrics(state, batch, classification_weight)
  total_loss.backward()
  state.optimizer.step()
  state.step += 1
  return state, _to_float_metrics(metrics)


@torch.no_grad()
def eval_step(state, batch, classification_weight):
  state.model.eval()
  batch = _prepare_batch(state, batch)
  _, metrics = _forward_metrics(state, batch, classification_weight)
  return _to_float_metrics(metrics)


def sum_loss_components(
  recon_loss, codebook_loss, commitment_loss, classification_loss
):
  return recon_loss + codebook_loss + commitment_loss + classification_loss
