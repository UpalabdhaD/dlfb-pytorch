"""Checkpoint helpers for PyTorch chapter models."""

import json
from functools import wraps
from pathlib import Path

import torch

from dlfb.log import log
from dlfb.utils.training import TrainState


def _checkpoint_file(store_path: str | Path) -> Path:
  path = Path(store_path).expanduser().resolve()
  return path if path.suffix == ".pt" else path / "checkpoint.pt"


def restore(store_path, state: TrainState):
  """Restore a train state and metrics from a PyTorch checkpoint."""
  return restore_checkpoint(_checkpoint_file(store_path), state)


def store(store_path, state: TrainState, metrics) -> None:
  """Store a train state and serializable metrics."""
  save_final_checkpoint(_checkpoint_file(store_path), state, metrics)


def restorable(train_fn):
  """Add optional restore-or-train checkpoint behavior to a train function."""

  @wraps(train_fn)
  def wrapper(state, store_path: str | None = None, **kwargs):
    if store_path:
      checkpoint_file = _checkpoint_file(store_path)
      try:
        state, metrics = restore_checkpoint(checkpoint_file, state)
      except FileNotFoundError:
        log.debug("Training new model and checkpointing state and metrics...")
        state, metrics = train_fn(state, **kwargs)
        save_final_checkpoint(checkpoint_file, state, metrics)
    else:
      log.debug("Training new model without checkpointing...")
      state, metrics = train_fn(state, **kwargs)
    return state, metrics

  return wrapper


def restore_checkpoint(checkpoint_file: str | Path, state: TrainState):
  """Load model/optimizer state on the model's current device."""
  path = Path(checkpoint_file)
  if not path.exists():
    raise FileNotFoundError(path)
  try:
    restored = torch.load(path, map_location=state.device, weights_only=True)
  except TypeError:  # PyTorch before the ``weights_only`` argument.
    restored = torch.load(path, map_location=state.device)
  state.load_state_dict(restored["state"])
  log.debug("Train state and metrics restored from checkpoint")
  return state, restored.get("metrics", {})


def save_final_checkpoint(checkpoint_file, state: TrainState, metrics):
  """Atomically save the final train state and JSON-compatible metrics."""
  path = Path(checkpoint_file)
  path.parent.mkdir(parents=True, exist_ok=True)
  # Round-trip through JSON so checkpoint metadata remains simple and safe for
  # ``weights_only=True`` loading.
  safe_metrics = json.loads(json.dumps(metrics))
  temporary = path.with_suffix(path.suffix + ".tmp")
  torch.save({"state": state.state_dict(), "metrics": safe_metrics}, temporary)
  temporary.replace(path)
