from typing import Literal

import torch

from dlfb.metrics import (
  calculate_false_positives,
  calculate_true_positives,
)


def precision_score(
  y_true: torch.Tensor,
  y_preds: torch.Tensor,
  n_labels: int,
  average: Literal["macro", "micro", "weighted"],
) -> torch.Tensor:
  """Computes precision score with macro, micro, or weighted averaging."""
  y_true = torch.as_tensor(y_true)
  y_preds = torch.as_tensor(y_preds, device=y_true.device)
  labels = torch.arange(int(n_labels), device=y_true.device)
  precisions = torch.stack(
    [calculate_precision_per_class(y_true, y_preds, label) for label in labels]
  )

  match average:
    case "macro":
      precision = torch.mean(precisions)
    case "micro":
      tp = torch.sum(y_preds == y_true)
      fp = torch.sum(y_preds != y_true)
      precision = tp / (tp + fp + 1e-8)  # Avoid division by zero.
    case "weighted":
      support = torch.stack([torch.sum(y_true == label) for label in labels])
      precision = torch.sum(
        precisions * (support / (torch.sum(support) + 1e-8))
      )
    case _:
      raise ValueError(f"Unsupported average type: {average}")

  return precision


def calculate_precision_per_class(
  y_true: torch.Tensor, y_pred: torch.Tensor, label: int
) -> torch.Tensor:
  """Computes precision for a single class."""
  y_true = torch.as_tensor(y_true)
  y_pred = torch.as_tensor(y_pred, device=y_true.device)
  tp = calculate_true_positives(y_true, y_pred, label)
  fp = calculate_false_positives(y_true, y_pred, label)
  return tp.float() / (tp + fp + 1e-8)  # Avoid division by zero.
