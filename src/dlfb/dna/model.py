"""PyTorch models for transcription-factor binding prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from dlfb.utils.training import TrainState, create_train_state


class TrainStateWithBatchNorm(TrainState):
  """Backward-compatible name for the DNA model training state."""


class _SamePadConv1d(nn.Conv1d):
  """Conv1d with TensorFlow/JAX-style asymmetric ``SAME`` padding."""

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    total = self.kernel_size[0] - 1
    left = total // 2
    return super().forward(F.pad(x, (left, total - left)))


def _channels_first(x: torch.Tensor) -> torch.Tensor:
  if x.ndim != 3:
    raise ValueError("DNA model input must have shape (batch, length, 4).")
  if x.shape[-1] == 4:
    return x.transpose(1, 2)
  if x.shape[1] == 4:
    return x
  raise ValueError("DNA model input must contain four one-hot channels.")


class _StateFactoryMixin:
  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainStateWithBatchNorm:
    """Materialize lazy layers and pair the model with an optimizer."""
    return create_train_state(
      self,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
      seed=rng,
      state_cls=TrainStateWithBatchNorm,
    )


class ConvModel(_StateFactoryMixin, nn.Module):
  """Basic CNN model for binary sequence classification."""

  def __init__(
    self,
    conv_filters: int = 64,
    kernel_size: tuple[int] = (10,),
    dense_units: int = 128,
  ):
    super().__init__()
    kernel = kernel_size[0]
    self.conv1 = _SamePadConv1d(4, conv_filters, kernel)
    self.conv2 = _SamePadConv1d(conv_filters, conv_filters, kernel)
    self.fc1 = nn.LazyLinear(dense_units)
    self.fc2 = nn.Linear(dense_units, dense_units // 2)
    self.output = nn.Linear(dense_units // 2, 1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = _channels_first(x).float()
    x = F.max_pool1d(F.gelu(self.conv1(x)), 2)
    x = F.max_pool1d(F.gelu(self.conv2(x)), 2)
    x = torch.flatten(x, 1)
    x = F.gelu(self.fc1(x))
    x = F.gelu(self.fc2(x))
    return self.output(x)


class ConvModelV2(_StateFactoryMixin, nn.Module):
  """CNN with batch normalization and dropout for binary classification."""

  def __init__(
    self,
    conv_filters: int = 64,
    kernel_size: tuple[int] = (10,),
    dense_units: int = 128,
    dropout_rate: float = 0.2,
  ):
    super().__init__()
    kernel = kernel_size[0]
    self.conv1 = _SamePadConv1d(4, conv_filters, kernel)
    self.bn1 = nn.BatchNorm1d(conv_filters)
    self.conv2 = _SamePadConv1d(conv_filters, conv_filters, kernel)
    self.bn2 = nn.BatchNorm1d(conv_filters)
    self.fc1 = nn.LazyLinear(dense_units)
    self.fc2 = nn.Linear(dense_units, dense_units // 2)
    self.output = nn.Linear(dense_units // 2, 1)
    self.dropout = nn.Dropout(dropout_rate)

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ) -> torch.Tensor:
    if is_training is not None:
      self.train(is_training)
    x = _channels_first(x).float()
    x = F.max_pool1d(F.gelu(self.bn1(self.conv1(x))), 2)
    x = F.max_pool1d(F.gelu(self.bn2(self.conv2(x))), 2)
    x = torch.flatten(x, 1)
    x = self.dropout(F.gelu(self.fc1(x)))
    x = self.dropout(F.gelu(self.fc2(x)))
    return self.output(x)


class ConvBlock(nn.Module):
  """Convolutional block with batch norm, GELU, and max pooling."""

  def __init__(
    self, conv_filters: int, kernel_size: tuple[int], pool_size: int,
    in_channels: int | None = None,
  ):
    super().__init__()
    conv_cls = nn.LazyConv1d if in_channels is None else _SamePadConv1d
    if in_channels is None:
      self.conv = conv_cls(conv_filters, kernel_size[0], padding="same")
    else:
      self.conv = conv_cls(in_channels, conv_filters, kernel_size[0])
    self.norm = nn.BatchNorm1d(conv_filters)
    self.pool_size = pool_size

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.max_pool1d(F.gelu(self.norm(self.conv(x))), self.pool_size)


class TransformerBlock(nn.Module):
  """Pre-normalized self-attention and feed-forward residual block."""

  def __init__(
    self,
    embedding_dim: int = 64,
    num_heads: int = 8,
    dense_units: int = 64,
    dropout_rate: float = 0.2,
  ):
    super().__init__()
    self.norm1 = nn.LayerNorm(embedding_dim)
    self.attention = nn.MultiheadAttention(
      embedding_dim, num_heads, dropout=dropout_rate, batch_first=True
    )
    self.norm2 = nn.LayerNorm(embedding_dim)
    self.fc1 = nn.Linear(embedding_dim, dense_units)
    self.fc2 = nn.Linear(dense_units, embedding_dim)
    self.dropout = nn.Dropout(dropout_rate)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    normalized = self.norm1(x)
    attended, _ = self.attention(normalized, normalized, normalized)
    x = x + attended
    return x + self.fc2(self.dropout(F.gelu(self.fc1(self.norm2(x)))))


class MLPBlock(nn.Module):
  """Dense, GELU, and dropout block."""

  def __init__(self, dense_units: int, dropout_rate: float = 0.0):
    super().__init__()
    self.dense = nn.LazyLinear(dense_units)
    self.dropout = nn.Dropout(dropout_rate)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.dropout(F.gelu(self.dense(x)))


class ConvTransformerModel(_StateFactoryMixin, nn.Module):
  """Model combining CNN, transformer, and MLP blocks."""

  def __init__(
    self,
    num_conv_blocks: int = 2,
    conv_filters: int = 64,
    kernel_size: tuple[int] = (10,),
    num_mlp_blocks: int = 2,
    dense_units: int = 128,
    dropout_rate: float = 0.2,
    num_transformer_blocks: int = 0,
    num_transformer_heads: int = 8,
    transformer_dense_units: int = 64,
  ):
    super().__init__()
    self.conv_blocks = nn.ModuleList(
      [
        ConvBlock(
          conv_filters,
          kernel_size,
          pool_size=2,
          in_channels=4 if index == 0 else conv_filters,
        )
        for index in range(num_conv_blocks)
      ]
    )
    self.transformer_blocks = nn.ModuleList(
      [
        TransformerBlock(
          embedding_dim=conv_filters,
          num_heads=num_transformer_heads,
          dense_units=transformer_dense_units,
          dropout_rate=dropout_rate,
        )
        for _ in range(num_transformer_blocks)
      ]
    )
    self.mlp_blocks = nn.ModuleList(
      [
        MLPBlock(dense_units // (index + 1), dropout_rate)
        for index in range(num_mlp_blocks)
      ]
    )
    self.output = nn.LazyLinear(1)

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ) -> torch.Tensor:
    if is_training is not None:
      self.train(is_training)
    x = _channels_first(x).float()
    for block in self.conv_blocks:
      x = block(x)
    x = x.transpose(1, 2)
    for block in self.transformer_blocks:
      x = block(x)
    x = torch.flatten(x, 1)
    for block in self.mlp_blocks:
      x = block(x)
    return self.output(x)
