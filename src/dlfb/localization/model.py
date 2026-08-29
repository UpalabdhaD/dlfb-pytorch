"""PyTorch VQ-VAE for protein-localization microscopy images."""

import torch
from torch import nn
from torch.nn import functional as F

from dlfb.utils.training import TrainState as BaseTrainState
from dlfb.utils.training import create_train_state


def get_model(num_classes, **model_params):
  return LocalizationModel(num_classes=num_classes, **model_params)


def get_num_embeddings(state) -> int:
  model = getattr(state, "model", state)
  return model.vector_quantizer.num_embeddings


class TrainState(BaseTrainState):
  """Training state for localization models."""


def _channels_first(x: torch.Tensor) -> torch.Tensor:
  if x.ndim != 4:
    raise ValueError("Localization images must be a four-dimensional batch.")
  if x.shape[-1] == 1:
    return x.permute(0, 3, 1, 2)
  return x


class LocalizationModel(nn.Module):
  """VQ-VAE model with a fully connected classification head."""

  def __init__(
    self,
    embedding_dim: int,
    num_embeddings: int,
    commitment_cost: float,
    num_classes: int,
    dropout_rate: float,
    classification_head_layers: int,
  ):
    super().__init__()
    self.encoder = Encoder(embedding_dim)
    self.vector_quantizer = VectorQuantizer(
      num_embeddings, embedding_dim, commitment_cost
    )
    self.decoder = Decoder(embedding_dim)
    self.classification_head = ClassificationHead(
      num_classes, dropout_rate, classification_head_layers
    )

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ):
    if is_training is not None:
      self.train(is_training)
    x = _channels_first(x).float()
    encoded = self.encoder(x)
    quantized, perplexity, codebook_loss, commitment_loss = (
      self.vector_quantizer(encoded)
    )
    decoded = self.decoder(quantized)
    logits = self.classification_head(torch.flatten(quantized, 1))
    return decoded, perplexity, codebook_loss, commitment_loss, logits

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainState:
    return create_train_state(
      self,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
      seed=rng,
      state_cls=TrainState,
    )

  def get_encoding_indices(self, x: torch.Tensor) -> torch.Tensor:
    encoded = self.encoder(_channels_first(x).float())
    return self.vector_quantizer.get_closest_codebook_indices(encoded)


class Encoder(nn.Module):
  """Convolutional encoder producing latent feature maps."""

  def __init__(self, latent_dim: int):
    super().__init__()
    self.conv1 = nn.Conv2d(1, latent_dim // 2, 4, stride=2, padding=1)
    self.conv2 = nn.Conv2d(latent_dim // 2, latent_dim, 4, stride=2, padding=1)
    self.conv3 = nn.Conv2d(latent_dim, latent_dim, 3, padding=1)
    self.res_block1 = ResnetBlock(latent_dim)
    self.res_block2 = ResnetBlock(latent_dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = F.relu(self.conv1(x))
    x = F.relu(self.conv2(x))
    x = self.conv3(x)
    return self.res_block2(self.res_block1(x))


def _group_count(channels: int) -> int:
  for groups in range(min(32, channels), 0, -1):
    if channels % groups == 0:
      return groups
  return 1


class ResnetBlock(nn.Module):
  """Residual convolutional block with GroupNorm and SiLU activation."""

  def __init__(self, latent_dim: int):
    super().__init__()
    groups = _group_count(latent_dim)
    self.norm1 = nn.GroupNorm(groups, latent_dim)
    self.conv1 = nn.Conv2d(latent_dim, latent_dim, 3, padding=1)
    self.norm2 = nn.GroupNorm(groups, latent_dim)
    self.conv2 = nn.Conv2d(latent_dim, latent_dim, 3, padding=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    hidden = self.conv1(F.silu(self.norm1(x)))
    hidden = self.conv2(F.silu(self.norm2(hidden)))
    return x + hidden


class VectorQuantizer(nn.Module):
  """Nearest-neighbor vector quantizer with a straight-through estimator."""

  def __init__(
    self, num_embeddings: int, embedding_dim: int, commitment_cost: float
  ):
    super().__init__()
    self.num_embeddings = num_embeddings
    self.embedding_dim = embedding_dim
    self.commitment_cost = commitment_cost
    self.codebook = nn.Embedding(num_embeddings, embedding_dim)
    nn.init.kaiming_uniform_(self.codebook.weight)

  def forward(self, inputs: torch.Tensor):
    quantized, encoding_indices = self.quantize(inputs)
    codebook_loss, commitment_loss = self.compute_losses(inputs, quantized)
    perplexity = self.calculate_perplexity(encoding_indices)
    ste = self.get_straight_through_estimator(quantized, inputs)
    return ste, perplexity, codebook_loss, commitment_loss

  def quantize(self, inputs: torch.Tensor):
    indices = self.get_closest_codebook_indices(inputs)
    quantized = F.embedding(indices, self.codebook.weight).permute(0, 3, 1, 2)
    return quantized.contiguous(), indices

  def get_closest_codebook_indices(self, inputs: torch.Tensor) -> torch.Tensor:
    distances = self.calculate_distances(inputs)
    flat_indices = torch.argmin(distances, dim=1)
    return flat_indices.reshape(inputs.shape[0], inputs.shape[2], inputs.shape[3])

  def calculate_distances(self, inputs: torch.Tensor) -> torch.Tensor:
    flat_inputs = inputs.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim)
    return (
      torch.sum(flat_inputs.square(), dim=1, keepdim=True)
      - 2 * torch.matmul(flat_inputs, self.codebook.weight.T)
      + torch.sum(self.codebook.weight.square(), dim=1).unsqueeze(0)
    )

  def compute_losses(self, inputs: torch.Tensor, quantized: torch.Tensor):
    codebook_loss = F.mse_loss(quantized, inputs.detach())
    commitment_loss = self.commitment_cost * F.mse_loss(
      quantized.detach(), inputs
    )
    return codebook_loss, commitment_loss

  def calculate_perplexity(self, encoding_indices: torch.Tensor) -> torch.Tensor:
    encodings = F.one_hot(
      encoding_indices.reshape(-1), num_classes=self.num_embeddings
    ).float()
    average_probabilities = encodings.mean(dim=0)
    return torch.exp(
      -torch.sum(average_probabilities * torch.log(average_probabilities + 1e-10))
    )

  @staticmethod
  def get_straight_through_estimator(
    quantized: torch.Tensor, inputs: torch.Tensor
  ) -> torch.Tensor:
    return inputs + (quantized - inputs).detach()


class ClassificationHead(nn.Module):
  """Fully connected classification head with optional dropout."""

  def __init__(self, num_classes: int, dropout_rate: float, layers: int):
    super().__init__()
    modules: list[nn.Module] = []
    for _ in range(max(0, layers - 1)):
      modules.extend([nn.LazyLinear(1000), nn.ReLU(), nn.Dropout(dropout_rate)])
    modules.append(nn.LazyLinear(num_classes))
    self.layers = nn.Sequential(*modules)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.layers(x)


class Decoder(nn.Module):
  """Decode quantized representations back to microscopy images."""

  def __init__(self, latent_dim: int):
    super().__init__()
    self.res_block1 = ResnetBlock(latent_dim)
    self.res_block2 = ResnetBlock(latent_dim)
    self.upsample1 = Upsample(latent_dim, latent_dim // 2, 2)
    self.upsample2 = Upsample(latent_dim // 2, 1, 2)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.res_block2(self.res_block1(x))
    x = F.relu(self.upsample1(x))
    return self.upsample2(x)


class Upsample(nn.Module):
  """Bilinear upsampling followed by a convolution."""

  def __init__(self, in_channels: int, out_channels: int, upfactor: int):
    super().__init__()
    self.upfactor = upfactor
    self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(
      x, scale_factor=self.upfactor, mode="bilinear", align_corners=False
    )
    return self.conv(x)
