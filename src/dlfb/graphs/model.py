"""PyTorch GraphSAGE model for drug-drug interaction prediction."""

import torch
from torch import nn
from torch.nn import functional as F

from dlfb.graphs.dataset import Graph
from dlfb.utils.training import (
  TrainState as BaseTrainState,
  build_optimizer,
  make_generator,
)


class TrainState(BaseTrainState):
  """Training state for graph models."""


class DdiModel(nn.Module):
  """Graph-based model for predicting drug-drug interactions."""

  def __init__(
    self,
    n_nodes: int,
    embedding_dim: int,
    dropout_rate: float,
    last_layer_self: bool,
    degree_norm: bool,
    n_mlp_layers: int = 2,
  ):
    super().__init__()
    self.node_encoder = NodeEncoder(
      n_nodes,
      embedding_dim,
      last_layer_self,
      degree_norm,
      dropout_rate,
    )
    self.link_predictor = LinkPredictor(
      embedding_dim, n_mlp_layers, dropout_rate
    )

  def forward(
    self,
    graph: Graph,
    pairs: dict[str, torch.Tensor] | torch.Tensor,
    is_training: bool | None = None,
    is_pred: bool = False,
  ):
    if is_training is not None:
      self.train(is_training)
    embeddings = self.node_encoder(graph)
    if is_pred:
      pairs = torch.as_tensor(pairs, dtype=torch.long, device=embeddings.device)
      return self.link_predictor(
        embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]
      )

    return {
      pair_type: self.link_predictor(
        embeddings[pair[:, 0]], embeddings[pair[:, 1]]
      )
      for pair_type, pair in pairs.items()
    }

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainState:
    del dummy_input
    if rng is not None:
      torch.manual_seed(make_generator(rng).initial_seed())
    if device is not None:
      self.to(device)
    return TrainState(self, build_optimizer(self, tx, learning_rate))

  @staticmethod
  def add_mean_embedding(embeddings: torch.Tensor) -> torch.Tensor:
    mean_embedding = torch.mean(embeddings, dim=0, keepdim=True)
    return torch.cat([embeddings, mean_embedding], dim=0)


class NodeEncoder(nn.Module):
  """Encode nodes with a two-layer GraphSAGE model."""

  def __init__(
    self,
    n_nodes: int,
    embedding_dim: int,
    last_layer_self: bool,
    degree_norm: bool,
    dropout_rate: float,
  ):
    super().__init__()
    self.node_embeddings = nn.Embedding(n_nodes, embedding_dim)
    nn.init.xavier_uniform_(self.node_embeddings.weight)
    self.conv1 = SAGEConv(embedding_dim, with_self=True, degree_norm=degree_norm)
    self.conv2 = SAGEConv(
      embedding_dim,
      with_self=last_layer_self,
      degree_norm=degree_norm,
    )
    self.dropout = nn.Dropout(dropout_rate)

  def forward(self, graph: Graph) -> torch.Tensor:
    x = self.node_embeddings(graph.nodes["gid"])
    x = self.dropout(F.relu(self.conv1(graph, x)))
    return self.conv2(graph, x)


class SAGEConv(nn.Module):
  """GraphSAGE convolution with optional self-loops and degree normalization."""

  def __init__(self, embedding_dim: int, with_self: bool, degree_norm: bool):
    super().__init__()
    self.with_self = with_self
    self.degree_norm = degree_norm
    self.linear = nn.Linear(embedding_dim * 2, embedding_dim)

  def forward(self, graph: Graph, x: torch.Tensor) -> torch.Tensor:
    n_nodes = x.shape[0]
    senders, receivers = graph.senders, graph.receivers
    if self.with_self:
      all_nodes = torch.arange(n_nodes, device=x.device)
      senders = torch.cat([senders, all_nodes])
      receivers = torch.cat([receivers, all_nodes])

    messages = x
    if self.degree_norm:
      sender_degree = self._degree(senders, n_nodes, x.dtype)
      messages = self.normalize_by_degree(messages, sender_degree)
    aggregated = self._segment_mean(messages[senders], receivers, n_nodes)
    if self.degree_norm:
      receiver_degree = self._degree(receivers, n_nodes, x.dtype)
      aggregated = self.normalize_by_degree(aggregated, receiver_degree)
    return self.linear(torch.cat([x, aggregated], dim=-1))

  @staticmethod
  def _degree(indices: torch.Tensor, n_nodes: int, dtype) -> torch.Tensor:
    degree = torch.zeros(n_nodes, dtype=dtype, device=indices.device)
    return degree.index_add_(
      0, indices, torch.ones(indices.shape[0], dtype=dtype, device=indices.device)
    )

  @staticmethod
  def _segment_mean(
    values: torch.Tensor, indices: torch.Tensor, n_nodes: int
  ) -> torch.Tensor:
    output = torch.zeros(
      (n_nodes, values.shape[-1]), dtype=values.dtype, device=values.device
    )
    output.index_add_(0, indices, values)
    counts = torch.zeros(n_nodes, dtype=values.dtype, device=values.device)
    counts.index_add_(0, indices, torch.ones_like(indices, dtype=values.dtype))
    return output / counts.clamp_min(1).unsqueeze(-1)

  @staticmethod
  def normalize_by_degree(
    x: torch.Tensor, degree: torch.Tensor
  ) -> torch.Tensor:
    return x * torch.rsqrt(degree.clamp_min(1)).unsqueeze(-1)

  @staticmethod
  def get_n_nodes(graph: Graph) -> int:
    return next(iter(graph.nodes.values())).shape[0]


class LinkPredictor(nn.Module):
  """Predict interaction scores from pairs of node embeddings."""

  def __init__(self, embedding_dim: int, n_layers: int, dropout_rate: float):
    super().__init__()
    self.hidden = nn.ModuleList(
      [nn.Linear(embedding_dim, embedding_dim) for _ in range(max(0, n_layers - 1))]
    )
    self.dropout = nn.Dropout(dropout_rate)
    self.output = nn.Linear(embedding_dim, 1)

  def forward(
    self, sender_embeddings: torch.Tensor, receiver_embeddings: torch.Tensor
  ) -> torch.Tensor:
    x = sender_embeddings * receiver_embeddings
    for layer in self.hidden:
      x = self.dropout(F.relu(layer(x)))
    return self.output(x).squeeze(-1)
