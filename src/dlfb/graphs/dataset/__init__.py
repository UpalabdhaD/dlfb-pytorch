"""PyTorch-native graph dataset containers."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from dlfb.graphs.dataset.pairs import Pairs


@dataclass
class Graph:
  """Minimal graph container used by the chapter's GraphSAGE implementation."""

  nodes: dict[str, torch.Tensor]
  senders: torch.Tensor
  receivers: torch.Tensor
  n_node: torch.Tensor
  n_edge: torch.Tensor
  edges: torch.Tensor | None = None
  globals: torch.Tensor | None = None

  def to(self, device: torch.device | str) -> "Graph":
    return Graph(
      nodes={name: value.to(device) for name, value in self.nodes.items()},
      senders=self.senders.to(device),
      receivers=self.receivers.to(device),
      n_node=self.n_node.to(device),
      n_edge=self.n_edge.to(device),
      edges=None if self.edges is None else self.edges.to(device),
      globals=None if self.globals is None else self.globals.to(device),
    )


@dataclass
class Dataset:
  """Graph dataset with nodes, edge pairs, and optional annotations."""

  n_nodes: int
  graph: Graph
  pairs: Pairs
  annotation: pd.DataFrame = field(default_factory=pd.DataFrame)

  def subset(
    self, node_ids: torch.Tensor, keep_original_ids: bool = True
  ) -> "Dataset":
    """Create a subset based on the given global node IDs."""
    node_ids = torch.as_tensor(node_ids, dtype=torch.long).cpu()
    if keep_original_ids:
      gid = node_ids
      n_nodes = self.n_nodes
    else:
      gid = torch.arange(node_ids.shape[0])
      n_nodes = node_ids.shape[0]

    lookup = {key: index for index, key in enumerate(node_ids.tolist())}
    graph = self.subset_graph(lookup, gid)
    pairs = self.subset_pairs(lookup)
    annotation = self.subset_annotation(lookup)
    return Dataset(n_nodes, graph, pairs, annotation)

  def subset_graph(self, lookup, gid) -> Graph:
    """Filter nodes and reindex graph edges."""
    ids = list(lookup)
    senders = self.graph.senders.cpu().numpy()
    receivers = self.graph.receivers.cpu().numpy()
    edge_mask = np.isin(senders, ids) & np.isin(receivers, ids)
    subset_senders = torch.tensor(
      [lookup[key] for key in senders[edge_mask].tolist()], dtype=torch.long
    )
    subset_receivers = torch.tensor(
      [lookup[key] for key in receivers[edge_mask].tolist()], dtype=torch.long
    )
    return Graph(
      nodes={"gid": gid.long()},
      edges=None,
      senders=subset_senders,
      receivers=subset_receivers,
      n_node=torch.tensor([len(ids)], dtype=torch.long),
      n_edge=torch.tensor([int(edge_mask.sum())], dtype=torch.long),
      globals=None,
    )

  def subset_pairs(self, lookup: dict[int, int]) -> Pairs:
    """Filter and reindex positive and negative pairs."""
    ids = list(lookup)
    pairs = {}
    for pair_type in ["pos", "neg"]:
      values = getattr(self.pairs, pair_type).cpu().numpy()
      mask = np.isin(values[:, 0], ids) & np.isin(values[:, 1], ids)
      selected = values[mask]
      if selected.size == 0:
        pairs[pair_type] = torch.empty((0, 2), dtype=torch.long)
      else:
        pairs[pair_type] = torch.tensor(
          [[lookup[int(sender)], lookup[int(receiver)]] for sender, receiver in selected],
          dtype=torch.long,
        )
    return Pairs(pos=pairs["pos"], neg=pairs["neg"])

  def subset_annotation(self, lookup: dict[int, int]) -> pd.DataFrame:
    """Subset and reindex node annotations."""
    if self.annotation.empty:
      return self.annotation.copy()
    lookup_df = pd.DataFrame(
      {"node_id": lookup.keys(), "new_node_id": lookup.values()}
    )
    annotation = pd.merge(lookup_df, self.annotation, on="node_id", how="left")
    return annotation.drop(columns=["node_id"]).rename(
      columns={"new_node_id": "node_id"}
    )
