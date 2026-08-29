import numpy as np
import pandas as pd
import torch
from ogb.linkproppred import LinkPropPredDataset

from dlfb.graphs.dataset import Dataset, Graph
from dlfb.graphs.dataset.pairs import Pairs
from dlfb.utils.training import make_generator


class DatasetBuilder:
  """Build dataset splits for drug-drug interaction modeling."""

  def __init__(self, path):
    self.path = path

  def build(
    self,
    node_limit: int | None = None,
    rng: torch.Generator | int | None = None,
    keep_original_ids: bool = False,
  ) -> dict[str, Dataset]:
    dataset_splits = {}
    n_nodes, split_pairs = self.download()
    annotation = self.prepare_annotation()

    for name, split in split_pairs.items():
      pos_pairs, neg_pairs = split["edge"], split["edge_neg"]
      graph = self.prepare_graph(n_nodes, pos_pairs)
      pairs = self.prepare_pairs(graph, pos_pairs, neg_pairs)
      dataset_splits[name] = Dataset(n_nodes, graph, pairs, annotation)

    if node_limit and rng is not None:
      dataset_splits = self.subset(
        dataset_splits, rng, node_limit, keep_original_ids
      )
    return dataset_splits

  def download(self) -> tuple[int, dict]:
    raw = LinkPropPredDataset(name="ogbl-ddi", root=self.path)
    n_nodes = raw[0]["num_nodes"]
    split_pairs = raw.get_edge_split()
    split_pairs["train"]["edge_neg"] = None
    return n_nodes, split_pairs

  def prepare_annotation(self) -> pd.DataFrame:
    ddi_descriptions = pd.read_csv(
      f"{self.path}/ogbl_ddi/mapping/ddi_description.csv.gz"
    )
    node_to_dbid_lookup = pd.read_csv(
      f"{self.path}/ogbl_ddi/mapping/nodeidx2drugid.csv.gz"
    )
    first_drug = ddi_descriptions.loc[
      :, ["first drug id", "first drug name"]
    ].rename(columns={"first drug id": "dbid", "first drug name": "drug_name"})
    second_drug = ddi_descriptions.loc[
      :, ["second drug id", "second drug name"]
    ].rename(
      columns={"second drug id": "dbid", "second drug name": "drug_name"}
    )
    dbid_to_name_lookup = (
      pd.concat([first_drug, second_drug]).drop_duplicates().reset_index(drop=True)
    )
    return pd.merge(
      node_to_dbid_lookup.rename(
        columns={"drug id": "dbid", "node idx": "node_id"}
      ),
      dbid_to_name_lookup,
      on="dbid",
      how="inner",
    )

  def prepare_graph(self, n_nodes: int, pos_pairs) -> Graph:
    pos_pairs = torch.as_tensor(pos_pairs, dtype=torch.long)
    senders, receivers = self.make_undirected(pos_pairs[:, 0], pos_pairs[:, 1])
    return Graph(
      nodes={"gid": torch.arange(n_nodes, dtype=torch.long)},
      edges=None,
      senders=senders,
      receivers=receivers,
      n_node=torch.tensor([n_nodes], dtype=torch.long),
      n_edge=torch.tensor([len(senders)], dtype=torch.long),
      globals=None,
    )

  @staticmethod
  def make_undirected(
    senders: torch.Tensor, receivers: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.cat((senders, receivers)),
      torch.cat((receivers, senders)),
    )

  def prepare_pairs(
    self, graph: Graph, pos_pairs, neg_pairs=None
  ) -> Pairs:
    pos_pairs = torch.as_tensor(pos_pairs, dtype=torch.long)
    if neg_pairs is None:
      neg_pairs = self.infer_negative_pairs(graph)
    return Pairs(pos=pos_pairs, neg=torch.as_tensor(neg_pairs, dtype=torch.long))

  def infer_negative_pairs(self, graph: Graph) -> torch.Tensor:
    n_nodes = int(graph.n_node[0])
    neg_adj_mask = np.ones((n_nodes, n_nodes), dtype=np.uint8)
    neg_adj_mask[
      graph.senders.cpu().numpy(), graph.receivers.cpu().numpy()
    ] = 0
    neg_adj_mask = np.triu(neg_adj_mask, k=1)
    return torch.from_numpy(np.array(neg_adj_mask.nonzero()).T).long()

  def subset(
    self,
    dataset_splits: dict[str, Dataset],
    rng: torch.Generator | int,
    node_limit: int,
    keep_original_ids: bool = False,
  ) -> dict[str, Dataset]:
    n_nodes = dataset_splits["train"].n_nodes
    if node_limit > n_nodes:
      raise ValueError("node_limit cannot be larger than the graph")
    node_ids = torch.randperm(
      n_nodes, generator=make_generator(rng)
    )[:node_limit]
    return {
      name: dataset.subset(node_ids, keep_original_ids)
      for name, dataset in dataset_splits.items()
    }
