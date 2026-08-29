from pathlib import Path

import numpy as np
import torch


def test_source_has_no_legacy_framework_imports():
  source_root = Path(__file__).parents[1] / "src"
  legacy_imports = (
    "import jax",
    "from jax",
    "import flax",
    "from flax",
    "import optax",
    "import orbax",
    "import jraph",
    "import tensorflow",
  )
  offenders = []
  for source_file in source_root.rglob("*.py"):
    source = source_file.read_text()
    if any(legacy_import in source for legacy_import in legacy_imports):
      offenders.append(source_file.relative_to(source_root))
  assert offenders == []


def test_metrics_accept_numpy_and_return_tensors():
  from dlfb.metrics import accuracy_score
  from dlfb.metrics.f1 import f1_score
  from dlfb.metrics.precision import precision_score
  from dlfb.metrics.recall import recall_score

  y_true = np.array([0, 1, 2, 1])
  y_pred = np.array([0, 2, 2, 1])
  assert torch.isclose(accuracy_score(y_true, y_pred), torch.tensor(0.75))
  assert torch.isclose(
    precision_score(y_true, y_pred, 3, "weighted"), torch.tensor(0.875)
  )
  assert torch.isclose(
    recall_score(y_true, y_pred, 3, "weighted"), torch.tensor(0.75)
  )
  assert torch.isclose(
    f1_score(y_true, y_pred, 3, "weighted"), torch.tensor(0.75)
  )


def test_dna_model_training_step():
  from dlfb.dna.model import ConvModel
  from dlfb.dna.train import train_step

  batch = {
    "sequences": torch.rand(4, 40, 4),
    "labels": torch.tensor([[0.0], [1.0], [0.0], [1.0]]),
  }
  model = ConvModel(conv_filters=8, dense_units=16)
  state = model.create_train_state(42, batch["sequences"], None)
  state, metrics = train_step(state, batch)
  assert state.step == 1
  assert model(batch["sequences"]).shape == (4, 1)
  assert np.isfinite(metrics["loss"])


def test_protein_model_training_step():
  from dlfb.proteins.model import Model
  from dlfb.proteins.train import train_step

  model = Model(num_targets=3, dim=8)
  state = model.create_train_state(42, torch.zeros(2, 12), None)
  state, loss = train_step(
    state,
    {
      "embedding": torch.rand(4, 12),
      "target": torch.randint(0, 2, (4, 3)).float(),
    },
  )
  assert state.step == 1
  assert np.isfinite(loss)


def test_graph_model_training_step():
  from dlfb.graphs.dataset import Graph
  from dlfb.graphs.model import DdiModel
  from dlfb.graphs.train import train_step

  graph = Graph(
    nodes={"gid": torch.arange(6)},
    senders=torch.tensor([0, 1, 2, 3, 4, 5]),
    receivers=torch.tensor([1, 2, 3, 4, 5, 0]),
    n_node=torch.tensor([6]),
    n_edge=torch.tensor([6]),
  )
  pairs = {
    "pos": torch.tensor([[0, 1], [1, 2], [2, 3]]),
    "neg": torch.tensor([[0, 3], [1, 4], [2, 5]]),
  }
  model = DdiModel(6, 8, 0.1, True, True)
  state = model.create_train_state(42, None, None)
  state, metrics = train_step(state, graph, pairs)
  assert state.step == 1
  assert 0 <= metrics["hits@20"] <= 1


def test_localization_model_training_step():
  from dlfb.localization.model import LocalizationModel
  from dlfb.localization.train import train_step

  images = torch.rand(2, 1, 16, 16)
  model = LocalizationModel(
    embedding_dim=8,
    num_embeddings=16,
    commitment_cost=0.25,
    num_classes=3,
    dropout_rate=0.1,
    classification_head_layers=2,
  )
  state = model.create_train_state(42, images, None)
  state, metrics = train_step(
    state,
    {
      "frame_ids": torch.arange(2),
      "images": images,
      "labels": torch.tensor([0, 2]),
    },
    None,
    1.0,
  )
  assert state.step == 1
  assert np.isfinite(metrics["total_loss"])


def test_cancer_preprocessing_and_model():
  from dlfb.cancer.dataset.preprocessors import crop
  from dlfb.cancer.model.cnn import SimpleCnn

  image = torch.randint(0, 256, (80, 120, 3), dtype=torch.uint8)
  assert crop(image).shape == (224, 224, 3)
  batch = torch.rand(2, 32, 32, 3)
  model = SimpleCnn(num_classes=3)
  state = model.create_train_state(42, batch, None)
  assert state.model(batch).shape == (2, 3)


def test_pytorch_checkpoint_round_trip(tmp_path):
  from dlfb.proteins.model import Model
  from dlfb.utils.restore import restore, store

  model = Model(num_targets=3, dim=8)
  state = model.create_train_state(42, torch.zeros(2, 12), None)
  state.step = 7
  store(tmp_path, state, {"loss": [1.0]})
  restored, metrics = restore(tmp_path, state)
  assert restored.step == 7
  assert metrics == {"loss": [1.0]}
