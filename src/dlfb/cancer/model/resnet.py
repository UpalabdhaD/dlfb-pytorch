import torch
from torch import nn

from dlfb.cancer.model import (
  PRETRAINED_RESNETS,
  SkinLesionClassifierHead,
  TrainStateWithBatchNorm,
)
from dlfb.cancer.model.cnn import _channels_first
from dlfb.utils.training import create_train_state


def _scratch_resnet(layers: int) -> nn.Module:
  from transformers import ResNetConfig, ResNetModel

  depths = {18: [2, 2, 2, 2], 34: [3, 4, 6, 3], 50: [3, 4, 6, 3]}
  if layers not in depths:
    raise ValueError(f"Unsupported ResNet depth: {layers}")
  if layers == 50:
    config = ResNetConfig(depths=depths[layers], layer_type="bottleneck")
  else:
    config = ResNetConfig(
      depths=depths[layers],
      layer_type="basic",
      hidden_sizes=[64, 128, 256, 512],
    )
  return ResNetModel(config)


def _pretrained_resnet(layers: int) -> nn.Module:
  from transformers import ResNetModel

  try:
    checkpoint = PRETRAINED_RESNETS[layers]
  except KeyError as error:
    raise ValueError(f"Unsupported ResNet depth: {layers}") from error
  return ResNetModel.from_pretrained(checkpoint)


class ResNetFromScratch(nn.Module):
  """ResNet initialized from scratch with a custom classification head."""

  def __init__(
    self, num_classes: int, layers: int = 50, dropout_rate: float = 0.0
  ):
    super().__init__()
    self.layers = layers
    self.backbone = _scratch_resnet(layers)
    self.head = SkinLesionClassifierHead(num_classes, dropout_rate)

  def forward(
    self, x: torch.Tensor, is_training: bool | None = None
  ) -> torch.Tensor:
    if is_training is not None:
      self.train(is_training)
    x = _channels_first(x).float()
    features = self.backbone(pixel_values=x).pooler_output.flatten(1)
    return self.head(features)

  def configure_trainable_parameters(self) -> None:
    for parameter in self.parameters():
      parameter.requires_grad_(True)

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainStateWithBatchNorm:
    self.configure_trainable_parameters()
    return create_train_state(
      self,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
      seed=rng,
      state_cls=TrainStateWithBatchNorm,
    )

  def transfer_parameters(self, variables=None):
    """Compatibility hook; scratch models already own their parameters."""
    return self if variables is None else variables


class FinetunedResNet(ResNetFromScratch):
  """ResNet with pretrained Hugging Face weights and full fine-tuning."""

  def __init__(
    self, num_classes: int, layers: int = 50, dropout_rate: float = 0.0
  ):
    nn.Module.__init__(self)
    self.layers = layers
    self.backbone = _pretrained_resnet(layers)
    self.head = SkinLesionClassifierHead(num_classes, dropout_rate)


class FinetunedHeadResNet(FinetunedResNet):
  """Pretrained ResNet with a frozen backbone and trainable head."""

  def configure_trainable_parameters(self) -> None:
    for parameter in self.backbone.parameters():
      parameter.requires_grad_(False)
    for parameter in self.head.parameters():
      parameter.requires_grad_(True)

  def train(self, mode: bool = True):
    """Keep the frozen backbone's batch statistics fixed."""
    super().train(mode)
    self.backbone.eval()
    self.head.train(mode)
    return self


class PartiallyFinetunedResNet(FinetunedResNet):
  """Pretrained ResNet that fine-tunes its final stage and classifier head."""

  def configure_trainable_parameters(self) -> None:
    for name, parameter in self.backbone.named_parameters():
      parameter.requires_grad_("encoder.stages.3" in name)
    for parameter in self.head.parameters():
      parameter.requires_grad_(True)

  def create_train_state(
    self,
    rng=None,
    dummy_input=None,
    tx=None,
    *,
    learning_rate: float = 1e-3,
    device=None,
  ) -> TrainStateWithBatchNorm:
    state = super().create_train_state(
      rng,
      dummy_input,
      tx,
      learning_rate=learning_rate,
      device=device,
    )
    if tx is None:
      head_params = [parameter for parameter in self.head.parameters() if parameter.requires_grad]
      stage_params = [
        parameter
        for name, parameter in self.backbone.named_parameters()
        if parameter.requires_grad and "encoder.stages.3" in name
      ]
      state.optimizer = torch.optim.Adam(
        [
          {"params": head_params, "lr": learning_rate},
          {"params": stage_params, "lr": 1e-5},
        ]
      )
    return state
