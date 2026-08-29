def decay_mask(params):
  """Creates a weight decay mask that excludes biases and norm layers."""
  named_parameters = params.named_parameters() if hasattr(params, "named_parameters") else params
  return {
    name: not any(part in name.lower() for part in ("bias", "bn", "batchnorm", "norm"))
    for name, _ in named_parameters
  }
