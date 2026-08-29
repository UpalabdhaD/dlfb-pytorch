# dlfb

This repo contains the **`dlfb` companion library**, with utilities to simplify preprocessing, model building, training, and evaluation.

This fork provides a PyTorch-native implementation of every chapter. Models
are `torch.nn.Module` instances, batching uses PyTorch datasets/data loaders,
graph operations use native tensor scatter operations, and checkpoints use
`torch.save`/`torch.load`. JAX, Flax, Optax, Orbax, Jraph, and TensorFlow are not
required.

## PyTorch training state

Chapter models expose `create_train_state(...)` as a small compatibility
convenience. Pass a dummy input and, optionally, an optimizer factory:

```python
import torch

from dlfb.dna.model import ConvModel

model = ConvModel()
state = model.create_train_state(
  rng=42,
  dummy_input=torch.zeros(1, 101, 4),
  tx=lambda parameters: torch.optim.Adam(parameters, lr=1e-3),
)
```

The returned state contains `state.model`, `state.optimizer`, `state.step`, and
checkpoint-friendly `state_dict()`/`load_state_dict()` methods.

The library is installed as one of the setup steps in the Colab notebooks available in https://github.com/deep-learning-for-biology/notebooks.

## Contributing

We welcome contributions!

- **Issues:** Use Issues only for reproducible bugs in the codebase (e.g. broken code, dependency errors, incorrect results). This separation helps keep bug reports from getting lost in general conversation.
- **Pull Requests:** Contributions that add new utilities, improve existing implementations, or expand the notebooks are very welcome! Please keep PRs focused and include a clear description of the change.

## Citations

If you use `dlfb` in your work and would like to cite it, you can cite the book like this:

```bibtex
@book{deep_learning_for_biology,
  title     = {Deep Learning for Biology},
  author    = {Ravarani, C. and Latysheva, N.},
  publisher = {O’Reilly Media},
  year      = {2025},
}
```

Or more plainly as "Ravarani & Latysheva, Deep Learning for Biology, O’Reilly Media, 2025."

## License

The **code** in this repository is licensed under the Apache 2.0 License.
