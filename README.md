# PhD Jet Implementation

This repository contains a config-driven PyTorch implementation of Jet, a
transformer-based normalizing flow. The Jet architecture is shared across
experiments; each dataset has its own loader and JSON configuration.

## Layout

- `jet_pytorch/models/jet.py`: the shared invertible Jet architecture.
- `jet_pytorch/data/`: dataset readers (`mnist`, `mnist_m`, and image folders).
- `jet_pytorch/training.py`: training loop and checkpoint metadata.
- `jet_pytorch/sampling.py`: checkpoint-aware sample generation.
- `configs/`: one experiment configuration per dataset.

## MNIST experiments

Prepare the downloaded MNIST and MNIST-M archives as optional PNG folders:

```bash
python scripts/prepare_mnist_datasets.py
```

Train either experiment:

```bash
python train.py --config configs/mnist.json
python train.py --config configs/mnist_m.json
```

Every checkpoint records its model, dataset, and training configurations. Sample
from a checkpoint without manually repeating the latent shape:

```bash
python sample.py --checkpoint checkpoints/mnist/jet.pt --output outputs/mnist_samples.png --seed 50 --latents-output outputs/mnist_sample_latents.pt
```

During training, `outputs/mnist/` (or `outputs/mnist_m/`) receives a
`metrics.png` chart, `metrics.json` history, generated-sample grids, their
matching `sample_latents_epoch_*.pt` tensors, and paired
reconstruction grids. In a reconstruction grid, the left image is the validation
input and the right image is its exact inverse reconstruction.

The raw archives in `datasets/` are sufficient for the MNIST loaders; the PNG
exports exist for inspection and for the generic image-folder loader.
