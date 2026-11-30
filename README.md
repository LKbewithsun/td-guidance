# Temporal-Difference Guidance for Diffusion Models

Train a guidance model on noisy data and use its checkpoint to guide a diffusion sampler.

| Example | Data | Commands |
| --- | --- | --- |
| 2D guidance | Synthetic ring, bistable, two moons, and spiral examples | [CPU training and sampling](2d/README.md) |
| CIFAR-10 classifier guidance | CIFAR-10 with a provided split manifest | [Prepare, train, and sample images](cifar10/README.md) |
| ELF text guidance | T5-tokenized OpenWebText shards with AG News pseudo-labels | [Prepare, train, and sample text](elf/README.md) |
| COMPAS reward guidance | COMPAS-1x molecular geometries and properties | [Prepare, train, and sample ring graphs](compas/README.md) |

Use a separate Python environment for each example. The example READMEs define
the input layout, training commands, checkpoints and sample formats. Data and
pretrained base weights are obtained from the indicated sources.

See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for
the applicable code licenses.
