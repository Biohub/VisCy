---
license: bsd-3-clause
library_name: viscy
pipeline_tag: image-to-image
tags:
  - virtual-staining
  - microscopy
  - fluorescence-prediction
  - cell-biology
  - quantitative-phase-imaging
  - ome-zarr
  - feature-extraction
  - representation-learning
  - organelle-remodeling
---

# DynaCell

**Temporally consistent phenotyping of cells and organelles from live-cell imaging.**

DynaCell combines AI models, evaluations, and analysis pipelines for phenotyping living cells and tissues at single-cell resolution.
Its distinguishing objective is temporal consistency of predictions across live-cell images.
These predictions describe organelle morphology, cell morphology, cell cycle, infection state, and cell death.
The framework targets temporal consistency through post-training of foundation vision models for biology.

DynaCell supports fluorescence and label-free imaging across different temporal sampling intervals.
These include snapshots, longitudinal imaging without tracking, and finer sampling that enables single-cell tracking.
The framework connects virtual staining, segmentation, tracking, embedding, and phenotyping over time.
Its evaluations assess biological fidelity and downstream utility alongside image quality.
Its scope excludes image acquisition, reconstruction, and tissue analysis without single-cell resolution.

## Framework capabilities

| Capability | Purpose |
| --- | --- |
| **Stain** | Predict organelle fluorescence from label-free images. |
| **Embed** | Extract features for each cell, channel, and timepoint using models such as DynaCLR and CELL-DINO. |
| **Phenotype**, within Embed | Normalize features; calculate PCA, UMAP, and MMD; classify cell states. |
| **Eval** | Evaluate virtual-staining fidelity, biological fidelity, and downstream utility; extend evaluation to embeddings and classifiers. |

The framework defines `/dynacell` as its common skill entry point.
This repository stores model artifacts; the descriptions above define the broader framework.
The checkpoint inventory below identifies the artifacts available here.

## Available checkpoints

| Capability | Models in this repository | Checkpoints |
| --- | --- | --- |
| Embed | DynaCLR-2D-MIP-BagOfChannels | One shared encoder for organelle-remodeling analysis |
| Stain | CELL-Diff, FNet3D, VSCyto3D, UNeXt2, UNetViT3D, Pix2Pix3D | Full DynaCell v1 release: 68 checkpoints across three training sets and four organelles; plus 12 A549 demo copies used by the Space |
| Pretraining | VSCyto3D FCMAE encoder (Cytoland) | The self-supervised pretrain that the VSCyto3D models start from |

[VisCy](https://github.com/Biohub/VisCy) provides the model implementations and analysis workflows.
The [DynaCell evaluation suite project page](https://biohub.github.io/dynacell/) describes the virtual-staining benchmark.
The [DynaCell Space](https://huggingface.co/spaces/biohub/dynacell) demonstrates virtual staining.
This checkpoint repository currently requires authorized Hugging Face access.

## DynaCell Embed

One shared ConvNeXt-Tiny encoder processes each image channel independently.
The implementation uses [DynaCLR](https://github.com/Biohub/VisCy/tree/main/applications/dynaclr) in VisCy.
The organelle-remodeling workflows use DynaCLR-2D-MIP-BagOfChannels, run `jbrwhzr3`, epoch 105, step 84,800.

| Artifact | Description |
| --- | --- |
| [Checkpoint](dynacell_embed/epoch=105-step=84800.ckpt) | Original Lightning checkpoint; 768-dimensional features and 32-dimensional contrastive projections |
| [Encoder configuration](dynacell_embed/encoder_config.json) | Portable encoder constructor arguments |
| [Training configuration](dynacell_embed/training_config.yaml) | Original training settings with historical HPC paths |
| [Manifest](dynacell_embed/manifest.json) | SHA-256 checksums, file sizes, and checkpoint provenance |

Use the shared encoder for each organelle channel.
See the [embedding instructions](dynacell_embed/README.md) for loading, input preparation, and feature extraction.
Downstream control normalization, UMAP, MMD, and classification require separate analysis steps.

## Virtual-staining models

The DynaCell v1 release covers six architectures. Folder names are the `{model}` values used in the file layout below.

| Model (`{model}`) | Architecture | Inference |
| --- | --- | --- |
| **CELL-Diff** (`celldiff`) | Flow-matching diffusion, `dynacell.engine.DynacellFlowMatching` | Iterative ODE generation |
| **FNet3D** (`fnet3d`) | 3D U-Net, `DynacellUNet` with `FNet3D` | Deterministic regression |
| **VSCyto3D** (`vscyto3d`) | FCMAE-pretrained 3D U-Net, `DynacellUNet` with `fcmae` | Deterministic regression |
| **UNeXt2** (`unext2`) | The VSCyto3D architecture trained from scratch, `DynacellUNet` with `fcmae` | Deterministic regression |
| **UNetViT3D** (`unetvit3d`) | 3D U-Net with a ViT bottleneck, `DynacellUNet` with `UNetViT3D` | Deterministic regression, sliding window |
| **Pix2Pix3D** (`pix2pix3d`) | Conditional GAN with a UNetViT3D generator, `dynacell.engine.DynacellGAN` | EMA generator, sliding window |

## Virtual-staining targets

Each model takes one `Phase3D` input channel with a 512 × 512 XY patch.
FNet3D uses 32 Z slices; VSCyto3D and UNeXt2 use 15; UNetViT3D, Pix2Pix3D and CELL-Diff use eight.
Each checkpoint predicts one fluorescence target.

| Marker | Target |
| --- | --- |
| CAAX | Cell membrane |
| H2B | Nuclei / chromatin |
| SEC61B | Endoplasmic reticulum |
| TOMM20 | Mitochondria |

## Virtual-staining files

This repository mirrors every checkpoint released with the DynaCell evaluation suite: the `models/` tree of the public AWS Open Data release `s3://dynacell/v1/models/`, with the same paths and bytes. `dynacell_embed/`, `pretrained/` and the root demo copies are not part of the S3 release.

```
{train_set}/{organelle}/{model}/
    epoch=<E>-step=<S>[...].ckpt   # one checkpoint per folder
    config.yaml                    # training configuration (historical HPC paths)
checkpoints.csv                    # inventory: train_set, organelle, model, arch, pub_filename, size_gb, ...
```

- `{train_set}`: `ipsc` (hiPSC, Allen Institute), `a549` (A549, Biohub Mantis), or `joint` (both).
- `{organelle}`: `nucleus`, `membrane`, `er`, `mito`.
- `{model}`: `celldiff`, `fnet3d`, `vscyto3d`, `unext2`, `unetvit3d`, `pix2pix3d`.
  UNetViT3D has no A549- or joint-trained nucleus or membrane checkpoint, so the release holds 68 checkpoints.
- Read exact filenames from `checkpoints.csv` (its `pub_filename` column).
  Its path columns record internal provenance and are not needed to use the files.
- The S3 release's `models/README.md` is not mirrored; this card replaces it.

The 12 files at the repository root are byte-identical copies of the A549-trained CELL-Diff, FNet3D and VSCyto3D checkpoints, named for the [DynaCell Space](https://huggingface.co/spaces/biohub/dynacell).
Their names follow `{model}_{marker}.ckpt`, with markers `caax` (membrane), `h2b` (nucleus), `sec61b` (ER) and `tomm20` (mitochondria).

## Virtual-staining usage

```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download(
    "biohub/dynacell-checkpoints", "a549/membrane/vscyto3d/epoch=121-step=26474.ckpt"
)
# Load with dynacell.engine.DynacellUNet (FNet3D, VSCyto3D) or
# dynacell.engine.DynacellFlowMatching (CELL-Diff) using the VisCy prediction configuration.
```

Input data must use an OME-Zarr HCS store with `Phase3D` as the source channel.
See the [demo Space](https://huggingface.co/spaces/biohub/dynacell) and
[VisCy `applications/dynacell`](https://github.com/Biohub/VisCy/tree/main/applications/dynacell) for the prediction workflow.
See the [Embed instructions](dynacell_embed/README.md) for cell feature extraction.

## VSCyto3D FCMAE pretrain

`pretrained/vscyto3d_fcmae/` holds the self-supervised weights from
[*Robust virtual staining of landmark organelles with Cytoland*](https://www.nature.com/articles/s42256-025-01046-2):
the 3D UNeXt2 network pretrained as a fully convolutional masked autoencoder (FCMAE) on label-free volumes for 400 epochs.
The Cytoland VSCyto3D model and the DynaCell `vscyto3d` checkpoints were fine-tuned from it; to reproduce them, load only its encoder (`encoder_only: true`).
It is not a virtual-staining model on its own, and it is not part of the S3 release.

| Artifact | Description |
| --- | --- |
| [Checkpoint](pretrained/vscyto3d_fcmae/vscyto3d_fcmae_pretrain.ckpt) | Weights-only Lightning checkpoint (encoder and pretraining decoder, 30.2 M parameters), bit-identical to the final pretraining weights |
| [Instructions](pretrained/vscyto3d_fcmae/README.md) | Architecture, loading, and citation |

Cite the Cytoland paper when using these weights (see [Pretrain citation](#pretrain-citation)).

## Virtual-staining training data

`a549` checkpoints were trained on the A549 dataset (Biohub imaging infectomics dataset): live A549 cells imaged with the Mantis microscope, training split `s3://dynacell/v1/data/biohub-a549/train/`.
`ipsc` checkpoints were trained on the hiPSC dataset from the Allen Institute for Cell Science, training split `s3://dynacell/v1/data/aics-hipsc/train/`; `joint` checkpoints on both.
The label-free input is quantitative phase (`Phase3D`) reconstructed from brightfield z-stacks, paired with experimental fluorescence.
ER and mitochondrial targets use raw fluorescence without deconvolution.

## Resources and related studies

- [Infectomics imaging](https://biohub.ai/infectomics/imaging)
- [OrganelleBox](https://biohub.ai/infectomics/organellebox)
- [*Robust virtual staining of landmark organelles with Cytoland*](https://www.nature.com/articles/s42256-025-01046-2) (Nature Machine Intelligence, 2025).
- [*Embedding cell state dynamics via contrastive learning of representations of 3D dynamic imaging datasets*](https://neurips.cc/virtual/2025/128780) (ImageOmics workshop, NeurIPS 2025).
- [*The DynaCell Evaluation Suite for Dynamic 3D Virtual Staining of Live Cells*](https://arxiv.org/abs/2611.02324) (NeurIPS 2026, Evaluations and Datasets Track; [project page](https://biohub.github.io/dynacell/)).
- *Mapping Organelle Remodeling Dynamics during Viral Infections* (forthcoming preprint).

## License

BSD 3-Clause — © CZ Biohub SF.

## Virtual-staining citation

```bibtex
@inproceedings{kalinin2026dynacell,
  title     = {The {DynaCell} Evaluation Suite for Dynamic {3D} Virtual Staining of Live Cells},
  author    = {Kalinin, Alexandr A. and Zheng, Dihan and Theodoro, Taylla Milena and
               Ivanov, Ivan and Hirata-Miyasaki, Eduardo and Lee, See-Chi and Liu, Aofei and
               Varra, Sricharan Reddy and Chandler, Talon and Pradeep, Soorya and Liu, Chad and
               Leonetti, Manuel D. and Arias, Carolina and Huang, Bo and Mehta, Shalin B.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS 2026), Evaluations and Datasets Track},
  year      = {2026}
}
```

## Pretrain citation

```bibtex
@article{liu2025robust,
  title   = {Robust virtual staining of landmark organelles with {Cytoland}},
  author  = {Liu, Ziwen and Hirata-Miyasaki, Eduardo and Pradeep, Soorya and Rahm, Johanna V and
             Foley, Christian and Chandler, Talon and Ivanov, Ivan E and Woosley, Hunter O and
             Lee, See-Chi and Khadka, Sudip and others},
  journal = {Nature Machine Intelligence},
  volume  = {7},
  number  = {6},
  pages   = {901--915},
  year    = {2025},
  doi     = {10.1038/s42256-025-01046-2}
}
```
