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
| Stain | CELL-Diff, FNet3D, VSCyto3D | Four organelle targets per architecture; 12 checkpoints |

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

Three architectures each provide four organelle checkpoints.

| Model | Architecture | Inference |
| --- | --- | --- |
| **CELL-Diff** | Flow-matching diffusion, `dynacell.engine.DynacellFlowMatching` | Iterative ODE generation |
| **FNet3D** | 3D U-Net, `DynacellUNet` with `FNet3D` | Deterministic regression |
| **VSCyto3D** | FCMAE-pretrained 3D U-Net, `DynacellUNet` with `fcmae` | Deterministic regression |

## Virtual-staining targets

Each model takes one `Phase3D` input channel with a 512 × 512 XY patch.
FNet3D uses 32 Z slices; VSCyto3D uses 15; CELL-Diff uses eight.
Each checkpoint predicts one fluorescence target.

| Marker | Target |
| --- | --- |
| CAAX | Cell membrane |
| H2B | Nuclei / chromatin |
| SEC61B | Endoplasmic reticulum |
| TOMM20 | Mitochondria |

## Virtual-staining files

These checkpoints are the A549-trained baselines of the DynaCell evaluation suite, from its v1 release.
They match the checkpoint bytes under `s3://dynacell/v1/models/a549/{organelle}/{model}/`.
That release includes `README.md` and `checkpoints.csv` provenance files.
The S3 organelle names are `membrane`, `nucleus`, `er`, and `mito`.

The Hugging Face filenames follow `{model}_{organelle}.ckpt`.
Model names are `celldiff`, `fnet3d`, and `vscyto3d`.
Organelle names are `caax`, `h2b`, `sec61b`, and `tomm20`.

## Virtual-staining usage

```python
from huggingface_hub import hf_hub_download

checkpoint = hf_hub_download("biohub/dynacell-checkpoints", "vscyto3d_caax.ckpt")
# Load with dynacell.engine.DynacellUNet (FNet3D, VSCyto3D) or
# dynacell.engine.DynacellFlowMatching (CELL-Diff) using the VisCy prediction configuration.
```

Input data must use an OME-Zarr HCS store with `Phase3D` as the source channel.
See the [demo Space](https://huggingface.co/spaces/biohub/dynacell) and
[VisCy `applications/dynacell`](https://github.com/Biohub/VisCy/tree/main/applications/dynacell) for the prediction workflow.
See the [Embed instructions](dynacell_embed/README.md) for cell feature extraction.

## Virtual-staining training data

The training data come from the A549 dataset (Biohub imaging infectomics dataset): live A549 cells imaged with the Mantis microscope.
The label-free input is quantitative phase (`Phase3D`) reconstructed from brightfield z-stacks, paired with experimental fluorescence.
The virtual-staining models use the training split at `s3://dynacell/v1/data/biohub-a549/train/`.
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
