# DynaCell

**The DynaCell evaluation suite assesses dynamic 3D virtual staining of live cells** with paired
label-free and fluorescence time-lapse data, baseline models, and pixel, segmentation, and phenotype
metrics. This evaluation suite is part of DynaCell, a broader framework for image-based profiling
of cell-state dynamics.

- 📦 **Dataset:** [DynaCell on the AWS Open Data Registry](https://registry.opendata.aws/dynacell/)
- 🤗 **Demo:** [Interactive virtual-staining Space on Hugging Face](https://huggingface.co/spaces/biohub/dynacell)
- 📓 **Notebook:** [Get to know the DynaCell dataset](examples/notebooks/get-to-know-dynacell-dataset.ipynb)

## Agent skills

| Installed skill | Terminal command | Task | Assumptions |
| --- | --- | --- | --- |
| [`$dynacell-embed`](skills/dynacell-embed/SKILL.md) | `dynacell embed` | Extract raw cell embeddings | Calibrated HCS OME-Zarr, coordinates or supported nuclear labels, and readable weights. The default paper recipe needs focus and normalization metadata. |
| [`$dynacell-phenotype`](skills/dynacell-phenotype/SKILL.md) | `dynacell phenotype` | Compare populations with matched controls | Raw vectors share one feature space. The default needs variable matched controls at each analyzed timepoint. |
| [`$dynacell-stain`](skills/dynacell-stain/SKILL.md) | `dynacell predict` | Predict fluorescence from phase images | Reconstructed quantitative phase, model-specific Z depth, normalization statistics, and a compatible NVIDIA GPU. |
| [`$dynacell-stain-eval`](skills/dynacell-stain-eval/SKILL.md) | `dynacell evaluate` | Compare predicted and measured fluorescence | Predicted and held-out fluorescence volumes match by position, timepoint, and target channel. |
| [`$dynacell-stain-train`](skills/dynacell-stain-train/SKILL.md) | `dynacell fit` | Train or fine-tune a staining model | Paired phase and fluorescence images, separate training and validation positions, and sufficient GPU memory. |

**Run a demo.** Start with the [staining input guide](skills/dynacell-stain/references/inputs.md#public-dynacell-data) for the public test archive.
Follow the [staining setup](skills/dynacell-stain/references/setup.md) and [checkpoint inventory](skills/dynacell-stain/references/checkpoints.md).
Test one position first. Use its measured fluorescence for [staining evaluation](skills/dynacell-stain-eval/SKILL.md).

For embedding and phenotype analysis, follow the [commands and configuration templates](../dynaclr/examples/organelle_dynamics/README.md).
The Infectomics release prefix for embedding and phenotype demo data is `s3://bh-infectomics/v1/`.
List available datasets with `aws s3 ls --no-sign-request s3://bh-infectomics/v1/`.
An image store requires matching cell inputs and experimental metadata for embedding.
You can also start phenotype directly with raw AnnData Zarr and matched control metadata.
The templates require local paths, control assignments, and experimental times.
A successful full phenotype comparison produces PCA, UMAP, population MMD², and witness plots in PNG and PDF.



Virtual staining predicts fluorescence-like images of cell structures from
label-free microscopy (brightfield, phase contrast), enabling live-cell
profiling without the phototoxicity and photobleaching of direct fluorescent
labeling. Many models exist for this task, but their performance on volumetric
time-lapse data remains poorly characterized. The DynaCell evaluation suite
addresses this gap with three linked components:

- **Data** — the A549 dataset (Biohub imaging infectomics dataset), a new
  paired label-free and fluorescence 3D time-lapse dataset of live A549 cells
  (Mantis light-sheet microscope, 20-hour imaging, 4 organelles, Zika/Dengue
  perturbations), plus a reprocessed, curated subset of the Allen
  Institute WTC-11 hiPSC dataset for cross-cell-type and cross-microscope
  evaluation.
- **Baseline models** — four regression baselines, a deterministic 3D Pix2Pix
  GAN, and CELL-Diff under conditional-mean and sampled inference, trained under
  a shared protocol across nucleus, plasma membrane, endoplasmic reticulum (ER),
  and mitochondria.
- **Metrics** — a three-tier panel measuring pixel-level fidelity, organelle
  segmentation utility, and single-cell phenotypic similarity.

Across iPSC and A549 training/test domains, an evaluation-only HEK293T ablation,
4 organelles, and 3 perturbation states, results from the evaluation suite
expose trade-offs that
single-metric evaluation obscures. Deterministic point predictors preserve
paired spatial structure, while sampled CELL-Diff better captures
population-level phenotype distributions.

This directory is the DynaCell application of the [VisCy](../../README.md)
monorepo and holds the code of the DynaCell evaluation suite. See the paper
for the full description of the evaluation suite.

## Directory map

- **[configs/](configs/README.md)** — Hydra/LightningCLI configs: reusable recipes, generic examples, and the
  runnable benchmark leaves (`configs/benchmarks/virtual_staining/`).
- **[src/](src/README.md)** — the installable `dynacell` package: engines, data/manifest layer, evaluation
  pipeline, reporting, preprocessing, and the bundled dataset registry.
- **[tools/](tools/README.md)** — operational scripts: leaf submission, config generation, data/artifact builders.
- **[tests/](tests/README.md)** — the pytest suite (integration-first) for the package and tools.
- **[examples/](examples/README.md)** — the dataset notebook and the Hugging Face virtual-staining demo.
- **[CLAUDE.md](./CLAUDE.md)** — conventions reference: code↔paper names, prediction/eval-dir naming, batch
  semantics, eval runtime.

## Installation

DynaCell is part of the VisCy [uv](https://docs.astral.sh/uv/) workspace and
must be installed with `uv`. Install uv first if you don't have it
(`curl -LsSf https://astral.sh/uv/install.sh | sh`), then:

```bash
git clone https://github.com/Biohub/VisCy.git
cd VisCy
uv venv -p 3.13
source .venv/bin/activate
uv pip install -e "applications/dynacell[eval]"
```

The `eval` extra adds the evaluation stack (segmentation models, deep-feature
extractors, `cubic`) used for the paper's metrics; drop it if you only train
or predict. Python 3.12 or newer is required.

Plain `pip` does not work. DynaCell depends on in-workspace packages
(`viscy-data`, `viscy-models`, `viscy-transforms`, `viscy-utils`, `dynaclr`)
that are wired through `[tool.uv.sources]` in the repository-root
`pyproject.toml`. `pip` ignores that table: it fetches older, incompatible
`viscy-*` releases from PyPI and cannot find `dynaclr` at all.

For development (every workspace package, all extras, tests), sync the whole
workspace from the repository root instead:

```bash
uv venv -p 3.13
uv sync --all-packages --all-extras
```

See the repository [CONTRIBUTING.md](../../CONTRIBUTING.md) for full setup,
including HPC notes.

## Quickstart

Generic fit/predict configs for each model family live under `configs/examples/`.
Set `data_path` in the config or pass it on the command line:

```bash
cd applications/dynacell/configs/examples

# Regression baselines
uv run dynacell fit -c fnet3d/fit.yml   --data.init_args.data_path=/path/to/data.zarr
uv run dynacell fit -c unext2/fit.yml   --data.init_args.data_path=/path/to/data.zarr
uv run dynacell fit -c unetvit3d/fit.yml --data.init_args.data_path=/path/to/data.zarr

# Generative baseline (flow-matching CELL-Diff)
uv run dynacell fit -c celldiff/fit.yml --data.init_args.data_path=/path/to/data.zarr
```

Predict writes virtual stains to OME-Zarr via `HCSPredictionWriter`:

```bash
uv run dynacell predict -c unetvit3d/predict.yml --data.init_args.data_path=/path/to/data.zarr
```

Evaluate a prediction against its fluorescence target with the three-tier panel:

```bash
uv run dynacell evaluate io.pred_path=/path/to/prediction.zarr \
    io.gt_path=/path/to/target.zarr target_name=sec61b
```

## Architectures

Each baseline is trained separately per organelle. Code names differ from the
paper display names — see [CLAUDE.md](./CLAUDE.md) for the full translation.

### Regression baselines (`DynacellUNet`)

One spatially registered fluorescence estimate per label-free input; natural
references for localization, segmentation, and tracking.

- **FNet3D** — the classic 3D U-Net (Ounkomol et al. 2018); random-flip
  augmentation only.
- **UNeXt2** — a modern U-Net on the ConvNeXt V2 backbone (Cytoland).
- **VSCyto3D** — UNeXt2 with a pretrained FCMAE encoder (Cytoland).
- **UNetViT3D** — a hybrid CNN-Transformer adapted from the CELL-Diff backbone.

### Generative baselines

- **Pix2Pix3D** (`DynacellGAN`) — deterministic adversarial training with the
  UNetViT3D generator and a multiscale 3D PatchGAN discriminator.

- **CELL-Diff** (`DynacellFlowMatching`) — a 2D flow-matching virtual-staining model extended to 3D
  inputs and outputs. Samples plausible fluorescence volumes conditioned on
  phase; uses iterative flow-matching inpainting for large-volume inference, and
  a single-pass mean-prediction mode for point-estimate comparison. The
  flow-matching loss is computed internally — no external loss function needed.

## Evaluation metrics

Three tiers, each interrogating predicted stain quality differently:

- **Pixel fidelity** — PSNR, SSIM, PCC, NRMSE, plus microscopy-aware Fourier
  shell correlation (FSC), MicroSSIM, and a frequency-aware Spectral PCC robust
  to photobleaching-driven noise in fluorescence targets.
- **Segmentation utility** — Cellpose v4 cpdino instances for nucleus and
  membrane, and Allen Institute semantic segmenters for ER and mitochondria;
  masks are compared with overlap and instance-detection metrics.
- **Phenotype similarity** — a 22-feature handcrafted GLCM+ space and learned
  DINOv3, DynaCLR, CELL-DINO, and MorphEm embeddings; median cosine similarity
  between matched cells plus FID and KID between pooled predicted and
  experimental distributions.

## Config structure

- `configs/recipes/` — reusable fragments (model, trainer, data, topology).
- `configs/examples/` — generic fit/predict pair per model family (stubs with
  `#TODO` data-path placeholders).
- `configs/benchmarks/virtual_staining/` — runnable benchmark leaves composed
  from shared axes: one file per (organelle, train_set, model) for fit and one
  per (organelle, train_set, model, predict_set) for predict. See
  [the benchmarks README](configs/benchmarks/virtual_staining/README.md) for the
  layout, composition order, and reserved-key contract.

Benchmark leaves carry two reserved top-level keys (`launcher:` and `benchmark:`)
that are stripped before the config reaches LightningCLI, so
`uv run dynacell fit -c <benchmark-leaf.yml>` works without the submit tool.
`benchmark.dataset_ref` lookups resolve against a manifest registry bundled with
the package (`src/dynacell/_manifests/`), so `predict` works out of the box.

### Benchmark submit

`tools/submit_benchmark_job.py` drives one benchmark leaf end-to-end (compose →
strip launcher metadata → render sbatch → submit):

```bash
LEAF=applications/dynacell/configs/benchmarks/virtual_staining/er/celldiff/ipsc_confocal/train.yml

# Preview the rendered sbatch — stdout only, no disk writes, safe on any leaf:
uv run python applications/dynacell/tools/submit_benchmark_job.py $LEAF --print-script

# Preview the resolved LightningCLI config (launcher + benchmark keys stripped):
uv run python applications/dynacell/tools/submit_benchmark_job.py $LEAF --print-resolved-config

# Stage resolved YAML + sbatch under launcher.run_root without submitting:
uv run python applications/dynacell/tools/submit_benchmark_job.py $LEAF --dry-run

# Submit:
uv run python applications/dynacell/tools/submit_benchmark_job.py $LEAF

# Dotlist overrides deep-merge after compose (repeatable, no ${...} interpolation):
uv run python applications/dynacell/tools/submit_benchmark_job.py $LEAF \
    --override trainer.max_epochs=50 \
    --override data.init_args.batch_size=2
```

`--print-*` is pure preview (no writes, no submission); `--dry-run` writes
artifacts but skips `sbatch`; `--dry-run` with any `--print-*` lets preview win;
a bare invocation writes **and** submits.

## Subcommands

- `embed`, `phenotype`, `normalize`, `plot` — extract cell embeddings and compare
  populations using controls; `normalize` writes control-normalized embeddings and
  `plot` writes the PCA and UMAP plots without the MMD analysis.
  See the [profiling start page](../dynaclr/examples/organelle_dynamics/README.md) for configuration and data preparation.
  Install these commands' dependencies with the `profiler` extra.
- `fit`, `validate`, `predict` — supported for all architectures. For UNetViT3D
  and CELL-Diff, `yx_patch_size` and `z_window_size` in the data config must
  match the model's `input_spatial_size`.
- `evaluate`, `evaluate-grouped` — run the three-tier metric panel on one or many
  (model, organelle, condition) variants.
- `precompute-gt` — precompute and cache ground-truth segmentation and features.
- `report` — aggregate evaluation results into tables.
- `test` — not supported (raises `MisconfigurationException`; no `test_step`).

## Data and code availability

- **Code** — BSD-3-Clause, [github.com/Biohub/VisCy](https://github.com/Biohub/VisCy/tree/main/applications/dynacell).
- **Data** — OME-Zarr stores hosted on AWS Open Data. The A549 dataset
  is released under CC-BY-4.0; the reprocessed iPSC subset under the Allen
  Institute Terms of Use.
- **Demo** — a small demo subsample is at
  [dynacell_a549_demo.zip](https://dynacell.s3.us-west-2.amazonaws.com/v1/demo/dynacell_a549_demo.zip).
- **Trained checkpoints** — one per (training set, organelle, model) for all six
  baselines, at `s3://dynacell/v1/models/`. The
  [models README](https://dynacell.s3.us-west-2.amazonaws.com/v1/models/README.md)
  describes the layout, the `checkpoints.csv` manifest, and how to load a checkpoint.
  Download one model with
  `aws s3 cp --no-sign-request --recursive s3://dynacell/v1/models/ipsc/nucleus/vscyto3d/ ./vscyto3d_nucleus/`.

## Citation

If you use the DynaCell evaluation suite (code, data, or trained checkpoints),
please cite
([CITATION.cff](CITATION.cff)):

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

## Navigation

- Up: [VisCy monorepo](../../README.md)
- Subdirectories: [configs/](configs/README.md) · [src/](src/README.md) · [tools/](tools/README.md) ·
  [tests/](tests/README.md) · [examples/](examples/README.md)
- Guides: [2D virtual staining tutorial](docs/2d-virtual-staining-tutorial.md) (new source channel → train → predict and score on the lite test split)
- Guides: [3D virtual staining tutorial](docs/3d-virtual-staining-tutorial.md) (public AWS data → 3D fit on one or four GPUs → profile → predict and score on the iPSC test set)
