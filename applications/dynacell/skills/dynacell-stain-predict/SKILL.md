---
name: dynacell-stain-predict
description: Virtually stain organelles (nucleus, membrane, ER, mitochondria) from label-free quantitative phase (Phase3D) volumes with released DynaCell checkpoints (FNet3D, VSCyto3D, CELL-Diff), or with a checkpoint the user trained. Use for inference on the public DynaCell data or the user's own OME-Zarr data. Not for training models (dynacell-stain-train) or scoring predictions against fluorescence (dynacell-stain-eval).
---

# Virtual staining with DynaCell checkpoints

Predict fluorescence-like organelle volumes from a label-free `Phase3D` channel
with `dynacell predict`. Every command runs in the user's own environment; read
[local execution](references/setup.md) first.

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain-predict/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU, MCP handling
- [references/checkpoints.md](references/checkpoints.md): released checkpoints, download, how to choose one
- [references/configs.md](references/configs.md): verified predict configurations per model family
- [references/inputs.md](references/inputs.md): input contract and preparing the user's own data

```mermaid
flowchart LR
    D["HCS OME-Zarr with Phase3D (.ozx or .zarr)"] --> N["Normalization statistics in .zattrs"]
    N --> P["dynacell predict -c predict.yml"]
    C["Released or user-trained checkpoint"] --> P
    P --> O["Prediction store: TARGET_prediction channel"]
    O --> E["dynacell-stain-eval (if fluorescence GT exists)"]
```

## Workflow

1. **Establish the request.** Ask for, or read from the user's message: input
   data path, target organelle(s), and output location. If the user has no data,
   offer a public DynaCell test archive (see [inputs](references/inputs.md#public-dynacell-data)).
2. **Check the input** against the [input contract](references/inputs.md#input-contract):
   HCS OME-Zarr plate, a `Phase3D` channel, at least as many Z slices as the
   model's window, and per-FOV `normalization` statistics. Public DynaCell
   archives already satisfy it. For the user's own data, follow
   [preparing your own data](references/inputs.md#preparing-your-own-data).
3. **Choose a checkpoint** with [checkpoints](references/checkpoints.md#choosing-a-checkpoint):
   one per target organelle, trained on the cell type and microscope closest to
   the user's data. Download it; do not invent filenames — read them from
   `checkpoints.csv`.
4. **Write the config.** Copy the matching block from [configs](references/configs.md)
   into the user's working directory and fill every `TODO`. The model block must
   match the checkpoint's family exactly; the normalization is family-specific
   and silently wrong if mixed up (CELL-Diff uses `MinMaxSampled`, the others
   `NormalizeSampled`).
5. **Smoke test** on one FOV (`include_fov_names`) and confirm the output store
   has a `<target_channel>_prediction` channel with finite values before the full run.
6. **Run** `dynacell predict -c predict.yml`, one run per target organelle.
7. **Report** the output store paths, the checkpoint used (path + filename), the
   runtime commit, and any FOV subset. If the input has fluorescence ground
   truth, offer `dynacell-stain-eval`.

```sh
dynacell predict -c predict.yml
```

## Rules

- Load weights with `model.init_args.ckpt_path`. Never use a top-level
  `ckpt_path:` or `--ckpt_path` for released checkpoints: that is Lightning's
  resume path and it expects a matching training state.
- Do not copy the released `config.yaml` as a predict config. It is a training
  config with internal paths; use it only to confirm the model block.
- Each run needs a new `output_store`; do not point it at the input.
- Do not run `viscy preprocess` on a `.ozx` archive or a shared read-only copy;
  it writes into the store. Public archives already carry statistics.
- Predictions inherit the input voxel grid; models are not resampled to the
  user's pixel size. When the user's voxel size differs substantially from
  the checkpoint's training data, say so and suggest resampling first.
- A prediction is not a measurement of the organelle. Recommend `dynacell-stain-eval`
  on a held-out subset with fluorescence before drawing biological conclusions.
- Released models are trained on quantitative phase (`Phase3D`) reconstructed
  from brightfield z-stacks. Raw brightfield or phase-contrast input is out of
  distribution; say so instead of running silently.
