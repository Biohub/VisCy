---
name: dynacell-stain-train
description: Train a 3D virtual-staining model (FNet3D or CELL-Diff) that predicts an organelle fluorescence channel from label-free quantitative phase (Phase3D), on the public DynaCell training data or the user's own paired OME-Zarr data, with dynacell fit on one GPU. Use when no released checkpoint fits the user's cells, microscope or organelle. Not for inference with existing checkpoints (dynacell-stain-predict) or scoring predictions (dynacell-stain-eval).
---

# Train a virtual-staining model

Fit a model on paired label-free (`Phase3D`) and fluorescence volumes with
`dynacell fit`. Every command runs in the user's own environment; read
[local execution](references/setup.md) first.

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain-train/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU, MCP handling
- [references/data.md](references/data.md): training data contract, public DynaCell archives, preparing own data, splits
- [references/configs.md](references/configs.md): verified fit configurations (FNet3D, CELL-Diff), monitoring, resuming

```mermaid
flowchart LR
    D["Paired HCS OME-Zarr: Phase3D + fluorescence"] --> N["Normalization statistics"]
    N --> F["dynacell fit -c fit.yml"]
    F --> C["checkpoints/*.ckpt + logs"]
    C --> S["dynacell-stain-predict: predict held-out data"]
    S --> E["dynacell-stain-eval: score against held-out fluorescence"]
```

## Workflow

1. **Check that training is needed.** If a released checkpoint matches the
   user's organelle and is close to their cells and microscope, suggest `dynacell-stain-predict`
   first, followed by `dynacell-stain-eval` on a few FOVs with fluorescence. Train when
   that evaluation is poor or no checkpoint matches.
2. **Establish the data:** the training plate, source and target channel names,
   voxel size, and which positions are held out for testing. Check it against
   the [data contract](references/data.md#training-data-contract). The public
   DynaCell `train/` archives satisfy it; own data may need
   [preparation](references/data.md#preparing-your-own-data).
3. **Choose a family.** Default to FNet3D: it trains on one 24 GB GPU and is
   deterministic. Choose CELL-Diff only when the user wants a generative model
   and has a GPU with at least 40 GB (80 GB to match the released batch size).
4. **Write the config** from [configs](references/configs.md) in the user's
   working directory; fill every `TODO`. Set channel names in every place they
   appear (data channels, normalization keys, crop keys).
5. **Smoke test** with the smoke settings in [configs](references/configs.md#smoke-test)
   and confirm the run stops after 20 steps and writes `last.ckpt`.
6. **Train.** A full FNet3D run is about 200,000 steps (the released DynaCell
   checkpoints trained 87,000 to 200,000 steps), which takes days on one GPU.
   Plan the run with the user: wall time, storage for checkpoints, and how the
   job is kept alive (scheduler, `tmux`, `nohup`). Resume interrupted runs from
   `last.ckpt` as in [resuming](references/configs.md#resuming).
7. **Hand off.** Report the best checkpoint path, the config, and the runtime
   commit. Predict held-out positions with `dynacell-stain-predict` (same model block, the
   checkpoint as `model.init_args.ckpt_path`) and score them with `dynacell-stain-eval`.

## Rules

- Never train on positions used for evaluation. For DynaCell data, train only
  on `train/` archives; `test/` archives are for evaluation. Inside a run,
  `split_ratio: 0.8` holds out 20% of training positions for validation.
- Use one GPU (`devices: 1`, `strategy: auto`) unless the user asks for more.
  Multi-GPU changes the effective batch size.
- Use `TensorBoardLogger`, or `logger: false` with `log_batches_per_epoch: 0`.
  `CSVLogger` crashes at the first validation epoch because the model logs
  image grids. Use W&B only if the user asks and is logged in.
- Keep the source and target normalizations of the chosen family. Predicting
  later with a different normalization degrades results silently.
- Do not start a multi-day run without the user's go-ahead on its cost
  (GPU-days and storage).
