---
name: dynacell-stain-train
description: Guide model training on the user's own computer, from paired phase and fluorescence volumes to a checkpoint for virtual staining. Choose a model - FNet3D, VSCyto3D, UNeXt2, UNetViT3D, Pix2Pix3D or CELL-Diff - that predicts an organelle fluorescence channel from label-free quantitative phase (Phase3D), on public DynaCell training data or their own paired OME-Zarr data, with dynacell fit on one GPU. Covers whether to train, install, data pairing and splits, model choice, a smoke test, planning and monitoring the full run, resuming, and handing the checkpoint to inference and evaluation. Needs a client that can run shell commands where the data and an NVIDIA GPU are. Not for inference with existing checkpoints (dynacell-stain) or scoring predictions (dynacell-stain-eval).
---

# Train a DynaCell virtual-staining model: guided

Guide the user from paired label-free and fluorescence data to a trained
checkpoint they have evaluated. This is an **interactive** skill: ask one
question at a time, wait for the answer, run the commands, and review results
together. Training takes days, so agree on cost before every long step.

**Requirements.** Commands run in the user's environment on a Linux machine
with an NVIDIA GPU (24 GB or more; some models need 48-80 GB) that can read
the data. If the client cannot run commands, give the user each stage's
commands and configs and ask for the output; never claim a run you did not
see. Read [local execution](references/setup.md) before Stage 2.

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain-train/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU sizing, MCP handling
- [references/data.md](references/data.md): training data contract, public archives, own data, splits
- [references/configs.md](references/configs.md): verified fit configurations for every family, smoke test, monitoring, resuming, fine-tuning

## Organize the work

```
dynacell-train/
├── data/       # training plate(s) and the held-out test plate
├── configs/    # fit_<model>_<organelle>.yml
└── runs/       # one directory per run: TensorBoard logs + checkpoints/
```

---

## Stage 1: Does the user need to train?

Explain briefly: training learns a mapping from their label-free channel to one
fluorescence channel from paired volumes. It takes GPU-days. A released
checkpoint may already be good enough.
For fine-tuning, select compatible starting weights from the [DynaCell checkpoint inventory](https://dynacell.s3.us-west-2.amazonaws.com/v1/models/checkpoints.csv) or supply a local checkpoint.

**Ask:** "What organelle, cell type and microscope, and have you tried a
released checkpoint on your data?"

- No released checkpoint tried, and the input is quantitative phase of
  similar cells: suggest `dynacell-stain` plus `dynacell-stain-eval` on a few
  positions first. Train only if that evaluation is poor.
- Different modality (raw brightfield, DIC, phase contrast), cell type far from
  A549 and hiPSC, or an organelle marker not released: training is the route.
- Released checkpoint close but not good enough: suggest fine-tuning
  ([fine-tuning](references/configs.md#fine-tuning)), which needs far fewer steps.

## Stage 2: Install

Follow [setup](references/setup.md#install). Ask for the GPU model and memory,
and how the user runs long jobs (workstation with `tmux`, a SLURM cluster, a
cloud VM). Record `git rev-parse HEAD`.

## Stage 3: Data

Walk through the [data contract](references/data.md#training-data-contract)
one item at a time:

1. **Pairs.** Source and target must be voxel-aligned volumes of the same
   cells. Ask how they were acquired; different cameras need registration.
2. **Plate.** Write or convert to an HCS OME-Zarr plate with both channels
   ([preparing your own data](references/data.md#preparing-your-own-data)).
   For the public data, download a `train/` archive.
3. **Held-out test set.** Agree on test positions before training and keep
   them out of the training plate. For DynaCell data, the `test/` archives are
   the test set.
4. **Statistics.** Run `viscy preprocess` for both channels on the writable
   plate.

**Ask:** confirm channel names, voxel size, number of positions, and which are
held out.

## Stage 4: Choose a model

Present [the families](references/configs.md#choosing-a-family) in a few
sentences, with their GPU memory and speed on the user's GPU, recommend one
(FNet3D for a first model, fine-tuning when a close checkpoint exists), and let
the user decide.

## Stage 5: Write the config and smoke-test it

Copy the family's block from [configs](references/configs.md) to
`configs/fit_<model>_<organelle>.yml`. Fill every `TODO`; channel names appear
in several places (data, normalizations, crops). Add the
[smoke settings](references/configs.md#smoke-test), use a throwaway run
directory, and run:

```sh
dynacell fit -c configs/fit_<model>_<organelle>.yml
```

It passes when it stops at the smoke step limit and writes `last.ckpt`. On out-of-memory
errors, lower the batch as the family's notes say, then rerun the smoke test.
Report the peak GPU memory and seconds per step.

## Stage 6: Plan and start the full run

Remove the smoke settings and estimate the duration from the measured seconds
per step and the family's step or epoch budget. Tell the user the GPU-days and
the checkpoint storage, and **ask for the go-ahead**. Help them start it so it
survives a closed terminal (their scheduler, `tmux` or `nohup`), with logs in
the run directory.

## Stage 7: Monitor together

Start TensorBoard on the run directory
([monitoring](references/configs.md#monitoring)) and check in at milestones:
loss falling and flattening, sample image grids showing organelles that
sharpen over time. If a run dies, resume it
([resuming](references/configs.md#resuming)); never restart from scratch
without asking.

## Stage 8: Hand off

Pick the checkpoint with the user: the best validation loss for deterministic
models; for CELL-Diff and Pix2Pix3D, compare the last few epochs on held-out
positions with `dynacell-stain-eval`, because their losses do not track image quality.
Then predict the held-out positions with `dynacell-stain` (same model block,
checkpoint as `model.init_args.ckpt_path`) and score them with
`dynacell-stain-eval`. Report the checkpoint path, config, runtime commit and the
held-out metrics.

## Rules

- Never train on evaluation positions; `split_ratio: 0.8` already holds 20% of
  training positions out for validation.
- One GPU (`devices: 1`, `strategy: auto`) unless the user asks for more;
  multi-GPU changes the effective batch size.
- Log with `TensorBoardLogger`. `CSVLogger` crashes at the first validation
  because the models log image grids. Use W&B only if the user asks and is
  logged in.
- Keep each family's normalizations; predicting later with different ones
  degrades results silently.
- Do not start a multi-day run without the user's go-ahead.
