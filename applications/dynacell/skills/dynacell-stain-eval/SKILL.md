---
name: dynacell-stain-eval
description: Guide virtual staining evaluation on the user's own computer by comparing predicted and measured fluorescence with image and segmentation metrics. Use the DynaCell evaluation suite to interpret and compare pixel metrics (PCC, SSIM, scale-invariant and foreground variants, FSC) and organelle segmentation metrics (Dice, IoU, instance AP for nucleus and membrane). Use after dynacell-stain, dynacell-stain-train or any model that writes an HCS OME-Zarr prediction. Needs a client that can run shell commands where the data and an NVIDIA GPU are. Not for running inference (dynacell-stain) or training (dynacell-stain-train).
---

# Evaluate virtual staining: guided

Guide the user from a prediction store to metrics they understand and can
compare. This is an **interactive** skill: ask one question at a time, run the
commands, and interpret the numbers together.

**Requirements.** Commands run in the user's environment on a Linux machine
with an NVIDIA GPU (about 16 GB) that can read both stores. If the client
cannot run commands, give the user the commands and ask for the output; never
claim a run you did not see. Read [local execution](references/setup.md).

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain-eval/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU sizing, MCP handling
- [references/metrics.md](references/metrics.md): commands per organelle, required keys, metrics, outputs, reference values, comparing models

---

## Stage 1: What will be measured

Explain briefly:

- **Pixel metrics** compare prediction and fluorescence voxel by voxel (PCC,
  SSIM and variants).
- **Mask metrics** segment both and compare the organelle masks (Dice, IoU);
  for nucleus and membrane also per-object accuracy (instance AP).
- With `compute_feature_metrics=false` the run skips feature and realism
  metrics (CellProfiler, DINOv3, DynaCLR and CellDINO embedding distances,
  KID/FID); this skill does not compute them.
- The ground truth must be real fluorescence of the same cells, never the
  model's input or another prediction.

**Ask:** "Which prediction store and which fluorescence store, and which
organelle?"

## Stage 2: Check that the stores line up

Inspect both stores (channels, positions, timepoints, shape, scale), for
example with the snippet in [metrics](references/metrics.md#checking-the-stores).
Walk through the result:

1. Positions are matched by name; both stores need the same positions.
2. Each position needs the same number of timepoints and the same ZYX shape.
   A prediction on a FOV subset can be scored with `limit_positions` (first N
   positions); a timepoint subset cannot be scored against the full GT.
3. Voxel size: read it from the stores, or ask. Public hiPSC archives store an
   identity scale; hiPSC is `[0.290, 0.108, 0.108]` µm, A549
   `[0.174, 0.1494, 0.1494]` µm.
4. For membrane, find a store with GT nuclei and the same position names.

## Stage 3: Smoke test

Build the command for the organelle from [commands](references/metrics.md#commands),
add `limit_positions=1`, and run it. Confirm `pixel_metrics.csv` and
`mask_metrics.csv` appear in `save.save_dir`, and show the user the first rows.
The first nucleus or membrane run downloads Cellpose-DINO weights (about 1.2 GB).

## Stage 4: Full evaluation

Estimate the time (about 1-2 min per position of 10 timepoints on an A40), agree
on the scope, remove `limit_positions`, use a new `save.save_dir`, and run.

## Stage 5: Interpret together

Summarize mean and spread of the headline metrics with the number of
position x timepoint volumes, and explain them:

- PCC and SSIM near 1 mean close agreement; compare with the
  [reference values](references/metrics.md#reference-values) of the released
  models on the public test data to calibrate expectations.
- If pixel metrics are high but Dice is low, the intensities agree but object
  boundaries do not; look at `segmentation_results.zarr` together.
- `FG_*` metrics ignore background agreement; trust them over whole-image
  metrics when most of the volume is empty.
- Metrics on a subset are a subset; MicroMS3IM values from subsets are not
  comparable to full runs.

**Ask** whether the result answers their question, or whether they want to
compare models or check specific positions.

## Stage 6: Compare models (optional)

Evaluate each model on the same GT and positions, one `save.save_dir` each,
then run `dynacell report` ([comparing models](references/metrics.md#comparing-models))
and walk through the table.

## Rules

- Always pass `compute_feature_metrics=false`.
- Do not use `leaf=`, `target=` or `predict_set=` config groups or
  `benchmark.dataset_ref`; they resolve benchmark dataset manifests; pass explicit paths instead.
- Always pass `pixel_metrics.spacing`.
- Never evaluate a model on data it was trained on. For DynaCell checkpoints use
  only `test/` archives.
- Re-runs reuse valid results in `save.save_dir`; add
  `force_recompute.final_metrics=true` to recompute.
