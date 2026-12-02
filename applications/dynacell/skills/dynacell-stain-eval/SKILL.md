---
name: dynacell-stain-eval
description: Score virtual-staining predictions against fluorescence ground truth with the DynaCell evaluation suite - pixel metrics (PCC, SSIM, scale-invariant and foreground variants, FSC) and organelle segmentation metrics (Dice, IoU, optional instance AP for nucleus and membrane). Use after dynacell-stain-predict or any model that writes an HCS OME-Zarr prediction. Not for running inference (dynacell-stain-predict) or training (dynacell-stain-train).
---

# Evaluate virtual staining

Compare a prediction store with a fluorescence ground-truth (GT) store using
`dynacell evaluate`. Every command runs in the user's own environment; read
[local execution](references/setup.md) first.

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain-eval/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU, MCP handling
- [references/metrics.md](references/metrics.md): commands per organelle, required keys, metrics, outputs, comparing models

```mermaid
flowchart LR
    P["Prediction store (TARGET_prediction)"] --> E["dynacell evaluate"]
    G["Fluorescence GT store"] --> E
    E --> PX["Pixel metrics: PCC, SSIM, FSC, ..."]
    E --> S["Segment prediction and GT"]
    S --> M["Mask metrics: Dice, IoU (+ instance AP)"]
    PX --> R["dynacell report: model comparison"]
    M --> R
```

## Workflow

1. **Collect the inputs:** prediction store and its channel name (stores from
   `dynacell-stain-predict` use `<target_channel>_prediction`), GT store and channel, target
   organelle, voxel size `[z, y, x]` in µm, and an output directory. Read
   channel names and voxel size from the stores rather than asking when you can.
2. **Check that the stores line up:** both must hold the same positions (matched
   by name) with the same number of timepoints per position and the same ZYX
   shape. A prediction made on a FOV subset is scored with `limit_positions`
   (first N positions); a timepoint subset cannot be scored against the full GT.
3. **Pick the command** for the organelle in [metrics](references/metrics.md#commands):
   ER and mitochondria segment with weight-free classical workflows; nucleus
   and membrane use Cellpose-DINO (`cpdino`), which downloads its weights
   anonymously on first use. Membrane also needs a GT nuclei store.
4. **Smoke test** with `limit_positions=1` and confirm `pixel_metrics.csv` and
   `mask_metrics.csv` appear.
5. **Run** the full evaluation. Valid saved results in `save.save_dir` are
   reused; add `force_recompute.final_metrics=true` to recompute.
6. **Report** mean and spread of the headline metrics (PCC, SSIM, Dice; mAP for
   nucleus and membrane with instance AP) with the number of FOV x timepoint
   volumes, the output directory, and the runtime commit. To compare models,
   run one evaluation per model on the same GT and positions, then
   `dynacell report` (see [comparing models](references/metrics.md#comparing-models)).
   Say which organelle paths were verified for this skill (ER, membrane) and
   which were not (mitochondria, nucleus) when reporting results from the latter.

## Rules

- Always pass `compute_feature_metrics=false`. The feature tier of the suite
  (CellProfiler, DINOv3, DynaCLR and CellDINO embedding distances, KID/FID)
  needs a cell segmentation store, reference statistics and checkpoints that
  are not public yet. If the user asks for realism or feature metrics, say they
  are not available in this version.
- Do not use `leaf=`, `target=` or `predict_set=` config groups or
  `benchmark.dataset_ref`. They resolve Biohub-internal dataset manifests.
- Pass `pixel_metrics.spacing` explicitly. Public hiPSC archives store an
  identity scale, so the voxel size cannot be read from them: hiPSC is
  `[0.290, 0.108, 0.108]`, A549 `[0.174, 0.1494, 0.1494]`.
- Never evaluate a model on data it was trained on. For DynaCell checkpoints
  use only the `test/` archives.
- Report metrics computed on a subset (`limit_positions`) as a subset.
  MicroMS3IM is calibrated on the evaluated positions, so subset values are
  not comparable to full runs.
- If the user has no GT fluorescence for their own data, this skill does not
  apply; say so instead of scoring against the input.
