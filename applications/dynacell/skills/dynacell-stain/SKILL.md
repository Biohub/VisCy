---
name: dynacell-stain
description: Guide virtual staining on the user's own computer, from label-free phase volumes to predicted fluorescence images of a selected organelle. For Phase3D volumes, select any released DynaCell model - FNet3D, VSCyto3D, UNeXt2, UNetViT3D, Pix2Pix3D or CELL-Diff - or a checkpoint they trained, on public DynaCell data or their own OME-Zarr data. Targets include nuclei, membranes, ER, and mitochondria. Covers suitability, install, data inspection and preparation, model choice, checkpoint download, a smoke test, the full run, and next steps. Needs a client that can run shell commands where the data and an NVIDIA GPU are. Not for training (dynacell-stain-train) or scoring predictions (dynacell-stain-eval).
---

# Virtual staining with DynaCell: guided inference

Guide the user, stage by stage, from a label-free volume to virtually stained
organelles they can trust. This is an **interactive** skill: ask one question
at a time, wait for the answer, run the commands, and look at the results
together. Do not dump every question at once; adapt to what the user reports.

**Requirements.** Commands run in the user's environment, on a Linux machine
with an NVIDIA GPU that can read the data. If the client cannot run commands,
give the user the commands and configs from each stage and ask them to report
the output; never claim a run you did not see. Read
[local execution](references/setup.md) before Stage 2.

Supporting files, relative to this skill folder (over MCP, read them as
`skill://dynacell-stain/<path>`):

- [references/setup.md](references/setup.md): install, runtime commit, GPU sizing, MCP handling
- [references/inputs.md](references/inputs.md): input contract, public data, inspecting and preparing own data
- [references/checkpoints.md](references/checkpoints.md): released checkpoints, download, choosing one
- [references/configs.md](references/configs.md): verified predict configurations for every family

## Organize the work

Create one working folder for the session and keep stages apart:

```
dynacell-stain/
├── data/          # downloaded archives or links to the user's stores
├── checkpoints/   # downloaded .ckpt files
├── configs/       # predict_<model>_<organelle>.yml
└── predictions/   # one output store per run
```

Never write into the skill folder or into the user's original data.

---

## Stage 1: Is virtual staining right for this data?

Give this context briefly, in your own words:

- The models predict a fluorescence-like image of one organelle (nucleus,
  membrane, ER or mitochondria) from a 3D quantitative phase volume
  (`Phase3D`, reconstructed from a brightfield z-stack, e.g. with waveorder).
  One model run predicts one organelle.
- Released checkpoints were trained on A549 cells (Biohub Mantis microscope),
  hiPSC (Allen Institute), or both. They work best on similar cells, optics and
  voxel sizes; on other data, check the result against fluorescence before
  relying on it.
- A prediction is an estimate, not a measurement. Deterministic models give the
  same output every run; generative ones (CELL-Diff, Pix2Pix3D) give more
  realistic texture, and CELL-Diff gives a different sample each run.

**Ask:** "Which organelle(s) do you want, and do you have your own data or
should we start with a public DynaCell example?"

## Stage 2: Install

Follow [setup](references/setup.md#install). Confirm `dynacell --help` lists
`predict` and `preprocess`, and record `git rev-parse HEAD`. Ask which GPU the
user has (model and memory); it decides the model and subset sizes later.

## Stage 3: Data

**Public example:** download one A549 `test/` archive for the chosen organelle
([public data](references/inputs.md#public-dynacell-data)); it needs no
preparation. Tell the user the size (24-32 GB) before downloading.

**Own data:** ask for the path, then inspect it with the
[inspection snippet](references/inputs.md#inspecting-a-store) and walk through
what it shows, one item at a time:

1. Is it an HCS OME-Zarr plate? If not, convert it
   ([preparing your own data](references/inputs.md#preparing-your-own-data)).
2. Which channel is quantitative phase? If there is none (raw brightfield,
   phase contrast, DIC), say the released models expect reconstructed phase and
   suggest reconstructing it first, or training a model on their modality with
   `dynacell-stain-train`.
3. Voxel size and Z depth: compare with the training grids (A549 Z 0.174 µm,
   YX 0.149 µm; hiPSC Z 0.29 µm, YX 0.108 µm). If they differ by much more than
   the two training sets differ from each other, suggest resampling first.
4. Normalization statistics present? If not, run `viscy preprocess` on a
   writable copy.

**Ask:** confirm the phase channel name and voxel size before going on.

## Stage 4: Choose a model and checkpoint

Present the options from [choosing a checkpoint](references/checkpoints.md#choosing-a-checkpoint)
in two or three sentences, recommend one, and let the user decide:

- training set (`a549`, `ipsc`, `joint`) closest to their cells;
- model family, trading speed, determinism and realism against GPU memory
  ([families](references/checkpoints.md#families)).

Download the checkpoint with its exact filename from `checkpoints.csv`.

## Stage 5: Smoke test on one position

Copy the family's block from [configs](references/configs.md) to
`configs/predict_<model>_<organelle>.yml`, fill every `TODO`, set
`include_fov_names` to one position (uncomment it where needed), and limit
the slow families as in [smoke test](references/configs.md#smoke-test). Then
run:

```sh
dynacell predict -c configs/predict_<model>_<organelle>.yml
```

Then check the output with the [output check](references/configs.md#checking-the-output)
and show it to the user: open input and prediction side by side in napari if
they have it with the `napari-ome-zarr` plugin, or save a central Z slice of
`Phase3D` and the prediction as one figure with equal aspect. Describe what to
look for (organelle shapes where cells are, dark background, no tiling seams)
and **ask what they see**. If the result looks wrong, revisit Stage 3 (channel,
voxel size, normalization) before changing the model.

## Stage 6: Full run

Estimate the time from [setup](references/setup.md#hardware) and the number of
positions x timepoints, tell the user, and agree on the scope.
Copy the smoke configuration to a full-run configuration. Remove `trainer.limit_predict_batches`
from the YAML and any command-line overrides. Remove `include_fov_names` for a full plate,
or set it to the agreed positions. Select a new `output_store` and run.
For each position, verify that prediction wrote every requested timepoint.
A successful exit or the dimensions of a preallocated store alone cannot establish coverage.
For many organelles, run one config per checkpoint.

Report: output store paths and channel names, checkpoint files, runtime commit,
and any subset.

## Stage 7: Next steps

- Has fluorescence for some positions? Offer `dynacell-stain-eval` to measure
  how good the predictions are on their data.
- Results poor, or no checkpoint fits the cell type or modality? Offer
  `dynacell-stain-train` to fine-tune or train on their paired data.

## Rules

- Load weights with `model.init_args.ckpt_path`. Never use a top-level
  `ckpt_path:` or `--ckpt_path` for released checkpoints: that is Lightning's
  resume path.
- Use the model block and normalization of the checkpoint's family exactly as
  in [configs](references/configs.md); a mismatched normalization still writes
  a store, with worse predictions.
- Do not use the released `config.yaml` as a predict config; it is a training
  config.
- Each run needs a new `output_store`; never point it at the input.
- Never run `viscy preprocess` on a `.ozx` archive or on shared read-only data.
