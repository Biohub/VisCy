# Evaluation commands, metrics and outputs

`dynacell evaluate` is a Hydra command: every setting is a `key=value`
override. Quote any override that contains brackets.

## Required keys

| Key | Meaning |
| --- | --- |
| `target_name` | `nucleus`, `membrane`, `er` or `mitochondria`; selects the segmentation workflow |
| `io.pred_path` | prediction store (HCS OME-Zarr, `.zarr` or `.ozx`) |
| `io.pred_channel_name` | channel in the prediction store, e.g. `Structure_prediction` |
| `io.gt_path` | GT store with the same positions, timepoints and ZYX shape |
| `io.gt_channel_name` | GT channel: `Nuclei`, `Membrane` or `Structure` in DynaCell archives |
| `pixel_metrics.spacing` | voxel size `[z, y, x]` in µm |
| `save.save_dir` | output directory |
| `compute_feature_metrics=false` | always; see the rule in `SKILL.md` |

Useful optional keys: `limit_positions=N` (first N positions only),
`force_recompute.final_metrics=true` (ignore saved results),
`compute_microssim=false` (skip MicroMS3IM to save time).

## Checking the stores

```python
from iohub import open_ome_zarr

for path in ["predictions/fnet3d_er.zarr", "data/SEC61B_mock.ozx"]:
    with open_ome_zarr(path, mode="r") as plate:
        positions = {name: pos["0"].shape for name, pos in plate.positions()}
        first = next(iter(positions))
        print(path, plate.channel_names, len(positions), "positions;",
              first, positions[first], "scale", plate[first].scale)
```

Compare the position names, the T and ZYX parts of the shapes, and the channel
names between the two lines.

## Commands

### ER or mitochondria

Segmented with classical Allen Cell Structure Segmenter workflows (no model
weights). Verified on A549 ER: PCC and Dice matched the DynaCell benchmark
evaluation of the same predictions to within 2e-5.

```bash
dynacell evaluate \
  target_name=er \
  io.pred_path=predictions/fnet3d_er.zarr \
  io.pred_channel_name=Structure_prediction \
  io.gt_path=data/SEC61B_mock.ozx \
  io.gt_channel_name=Structure \
  'pixel_metrics.spacing=[0.174,0.1494,0.1494]' \
  compute_feature_metrics=false \
  save.save_dir=eval/fnet3d_er_mock
```

For mitochondria set `target_name=mitochondria` and use the TOMM20 archive
(`Structure` channel). The mitochondria path was not run for this skill.

### Membrane

Whole-cell segmentation with Cellpose-DINO (`cpdino`) needs the GT nuclei to
carve each cell, and `cpdino` requires instance AP to be on. Verified on A549
membrane: PCC matched the benchmark evaluation to 2e-5, Dice to 0.004 and mAP to
0.003 (Cellpose-DINO masks vary slightly between GPU types).

```bash
dynacell evaluate \
  target_name=membrane \
  io.pred_path=predictions/fnet3d_membrane.zarr \
  io.pred_channel_name=Membrane_prediction \
  io.gt_path=data/CAAX_mock.ozx \
  io.gt_channel_name=Membrane \
  io.nuclei_gt_path=data/H2B_mock.ozx \
  segmentation.nuclei_channel_name=Nuclei \
  segmentation.backend=cpdino \
  compute_instance_ap=true \
  'pixel_metrics.spacing=[0.174,0.1494,0.1494]' \
  compute_feature_metrics=false \
  save.save_dir=eval/fnet3d_membrane_mock
```

- A549 keeps membrane GT (`CAAX_<condition>.ozx`) and nuclei GT
  (`H2B_<condition>.ozx`) in separate archives with the same FOV names.
- hiPSC keeps both in `cell.ozx`: omit `io.nuclei_gt_path` (it defaults to the
  GT store) and keep `segmentation.nuclei_channel_name=Nuclei`.
- For the user's own data, `io.nuclei_gt_path` points at any store with a
  nuclear fluorescence channel and the same position names.

### Nucleus

```bash
dynacell evaluate \
  target_name=nucleus \
  io.pred_path=predictions/fnet3d_nucleus.zarr \
  io.pred_channel_name=Nuclei_prediction \
  io.gt_path=data/H2B_mock.ozx \
  io.gt_channel_name=Nuclei \
  segmentation.backend=cpdino \
  compute_instance_ap=true \
  'pixel_metrics.spacing=[0.174,0.1494,0.1494]' \
  compute_feature_metrics=false \
  save.save_dir=eval/fnet3d_nucleus_mock
```

The nucleus path uses the same backend as membrane but was not run for this
skill. Without `segmentation.backend=cpdino` the default nucleus and membrane
segmenter downloads Allen Cell model weights through `quilt3`; that route was
not verified, so prefer `cpdino`.

Cellpose-DINO weights (about 1.2 GB) download anonymously from Hugging Face
(`mouseland/cellpose-sam`) on first use into `~/.cellpose/models`; set
`CELLPOSE_LOCAL_MODELS_PATH` to put them elsewhere.

## Metrics

Pixel metrics (`pixel_metrics.csv`, one row per position x timepoint):

- `PCC`: Pearson correlation of prediction and GT voxels.
- `SSIM`, `NRMSE`, `PSNR`: computed after min-max scaling both volumes.
- `SI_*`: the same metrics after a least-squares scale-and-offset fit of the
  prediction to the GT; insensitive to global intensity scaling.
- `FG_*`: weighted by the GT foreground (interior) mask, so background
  agreement does not inflate them.
- `Spectral_PCC`, XY and Z Fourier shell correlation resolution, `MicroMS3IM`.

Mask metrics (`mask_metrics.csv`): `Dice`, `IoU`, `Precision`, `Recall` and
`Accuracy` between segmentations of the prediction and of the GT. With
`compute_instance_ap=true`: average precision at IoU 0.50 to 0.95 (`AP_0.50`
... `AP_0.95`), `mAP`, `instance_dice`, and object counts `n_gt` / `n_pred`.

## Reference values

Mean PCC of released A549-trained checkpoints on the public A549 mock test
archives, as measured for this skill (all 12 positions x 10 timepoints unless
noted); the DynaCell benchmark evaluation agrees:

| Organelle | FNet3D | VSCyto3D | CELL-Diff (fast sampler) |
| --- | --- | --- | --- |
| ER (`SEC61B_mock`) | 0.726 | 0.731 | 0.705 (1 position) |
| Membrane (`CAAX_mock`) | 0.738 (2 positions) | | |

Evaluating a released checkpoint on its public test archive should reproduce
these values to about 0.001 for deterministic models. A large gap points to a
setup problem (wrong channel, normalization or checkpoint), not to the model.

## Outputs in `save.save_dir`

- `pixel_metrics.csv` / `.npy`, `mask_metrics.csv` / `.npy`
- `pixel_metrics/`, `mask_metrics/`: per-metric plots
- `segmentation_results.zarr`: `prediction_seg` and `target_seg` masks
- `metrics_provenance.json`: settings and software versions; keep it with the numbers
- `eval_timing.csv`

The working directory also receives `pipeline.log`.

## Comparing models

Evaluate each model on the same GT and positions, one `save.save_dir` each,
then:

```bash
dynacell report \
  +results_dirs.FNet3D=eval/fnet3d_er_mock \
  +results_dirs.VSCyto3D=eval/vscyto3d_er_mock \
  output_dir=eval/report_er_mock \
  figure_format=png
```

The `+` prefix is required: `results_dirs` starts empty. The command prints a
mean +/- standard deviation table and writes `comparison_table.tex` and
`comparison_barplot.<figure_format>` (default `pdf`) for the pixel (`PCC`,
`SSIM`, `NRMSE`, `PSNR`) and mask (`Dice`, `IoU`) metrics. Bold marks the best
model per column.
