# Released checkpoints

DynaCell v1 checkpoints are public in the AWS Open Data bucket
`s3://dynacell/v1/models/` (region `us-west-2`, anonymous read). The layout is

```
s3://dynacell/v1/models/<train_set>/<organelle>/<model>/
    epoch=<E>-step=<S>[...].ckpt   # one checkpoint per folder
    config.yaml                    # training config (reference only)
s3://dynacell/v1/models/checkpoints.csv   # inventory, one row per checkpoint
```

- `train_set`: `ipsc` (hiPSC, WTC-11, Allen Institute confocal), `a549` (A549
  lung cancer cells, Biohub Mantis light-sheet), `joint` (both).
- `organelle`: `nucleus`, `membrane`, `er`, `mito`.
- `model`: `fnet3d`, `vscyto3d`, `unext2`, `celldiff`, `unetvit3d`, `pix2pix3d`.
- Input for every checkpoint: one `Phase3D` channel (quantitative phase).

Select the training set, organelle, model, and filename from the [Hugging Face checkpoint inventory](https://huggingface.co/biohub/dynacell-checkpoints/blob/80c63018b38ffe5420e004e717e44b368f15771e/checkpoints.csv).
Use the exact repository revision and file path when downloading. The S3 instructions below support anonymous access.

Read `checkpoints.csv` for the exact filename: use only its `train_set`,
`organelle`, `model` and `pub_filename` columns. Download a folder with either

```bash
aws s3 cp --no-sign-request --recursive \
  s3://dynacell/v1/models/a549/er/fnet3d/ checkpoints/a549_er_fnet3d/
# or plain HTTPS, quoting the URL because filenames contain '='
curl -fL -o checkpoints/a549_er_fnet3d.ckpt \
  "https://dynacell.s3.us-west-2.amazonaws.com/v1/models/a549/er/fnet3d/epoch=350-step=185679.ckpt"
```

Sizes per checkpoint: FNet3D 0.42 GB, VSCyto3D and UNeXt2 0.39 GB, UNetViT3D
0.94 GB, CELL-Diff 1.12 GB, Pix2Pix3D 1.51 GB.

## Families

| `model` folder | Paper name | Config block | Z window | Notes |
| --- | --- | --- | --- | --- |
| `fnet3d` | FNet3D | [FNet3D](configs.md#fnet3d) | 32 | deterministic; needs the most GPU memory at `full_image` |
| `vscyto3d` | VSCyto3D (FCMAE-pretrained UNeXt2) | [VSCyto3D](configs.md#vscyto3d-and-unext2) | 15 | deterministic; fastest |
| `unext2` | UNeXt2 trained from scratch | [VSCyto3D](configs.md#vscyto3d-and-unext2) | 15 | same block as VSCyto3D (`architecture: fcmae`), its own checkpoint |
| `unetvit3d` | UNetViT3D (U-Net with a ViT bottleneck) | [UNetViT3D](configs.md#unetvit3d) | 8 | deterministic; fixed 8 x 512 x 512 input, tiled in YX |
| `pix2pix3d` | Pix2Pix3D (GAN, UNetViT3D generator) | [Pix2Pix3D](configs.md#pix2pix3d) | 8 | deterministic at predict (EMA generator); realistic texture; about 4x slower than UNetViT3D (estimated from its 4 tilings) |
| `celldiff` | CELL-Diff (flow matching) | [CELL-Diff](configs.md#cell-diff) | 8 per tile | generative and stochastic; realistic texture; slowest |

Not every family exists for every training set and organelle: there are 12
checkpoints per family except `unetvit3d`, which has 8 (none for `a549` or
`joint` nucleus and membrane). Check `checkpoints.csv`.

## Choosing a checkpoint

1. **Organelle:** one checkpoint per target. To stain several organelles, run
   one predict per checkpoint, each with its own output store.
2. **Training domain:** prefer the `train_set` closest to the user's data.
   - A549 or other adherent cancer cell lines → `a549`.
   - hiPSC or similar epithelial colonies → `ipsc`.
   - Unsure or mixed → `joint` (trained on both).
3. **Family:** start with `vscyto3d` (fast and deterministic). Use
   `fnet3d` or `unext2` for a second deterministic baseline, and `unetvit3d`
   for a transformer baseline. Use `pix2pix3d` (deterministic) or `celldiff`
   (stochastic) when the user wants realistic texture and accepts runs 100x or
   more slower than VSCyto3D; run those on a FOV subset first.
4. **Voxel size:** training grids are A549 Z 0.174 µm, YX 0.1494 µm; hiPSC
   Z 0.290 µm, YX 0.108 µm. Models are not scale-invariant. Ask for the user's
   voxel size and, if it differs substantially, suggest resampling the input
   to the training grid before prediction.

A checkpoint the user trained with `dynacell-stain-train` works the same way: reuse the
model block from its training config and the normalization of its family.
