# Training data

## Training data contract

`dynacell fit` reads one HCS OME-Zarr plate (OME-NGFF 0.5, Zarr v3; a `.zarr`
directory or a `.ozx` archive read in place):

- **Layout:** positions `row/column/fov`, each with a `(T, C, Z, Y, X)` image
  `0`; position names are free.
- **Channels:** a label-free source (`Phase3D`) and the fluorescence target in
  the same position, voxel-aligned.
- **Size:** Z at least 32 for FNet3D and 13 for CELL-Diff; YX at least 64
  (FNet3D) or 624 (CELL-Diff).
- **Normalization statistics** for both channels in each position's
  attributes, written by `viscy preprocess`.
- **Enough positions:** 20% of positions are held out for validation
  (`split_ratio: 0.8`), so fewer than 5 positions leaves no validation
  position. Public A549 training archives hold 11-12 positions of 10
  timepoints; hiPSC archives hold several hundred single-timepoint positions.

## Public DynaCell training data

All archives are on AWS Open Data at `s3://dynacell/v1/data/` (anonymous read)
and already carry normalization statistics:

| Archive | Target channel (organelle) | Size |
| --- | --- | --- |
| `biohub-a549/train/H2B_{mock,DENV,ZIKV}.ozx` | `Nuclei` | 24-32 GB each |
| `biohub-a549/train/CAAX_{mock,DENV,ZIKV}.ozx` | `Membrane` | |
| `biohub-a549/train/SEC61B_{mock,DENV,ZIKV}.ozx` | `Structure` (ER) | |
| `biohub-a549/train/TOMM20_{mock,DENV,ZIKV}.ozx` | `Structure` (mitochondria) | |
| `aics-hipsc/train/cell.ozx` | `Nuclei` and `Membrane` | 91 GB |
| `aics-hipsc/train/SEC61B.ozx` | `Structure` (ER) | 89 GB |
| `aics-hipsc/train/TOMM20.ozx` | `Structure` (mitochondria) | 104 GB |

A549 archives are split by infection condition (mock, dengue, Zika). The
released `a549` checkpoints trained on all three conditions together; a run on
one archive trains on one condition. Combining several plates in one run is
not covered by this skill.

```bash
aws s3 cp --no-sign-request \
  s3://dynacell/v1/data/biohub-a549/train/SEC61B_mock.ozx data/train/
# or
curl -fL -o data/train/SEC61B_mock.ozx \
  https://dynacell.s3.us-west-2.amazonaws.com/v1/data/biohub-a549/train/SEC61B_mock.ozx
```

Evaluate trained models on the matching `test/` archive (same names), never on
`train/`.

## Preparing your own data

1. Write source and target into one HCS OME-Zarr plate. From NumPy arrays of
   shape `(T, 2, Z, Y, X)` (channel 0 phase, channel 1 fluorescence):

   ```python
   import numpy as np
   from iohub.ngff import open_ome_zarr
   from iohub.ngff.models import TransformationMeta

   volumes = {"A/1/0": np.load("fov0.npy"), "A/1/1": np.load("fov1.npy")}  # each (T, 2, Z, Y, X)
   zyx_um = [0.174, 0.1494, 0.1494]  # the user's voxel size

   with open_ome_zarr("train.zarr", layout="hcs", mode="w-",
                      channel_names=["Phase3D", "Structure"], version="0.5") as plate:
       for name, data in volumes.items():
           pos = plate.create_position(*name.split("/"))
           pos.create_image(
               "0",
               data.astype(np.float32),
               chunks=(1, 1, 1) + data.shape[-2:],
               transform=[TransformationMeta(type="scale", scale=[1.0, 1.0, *zyx_um])],
           )
   ```

2. Compute statistics for both channels (writes into the store; never run it
   on a `.ozx` or shared read-only data):

   ```bash
   viscy preprocess --data_path=train.zarr '--channel_names=[Phase3D,Structure]' \
     --num_workers=4 --block_size=32
   ```

3. Hold out test positions before training: write them to a separate plate,
   or keep the user's list of test positions and never put them in the
   training plate.
4. Register source and target if they come from different cameras; the model
   learns any misalignment as blur.

To fine-tune instead of training from scratch, start from a released
checkpoint of the same family by setting `model.init_args.ckpt_path` in the fit
config (weights only; the optimizer starts fresh). This route was not run for
this skill.
