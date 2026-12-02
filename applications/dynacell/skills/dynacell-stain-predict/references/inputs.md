# Inputs

## Input contract

`dynacell predict` reads an HCS OME-Zarr plate (OME-NGFF 0.5, Zarr v3):

- **Layout:** positions `row/column/fov`, each with a `(T, C, Z, Y, X)` image
  `0`. Position names are free (`A/1/0`, `0/0/fov0000`, ...).
- **Source channel:** quantitative phase named `Phase3D` (or change
  `source_channel` and the normalization `keys` in the config). Other channels
  may be present and are ignored. No fluorescence channel is needed.
- **Z depth:** at least the model's window: 32 (FNet3D), 15 (VSCyto3D,
  UNeXt2), 8 (CELL-Diff).
- **Normalization statistics** in each position's attributes
  (`.zattrs["normalization"]["Phase3D"]`), written by `viscy preprocess`:
  `fov_statistics` (FNet3D, VSCyto3D) or `timepoint_statistics` (CELL-Diff).
  Without them predict fails with `KeyError: 'norm_meta'`.
- **Format:** a `.zarr` directory, or a zipped `.ozx` archive read in place.
- **Voxel size:** recorded as the image's scale transform; predictions inherit
  it. See [choosing a checkpoint](checkpoints.md#choosing-a-checkpoint) for the
  training voxel sizes.

The prediction store mirrors the input's positions and timepoints with one
channel, `<target_channel>_prediction`, in float32.

## Inspecting a store

Run this with the dynacell environment's Python to see what a store holds:

```python
from iohub import open_ome_zarr

with open_ome_zarr("own_data.zarr", mode="r") as plate:  # also works on .ozx
    print("channels:", plate.channel_names)
    positions = list(plate.positions())
    print("positions:", len(positions), "e.g.", [name for name, _ in positions[:3]])
    name, pos = positions[0]
    print("shape (T, C, Z, Y, X):", pos["0"].shape, "scale (T, C, Z, Y, X):", pos.scale)
    print("normalization stats:", list(pos.zattrs.get("normalization", {})))
```

`normalization stats` lists the channels that already have statistics; an
empty list means `viscy preprocess` is still needed. A scale of all ones
usually means the voxel size was not recorded; ask the user for it.

## Public DynaCell data

The DynaCell v1 dataset is on AWS Open Data at `s3://dynacell/v1/data/`
(anonymous read; https://registry.opendata.aws/dynacell/). Every archive
already meets the input contract, including normalization statistics.

| Archive | Content | Size |
| --- | --- | --- |
| `biohub-a549/{train,test}/{H2B,CAAX,SEC61B,TOMM20}_{mock,DENV,ZIKV}.ozx` | A549 cells, mock or infected with dengue or Zika virus; 48 x 640 x 960 voxels, 10 timepoints; channels `Phase3D`, `Brightfield` and one of `Nuclei` (H2B), `Membrane` (CAAX), `Structure` (SEC61B = ER, TOMM20 = mitochondria). Licence CC BY 4.0. | 24-32 GB each |
| `aics-hipsc/{train,test}/{cell,SEC61B,TOMM20}.ozx` | hiPSC (WTC-11) from the Allen Institute, one timepoint per FOV; `cell` holds `Nuclei` and `Membrane`; Z 40-44, YX 512-924; `Phase3D` present. Allen Institute Terms of Use. | test 8-9 GB, train 89-104 GB each |

Download an archive (no AWS account needed):

```bash
aws s3 cp --no-sign-request \
  s3://dynacell/v1/data/biohub-a549/test/SEC61B_mock.ozx data/
# or
curl -fL -o data/SEC61B_mock.ozx \
  https://dynacell.s3.us-west-2.amazonaws.com/v1/data/biohub-a549/test/SEC61B_mock.ozx
```

For a first try, one A549 `test/` archive and the matching `a549` checkpoint
are enough. Use `test/` archives to evaluate DynaCell checkpoints; the
checkpoints were trained on the `train/` archives.

Public hiPSC archives store an identity scale; their voxel size is Z 0.290 µm,
YX 0.108 µm.

## Preparing your own data

1. **Get quantitative phase.** Released models expect `Phase3D` reconstructed
   from a brightfield z-stack (for example with waveorder). If the user has
   only raw brightfield or phase contrast, say the input is out of
   distribution for the released checkpoints and suggest reconstruction or
   `dynacell-stain-train`.
2. **Write an HCS OME-Zarr plate** if the data is not one yet. From NumPy
   arrays of shape `(T, C, Z, Y, X)` with iohub (installed with dynacell):

   ```python
   import numpy as np
   from iohub.ngff import open_ome_zarr
   from iohub.ngff.models import TransformationMeta

   volumes = {"A/1/0": np.load("fov0.npy"), "A/1/1": np.load("fov1.npy")}  # each (T, 1, Z, Y, X)
   zyx_um = [0.174, 0.1494, 0.1494]  # the user's voxel size

   with open_ome_zarr("own_data.zarr", layout="hcs", mode="w-",
                      channel_names=["Phase3D"], version="0.5") as plate:
       for name, data in volumes.items():
           pos = plate.create_position(*name.split("/"))
           pos.create_image(
               "0",
               data.astype(np.float32),
               chunks=(1, 1, 1) + data.shape[-2:],
               transform=[TransformationMeta(type="scale", scale=[1.0, 1.0, *zyx_um])],
           )
   ```

   For TIFF or vendor formats, convert first (iohub's `iohub convert` handles
   several microscope formats).
3. **Compute normalization statistics** (writes into the store, so it must be
   a writable `.zarr` copy, never a `.ozx` or shared read-only data):

   ```bash
   viscy preprocess --data_path=own_data.zarr '--channel_names=[Phase3D]' \
     --num_workers=4 --block_size=32
   ```

   `dynacell preprocess` is the same command. It writes `dataset_statistics`,
   `fov_statistics` and per-timepoint `timepoint_statistics` (including the
   p1/p99 that CELL-Diff needs). Statistics depend on the data they are
   computed from: computing them over all timepoints of a FOV matches how the
   released models were trained.
4. **Predict** with the config for the chosen family, `data_path` set to
   `own_data.zarr`. Run from a writable directory; predict writes a
   `config.yaml` there.

This route was verified on a two-FOV store written as above: after
`viscy preprocess`, VSCyto3D predictions matched those from the public archive
(voxel PCC above 0.9999; the small difference came from statistics computed
over 2 instead of 10 timepoints).
