# Predict configurations

Each block below ran end to end on the public A549 ER test archive
(`data/biohub-a549/test/SEC61B_mock.ozx`) at the runtime commit in
[setup](setup.md), and its predictions were compared with the DynaCell
benchmark evaluation of the same checkpoint:

- FNet3D, VSCyto3D and UNeXt2: all 120 FOV x timepoint volumes, mean PCC
  difference below 1e-5.
- UNetViT3D (2 FOVs, 20 volumes) and Pix2Pix3D (1 FOV, 10 volumes): PCC within
  5e-6 of the benchmark evaluation on every volume, and voxel-wise identical to
  the benchmark predictions up to float rounding.
- CELL-Diff: matched on the mean (0.705 vs 0.707 on 10 volumes); single
  volumes vary because the model samples noise.

Every released checkpoint (68, all families, train sets and organelles) loads
into the matching block below with strict key matching. Only the A549 ER and
membrane predictions were compared with the benchmark evaluation.

Save the block as `predict.yml` in the user's working directory and fill every
`TODO`. Run it with:

```sh
dynacell predict -c predict.yml
```

Common fields:

- `output_store`: a new `.zarr` path. The writer creates an HCS plate with the
  same positions as the input and one channel named `<target_channel>_prediction`.
- `ckpt_path` (under `model.init_args`): the downloaded `.ckpt`.
- `data_path`: an HCS OME-Zarr plate, either a public `.ozx` archive (read
  directly, no extraction) or a `.zarr` directory.
- `target_channel`: names the output channel only; the input does not need to
  contain it. Use the GT channel name of the matching DynaCell archive
  (`Nuclei`, `Membrane` or `Structure`) so `dynacell-stain-eval` commands line up, or any
  name the user prefers.
- `include_fov_names`: optional list of positions (`row/col/fov`, e.g.
  `"0/0/fov0000"`) for a smoke test or subset. Remove it for the full plate.
- Keep `keys: [Phase3D]` in `normalizations`. Listing a target channel there
  fails at predict time, because only the source channel is loaded.
- To use another source channel name, change `source_channel` and the
  normalization `keys` together.

## FNet3D

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 32-true
  logger: false
  callbacks:
    - class_path: viscy_utils.callbacks.prediction_writer.HCSPredictionWriter
      init_args:
        output_store: predictions/fnet3d_er.zarr  # TODO: new output store
model:
  class_path: dynacell.engine.DynacellUNet
  init_args:
    architecture: FNet3D
    model_config:
      in_channels: 1
      out_channels: 1
      depth: 4
      mult_chan: 32
      in_stack_depth: 32
    predict_method: full_image
    predict_overlap: [4, 256, 256]
    ckpt_path: checkpoints/a549_er_fnet3d.ckpt  # TODO: downloaded checkpoint
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/SEC61B_mock.ozx  # TODO: input plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: output channel name (Nuclei, Membrane or Structure)
    z_window_size: 32
    yx_patch_size: [512, 512]
    batch_size: 1
    num_workers: 0
    # include_fov_names: ["0/0/fov0000"]  # optional subset
    normalizations:
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Phase3D]
          level: fov_statistics
          subtrahend: mean
          divisor: std
    augmentations: []
return_predictions: false
```

`full_image` runs the whole volume at once: ~22 GB of GPU memory for 48 x 640
x 960 voxels. Z must be at least 32.

## VSCyto3D and UNeXt2

The released `vscyto3d` and `unext2` checkpoints share this block
(`architecture: fcmae`); only `ckpt_path` differs.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 32-true
  logger: false
  callbacks:
    - class_path: viscy_utils.callbacks.prediction_writer.HCSPredictionWriter
      init_args:
        output_store: predictions/vscyto3d_er.zarr  # TODO: new output store
model:
  class_path: dynacell.engine.DynacellUNet
  init_args:
    architecture: fcmae
    model_config:
      in_channels: 1
      out_channels: 1
      in_stack_depth: 15
      decoder_conv_blocks: 2
      dims: [96, 192, 384, 768]
      encoder_blocks: [3, 3, 9, 3]
      encoder_drop_path_rate: 0.1
      pretraining: false
      stem_kernel_size: [5, 4, 4]
    predict_method: full_image
    predict_overlap: [4, 256, 256]
    ckpt_path: checkpoints/a549_er_vscyto3d.ckpt  # TODO: downloaded checkpoint
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/SEC61B_mock.ozx  # TODO: input plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: output channel name
    z_window_size: 15
    yx_patch_size: [512, 512]
    batch_size: 1
    num_workers: 0
    # include_fov_names: ["0/0/fov0000"]  # optional subset
    normalizations:
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Phase3D]
          level: fov_statistics
          subtrahend: mean
          divisor: std
    augmentations: []
return_predictions: false
```

Z must be at least 15.

## UNetViT3D

A U-Net with a vision-transformer bottleneck. Its input is fixed at
8 x 512 x 512, so the predictor slides 512 x 512 windows over larger fields
of view (`sliding_window`) and blends their overlaps with a cosine weight.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 32-true
  logger: false
  callbacks:
    - class_path: viscy_utils.callbacks.prediction_writer.HCSPredictionWriter
      init_args:
        output_store: predictions/unetvit3d_er.zarr  # TODO: new output store
model:
  class_path: dynacell.engine.DynacellUNet
  init_args:
    architecture: UNetViT3D
    model_config:
      in_channels: 1
      out_channels: 1
      input_spatial_size: [8, 512, 512]
      dims: [64, 128, 256, 256]
      num_res_block: [2, 2, 2]
      hidden_size: 512
      num_heads: 8
      dim_head: 64
      num_hidden_layers: 8
      patch_size: 4
    predict_method: sliding_window
    predict_overlap: [4, 256, 256]
    predict_blend: cosine
    ckpt_path: checkpoints/a549_er_unetvit3d.ckpt  # TODO: downloaded checkpoint
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/SEC61B_mock.ozx  # TODO: input plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: output channel name
    z_window_size: 8  # must equal input_spatial_size[0]
    yx_patch_size: [512, 512]
    batch_size: 1
    num_workers: 0
    include_fov_names: ["0/0/fov0000"]  # TODO: subset first; remove for the full plate
    normalizations:
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Phase3D]
          level: fov_statistics
          subtrahend: mean
          divisor: std
    augmentations: []
return_predictions: false
```

Z must be at least 8; fields of view smaller than 512 x 512 in YX were not
tested. Use `sliding_window`, as the released predictions did. The released
`config.yaml` says `full_image`, which was not run; the network is built for
its fixed input size.

## Pix2Pix3D

A conditional GAN whose generator is the UNetViT3D network above. Predict runs
the exponential-moving-average (EMA) copy of the generator, which the paper's
numbers use, and averages four tilings shifted by a few pixels to remove
tiling and token-grid artifacts. The output is deterministic. The writer's
`z_reduction: center` takes each Z plane from the window centred on it. Keep
the discriminator block as written: the checkpoint carries its weights, and a
predict without it was not run.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 32-true
  logger: false
  callbacks:
    - class_path: viscy_utils.callbacks.prediction_writer.HCSPredictionWriter
      init_args:
        output_store: predictions/pix2pix3d_er.zarr  # TODO: new output store
        z_reduction: center
model:
  class_path: dynacell.engine.DynacellGAN
  init_args:
    architecture: UNetViT3D
    generator_config:
      in_channels: 1
      out_channels: 1
      input_spatial_size: [8, 512, 512]
      dims: [64, 128, 256, 256]
      num_res_block: [2, 2, 2]
      hidden_size: 512
      num_heads: 8
      dim_head: 64
      num_hidden_layers: 8
      patch_size: 4
    discriminator_config:
      base_channels: 64
      in_channels: 2
      num_scales: 2
      use_spectral_norm: true
    use_ema_at_predict: true
    predict_method: sliding_window
    predict_overlap: [4, 256, 256]
    predict_blend: cosine
    predict_phase_shifts: [[0, 0], [5, 11], [11, 22], [22, 5]]
    ckpt_path: checkpoints/a549_er_pix2pix3d.ckpt  # TODO: downloaded checkpoint
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/SEC61B_mock.ozx  # TODO: input plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: output channel name
    z_window_size: 8  # must equal input_spatial_size[0]
    yx_patch_size: [512, 512]
    batch_size: 1
    num_workers: 0
    include_fov_names: ["0/0/fov0000"]  # TODO: subset first; remove for the full plate
    normalizations:
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Phase3D]
          level: fov_statistics
          subtrahend: mean
          divisor: std
    augmentations: []
return_predictions: false
```

The log line `DynacellGAN predict: using EMA generator` confirms the right
generator. Keep `use_ema_at_predict: true`: the raw generator gives a slightly
different image whose PCC is close enough to hide the mistake.

## CELL-Diff

CELL-Diff is a flow-matching generative model. It needs **min-max
normalization on per-timepoint p1/p99** (`MinMaxSampled`,
`timepoint_statistics`). With the FNet3D normalization it still writes a
store, but PCC against fluorescence dropped in our check. It samples noise, so repeated runs differ;
`seed_everything` fixes the draw for one configuration.

This block uses the fast sampler from the DynaCell paper's lite benchmark: a
midpoint solver on 8 time points (14 network evaluations per tile), ~5 min per
48 x 640 x 960 volume on an A40. For the paper's production sampler, delete
the `predict_sampling_method` and `predict_time_schedule` lines, and set
`num_generate_steps: 100`, `predict_overlap: [4, 256, 256]` and
`precision: 32-true`. It uses about 4x more network evaluations and was not
run for this skill.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: bf16-mixed
  logger: false
  callbacks:
    - class_path: viscy_utils.callbacks.prediction_writer.HCSPredictionWriter
      init_args:
        output_store: predictions/celldiff_er.zarr  # TODO: new output store
model:
  class_path: dynacell.engine.DynacellFlowMatching
  init_args:
    net_config:
      input_spatial_size: [8, 512, 512]
      in_channels: 1
      dims: [64, 128, 256, 256]
      num_res_block: [2, 2, 2]
      hidden_size: 512
      num_heads: 8
      dim_head: 64
      num_hidden_layers: 8
      patch_size: 4
    transport_config:
      path_type: Linear
      prediction: velocity
    predict_method: iterative
    predict_overlap: [2, 256, 256]
    predict_sampling_method: midpoint
    predict_time_schedule: [0.4, 0.3]
    num_generate_steps: 8
    ckpt_path: checkpoints/a549_er_celldiff.ckpt  # TODO: downloaded checkpoint
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/SEC61B_mock.ozx  # TODO: input plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: output channel name
    z_window_size: 48  # TODO: set to the input's Z depth (>= 8)
    yx_patch_size: [512, 512]
    batch_size: 1
    num_workers: 0
    include_fov_names: ["0/0/fov0000"]  # TODO: subset first; remove for the full plate
    normalizations:
      - class_path: viscy_transforms.MinMaxSampled
        init_args:
          keys: [Phase3D]
          level: timepoint_statistics
    augmentations: []
return_predictions: false
```

`z_window_size` is the whole Z stack the sampler tiles over in windows of 8
slices; set it to the input's Z depth (48 for A549, 40 or 44 for hiPSC).

## Smoke test

Set `include_fov_names` to one position. One position holds every timepoint
(10 for the public A549 archives). For the slow families, also predict only
the first timepoint by adding, under `trainer:`,

```yaml
  limit_predict_batches: 41  # Z - z_window_size + 1
```

one batch per Z window of the first volume: 41 for a 48-plane volume with
UNetViT3D or Pix2Pix3D, 34 with VSCyto3D or UNeXt2, 17 with FNet3D. The later
timepoints of that position stay empty in the output store. Expected smoke
time on an A40:

| Family | Smoke scope | Time |
| --- | --- | --- |
| FNet3D, VSCyto3D, UNeXt2 | one position | under 3 min |
| UNetViT3D | first volume | ~3-4.5 min |
| Pix2Pix3D | first volume | 13-26 min (shared GPU) |
| CELL-Diff | one position | ~50 min |

`limit_predict_batches` does not limit CELL-Diff's output, so keep CELL-Diff
to one position.

Before the full run, remove the smoke-test batch cap (`trainer.limit_predict_batches`).
Restore the agreed positions and use a fresh output store.
An active batch cap can end prediction normally while later timepoints remain unwritten.

## Checking the output

On the smoke test, open the store with iohub and confirm the channel name,
shape and finite values before the full run:

```python
from iohub import open_ome_zarr
import numpy as np

with open_ome_zarr("predictions/vscyto3d_er.zarr", mode="r") as plate:
    for name, pos in plate.positions():
        arr = pos["0"]
        print(name, pos.channel_names, arr.shape, np.isfinite(arr[0]).all())
        break
```
