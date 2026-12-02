# Fit configurations

Both blocks follow the recipes of the released DynaCell checkpoints (the
training `config.yaml` next to each checkpoint in `s3://dynacell/v1/models/`),
adapted to one GPU and local logging. Both ran at the runtime commit in
[setup](setup.md) on the public A549 ER training archive
(`data/biohub-a549/train/SEC61B_mock.ozx`) on one 48 GB A40, each for 20
optimizer steps with the [smoke settings](#smoke-test), validation, TensorBoard
logging and checkpointing. Neither was trained to convergence for this skill.

Save a block as `fit.yml` in the user's working directory, fill every `TODO`,
and run:

```sh
dynacell fit -c fit.yml
```

Channel names appear in several places. For a different organelle or the
user's own data, change `target_channel`, the target normalization `keys`, the
crop `keys` and `w_key` together. DynaCell archives name targets `Nuclei`,
`Membrane` or `Structure` (ER and mitochondria).

## FNet3D

Per step: 6 volumes x 8 random 32 x 64 x 64 crops = 48 patches (`batch_size`
counts patches; it must be divisible by `num_samples`). Crops are weighted
toward bright target voxels (`RandWeightedCropd`). About 19 GB of GPU memory.

```yaml
seed_everything: 0
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 32-true
  max_steps: 200000
  log_every_n_steps: 50
  logger:
    class_path: lightning.pytorch.loggers.TensorBoardLogger
    init_args:
      save_dir: runs/fnet3d_er  # TODO: run directory
      name: fnet3d
  callbacks:
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: runs/fnet3d_er/checkpoints  # TODO: checkpoint directory
        monitor: loss/validate
        mode: min
        save_top_k: 4
        save_last: true
        every_n_epochs: 1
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
    loss_function:
      class_path: torch.nn.MSELoss
    lr: 0.001
    schedule: Constant
    log_batches_per_epoch: 8
    log_samples_per_batch: 1
    example_input_yx_shape: [256, 256]
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/train/SEC61B_mock.ozx  # TODO: training plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: fluorescence channel to predict
    z_window_size: 32
    split_ratio: 0.8
    batch_size: 48
    num_workers: 4
    yx_patch_size: [64, 64]
    mmap_preload: false
    normalizations:
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Phase3D]
          level: fov_statistics
          subtrahend: mean
          divisor: std
      - class_path: viscy_transforms.NormalizeSampled
        init_args:
          keys: [Structure]  # TODO: target channel
          level: fov_statistics
          subtrahend: mean
          divisor: std
    augmentations:
      - class_path: viscy_transforms.RandWeightedCropd
        init_args:
          keys: [Phase3D, Structure]  # TODO: source + target channels
          w_key: Structure  # TODO: target channel
          spatial_size: [32, 64, 64]
          num_samples: 8
    gpu_augmentations:
      - class_path: viscy_transforms.BatchedRandFlipd
        init_args:
          keys: [source, target]
          spatial_axes: [1]
          prob: 0.5
      - class_path: viscy_transforms.BatchedRandFlipd
        init_args:
          keys: [source, target]
          spatial_axes: [2]
          prob: 0.5
    val_augmentations:
      - class_path: viscy_transforms.CenterSpatialCropd
        init_args:
          keys: [Phase3D, Structure]  # TODO: source + target channels
          roi_size: [32, 64, 64]
```

The input Z depth must be at least 32. The smoke run measured about 4 s per
step over 20 steps on a shared A40; at that rate 200,000 steps take about 10
days. The released FNet3D checkpoints trained 87,000 to 200,000 steps.

## CELL-Diff

Flow-matching generative model. Per step: one random 13 x 624 x 624 crop,
randomly rotated, sheared and scaled, then center-cropped to 8 x 512 x 512.
Both channels use min-max normalization on per-timepoint p1/p99, which
`dynacell-stain-predict` must reuse at predict time.

GPU memory: 1 patch per step used about 31 GB; 2 patches ran out of memory on a
48 GB A40. The released checkpoints trained with 4 patches per step on each of
4 GPUs with 80 GB or more, for 20 epochs. On smaller GPUs keep `batch_size: 1`;
`trainer.accumulate_grad_batches: 4` approximates a larger batch but was not
tested.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: bf16-mixed
  max_epochs: 20
  log_every_n_steps: 50
  logger:
    class_path: lightning.pytorch.loggers.TensorBoardLogger
    init_args:
      save_dir: runs/celldiff_er  # TODO: run directory
      name: celldiff
  callbacks:
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: runs/celldiff_er/checkpoints  # TODO: checkpoint directory
        save_top_k: -1
        save_last: true
        every_n_epochs: 1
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
    lr: 0.0003
    schedule: WarmupCosine
    warmup_steps: 8500
    warmup_multiplier: 0.001
    log_batches_per_epoch: 8
    log_samples_per_batch: 1
    num_generate_steps: 100
    num_log_steps: 10
    compute_validation_loss: false
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/train/SEC61B_mock.ozx  # TODO: training plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: fluorescence channel to predict
    z_window_size: 13
    split_ratio: 0.8
    batch_size: 1
    num_workers: 4
    yx_patch_size: [512, 512]
    mmap_preload: false
    normalizations:
      - class_path: viscy_transforms.MinMaxSampled
        init_args:
          keys: [Phase3D]
          level: timepoint_statistics
          data_range: p1_p99
      - class_path: viscy_transforms.MinMaxSampled
        init_args:
          keys: [Structure]  # TODO: target channel
          level: timepoint_statistics
          data_range: p1_p99
    augmentations:
      - class_path: viscy_transforms.RandWeightedCropd
        init_args:
          keys: [Phase3D, Structure]  # TODO: source + target channels
          w_key: Structure  # TODO: target channel
          spatial_size: [13, 624, 624]
          num_samples: 1
    gpu_augmentations:
      - class_path: viscy_transforms.BatchedRandAffined
        init_args:
          keys: [source, target]
          prob: 0.8
          rotate_range: [3.14, 0.0, 0.0]
          shear_range: [0.0, 0.05, 0.05]
          scale_range: [[0.7, 1.3], [0.5, 1.5], [0.5, 1.5]]
          isotropic_scale: false
          scale_z_shear: true
          mode: bilinear
          padding_mode: zeros
          safe_crop_size: [8, 512, 512]
          safe_crop_coverage: 0.9
      - class_path: viscy_transforms.BatchedCenterSpatialCropd
        init_args:
          keys: [source, target]
          roi_size: [8, 512, 512]
      - class_path: viscy_transforms.BatchedRandAdjustContrastd
        init_args:
          keys: [source]
          gamma: [0.8, 1.2]
          prob: 0.5
      - class_path: viscy_transforms.BatchedRandScaleIntensityd
        init_args:
          keys: [source]
          factors: 0.5
          prob: 0.5
      - class_path: viscy_transforms.BatchedRandGaussianNoised
        init_args:
          keys: [source]
          prob: 0.5
          mean: 0.0
          std: 0.3
          sample_std: true
      - class_path: viscy_transforms.BatchedRandGaussianSmoothd
        init_args:
          keys: [source]
          sigma_x: [0.25, 0.75]
          sigma_y: [0.25, 0.75]
          sigma_z: [0.25, 0.75]
          prob: 0.5
    val_gpu_augmentations:
      - class_path: viscy_transforms.BatchedCenterSpatialCropd
        init_args:
          keys: [source, target]
          roi_size: [8, 512, 512]
```

The input needs at least 13 Z slices and 624 x 624 pixels in YX. With
`compute_validation_loss: false`, validation logs sample images only, so the
checkpoint callback keeps every epoch instead of ranking by a loss.

## Smoke test

Before a full run, add these lines under `trainer:` and use a throwaway run
directory:

```yaml
  max_steps: 20             # replaces max_steps / max_epochs
  limit_train_batches: 10
  limit_val_batches: 2
```

The smoke test passes when the run exits cleanly after 20 steps and the
checkpoint directory holds `last.ckpt`. It also shows whether the batch fits in
GPU memory.

## Monitoring

```sh
tensorboard --logdir runs/fnet3d_er
```

FNet3D logs `loss/train` and `loss/validate`, plus image grids of source,
target and prediction. Tell the user what to look for: validation loss falling
then flattening, and predicted organelles sharpening in the image grids.

## Resuming

Resume an interrupted run with its own last checkpoint (this restores optimizer
state and the step counter):

```sh
dynacell fit -c fit.yml --ckpt_path runs/fnet3d_er/checkpoints/last.ckpt
```

Use this top-level `--ckpt_path` only to resume the same run. To predict with
the trained model, use `dynacell-stain-predict` with `model.init_args.ckpt_path`.
