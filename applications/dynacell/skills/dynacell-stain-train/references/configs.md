# Fit configurations

Every block follows the recipe of the released DynaCell checkpoints (the
training `config.yaml` next to each checkpoint in `s3://dynacell/v1/models/`),
adapted to one GPU and local logging. Each ran at the runtime commit in
[setup](setup.md) on the public A549 ER training archive
(`data/biohub-a549/train/SEC61B_mock.ozx`) on one 48 GB A40 with the
[smoke settings](#smoke-test): 20 optimizer steps (Pix2Pix3D 40), validation,
TensorBoard logging and checkpointing. A checkpoint from each smoke run then
loaded and predicted with the matching `dynacell-stain-predict` block. None was
trained to convergence for this skill.

Save a block as `fit.yml` in the user's working directory, fill every `TODO`,
and run:

```sh
dynacell fit -c fit.yml
```

Channel names appear in several places. For a different organelle or the
user's own data, change `target_channel`, the target normalization `keys`, the
crop `keys` and `w_key` together. DynaCell archives name targets `Nuclei`,
`Membrane` or `Structure` (ER and mitochondria).

## Choosing a family

| Family | Starts from | Patches per step on a 48 GB GPU (released) | GPU memory | Released budget | Choose when |
| --- | --- | --- | --- | --- | --- |
| [FNet3D](#fnet3d) | random init | 48 (48) | ~19 GB | 87,000-200,000 steps | first model; simplest recipe |
| [UNeXt2](#vscyto3d-and-unext2) | random init | 32 (32 per GPU on 4 GPUs) | ~30 GB | 200 epochs | a deterministic model with a larger network and mixed L1 + MS-SSIM loss |
| [VSCyto3D](#vscyto3d-and-unext2) | FCMAE-pretrained encoder | 32 (32 per GPU on 4 GPUs) | ~30 GB | 200 epochs | same network as UNeXt2 with a pretrained start |
| [UNetViT3D](#unetvit3d) | random init | 1 (4) | ~27 GB | 20 epochs | a transformer baseline |
| [Pix2Pix3D](#pix2pix3d) | random init | 1 (4 per GPU on 4 GPUs) | ~27 GB | 40 epochs | realistic texture with deterministic output; two networks to monitor |
| [CELL-Diff](#cell-diff) | random init | 1 (4 per GPU on 4 GPUs) | ~31 GB | 20 epochs | realistic texture, stochastic output |

GPU memory is the measured peak per process at the batch in the third column.
For UNetViT3D and Pix2Pix3D, 2 patches per step ran out of memory on an empty
48 GB A40, so 1 patch is the most a 48 GB card fits. On an 80 GB GPU, try the
released batch with a smoke test.

A smaller batch than released means more optimizer steps per epoch and a
different effective batch; results can differ from the paper's checkpoints.

Run time per step was measured only for FNet3D (about 4 s). For the others,
measure it in the smoke test and estimate the full run from the budget above
before asking the user for the go-ahead.

To start from a released checkpoint instead, see [fine-tuning](#fine-tuning).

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

## VSCyto3D and UNeXt2

Both use the UNeXt2 network (`architecture: fcmae`) and the same recipe:
mixed L1 + MS-SSIM loss, 32 patches per step (8 volumes x 4 random
20 x 600 x 600 crops, randomly rotated, sheared and scaled, then
center-cropped to 15 x 384 x 384), and a warmup-cosine learning rate. The
target uses median/IQR normalization, unlike FNet3D. About 30 GB of GPU
memory. They differ only in the starting weights:

- **UNeXt2:** random init, the block as written.
- **VSCyto3D:** the encoder starts from the FCMAE-pretrained weights of the
  Cytoland paper, the same weights the released DynaCell `vscyto3d`
  checkpoints started from, and the decoder from random init. Download
  them from the DynaCell checkpoint repository on Hugging Face (0.12 GB):

  ```sh
  hf download biohub/dynacell-checkpoints \
    pretrained/vscyto3d_fcmae/vscyto3d_fcmae_pretrain.ckpt --local-dir checkpoints
  ```

  The file lands in `checkpoints/pretrained/vscyto3d_fcmae/`. If the
  download fails with `Repository not found`, the repository is not public
  yet; tell the user and offer option B.

  and set `ckpt_path` to the file and `encoder_only: true` (option A in the
  block). To continue from a released DynaCell `vscyto3d` checkpoint of the
  target organelle instead, set `ckpt_path` to it without `encoder_only`
  (option B; this is [fine-tuning](#fine-tuning)).

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: 16-mixed
  max_epochs: 200
  log_every_n_steps: 50
  logger:
    class_path: lightning.pytorch.loggers.TensorBoardLogger
    init_args:
      save_dir: runs/unext2_er  # TODO: run directory
      name: unext2_a549_er
  callbacks:
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: runs/unext2_er/checkpoints  # TODO: checkpoint directory
        monitor: loss/validate
        mode: min
        save_top_k: 4
        save_last: true
        every_n_epochs: 1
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
    loss_function:
      class_path: viscy_utils.losses.MixedLoss
      init_args:
        l1_alpha: 0.5
        l2_alpha: 0.0
        ms_dssim_alpha: 0.5
    lr: 0.0004
    schedule: WarmupCosine
    warmup_steps: 8500
    warmup_multiplier: 0.001
    log_batches_per_epoch: 8
    log_samples_per_batch: 1
    example_input_yx_shape: [256, 256]
    # VSCyto3D, option A (paper recipe): encoder from the FCMAE pretrain
    # ckpt_path: checkpoints/pretrained/vscyto3d_fcmae/vscyto3d_fcmae_pretrain.ckpt
    # encoder_only: true
    # VSCyto3D, option B: continue from a released DynaCell vscyto3d checkpoint
    # ckpt_path: checkpoints/a549_er_vscyto3d.ckpt
data:
  class_path: viscy_data.hcs.HCSDataModule
  init_args:
    data_path: data/train/SEC61B_mock.ozx  # TODO: training plate (.ozx or .zarr)
    source_channel: Phase3D
    target_channel: Structure  # TODO: fluorescence channel to predict
    z_window_size: 20
    split_ratio: 0.8
    batch_size: 32
    num_workers: 4
    yx_patch_size: [384, 384]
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
          subtrahend: median
          divisor: iqr
    augmentations:
      - class_path: viscy_transforms.RandWeightedCropd
        init_args:
          keys: [Phase3D, Structure]  # TODO: source + target channels
          w_key: Structure  # TODO: target channel
          spatial_size: [20, 600, 600]
          num_samples: 4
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
      - class_path: viscy_transforms.BatchedCenterSpatialCropd
        init_args:
          keys: [source, target]
          roi_size: [15, 384, 384]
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
          roi_size: [15, 384, 384]
```

The input needs at least 20 Z slices and 600 x 600 pixels in YX.

## UNetViT3D

U-Net with a vision-transformer bottleneck and a fixed 8 x 512 x 512 input.
Per step: one random 13 x 624 x 624 crop, randomly rotated, sheared and
scaled, then center-cropped to 8 x 512 x 512; MSE loss (the default when no
`loss_function` is given). The released recipe used 4 patches per step on one
GPU; this block uses 1 (about 27 GB), because 2 ran out of memory on an empty
48 GB A40.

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
      save_dir: runs/unetvit3d_er  # TODO: run directory
      name: unetvit3d_a549_er
  callbacks:
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: runs/unetvit3d_er/checkpoints  # TODO: checkpoint directory
        monitor: loss/validate
        mode: min
        save_top_k: 4
        save_last: true
        every_n_epochs: 1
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
    lr: 0.0003
    schedule: WarmupCosine
    warmup_steps: 8500
    warmup_multiplier: 0.001
    log_batches_per_epoch: 8
    log_samples_per_batch: 1
    example_input_yx_shape: [256, 256]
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
          subtrahend: median
          divisor: iqr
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

The input needs at least 13 Z slices and 624 x 624 pixels in YX.

## Pix2Pix3D

A conditional GAN: the UNetViT3D network above as generator and a two-scale
patch discriminator, with an L1 term (`lambda_l1: 10`), R1 gradient penalty
every 16 discriminator steps, LeCam regularization, and an EMA copy of the
generator that predict uses. Data pipeline and memory as for UNetViT3D.

Two counting rules differ from the other families:

- Each batch runs one discriminator and one generator optimizer step, so
  Lightning's step counter advances by 2 per batch.
- Bound the run with `max_epochs` (released: 40). A `max_steps` bound ends the
  learning-rate schedule halfway, because the schedulers step once per batch.

```yaml
seed_everything: 42
trainer:
  accelerator: gpu
  devices: 1
  strategy: auto
  num_nodes: 1
  precision: bf16-mixed
  max_epochs: 40
  log_every_n_steps: 50
  logger:
    class_path: lightning.pytorch.loggers.TensorBoardLogger
    init_args:
      save_dir: runs/pix2pix3d_er  # TODO: run directory
      name: pix2pix3d_a549_er
  callbacks:
    - class_path: lightning.pytorch.callbacks.LearningRateMonitor
      init_args:
        logging_interval: step
    - class_path: lightning.pytorch.callbacks.ModelCheckpoint
      init_args:
        dirpath: runs/pix2pix3d_er/checkpoints  # TODO: checkpoint directory
        monitor: loss/validate_ema
        mode: min
        save_top_k: 4
        save_last: true
        every_n_epochs: 1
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
    lambda_l1: 10.0
    loss_type: nonsat
    lambda_adv: 1.0
    r1_gamma: 10.0
    r2_gamma: 0.0
    r1_every: 16
    ema_kimg: 10.0
    lecam_gamma: 0.3
    lecam_decay: 0.9
    use_ema_at_predict: true
    lr_g: 0.0002
    lr_d: 0.0002
    schedule: WarmupCosine
    warmup_steps: 8500
    warmup_multiplier: 0.001
    log_batches_per_epoch: 8
    log_samples_per_batch: 1
    example_input_yx_shape: [512, 512]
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
          subtrahend: median
          divisor: iqr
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

The checkpoint callback ranks by the EMA generator's validation loss
(`loss/validate_ema`). GAN losses do not track image quality well; pick the
final checkpoint by evaluating a few on held-out positions with
`dynacell-stain-eval`.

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

For Pix2Pix3D use `max_steps: 40` (20 batches), so the first R1 penalty
runs.

The smoke test passes when the run exits cleanly after the set steps and the
checkpoint directory holds `last.ckpt`. It also shows whether the batch fits in
GPU memory. Smoke losses do not predict the full run: with `max_steps` set,
the warmup-cosine schedule shrinks its warmup to the smoke length.

## Monitoring

```sh
tensorboard --logdir runs/fnet3d_er
```

Deterministic families log `loss/train` and `loss/validate`; Pix2Pix3D logs
generator and discriminator losses and `loss/validate_ema`. All log image
grids of source, target and prediction. Tell the user what to look for: validation loss falling
then flattening, and predicted organelles sharpening in the image grids.

## Resuming

Resume an interrupted run with its own last checkpoint (this restores optimizer
state and the step counter):

```sh
dynacell fit -c fit.yml --ckpt_path runs/fnet3d_er/checkpoints/last.ckpt
```

Use this top-level `--ckpt_path` only to resume the same run. To predict with
the trained model, use `dynacell-stain-predict` with `model.init_args.ckpt_path`.

## Fine-tuning

To adapt a released checkpoint to new data, start the fit from it with
`model.init_args.ckpt_path` (weights only; optimizer, schedule and step
counter start fresh). Use the same family's block, so the network matches
the checkpoint, and a checkpoint of the same organelle.

```yaml
model:
  init_args:
    ckpt_path: checkpoints/a549_er_fnet3d.ckpt  # TODO: released checkpoint of the same family
```

Measured on the A549 ER training archive: the first validation loss was 0.198
from the released FNet3D checkpoint vs 0.800 from random init, and VSCyto3D
reached 0.163 after 10 steps vs 0.945 for UNeXt2 from random init. Fine-tuning
was run for FNet3D and VSCyto3D only; the number of steps a fine-tune needs
was not measured. Agree on a step budget with the user, evaluate on held-out
positions, and compare with the released checkpoint on the same positions.
In the FNet3D check at the recipe's learning rate, validation loss was 0.198
at step 0, 0.286 at step 10 and 0.214 at step 20; a lower `lr` may avoid the
early rise but was not tested.
