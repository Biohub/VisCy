# Embedding configurations

Read [local execution](setup.md) before creating configuration files.
Complete TODO fields from actual data and checkpoint metadata.
These examples contain placeholders, not supplied weights or data.
Save the selected YAML block to the user's working directory.
For label inputs, replace `cell_index` using [data without tracking](inputs.md#data-without-tracking).

## DynaCell or DynaCLR

Download the default DynaCLR checkpoint with the Hugging Face CLI:

```sh
hf download biohub/dynacell-checkpoints 'dynacell_embed/epoch=105-step=84800.ckpt' --revision cf37dc0e675bd46b1fcd81217e0ba76f8c567a92
```

Use the printed local path in the YAML. The CLI reuses its cache on subsequent runs.
If Hugging Face returns 401 or 403, use `hf auth login` with an account that has repository access, or use a verified local copy.

```yaml
# TODO comments identify values to supply or check before execution.
# The agent resolves paths and calculates hashes from supplied files.
schema_version: 1
root: .  # TODO: Set the base directory for relative input paths.
model_family: dynaclr
inference_recipe: paper
# Default: DynaCLR-2D-MIP-BagOfChannels, epoch 105, step 84800. Set the local path.
checkpoint: models/epoch=105-step=84800.ckpt
# Verify the downloaded checkpoint against this release digest.
checkpoint_sha256: e409a5a079aace593f50c4e8f652aabd1f408670adc6989514f0fe996de242df
# TODO: Supply the canonical cell table, or replace cell_index with labels using the input contract.
cell_index: cells.parquet
# TODO (agent): Record checkpoint, preprocessing and features/projections identity.
# Reuse this identity in phenotype.
feature_space: replace-with-checkpoint-preprocessing-and-output-identity
control_label: uninfected  # TODO: Confirm the exact control value in the perturbation column.
# For the paper recipe, adjust batch_size for available hardware.
predict:
  batch_size: 32
  embedding_key: features  # The paper encoder exports features.
# For a different representation checkpoint, set model_family: dynacell and inference_recipe: training.
# Supply its training_config, local checkpoint path, expected SHA-256, and matching embedding_key.
```

## CELL-DINO

```yaml
# TODO comments identify values to supply or check before execution.
# The agent resolves paths and calculates hashes from supplied files.
schema_version: 1
root: .  # TODO: Set the base directory for relative input paths.
model_family: cell_dino
inference_recipe: training
# TODO (user): Complete FAIR access and terms, then download compatible CELL-DINO weights yourself.
# We support local weights but do not provide, download, or redistribute them.
# TODO (agent): Ask for the downloaded weights path; do not substitute a shared checkpoint.
checkpoint: replace-with-user-downloaded-cell-dino-weights-path
# TODO (agent): Calculate SHA-256 from the checkpoint file.
checkpoint_sha256: replace-with-checkpoint-sha256
# TODO: Supply the matching model and image preprocessing recipe.
training_config: cell_dino_recipe.yaml
# TODO: Supply the canonical cell table, or replace cell_index with labels using the input contract.
cell_index: cells.parquet
# TODO (agent): Record checkpoint, preprocessing and features/projections identity.
# Reuse this identity in phenotype.
feature_space: replace-with-checkpoint-preprocessing-and-output-identity
control_label: uninfected  # TODO: Confirm the exact control value in the perturbation column.
# Optional runtime settings; adjust batch_size and num_workers for available hardware.
predict:
  batch_size: 16
  num_workers: 0
  precision: 32-true
  embedding_key: features  # TODO: Confirm features or the trained projections representation.
# Supply canonical experiment, marker, control-group and timing metadata in cells.parquet.
```

## CELL-DINO image recipe

```yaml
# Frozen CELL-DINO image preprocessing for the embed skill.
# The embed manifest supplies the verified weights and cell-index paths.
model:
  class_path: dynaclr.engine.ContrastiveModule
  init_args:
    encoder:
      class_path: viscy_models.foundation.cell_dino.CellDinoModel
      init_args:
        weights_path: supplied-by-embed-manifest.pth
        img_size: 224
        patch_size: 16
        freeze: true
        projection: null
data:
  class_path: dynaclr.data.datamodule.MultiExperimentDataModule
  init_args:
    cell_index_path: supplied-by-embed-manifest.parquet
    z_window: 1
    yx_patch_size: [256, 256]
    final_yx_patch_size: [160, 160]
    channels_per_sample: 1
    focus_channel: null
    reference_pixel_size_xy_um: null
    reference_pixel_size_z_um: null
    # CellDinoModel applies resize and per-image spatial z-score normalization.
    normalizations: []
```

Save the CELL-DINO image recipe as `cell_dino_recipe.yaml` beside the embedding configuration.
The runner replaces its weights path with the user-provided `checkpoint`.
