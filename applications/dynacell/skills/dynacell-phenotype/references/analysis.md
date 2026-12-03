# Phenotype input and analysis contract

Use raw embeddings in an AnnData Zarr store, with vectors in `X` and aligned metadata in `obs`.
Images, segmentation, tracking and checkpoint files are unnecessary for this route.
The experiment, cell identifier and marker combination must be unique.
Preserve checkpoint, preprocessing and representation identity in `feature_space`.
Copy it from `uns/organelle_feature_space` or the embedding run's resolved configuration when available.
For external embeddings, request the actual feature-space identity instead of inventing one.
Do not present already normalized vectors as raw embeddings.

Required observation fields:

| Field | Meaning |
| --- | --- |
| `cell_id` | Unique cell/frame observation identity within the experiment and marker. |
| `experiment` | Source acquisition or experiment; never pool different experiments during normalization. |
| `marker` | Measured marker. |
| `perturbation` | Experimental treatment, including the exact configured control label. |
| `control_group` | Matching control group within the experiment. |
| `replicate` | Experimental replicate identity. |
| `hours_post_perturbation` | Actual experimental time in hours. |

For external vector tables, align vectors and metadata by explicit observation keys before writing AnnData Zarr.
With pandas 3 and AnnData 0.12.6, convert string columns before writing aligned metadata:

```python
with pd.option_context("future.infer_string", False):
    obs = obs.copy()
    for column in obs.select_dtypes(include="string"):
        obs[column] = obs[column].astype(object)
    obs.index = pd.Index(obs.index.to_numpy(dtype=str), dtype=object)
    ad.AnnData(X=vectors, obs=obs).write_zarr("raw.zarr")
```
Use `columns` for source-to-canonical names and `metadata` only for constants in missing fields.
When timing is absent, derive it from `t * interval_minutes / 60 + first_frame_hpi` using supplied experimental facts.
Request missing control assignments, experiment identities and timing.
Keep biological track identities null when temporal tracking is unavailable.
Never reuse independently segmented cell labels as biological tracks.

## Configuration

Save this YAML block to a local file before running the command.

```yaml
# TODO comments identify values to supply or check before execution.
# The agent fills values from supplied files and asks for missing experimental facts.
schema_version: 1
root: .  # TODO: Set the base directory for relative input paths.
# TODO: Copy the embed output's uns/organelle_feature_space or resolved_manifest.yaml feature_space.
# This identifies checkpoint, preprocessing and output representation; it is not just a checkpoint hash.
feature_space: replace-with-embed-feature-space-identity
embeddings: results/embed/predictions.zarr  # TODO: Set the raw embedding output path.
control_label: uninfected  # TODO: Confirm the exact control value in the perturbation column.
normalization:
  mode: per_timepoint  # Optional: Use pooled to combine controls across timepoints.
# TODO: Keep only aliases needed by your input; omit columns for canonical metadata.
columns:
  source_cell_id: cell_id
# TODO: Replace these examples only for missing columns with constant values; otherwise omit metadata.
# Supply experiment/marker/perturbation per observation, not inferred from paths.
metadata:
  control_group: acquisition-1
  replicate: biological-replicate-1
# TODO: Supply actual timing only when hours_post_perturbation is absent; otherwise omit timing.
timing:
  interval_minutes: 30
  first_frame_hpi: 3
# Optional analysis settings; these defaults do not require replacement.
analysis:
  seed: 42
  min_cells: 20
  max_cells: 180
  permutations: 200
  repeats: 50
```

## Analysis

Normalization fits controls independently for each marker, experiment and control group.
Select the temporal grouping in the phenotype configuration:

```yaml
normalization:
  mode: per_timepoint  # Default; alternative: pooled.
```

| Mode | Center and scale | Required controls |
| --- | --- | --- |
| `per_timepoint` | Default. Control median and `1.4826 * MAD` fitted separately at each exact HPI. No smoothing or interpolation. | Controls at every observed HPI. |
| `pooled` | One control median and `1.4826 * MAD` across all control observations in the group. | Controls somewhere within the group. |

Pooled normalization weights each control observation equally; timepoints with more controls contribute more observations.
The scale floor is the first percentile of positive MAD values.
Each fitted scale uses its own floor; missing required controls or all-zero MAD values fail normalization.
Both modes support a single timepoint when controls have nonzero variation.
Raw embeddings remain unchanged.
`normalization.json` records the mode, reference timepoints, fitted centers, scales and control counts.
Each pooled fit stores one center and scale; each per-timepoint fit stores its own center and scale.
Saved normalization from another mode is rejected.
The removed `time_matched` recipe used smoothing and pooled residual scaling.
Recompute its saved outputs from raw embeddings; the current default produces different results.
Start from the raw embedding output or explicitly rerun `normalize` when changing modes.

PCA fits each marker separately and retains at least 80% of variance.
Conditions and timepoints share that marker's fit.
MMD compares all treated cells with controls from the same experiment, control group and exact HPI.
This matching rule also applies when normalization pools controls across timepoints.
It uses one median bandwidth per marker.
UMAP provides visualization coordinates only.

| Setting | Default |
| --- | --- |
| `seed` | 42 |
| `min_cells` / `max_cells` | 20 / 180 |
| `permutations` / `repeats` | 200 / 50 |
| `representation` | `control_pca80`; `raw` selects unnormalized encoder vectors. |
| `sampling_unit` | `observation`; `track_id` or `lineage_id` requires genuine identifiers and `fov_name`. |

Insufficient matched cells produce explicit status rows.
Subsampling intervals describe stability, not biological replicate confidence.
Treatment, infection annotations and classifier predictions remain separate.

## Outputs

| Output | Contents |
| --- | --- |
| `predictions.zarr` | Raw `X`, metadata and optional classifier predictions. Phenotype also includes `obsm/X_control_mad`. |
| `embeddings.parquet` | Raw `embeddings`; phenotype also includes normalized `ctrl-norm-embedding`. |
| `predictions.parquet` | Metadata, labels and probabilities. |
| `normalization.json` | Fitted control parameters and source/output checksums. |
| Coordinate Parquet, PNG/PDF, fitted models | Per-marker PCA/UMAP results. |
| `mmd_curves.csv`, `mmd_samples.parquet` | Population comparisons and selected observation identities. |
| `mmd_witness_scores.parquet` | One score per observation and eligible treatment–control comparison; controls can appear in multiple comparisons. |
| `resolved_manifest.yaml`, `provenance.json`, `artifacts.json` | Input paths, settings and output inventory. |

`observation_id` links embedding vectors to observation metadata.
Hashed filenames prevent marker labels from creating unsafe paths.
Use new output directories.
Failures omit the completion provenance file.

The `normalize` command separately writes `normalized.zarr`.
The `plot` command skips MMD.
`python -m dynaclr.evaluation.organelle_workflow` also accepts `infer` and `analyze`, the same stages as `embed` and `phenotype`.
Refit normalization after changing the input population, controls or raw vectors.

### Interpreting labels and MMD witness scores

The full phenotype run writes four plot types as PNG and PDF: PCA, UMAP, population MMD², and per-cell MMD witness scores.
The witness plot shows well conditions at each timepoint. Black bars mark condition medians.

The perturbation legend shows experimental well conditions. Cell annotations and classifier predictions use separate fields and plots.
The empirical witness is mean Gaussian-kernel similarity to sampled treated cells minus mean similarity to sampled controls.
It uses the MMD representation, references, and bandwidth from that comparison. Positive values indicate greater treated-reference similarity.
Reference observations include their self-similarity; `in_reference` identifies them. These descriptive scores do not estimate infection probability or per-cell significance.
Bins with insufficient matched cells have no witness rows. The table preserves the cell identifier and both comparison labels.
