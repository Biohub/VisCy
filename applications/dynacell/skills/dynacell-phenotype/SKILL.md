---
name: dynacell-phenotype
description: Guide population comparisons on the user's own computer, from single-cell embeddings to plots of treated and control wells over time. Normalize against controls and generate UMAP plots and MMD comparisons of population shifts. Guide the user through matching control wells and interpreting population shifts at each timepoint. Requires a client that can run shell commands locally. Use for embedding analysis, not image inference, model training or temporal alignment.
---

Read the [analysis contract and configuration](references/analysis.md).
Use [local execution](references/setup.md) for environment setup and MCP resource handling.
Set `embeddings` to the embed output's `predictions.zarr`.
Use a supplied configuration, or complete the phenotype template from the embedding output and experimental metadata.
Copy `feature_space` from `uns/organelle_feature_space` or the embedding run’s resolved configuration.
Resolve TODO fields; omit metadata and timing defaults when the input already supplies those columns.
Accept any YAML filename and check for unresolved placeholders.
Use the [input contract](references/analysis.md#phenotype-input-and-analysis-contract) for external embeddings or missing metadata.
Ask for control identities and time references when the supplied data does not establish them.

```mermaid
flowchart LR
    R["Raw embeddings"] --> N["Control median / MAD normalization"]
    C["Control groups + HPI"] --> N
    N --> P["PCA: 80% variance"]
    P --> U["UMAP figures"]
    P --> M["MMD per HPI"]
    C --> M
    R -.-> K["Optional compatible classifier"]
    K -. "labels for coloring" .-> U
```

```sh
dynacell phenotype --config /path/to/phenotype.yml --output results/phenotype
```

Use each marker, experiment and control group's own controls.
Set `normalization.mode` from the requested comparison:

| Mode | Control reference |
| --- | --- |
| `per_timepoint` | Default. Separate median and MAD at every timepoint; controls must exist at each timepoint. |
| `pooled` | One median and MAD from all control observations across timepoints within each group. |

Use `per_timepoint` or `pooled` for single-timepoint data.
Do not smooth control medians or interpolate missing timepoints.
Recompute older smoothed outputs from raw embeddings.
Start from raw embeddings when changing modes.
Preserve raw embeddings alongside normalized embeddings.
Compare all treated cells with matched controls, independently of classifier predictions.
Keep model feature spaces separate.
Report insufficient-cell status rows.
Describe subsampling bands as stability intervals.

Run the CLI after resolving required inputs and report output paths and validation results.
Optional trusted classifiers consume compatible raw embeddings.
Keep treatment, annotation and prediction fields separate.
Use `normalize` or `plot` commands when only an intermediate output is needed.
The full phenotype run writes four plot types as PNG and PDF: PCA, UMAP, population MMD², and per-cell MMD witness scores.
The witness plot shows well conditions at each timepoint. Black bars mark condition medians.
Read per-cell MMD witness scores from `mmd_witness_scores.parquet`. Temporal alignment is outside this skill.
