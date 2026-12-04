---
name: dynacell-embed
description: Guide embedding extraction on the user's own computer, from microscopy images and cell locations to one embedding per cell observation. Choose a DynaCLR checkpoint or supply downloaded CELL-DINO weights. Inspect sample cell crops before processing the plate. Requires a client that can run shell commands locally. Use for image inference, not analysis of existing embeddings or model training.
---

Read [local execution](references/setup.md) and the [input contract](references/inputs.md).
Use the [configuration examples](references/configuration.md) for the selected checkpoint family.
Default to the DynaCLR-2D-MIP-BagOfChannels paper encoder unless the user selects another model.
Ask for the local DynaCLR checkpoint path. Users with release access can supply their downloaded weights.
Verify the default file against the release digest in the configuration example before inference.
Use a supplied configuration, or complete the matching template from available files and user-provided facts.
Resolve TODO fields before execution; ask only for missing paths, model choices or experimental facts.
For CELL-DINO, require a user-provided local weights path.
If absent, ask the user to complete [FAIR's download process](https://ai.meta.com/resources/models-and-libraries/cell-dino-downloads/) and provide that path.
Do not download, distribute, or substitute CELL-DINO weights or accept terms for the user.
If the user already supplied the path and completed that process, continue without requesting approval again.
Calculate checkpoint SHA-256 from the selected file.
Record checkpoint, preprocessing and representation identity in `feature_space`.
Accept any YAML filename; copying the template is optional.
Inspect its contents for unresolved placeholders and missing inputs before execution.
For incompatible inputs, follow [data preparation](references/inputs.md#prepare-external-data) and prepare the missing artifacts.
Ask only for facts that cannot be recovered from the supplied data.
For data without tracking, follow the [independent-instance table contract](references/inputs.md#data-without-tracking).
For supported nuclear labels, replace `cell_index` with `labels` in the configuration.
The same `embed` command prepares independent cell/frame instances before inference.
Supply the actual starting experimental time; multiple frames also require their interval.

```mermaid
flowchart LR
    I["Images + cell coordinates"] --> P["Crop, focus, resize and normalize images"]
    L["Images + nuclear labels"] --> D["Independent cell/frame instances"]
    D --> P
    C["Selected checkpoint + recipe"] --> P
    C --> E["Encoder inference"]
    P --> E
    E --> O["Raw embeddings + source identities"]
```

```sh
dynacell embed --config /path/to/embedding.yml --output results/embed
```

Use the selected checkpoint's model configuration and image recipe.
Check source-image correspondence on a small sample before full inference.
Preserve cell identities and checkpoint provenance.
Keep generated instance identifiers separate from biological track identities.

Run the CLI after resolving required inputs and report output paths and validation results.
The runner verifies checkpoint checksums and rejects classifier configurations.
Pass `predictions.zarr` to phenotype for control normalization and population analysis.
