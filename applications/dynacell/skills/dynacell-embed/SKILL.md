---
name: dynacell-embed
description: Guide embedding extraction on the user's own computer, from microscopy images and cell locations to one embedding per cell observation. Choose a DynaCLR checkpoint or supply downloaded CELL-DINO weights. Inspect sample cell crops before processing the plate. Requires a client that can run shell commands locally. Use for image inference, not analysis of existing embeddings or model training.
---

Read [local execution](references/setup.md) and the [input contract](references/inputs.md).
Use the [configuration examples](references/configuration.md) for the selected checkpoint family.
Default to the DynaCLR-2D-MIP-BagOfChannels paper encoder unless the user selects another model.
If the user already supplied the default checkpoint, use their file. Otherwise, download it from the [Biohub Hugging Face release](https://huggingface.co/biohub/dynacell-checkpoints/tree/main/dynacell_embed) using the [pinned download command](references/configuration.md#dynacell-or-dynaclr).
Set `checkpoint` to the returned local file path. If access is restricted, ask the user to sign in with an authorized Hugging Face account or supply a local copy.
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
Read existing normalization attributes without modifying the source. If statistics are missing, follow the [writable-copy procedure](references/inputs.md#image-statistics-and-focus) before inference.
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

## Smoke test before scaling up

1. Copy the configuration and keep its paths valid. For coordinate input, write a separate cell index for one representative field with the selected channels and a few cells and frames. For label input, restrict `labels.perturbation_wells` to one small well. This includes every field in that well.
2. Apply the [crop boundary check](references/inputs.md#images-and-coordinates) to the trial and full cell selections. Preview centered crops against their source images, including a retained observation near the edge. Verify the channel, frame and absence of padding. Run the same checkpoint and recipe into a fresh trial directory and record elapsed time.
3. Open the trial's `predictions.zarr`. Match its observation keys (experiment, cell ID and marker) to the selected, included observations. Account for exclusions. Require exactly one finite vector per included observation and the expected feature dimension for the selected encoder.

Report the trial scope, elapsed time and checks. Stop on failure and diagnose the trial before scaling up.
Estimate full-run time from comparable observations or comparison groups; identify startup costs and uncertainty.
Confirm the full scope with the user unless they already authorized that exact scope.
Restore the full input and use a separate output directory for the full run.

```sh
dynacell embed --config /path/to/embedding.yml --output results/embed
```

Use the selected checkpoint's model configuration and image recipe.
Check source-image correspondence on a small sample before full inference.
Preserve cell identities and checkpoint provenance.
Keep generated instance identifiers separate from biological track identities.

Report the output paths and validation results.
The runner verifies checkpoint checksums and rejects classifier configurations.
Pass `predictions.zarr` to phenotype for control normalization and population analysis.
