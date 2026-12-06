# Local execution

Biohub MCP serves these instructions as text; it does not execute inference or analysis.
Use the user's local execution environment and accessible data paths.
If the client cannot execute commands, provide the completed configuration and commands for the user.
Do not claim execution without tool results.
This skill calls no Biohub tools.

## Check the local environment

Use the same runtime for DynaCLR and CELL-DINO. Select the checkpoint in the [embedding configuration](configuration.md).
Run this check in the environment that will process the images:

```bash
dynacell embed --help
```

Check that the command lists `--config` and `--output`.
Reuse the environment if it supports the selected recipe and its dependencies.
Verify the recipe on a small input before a full run.
Record the installed DynaCell version with the run. For a source checkout, record its Git commit.

## Install the tested runtime if needed

If the command or recipe is unavailable, use this tested VisCy snapshot in a separate checkout:

```bash
git clone https://github.com/Biohub/VisCy.git viscy-profiler
cd viscy-profiler
git checkout --detach 4b62f390b48ad49c2f297cbb008891d49cfbad4e
uv sync --locked --package dynacell --extra profiler
source .venv/bin/activate
dynacell embed --help
git rev-parse HEAD
```

Read relative skill references through the same resource mechanism used for `SKILL.md`.
For MCP delivery, resolve them beneath `skill://dynacell-embed/`.
Save YAML code blocks as files in the user's working directory before passing them to the CLI.
Do not assume resource text already exists as local files.
Use any configuration filename and a new output directory for each run.
Resolve input paths against configuration `root`, relative to its containing directory.
The CLI rejects `replace-with-...` values; it does not resolve TODO comments or infer experimental facts.
