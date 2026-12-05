# Local execution

Biohub MCP serves these instructions as text; it does not execute inference or analysis.
Use the user's local execution environment and accessible data paths.
If the client cannot execute commands, provide the completed configuration and commands for the user.
Do not claim execution without tool results.
This skill calls no Biohub tools.

Use VisCy runtime commit `4b62f390b48ad49c2f297cbb008891d49cfbad4e` from `https://github.com/Biohub/VisCy.git`.
This commit contains the four phenotype plots and per-cell witness export.
Reuse an existing checkout at that commit when available.
Otherwise, create a separate checkout without changing the user's current branch:

```bash
git clone https://github.com/Biohub/VisCy.git viscy-profiler
cd viscy-profiler
git checkout --detach 4b62f390b48ad49c2f297cbb008891d49cfbad4e
```

Record the actual checkout commit with the run.
This version currently belongs to PR #540; it is not a published release.

Run from that checkout's root:

```bash
git rev-parse HEAD
uv sync --locked --package dynacell --extra profiler
source .venv/bin/activate
dynacell phenotype --help
```

`uv sync` installs software dependencies; it does not supply model checkpoints or experimental data.
Use the model's compatible hardware and sufficient storage for the selected dataset.
Run a small input validation before full inference.

Read relative skill references through the same resource mechanism used for `SKILL.md`.
For MCP delivery, resolve them beneath `skill://dynacell-phenotype/`.
Save YAML code blocks as files in the user's working directory before passing them to the CLI.
Do not assume resource text already exists as local files.
Use any configuration filename and a new output directory for each run.
Resolve input paths against configuration `root`, relative to its containing directory.
The CLI rejects `replace-with-...` values; it does not resolve TODO comments or infer experimental facts.
