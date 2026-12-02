# Local execution

Biohub MCP serves these instructions as text; it does not run inference,
training or evaluation. Every command runs in the user's own environment, on
data paths the user can reach. If the client cannot run commands, give the user
the completed configuration and commands to run themselves. Never claim a run
happened without its output. This skill calls no Biohub tools.

## Install

Use VisCy runtime commit `b67a38b0c0b9556b83291526935ce06f98ab9ec4` from
`https://github.com/Biohub/VisCy.git`; the configurations in this skill were
verified against it. Reuse a checkout at that commit if one exists. Otherwise
make a separate one without touching the user's current branch:

```bash
git clone https://github.com/Biohub/VisCy.git viscy-dynacell
cd viscy-dynacell
git checkout --detach b67a38b0c0b9556b83291526935ce06f98ab9ec4
uv sync --locked --package dynacell --extra eval --extra eval_gpu
source .venv/bin/activate
dynacell --help
```

- Needs `uv` (https://docs.astral.sh/uv/), Linux with an NVIDIA GPU and a
  CUDA 13-capable driver, and about 10 GB for the uv cache. A cold install
  takes a few minutes.
- `dynacell` is not on PyPI, and plain `pip install` of the workspace packages
  pulls stale releases. Use the locked `uv sync` above.
- The same environment serves `dynacell-stain-predict`, `dynacell-stain-train` and `dynacell-stain-eval`.
- `uv sync` installs software only; it does not download checkpoints or data.
- Record `git rev-parse HEAD` with every run.

## Hardware

Measured on one 48 GB NVIDIA A40 with A549 volumes of 48 x 640 x 960 voxels:

| Task | GPU memory | Time |
| --- | --- | --- |
| Predict, FNet3D (`full_image`) | ~22 GB | ~15 s per volume |
| Predict, VSCyto3D or UNeXt2 | ~2 GB | ~3 s per volume |
| Predict, UNetViT3D (sliding window) | ~7 GB | up to ~3 min per volume (shared GPU) |
| Predict, Pix2Pix3D (4 shifted tilings) | ~7 GB | 13-26 min per volume (shared GPU) |
| Predict, CELL-Diff (fast sampler) | ~6 GB | ~5 min per volume |
| Fit, FNet3D (48 patches of 32 x 64 x 64 per step) | ~19 GB | ~4 s per step |
| Fit, VSCyto3D or UNeXt2 (32 patches per step) | ~30 GB | not measured |
| Fit, UNetViT3D or Pix2Pix3D (1 patch per step) | ~27 GB | not measured |
| Fit, CELL-Diff (1 patch per step) | ~31 GB | not measured |
| Evaluate, pixel + mask | ~13-15 GB | ~1-2 min per FOV of 10 timepoints |

Smaller volumes need less. Ask the user which GPU they have when a run is
large, and scale the plan (FOV subset, fast sampler) to it.

## Files and resources

- Read relative skill references through the same mechanism used for
  `SKILL.md`. Over MCP, resolve them beneath `skill://dynacell-stain-predict/`.
- Save YAML blocks from the references as files in the user's working
  directory before passing them to the CLI. Never write into the skill folder.
- Use a new output directory or store for each run.
- `dynacell predict` and `dynacell fit` take LightningCLI configs
  (`-c config.yml`; override with `--key=value`).
  `dynacell evaluate` takes Hydra overrides (`key=value`).
