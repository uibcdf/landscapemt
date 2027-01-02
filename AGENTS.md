# LandscapeMT contributor instructions

## Mandatory MolSysSuite instructions

Read and follow `MOLSYSSUITE_GUIDE.md` before working in this repository.

Within their stated scope, its common rules take precedence over this file
and any nested `AGENTS.md`. Local instructions may refine them; deviations
require the documented policy exception process.

The synchronized guide is owned by `uibcdf/molsyssuite`. It includes the
[reusable-tool ownership rules](MOLSYSSUITE_GUIDE.md#modular-reusable-tools)
and [working-instruction rules](MOLSYSSUITE_GUIDE.md#durable-working-instructions).
For work under `devguide/`, also read `devguide/AGENTS.md` and its local
reporting protocol. Keep repository-specific instructions below.

## Local project context

Read [the project README](README.md) for its scientific scope and [the issue inventory](devguide/ISSUE_TRACKING.md) for tracker history.

## Local development

For retained Aib₉ trajectories and checkpoint verification, use the
[development data record](devguide/README.md#local-development-data).

In the MolI workspace, develop LandscapeMT with Python 3.14 in the
`MolI_dev@3.14` Conda environment.

```bash
conda activate MolI_dev@3.14
```
