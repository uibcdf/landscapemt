# LandscapeMT

**Mapping the Conformational Free-Energy Landscape of Molecular Systems**

LandscapeMT is a MolSysSuite component for conformational thermodynamics,
kinetics, reweighting and exploration.

- Start with the [Cookbook](content/cookbook/index.md) to adapt a working
  example to your own molecular system.
- Consult the [bias API](content/bias.md) for units, array shapes,
  periodicity and error handling.
- Prepare [periodic umbrella windows](content/periodic_umbrellas.md) for
  OpenMM or GROMACS and reweight saved torsions with PyMBAR.
- Compare [conditional populations](content/conditional_populations.md)
  to check whether results still depend on the starting conformation.
- Evaluate [sampling strategies](content/sampling_comparison.md) at
  a fixed integration budget against a known population.
- Choose [starting frames](content/starting_frames.md) and trace each
  new trajectory to a structure in the original simulation.
- Use [adaptive sampling](content/adaptive_sampling.md) to select
  new trajectories and measure basin discovery over successive rounds.
- Visit [BenchLab](content/benchlab/index.md) for physical references,
  engine comparisons and reproducible method studies.

```{toctree}
:maxdepth: 2

content/cookbook/index
content/bias
content/periodic_umbrellas
content/conditional_populations
content/sampling_comparison
content/starting_frames
content/adaptive_sampling
content/benchlab/index
```
