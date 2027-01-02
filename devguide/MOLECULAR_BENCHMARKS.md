# Small molecular benchmarks for enhanced sampling

**Panel agreed on 2026-12-28.** Start with the alanine controls. Use alanine
tetrapeptide for the first molecular comparison of restart policies, Aib₉ for
multiple routes between helices and CLN025 for folding. Choose the system
by the scientific question. The number of solute residues alone says little
about the cost of solvent or of observing transitions in both directions.

| System | Size | What the experiment measures | Evidence in LandscapeMT |
| --- | --- | --- | --- |
| Alanine dipeptide, ACE–Ala–NME | 22 atoms in vacuum | Periodic coordinates, bias energies and joint φ/ψ distributions | [Matched geometries](../docs/content/benchlab/molecular/alanine_dipeptide/matched_reference.ipynb) and [umbrella sampling](../docs/content/cookbook/periodic_umbrellas.ipynb) |
| Alanine tetrapeptide, ACE–Ala₃–NME | 42 atoms in vacuum | Sustained discovery in eight regions with two choices of coordinates | [Saved angles](../docs/content/benchlab/molecular/alanine_tetrapeptide/index.md), [restart pilot](../docs/content/benchlab/molecular/alanine_tetrapeptide/restarts.md) and [24 matched campaigns](../docs/content/benchlab/molecular/alanine_tetrapeptide/policies.md) |
| Met-enkephalin, YGGFM | 5 residues | Chemical diversity, adaptive windows and hidden coordinates | Starting structure in MolSysMT. Aqueous sampling study planned. |
| Aib₉ | 9 residues in 1,540 waters | Helix inversion, intermediate routes and mirror symmetry | [Source audit](../docs/content/benchlab/molecular/aib9/index.md), [five passages](../docs/content/cookbook/aib9_passages.ipynb), [solvated pilot](../docs/content/benchlab/molecular/aib9/relaxation.md) and [four 10 ns controls](../docs/content/benchlab/molecular/aib9/reference.md) |
| Chignolin CLN025 | 10 residues | Folding, unfolding and competing hairpins | [Registry controls](../docs/content/benchlab/molecular/cln025.md) on solution and crystal references. |
| Trp-cage | 20 residues | Tertiary contacts and longer folding times | Later test. Check which variant supplies the reference. |

Keep [pentalanine](../docs/content/cookbook/starting_frames.ipynb) as a
separate engineering control. Its saved trajectory supports frame recovery,
parent identity and retry tests. Selecting a restartable frame and improving
coverage are different outcomes.

## Discovery on a small landscape

[Invernizzi and Parrinello](https://arxiv.org/pdf/2201.09950) defined eight
basins by the signs of three φ angles in capped alanine tetrapeptide.
Their bias experiments took roughly two orders of magnitude longer with
ψ than with φ. Measure this sensitivity independently for restart policies.
The [PLUMED files](https://www.plumed-nest.org/eggs/22/003/) call the
capped molecule `ala4`, while [Beyerle's archive](https://doi.org/10.5281/zenodo.8015187)
calls it `ala3`. MolSysMT's bundled `trialanine` has different termini.

Three saved 1 μs records at 400 K each touched all eight regions. At a
1 ps stride, the records confirmed **6, 8 and 6** regions respectively.
These totals held for thresholds of 3, 10 and 50 consecutive frames. The
[analysis](../docs/content/cookbook/tetrapeptide_coverage.ipynb) identifies
`-++` and `+++` as difficult regions for these starting conditions. The ZIP
lacks Cartesian trajectories. A new Hamiltonian needs its own reference.

The [OpenMM pilot](../docs/content/cookbook/tetrapeptide_restarts.ipynb)
uses two minimized starts and a separately specified ff14SB model. All
40 launches could be recovered from their parents. At 120 ps per case,
the only excursion was 0.0301° from the periodic boundary and lasted
one frame. Keep the short run for regression tests.

The [duration study](../docs/content/benchlab/molecular/alanine_tetrapeptide/duration.md)
generated 16 continuous paths of 2 ns each. Two of eight paths from each
start confirmed another region by 250 ps. The
[first-discovery comparison](ADAPTIVE_SAMPLING_PLAN.md#paired-molecular-comparison)
used that horizon on each of two paths for 500 ps per arm. No policy
cleared both controls. From `-+-` no arm succeeded more than once in
12 campaigns. The [longer two-path study](../docs/content/benchlab/molecular/alanine_tetrapeptide/controls.md)
selected 250 ps per path from `---` and 750 ps from `-+-` for first
discovery. At 1 ns from `-+-`, four continuous campaigns and zero
uniform campaigns reached a third region. The
[independent interval experiment](ADAPTIVE_SAMPLING_PLAN.md#interval-outcomes-and-decision)
found two continuous successes and one with 50 ps restarts in nine
fresh campaigns. A single restart succeeded three times. No interval
showed a reliable gain. Discovery of all eight regions remains a separate
experiment.

## Helix inversion

Start the Aib₉ study from left- and right-handed helices of
α-aminoisobutyric acid. Resolve intermediate routes using internal
torsions. Check equal free
energies for mirror-related states only if the full model, including
termini, parameters and environment, preserves the symmetry.
[Mehdi et al.](https://doi.org/10.1021/acs.jctc.2c00058) used five internal
residues to define 32 initial labels. Metastability needs independent
validation. In their [4,749-atom solvated system](https://arxiv.org/pdf/2112.11201)
an unbiased 500 ns run at 400 K remained in one handedness.

### First Aib₉ experiment

**Analysis design, 2026-12-29.** Can saved frames
resolve the routes between opposite backbone configurations? Check the
[OpenMM inputs](https://zenodo.org/records/14679134) and
[GROMACS data](https://zenodo.org/records/8015187) separately. Audit
the cap atoms, water, CMAP corrections, thermodynamic conditions,
observation times and correspondence of angles to coordinates.
Test parity of the energy on complete solvated structures.

Use the signs of φ for residues 3–7 in sequence order, with a positive
angle contributing one bit. Treat 0 and 31 as the two endpoint labels.
These are operational definitions. They need no fitted clustering
model and do not establish hydrogen bonding or metastability.

- In the OpenMM coordinate record, require three consecutive saved
  observations at each end. Repeat with one and ten. Count both
  directions separately. Start each passage at the last frame of the
  last qualifying visit and finish at the first frame of the next
  qualifying opposite visit. Keep the confirmation frame as well.
- Preserve all intervening label changes, including short returns.
  Count paths with a change in multiple bits at one saved step.
  Inspect the same events at the finer angle stride, matching the
  endpoint observation span in physical time where possible. A coarse
  change can hide intermediate labels.
- A gap, a restart or a change of record ends the observation. Keep the
  three sources separate. A series without a verified clock or matching
  coordinates can support a label inventory without supplying a rate,
  a launch structure or independent replicates.

### Aib₉ evidence and limits

The [offline audit](../devtools/studies/check_aib9.py) verifies three
Zenodo checksums. The [BenchLab record](../docs/content/benchlab/molecular/aib9/index.md)
documents the model, the two clock checks, the inputs and the compressed
evidence. The [regression tests](../tests/test_aib9.py) recheck the
angles of both selected boxes, matching volumes, passage boundaries and
the six apparent double changes. The tests need no external engine.

The three topologies agree after include-path and whitespace normalization.
The peptide has 129 atoms with both caps included in the terminal AIB
residues. The two input GROs require different box lengths. Three peptide
bonds cross the boundary in the GROMACS structure. Include the SETTLES
waters when rebuilding the imaging graph. On both whole solvated structures
every force group passed inversion in the OpenMM Reference test.

The [matched-frame comparison](../devtools/studies/check_aib9_forces.py)
tests the GROMACS force switch and CMAP on DCD frames 717 and 3092.
Switching the potential instead changes the energy by 157–163 kJ/mol.
The force-switch implementation is specific to the deposited topology
and remains in the [OpenMM study](../devtools/studies/check_aib9_openmm.py).
The [new lesson](../docs/content/cookbook/aib9_relaxation.ipynb)
checks thermal and volume drift in the resulting paths.
The [pilot design](ADAPTIVE_SAMPLING_PLAN.md#solvated-openmm-pilot)
defines the tolerances and follow-up. Ensemble symmetry remains open.

The [extended study](../docs/content/benchlab/molecular/aib9/stability.md)
uses two sets of four 200 ps paths. The first search failed on the
finer blocks. A prospective 100 ps cut passed on four new stochastic
streams. The [replay](../docs/content/cookbook/aib9_stability.ipynb)
distinguishes thermal stability from changes in core occupancy.
Use the [recorded starts and timing decision](ADAPTIVE_SAMPLING_PLAN.md#extended-pressure-controls)
for a matched restart pilot. Count both sets as draws conditional
on the same four states.

The [conventional reference](../docs/content/benchlab/molecular/aib9/reference.md)
uses the 100 ps states of the second set. Its [lesson](../docs/content/cookbook/aib9_reference.ipynb)
compares 0.2 ps observations to the 10 ps grid of eligible restart
frames. A sustained visit on the fine grid can end before the next
eligible frame. Verify continuity through that frame before selecting
it. The [tests](../tests/test_aib9_reference.py) recompute the sign
and core labels, discovery ledger and worker overlap from the compact
files without a molecular simulation engine.

The [50 ns continuation](../docs/content/benchlab/molecular/aib9/continuation.md)
includes a right-to-left passage on R2. Its first strict-core confirmation
fell between two full states. By the next saved state the peptide had
left that core. The [lesson](../docs/content/cookbook/aib9_continuation.ipynb)
reconstructs both clocks. For a future inversion campaign, save the
complete state on confirmation or check continuous membership through
the next eligible frame. The separate [paired controls](../docs/content/benchlab/molecular/aib9/pairs.md)
keep one uniform restart distinct from engine checkpoint recovery.

Keep the following limitations with any downstream use.

- [John et al., Table I](https://arxiv.org/pdf/2411.09388#page=9)
  specifies 450 K and 200 ns. The archived production log averages
  500.727 K. Its 11,138 box volumes match the DCD on the step clock.
  The recorded coordinates span 222.76 ns. The log ends at a time
  limit and both angular tables have an incomplete final line.
  The interrupted record remains useful for route analysis. The nominal
  thermostat setting and the exact subset used for the paper remain open.
- The GROMACS `test` MDP specifies 500 K. Its array has 4,000,001
  angle records with no timestamps. The output frequency requested
  for coordinates does not determine the cadence of that array.
  All 32 sign labels occur. The `ref` input instead specifies 400 K
  well-tempered metadynamics. Keep its reference profile separate.
- Two threshold definitions and two observation grids gave five passages
  in the same OpenMM run. The [analysis decision](ADAPTIVE_SAMPLING_PLAN.md#aib₉-route-resolution)
  records how to compare future sampling policies.

## Folding with chignolin

The [template check](../docs/content/benchlab/molecular/cln025.md)
left the independent crystal structure undecided even when ten NMR
models provided the reference. Check strand hydrogen bonds on physical
decoys before treating a shifted contact pattern as a competing basin.

Use CLN025 [2RVD](https://www.rcsb.org/structure/2RVD). Record the native
contacts, hairpin registry and sustained arrivals from folded and unfolded
starts. Retain trajectories that never arrive. [Hruška et al.](https://fnueske.github.io/pdf/18_Hruska_AdaptiveSampling.pdf)
used a discrete model of 2RVD with a dominant folding process.
[AdaptivePy](https://doi.org/10.1021/acs.jctc.6c01596) compared nine policies
on alanine dipeptide and chignolin in explicit solvent. Verify the sequence
and protocol before a quantitative comparison. The original chignolin
[1UAO](https://www.rcsb.org/structure/1UAO) is a different peptide whose
[misfolded population depends on the force field](https://doi.org/10.1016/j.bpj.2012.03.024).

### Short CLN025 dynamics

Freeze the preceding structural rules before following independent
paths from 2RVD models 11 and 17, 5AWL and a 120° rotation of the
Gly7 backbone on model 11. Prepare each with ff14SB, implicit OBC2,
hydrogens at pH 7 and terminal carboxylate. Minimize and run 5 ps
at 300 K with a 2 fs step and 0.1 ps observations. Use the first
ten 2RVD models as templates. Keep the four labels, including
ambiguous structures. Require 11 observations per endpoint for
extended-to-folded or reverse passages. This short test measures
descriptor sensitivity to physical fluctuations and perturbation.

## Additional controls

- **Met-enkephalin.** Use `molsysmt.systems["Met-enkephalin"]`. Specify
  termini, solvent and a matching reference. The [aqueous umbrella study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3694627/)
  used two Cα pseudo-dihedrals. Compare conditional distributions within
  windows when assessing how much the projection hides.
- **Trp-cage.** MolSysMT provides TC5b [1L2Y](https://www.rcsb.org/structure/1L2Y)
  under `Trp-Cage`. The [model comparison](https://doi.org/10.1063/1.5053582)
  used [2JOF](https://www.rcsb.org/structure/2JOF). Keep their references separate.

## Evidence for a method comparison

1. Record chemistry, solvent, force field, ensemble, temperature, integration
   step, observation stride, coordinate definitions and starting pools.
   Use MolSysMT for molecular identity and geometry, OpenMM or GROMACS
   for propagation and LandscapeMT for selection and scoring.
2. Compare continuous extension, uniform restarts, least counts and
   AdaptiveBandit at equal aggregate integration cost. Keep the selector
   separate from the evaluation labels. Track model assumptions, parent
   IDs, velocity treatment, random seeds and analysis time. Use fresh
   paired campaigns to confirm any improvement measured in a pilot.
3. Report discovery curves, the fraction of campaigns reaching all targets,
   and misses by the stopping budget. For metadynamics and OPES, retain
   the bias history and test reweighting separately. Validate populations,
   free energies and kinetics against references appropriate to each claim.
4. Link the [BenchLab evidence](BENCHLAB_PLAN.md) and a downloadable
   [Cookbook lesson](../docs/content/cookbook/index.md) for each implemented
   case. Keep production runs outside the documentation build.
