# Can we start sampling from both Aib₉ helices?

The [source audit](index.md) identified one solvated structure of each
handedness. Here we check the force field on both structures and follow
two new velocity draws from each box. The four paths let us detect a
gross departure from the intended simulation conditions before we
invest in longer runs.

Run the [Cookbook lesson](../../../cookbook/aib9_relaxation.ipynb)
offline with {download}`forces.npz <forces.npz>` and
{download}`relaxation.npz <relaxation.npz>`. The raw observables let
you recompute every entry below and try different block boundaries.

## What changes when we switch the force?

The deposited GROMACS test specifies **force switching**. A force
switch adds a correction to each inverse power of the Lennard-Jones
force between 1.0 and 1.2 nm. Integrating that correction also shifts
the energy at shorter distances. The
[GROMACS force-switch equations](https://manual.gromacs.org/2023.3/reference-manual/functions/nonbonded-interactions.html)
give the correction and the constant that sets the energy to zero at
the cutoff. The [standard OpenMM switch](https://docs.openmm.org/latest/userguide/theory/02_standard_forces.html)
multiplies the potential by a switching function. Choosing the same
two distances in the two interfaces would change the model.

We used a custom force in the study for ordinary Lennard-Jones pairs.
It implements the deposited mixing rule and excludes all 5,304 pairs
handled separately by the native force. The original 1–4 interactions,
electrostatics and nine CMAP backbone corrections remain in OpenMM.
The model has 129 peptide atoms including caps, 1,540 TIP3 waters
and 4,690 constraints. We kept the deposited parameters and omitted
long-range dispersion corrections.

### Compare the same two frames without propagation

We evaluated both boxes at their saved coordinates before projecting
constraints. Whole molecules and box vectors came from DCD frames **717**
(R) and **3092** (L). GROMACS 2023.3 used mixed precision and CPU reruns.
OpenMM 8.6.1 used the Reference platform. Both used a 1.2 nm real-space
cutoff, PME interpolation order 5, a 56 × 56 × 56 mesh and a nominal
Ewald splitting parameter of 3 nm⁻¹. We ran two controls. One switches
the potential. The other keeps the force switch and zeros all charges,
including electrostatic pair products, with PME disabled.

Each entry is **R / L**. Energy differences are GROMACS minus OpenMM.
The force error is the root mean square over the 14,247 Cartesian
components in each frame.

| Model | Potential difference (kJ/mol) | RMS force difference (kJ/mol/nm) |
| --- | ---: | ---: |
| Force switch | +1.09208 / +1.19219 | 0.001753 / 0.002154 |
| Potential switch | +1.09378 / +1.19397 | 0.001754 / 0.002152 |
| Force switch with charges removed | +0.00530 / −0.00056 | 0.000300 / 0.001362 |

The two charged models agree on the CMAP contribution within
0.000004 kJ/mol across engines. For the selected force switch, RMS
force differences are below five parts per million of the corresponding
GROMACS RMS forces. The largest single component difference is
0.09114 kJ/mol/nm. The charge control locates most of the total energy
difference in the electrostatic calculation. The numerical cause and
its variation on other configurations remain open.

**Can the test distinguish the two switching prescriptions?** Subtract
the potential-switch result from the force-switch result in each
engine. The change in potential energy is +162.767 and +157.303 kJ/mol
in OpenMM. The GROMACS results differ from those changes by less than
0.002 kJ/mol. The RMS change in force is about 0.020 kJ/mol/nm in
GROMACS. The engines disagree on this change by less than 0.00011
kJ/mol/nm RMS in either frame. This is a check of the switching rule
on these boxes. It does not bound the differences in pressure, free
energies or long-time dynamics.

## Follow each velocity draw for 10 ps

We chose **500 K and 1 bar** from the deposited GROMACS test. The
temperature recorded for the archived OpenMM run is consistent with
this choice, although its thermostat setting remains unknown. We use
a new protocol for high-temperature exploration.

1. Import the common GROMACS topology. Use the force switch above,
   PME tolerance 0.0001 with the OpenMM grid choice, rigid water and
   constraints on bonds to hydrogen. Apply constraints to the supplied
   coordinates without energy minimization. Draw velocities independently.
2. Run 2 ps at fixed volume with the OpenMM CPU platform, one thread,
   deterministic force accumulation, a 2 fs step, Langevin middle,
   friction 1 ps⁻¹ and constraint tolerance 10⁻⁶.
3. Transfer positions, velocities and box to a second context. Check
   that they agree exactly across the handoff. Use a fresh stochastic
   stream and an isotropic Monte Carlo barostat at the same temperature,
   with a proposal every 25 steps. Run for another 8 ps.
4. Save energies, box vectors and the 18 backbone angles every 0.2 ps.
   Use the OpenMM kinetic energy and `2K/(R f)` with 9,554 kinetic degrees
   of freedom from MolSysMT, including the loss of three translations.
   Save all coordinates and velocities at 0, 2 and 10 ps.

R1, R2, L1 and L2 have indices 0 through 3. At index `i` the seeds are
`930001 + 10*i` and the next three integers for velocities, fixed-volume
noise, pressure-stage noise and barostat, respectively. Each pair shares
its initial geometry. These are four conditional runs from two frames
of a single source trajectory. Seeds record the draws requested from
the engine. Exact trajectories can depend on software and hardware.

### Check two blocks on each path

The pilot criteria were set before these runs. Average the 20 samples
in (2, 6] ps and the 20 in (6, 10] ps separately. Require finite data,
positive volume, at least one visible change in volume per block and
each mean temperature within 15 K of 500 K. Require the absolute change
in mean volume to be below 5% of the first mean and the absolute change
in mean potential energy below 0.25 kJ/mol per atom including solvent.

| Path | First mean (K) | Second mean (K) | ΔV / V₁ | ΔU per atom (kJ/mol) | Visible volume changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 498.02 | 492.21 | +3.20% | +0.0473 | 20 / 20 |
| R2 | 504.89 | 505.98 | +3.33% | +0.1605 | 18 / 19 |
| L1 | 495.09 | 505.64 | +3.03% | +0.1948 | 19 / 20 |
| L2 | 495.36 | 494.82 | +0.24% | −0.0466 | 20 / 20 |

Each path passes this screen. A count is the number of recorded
intervals with a change in volume, out of 20 in the first block and
20 in the second. Four proposals occur between observations, so these
counts cannot recover the acceptance rate.

**All four mean volumes increased.** The smaller change for L2 hides
an excursion. Its successive 2 ps block means were 63.39, 63.61,
62.50 and 64.80 nm³. The corresponding means increased throughout
R2 and L1. This sensitivity to block size is a reason to extend the
pressure-coupled controls before treating any endpoint as equilibrated.

The five central φ signs stayed in the starting configuration at all
204 observations. The stricter φ and ψ criterion identified 2, 6, 2
and 3 observations outside the initial core, respectively. Every such
observation was flanked by two inside the same core. A single central
angle crossed a threshold in each case. The 10 ps paths are shorter
than the 20 ps confirmation window used in the source audit. They
cannot establish inversion rates or rank restart policies.

The [extended controls](stability.md) follow all four endpoints under
pressure for another 200 ps and test a fixed relaxation time using a
second set of stochastic streams.

### Can we use the saved states for new launches?

We built a fresh OpenMM CPU context for each final state, preserving
the original setup box for automatic PME parameters and then loading
the actual 10 ps box, positions and velocities. All three arrays and
the kinetic energy were recovered exactly. The largest absolute
potential energy difference on reload was about 0.00198 kJ/mol,
below the check tolerance of 0.01 kJ/mol. Each context advanced one
step with finite energies using fresh seeds `940001 + 10*i` and
`940002 + 10*i`. These four test steps are excluded from the study.
The new launches start with new stochastic streams. Exact continuation
would also require the original engine state.

## Reproduce the study

The simulation inputs are {download}`aib9.npz <aib9.npz>` and
{download}`aib9_topology.zip <aib9_topology.zip>`. The first file adapts
the [Richard John deposit](https://zenodo.org/records/14679134) by
selecting and imaging two coordinate frames and retaining their boxes.
The [source audit](index.md) describes the other derived fields.
The second repackages four unchanged files from `aib9/ref` in
[Eric Beyerle's JARVIS archive](https://zenodo.org/records/8015187).
The files match those in `aib9/test`. Both sources use
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The new force evaluations and dynamics use those inputs. The topology
archive has SHA-256
`98afee9c38cd0fff50ff8d739cfcdb237cc6dbebefa1b07b9030b2d7e4aa6b9d`.

Run from the checkout with both inputs in
`docs/content/benchlab/molecular/aib9`. Regeneration uses MolSysMT,
MDTraj, OpenMM and the GROMACS executable. Only the fixed-coordinate
comparison needs GROMACS. Run the paths sequentially in a fresh output
directory and keep any failed runs for inspection.

```bash
python -m devtools.studies.check_aib9_forces --gmx gmx --output forces.npz
for i in 0 1 2 3
do
    python -m devtools.studies.check_aib9_openmm --path "$i" --output paths
done
python -m devtools.studies.summarize_aib9_openmm --paths paths --output relaxation.npz
python -m devtools.studies.check_aib9_openmm --verify-states relaxation.npz
```

Read the NPZ archives with `allow_pickle=False`. Physical arrays have
a matching `_metadata` field for PyUnitWizard `QuantityRecord`.

| Archive | Fields and axis order |
| --- | --- |
| `forces.npz` | `models` × `engines` × `frames`. The final axis of `energies` is `terms` (total potential, CMAP) in kJ/mol. The final two axes of `forces` are atom and component in kJ/mol/nm. `versions` follows engine order. |
| `relaxation.npz` | `frames` gives the source frame per path. `steps` × `dt` gives observation times in ps. `temperatures` (K), `energies` (potential, kinetic in kJ/mol), `boxes` (3 × 3 in nm) and `angles` (φ, ψ pairs in rad) start with path and observation. `labels` and `cores` follow the source audit. |
| Full states | `positions` (nm) and `velocities` (nm/ps) have axes path, saved state, atom and component. `checkpoint_rows` indexes the three saved states in `steps`. The archive also records `dof`, `energy_terms` and `seeds`. |
