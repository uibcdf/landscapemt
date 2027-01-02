# Optional engine integration review

The [LandscapeMT ecosystem review](https://git.uibcdf.org/MolI/landscapemt/issues/2)
is open. This record covers the local development package on Python 3.14.10
in `MolI_dev@3.14` and follows the
[MolSysSuite optional engine contract](../MOLSYSSUITE_GUIDE.md#optional-engines-and-external-methods).
The [scientific plan](SCIENTIFIC_PLAN.md#metabasis-as-an-optional-provider)
and [LandscapeMT #1](https://git.uibcdf.org/MolI/landscapemt/issues/1) describe ownership.

## Python routes

| Public operation | Provider | Installation guidance in [DepDigest](../landscapemt/_depdigest.py) |
| --- | --- | --- |
| `equilibrium.extract_backbone_dihedrals` | MolSysMT | Conda channel `uibcdf`. PyPI disabled. |
| `bias.PeriodicUmbrellas.openmm_force` | OpenMM | `openmm` from PyPI or Conda channel `conda-forge`. |
| `kinetics.build_transition_network` | Metabasis | Separately installed source build. Both PyPI and Conda disabled. |
| `reweighting.mbar_weights` | PyMBAR | `pymbar` from PyPI or Conda channel `conda-forge`. |
| `reweighting.multistate_weights` | PyMBAR via `mbar_weights` | Same PyMBAR route for filtered, interleaved samples. |
| `reweighting.read_openmmtools` | Saved ReplicaExchange 0.2 files via netCDF4 | [netCDF4 on PyPI](https://pypi.org/project/netCDF4/) or [netcdf4 on conda-forge](https://anaconda.org/conda-forge/netcdf4). |

Each route loads its provider on request. Missing installations raise
`LibraryNotFoundError` (`LMT-E020`). Provider execution errors propagate.
The equilibrium estimators accept saved coordinates and weights without
loading any of these providers. The [static bias calculation](../docs/content/bias.md)
uses NumPy and PyUnitWizard for the geometry, units and Cartesian
derivatives. The [force comparisons](../docs/content/benchlab/benchmarks/periodic_dihedral.md)
invoke OpenMM, GROMACS, PLUMED and Colvars from the developer studies.
No optional engine is bundled with LandscapeMT.

## Fixed torsional windows

The [window API](../docs/content/periodic_umbrellas.md) imports OpenMM
only to construct a force. The returned force exposes the quartet,
per-torsion parameters and spatial imaging flag. The application owns
the system, context, integrator and run history. The GROMACS method
renders text without invoking a binary. Saved angles need neither engine.
PyMBAR enters at the fitting step through `multistate_weights`.

The [window tests](../tests/test_periodic_umbrellas.py) simulate missing
OpenMM and compare two forces in the same OpenMM Reference context
against Cartesian derivatives. The [study record](EXTERNAL_METHODS.md#periodic-window-selection)
identifies the executed builds and checks. This establishes local
development coverage for fixed windows. Molecular runs on GROMACS and
cross-engine equivalence of sampled populations remain open.

## MolSysMT

The [equilibrium tests](../tests/test_equilibrium_phase1.py) compare 1000
selected pentalanine structures with explicit MolSysMT quartets. The full
and alanine-only selections address the same central residue at different
paired column indices. Matching the shared N, CA and C atom indices
preserves the structure mapping and the angle convention in radians.
The [alanine dipeptide study](../docs/content/benchlab/molecular/alanine_dipeptide/matched_reference.ipynb)
compares the saved frames with MDTraj 1.11.2 and NumPy. The largest
absolute wrapped angle difference was below 0.000001 rad. The local
MolSysMT installation was editable. Its version string alone cannot
identify a clean build.

The [starting frame workflow](../docs/content/cookbook/starting_frames.ipynb)
uses MolSysMT to recover six selected frames from the same pentalanine
trajectory. Pass one structure index to the OpenMM topology conversion
so it receives a single box. Retain all six coordinate frames in draw
order and check their periodic angles before launching the segments.
The selector itself operates on source IDs and optional group labels
without importing a molecular engine.

The [adaptive policies](../docs/content/adaptive_sampling.md) use NumPy
on the observations supplied by the caller. HTMD and PlayMolecule are
[research references](ADAPTIVE_SAMPLING_PLAN.md#gianni-de-fabritiis-htmd-and-playmolecule).
Neither is a runtime dependency. We reviewed public interfaces and licensing
and have no execution or equivalence results for these providers.

## Aib₉ coordinate and angle records

The [developer study](../devtools/studies/check_aib9.py) imports the
deposited topology through OpenMM 8.6.1 and checks energy parity on
the Reference platform. MDTraj 1.11.2 reads DCD coordinates and checks
the 18 explicit MolSysMT torsions using periodic images. The
[source audit](MOLECULAR_BENCHMARKS.md#aib₉-evidence-and-limits)
uses files from GROMACS and PLUMED without invoking their executables.
The bulk ZIP reader is specific to those checked records. The new
public passage analysis uses the same state and time validation as
transition counting and requires no optional provider. It traces saved
events without fitting a network, estimating rates or running dynamics.

The [fixed-frame control](../devtools/studies/check_aib9_forces.py)
ran GROMACS 2023.3 by CLI (mixed precision, CPU) and OpenMM 8.6.1
through Python (Reference). The [pilot](../devtools/studies/check_aib9_openmm.py)
uses OpenMM CPU, the deposited GROMACS topology and a study-specific
Lennard-Jones force switch. It checks particle and constraint counts,
pair exceptions, CMAP count and MolSysMT kinetic degrees of freedom.
MolSysMT measures torsions on whole peptide coordinates. The
[matched-frame results](../docs/content/benchlab/molecular/aib9/relaxation.md)
document a residual electrostatic energy discrepancy. The static mesh
differs from the automatic one used in dynamics.

The `--verify-states` check rebuilt all four CPU contexts and verified
exact coordinates, velocities and boxes at the saved endpoints. The
maximum potential energy deviation was below 0.002 kJ/mol. Each new
stream advanced one step with finite energies. A first local check
timed out after loading one state under a 2.25 GiB address-space
limit. A repeat on another core with `MALLOC_ARENA_MAX=2` and the
same limit completed. This result does not isolate a cause for the
timeout.

Both engine routes are development scripts. Their inputs, installation
requirements and outputs are separate from the public array diagnostic.
`landscapemt.diagnostics.npt_block_drift` and the
[offline lesson](../docs/content/cookbook/aib9_relaxation.ipynb)
use unit-bearing quantities without importing an MD engine. No new
runtime provider or engine selection rule is introduced.

### Aib₉ extension and replication

The [extension driver](../devtools/studies/extend_aib9_openmm.py)
requests the OpenMM OpenCL platform, mixed precision, device PME and
an explicit device index. It starts from an audited CPU state. Missing
OpenCL support stops this route. The [offline summary](../devtools/studies/summarize_aib9_extension.py)
and public `npt_stability_window` diagnostic run without OpenMM.
The [study](../docs/content/benchlab/molecular/aib9/stability.md)
records the model, archives, transfer limits and replication test.

On 2026-12-29 an explicit CUDA trial with OpenMM 8.6.1 failed to load
a module with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` (222). The local
environment contained NVRTC 13.5.37 and the installed driver was
580.196.07. This observation concerns that pairing. No driver or
environment changes were made. The alternative OpenCL test used the
installed NVIDIA ICD. For the R1 launch the relative RMS force errors
against CPU were 8.34 × 10⁻⁶ in mixed precision and 3.20 × 10⁻⁶
in double precision. On the same RTX 2080 Ti, timed stepping after
warm-up took about 0.39 and 6.42 ms per step respectively. These
single short measurements informed the choice of mixed precision.
The device probes contributed no observations to either experiment.

The 100 and 200 ps replication states passed CPU reloading and one
finite step each. The thermostat test seeds were `970001 + 10*i` and
`980001 + 10*i` respectively, with the next integer for pressure.
The 10 ps pilot verification retains its original CPU tolerances.

**Execution record.** Applied the manual Ixtlilton profile (SHA-256
`51c91f09efdbe692467dafb8f87960ce0693039d2cddb7c7bc42ba417c3e6ae1`)
and the MolI and MolSysSuite resource policies (digest prefixes
`6e3b1de7335c` and `185ab7b08583`). A transient user service enforced
a two-CPU quota, 4 GiB RAM ceiling, 80 tasks and 420 s per set.
The four paths ran serially on one initially idle device. GPU use
was observed every six seconds with a stop on competition, memory
pressure or budget overrun. This local check held no GPU reservation.
Both services exited successfully in 142 and 139 s. Peak host memory
was below 261 MiB per service and observed device use during stepping
was about 168 MiB. Both returned the device to idle. These observations
do not qualify a scheduler or an automatic CI lane.

### Four conventional Aib₉ paths

The [production driver](../devtools/studies/run_aib9_reference.py)
uses the same CPU and OpenCL model as the extensions. For starts
saved from OpenCL, allow 0.1 kJ/mol on CPU potential re-evaluation
and 0.01 kJ/mol on kinetic energy. The original pilot checks are
unchanged. Each launch then compares forces and energies on CPU
and OpenCL. A separate recovery probe stopped at step 1,000, loaded
the local checkpoint, verified coordinates, velocities, box and
clock, then advanced to step 2,000. This probe contributed no
observations to the [reference](../docs/content/benchlab/molecular/aib9/reference.md).

**Execution record, 2026-12-29.** The same manual Ixtlilton profile
and resource policy digests as above applied. A transient user service
limited the two workers and supervisor together to three CPUs,
3 GiB memory high, 4 GiB memory maximum, 112 tasks and 5160 s.
The devices were initially idle. One ran R1 then L2 and the other
L1 then R2. The supervisor checked competing processes, available
memory and disk, pressure, device identity and elapsed time at
roughly eight-second intervals. This was a monitored local run
without a GPU reservation. The service exited successfully after
3489.95 s, with a reported memory peak of 1.7 GiB and no swap.
Observed GPU memory peaked at 168 MiB per device.

All 400 blocks finished without checkpoint reloads. The local
`benchlab_runs/aib9_10ns/` directory contains the full states,
checkpoints, process timings and logs. The [offline summary](../devtools/studies/summarize_aib9_reference.py)
checks the 396 shared boundaries and compares MolSysMT angles to
an independent geometric calculation on every saved full state.
The [public replay](../docs/content/cookbook/aib9_reference.ipynb)
uses only the compact archives. The diagnostic
`landscapemt.diagnostics.simulation_throughput` accepts quantities
from any engine and scheduler. It does not start workers or reserve
resources.

## Metabasis

The [shared case](https://git.uibcdf.org/MolI/metabasis/issues/1)
uses [revision 887cfe5](https://git.uibcdf.org/MolI/metabasis/src/commit/887cfe53baa06b8d127bdf4a4bbaeb79837ad20b).
A temporary installation built from that revision passed all seven
[network tests](../tests/test_mapped_network.py) against the LandscapeMT
working tree. The test process checked that the provider was imported from
the temporary installation. The build reported `0.1.0.dev0`.

`MappedTransitionNetwork` retains the native `TransitionNetwork`, input
segments and actual state IDs. Physical times are converted to ps.
The [frame and archive checks](BENCHLAB_PLAN.md#metabasis-integration-checks)
cover trajectory order, true gaps, unassigned observations, block replay
and molecular stride. Keep the molecular source map alongside a saved
trajectory archive. An archive of state IDs alone cannot distinguish
the reason an observation was masked.

For [LandscapeMT #4](https://git.uibcdf.org/MolI/landscapemt/issues/4),
`kinetics.state_trajectories_from_basins` maps the complete ordered source
table without importing Metabasis. `MappedTransitionNetwork.save_trajectory_archive`
delegates storage to Metabasis with identity relation and returns a
binding for the file and in-memory source map. Reconstruct the map
from retained inputs and call `verify_trajectory_archive` before joining
by run and position. The [checks](../tests/test_basin_trajectories.py)
exercise reordering, changed masks, clocks and terminal indices. The
binding checks consistency with the retained record. It cannot establish
that the original molecular identifiers or sampling interval were correct.

On 2026-12-31 the local Python 3.14.10 environment used the editable
Metabasis development build reporting `0.1.0.dev0`. All twelve
combinations of run and basin order recovered the expected three
transitions and replayed the saved observations at block sizes 1, 2
and 8. The [pentalanine test](../tests/test_mapped_network.py)
recovered the two windows at block sizes 1, 7 and 32, including the
gap at frame 220. The 60 transitions covered 38 directed edges at
20 ps. This is local integration evidence for the development tree.
It does not qualify a distributed package.

The [AdaptiveBandit experiment](../docs/content/benchlab/synthetic/2d/hierarchical_funnel/adaptive_bandit.md)
used the local Metabasis development working tree based on 887cfe5,
including unpublished stochastic-network changes. It reported the same
version string. The experiment uses `copy` and `add_trajectories` on the
count graph, then `to_stochastic_network`, `get_origin_probabilities`,
`original_ids` and `propagate`. Check for those capabilities before
running the example. The recorded commit alone does not identify this
build. The public selector takes a probability vector and works without
Metabasis. The experiment checks stationarity on the symmetrized graph
and leaves inference from adaptively selected starts open.

These SHA-256 digests identify the main Metabasis files used in the
2026-12-28 local AdaptiveBandit run. They allow comparison with another
checkout while the stochastic network work is unpublished.

| File under `metabasis/` | SHA-256 |
| --- | --- |
| `network/stochastic_network.py` | `65c339f5058c16f23a614d08041b1004278c0586ab2fe88d70154628b13e718b` |
| `network/transition_network.py` | `2873ca7165890a98462d51446f4ab9791e75d61ab98e7ca4eaade6c628d8bcb9` |
| `_rust.abi3.so` | `f0336abcd7e02501bf99a9133a33c292f8a361f4b313bf72b9ef55f56de789e6` |

The original pilot covers adjacent counts only. The provider's SSD research
and longer-lag estimators need separate tests. Once the consumer revision
is available, record the optional integration in MolSysSuite with the
consumer's [declaration](../landscapemt/_depdigest.py) and
[call site](../landscapemt/kinetics/network.py).

## PyMBAR

The [MBAR tests](../tests/test_mbar.py) check PyMBAR 4.2.0 against a
direct call, an exactly enumerated target and independent double-well
quadrature. The caller supplies grouped, dimensionless reduced potentials,
positive window counts and one target vector. The adapter appends the
target with zero samples. `MBARWeights` retains weights in input order,
counts, the sampled-window overlap matrix and scalar, weight-based
effective sample size and software provenance. A disconnected fit or
overlap at or below the required threshold raises `InsufficientOverlapError`
(`LMT-E030`). Estimate temporal uncertainty by refitting across blocks,
as in the [umbrella study](../docs/content/benchlab/benchmarks/umbrella_mbar.ipynb).

The [multistate tests](../tests/test_multistate.py) compare the mapped
fit with a direct PyMBAR call using the generating state of each sample.
They cover nonconsecutive sampled rows, unequal counts, a filtered refit,
an externally supplied target, sampled and unsampled targets and an
exactly enumerated population. The returned sample counts and overlap
matrix use the order of the recorded sampled state IDs. The weights
and target potentials retain original observation order.

## Saved OpenMMTools data

[read_openmmtools](../landscapemt/reweighting/openmmtools.py) loads local
analysis records with netCDF4 1.7.5 on the reviewed platform. The analysis
file's last committed iteration limits all reads. The optional checkpoint
file must match the UUID and interval. Its structure row and replica
identify the coordinates. The reader requires complete position records
in nm, explicit neighborhood flags and reduced energies in kT. It retains
the file references, program information and run ID separately from the
version and attribution of the parser.

The [parser tests](../tests/test_openmmtools_reader.py) cover an
uncommitted tail, mismatched and incomplete files, invalid units, a
numeric placeholder for a missing evaluation, missing parser and native
file errors. A fresh interpreter checks that reading alone loads neither
PyMBAR nor a simulation engine. The [molecular study](EXTERNAL_METHODS.md#molecular-exchange-and-sparse-checkpoints)
compares the reader with the pinned reporter and verifies the fit against
recomputed potentials. This covers a single segment and full checkpoints.
Cross-file restarts and analysis-only atom subsets remain unqualified.

## Checks and limits

Run the following local checks with the desired providers installed.

```bash
python -B -m pytest --receptor=llm -p no:cacheprovider \
  tests/test_molsyssuite_integrations.py tests/test_equilibrium_phase1.py \
  tests/test_mapped_network.py tests/test_mbar.py \
  tests/test_multistate.py tests/test_openmmtools_reader.py \
  tests/test_periodic_umbrellas.py
```

A fresh Python process checks lazy imports. The Metabasis and PyMBAR
tests simulate absence through DepDigest and inject execution failures
separately. Provider-specific tests may skip when a provider is absent.
For installed checks verify the imported paths, require the selected
tests to execute and reject skips. CI qualification and public package
availability remain separate items in the ecosystem review.

On 2026-12-27 a local installed-package check ran all 89 Python tests
on Linux x86-64 with zero skips. It built both wheels offline from
the LandscapeMT working tree and an archive of the Metabasis revision
above. The test process ran outside both checkouts, checked the origins
of LandscapeMT, its Rust extension, Metabasis and PyMBAR, and used the
remaining dependencies from the development environment. The LandscapeMT
source copy omitted Git metadata, so its wheel used the fallback version.
These digests identify the two temporary builds for that run.

| Wheel | SHA-256 |
| --- | --- |
| `landscapemt-0.1.0+unknown-cp311-abi3-linux_x86_64.whl` | `69a717d9aa64edeba2340aba9bf94937d23735218e0ab55f8ff430914f093fe2` |
| `metabasis-0.1.0.dev0-cp311-abi3-linux_x86_64.whl` | `3eeb5154ab6858177c7d55d2b1ab70bd33d20dd06e4c6ffd866219ec8b985680` |

On the same day a second offline build included the saved-file reader
and the multistate PyMBAR fit. All 129 tests passed with zero skips
outside the two checkouts on Linux x86-64 with CPython 3.14.10. The
Metabasis revision and build procedure were unchanged. Import checks
confirmed both installed wheels, the Rust extension and the environment's
PyMBAR 4.2.0 and netCDF4 1.7.5. The [exact population study](../devtools/studies/check_multistate_inputs.py)
recovered 2/3. The [exchange study](../devtools/studies/check_exchange_frames.py)
matched 18 saved structures to their observations out of 54, then retained
eight per sampled state after excluding iteration zero.

| Wheel | SHA-256 |
| --- | --- |
| `landscapemt-0.1.0+unknown-cp311-abi3-linux_x86_64.whl` | `9a3e35cf71241723dc2fa654195c7da9171fd4bafb4f774491a7f8bdbc3a71f3` |
| `metabasis-0.1.0.dev0-cp311-abi3-linux_x86_64.whl` | `f6ee03f35e20a3ee3632355e57c85509741a1e2a6837ad21adb7f61a1cb50c7c` |

The development environment's `pip check` reported missing OpenFF Toolkit
requirements (`openff-forcefields`, `openff-interchange`, `openff-nagl`
and `openff-nagl-models`). Neither study requires these packages.
