"""Compare the public bias evaluator with static forces from molecular engines."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyunitwizard as puw

from landscapemt.bias import PeriodicUmbrellas

if __package__:
    from . import _bias_reference as reference
    from ._gromacs_points import PULL, invoke, write_points
else:
    import _bias_reference as reference
    from _gromacs_points import PULL, invoke, write_points

ROUTES = (
    "analytic",
    "openmm",
    "openmm-plumed",
    "gromacs",
    "gromacs-plumed",
    "gromacs-colvars",
)
DT_PS = 0.001
DIFFERENCE_PULL = """pull = yes
pull-ngroups = 3
pull-ncoords = 3
pull-group1-name = A
pull-group2-name = B
pull-group3-name = C
pull-coord1-type = umbrella
pull-coord1-geometry = distance
pull-coord1-groups = 1 2
pull-coord1-dim = Y Y Y
pull-coord1-k = 0
pull-coord2-type = umbrella
pull-coord2-geometry = distance
pull-coord2-groups = 2 3
pull-coord2-dim = Y Y Y
pull-coord2-k = 0
pull-coord3-type = umbrella
pull-coord3-geometry = transformation
pull-coord3-expression = x1-x2
pull-coord3-dx = {dx:.12g}
pull-coord3-init = {center:.12g}
pull-coord3-k = {spring:.12g}
"""


def dihedral_window():
    return PeriodicUmbrellas(
        centers=puw.quantity([reference.ANGLE_DEG], "deg"),
        stiffness=puw.quantity(reference.TORSION_SPRING, "kJ/mol/rad**2"),
    )


def plumed_input(case="distance"):
    """Exercise a different length unit in both PLUMED couplings."""
    if case == "dihedral":
        return f"""UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
d: TORSION ATOMS=1,2,3,4
b: RESTRAINT ARG=d AT={np.deg2rad(reference.ANGLE_DEG):.17g} KAPPA={reference.TORSION_SPRING}
"""
    center = puw.get_value(
        puw.quantity(reference.CENTERS_NM[case], "nm"), to_unit="angstrom"
    )
    spring = puw.get_value(
        puw.quantity(reference.SPRING, "kJ/mol/nm**2"), to_unit="kJ/mol/angstrom**2"
    )
    coordinate = "d: DISTANCE ATOMS=1,2"
    if case == "difference":
        coordinate = """d12: DISTANCE ATOMS=1,2
d23: DISTANCE ATOMS=2,3
d: COMBINE ARG=d12,d23 COEFFICIENTS=1,-1 PERIODIC=NO"""
    return f"""UNITS LENGTH=A ENERGY=kj/mol TIME=ps
{coordinate}
b: RESTRAINT ARG=d AT={center:.12g} KAPPA={spring:.12g}
"""


def run_openmm(xyz, case, *, plumed):
    import openmm as mm
    from openmm import unit

    print("OpenMM", mm.version.version, "Reference")
    kj = unit.kilojoule_per_mole
    system = mm.System()
    for _ in range(xyz.shape[1]):
        system.addParticle(12 * unit.dalton)
    system.setDefaultPeriodicBoxVectors(
        *(reference.BOX_NM * np.eye(3) * unit.nanometer)
    )
    if case != "dihedral":
        center = reference.CENTERS_NM[case] * unit.nanometer
        spring = reference.SPRING * kj / unit.nanometer**2
    if plumed:
        import openmmplumed

        system.addForce(openmmplumed.PlumedForce(plumed_input(case)))
        # The plugin asks the system whether to forward the box.
        # This empty force declares periodicity without adding another bias.
        bond = mm.HarmonicBondForce()
    elif case == "dihedral":
        bond = dihedral_window().openmm_force(
            0, quartet=[0, 1, 2, 3], periodic_box=True
        )
    elif case == "difference":
        bond = mm.CustomCompoundBondForce(
            3, "0.5*k*(distance(p1,p2)-distance(p2,p3)-s0)^2"
        )
        bond.addGlobalParameter("s0", center)
        bond.addGlobalParameter("k", spring)
        bond.addBond([0, 1, 2], [])
    else:
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, center, spring)
    if case != "dihedral" or plumed:
        bond.setUsesPeriodicBoundaryConditions(True)
    system.addForce(bond)
    context = mm.Context(
        system,
        mm.VerletIntegrator(DT_PS * unit.picosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    energy = np.empty(len(xyz))
    forces = np.empty_like(xyz)
    for i, positions in enumerate(xyz):
        context.setPositions(positions * unit.nanometer)
        state = context.getState(getEnergy=True, getForces=True)
        energy[i] = state.getPotentialEnergy().value_in_unit(kj)
        forces[i] = state.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)
    np.testing.assert_equal(context.getStepCount(), 0)
    return energy, forces


def gro_frame(step, positions):
    """Keep displacements down to 10^-6 nm and identify every rerun frame."""
    lines = [f"points t= {step * DT_PS:.6f} step= {step}", f"{len(positions):5d}"]
    for i, point in enumerate(positions, 1):
        lines.append(f"{i:5d}REF      X{i:5d}" + "".join(f"{x:18.13f}" for x in point))
    lines.append(" ".join([str(reference.BOX_NM)] * 3))
    return "\n".join(lines) + "\n"


def read_rows(path, count, columns):
    rows = np.loadtxt(path, ndmin=2)
    np.testing.assert_equal(rows.shape, (count, columns + 1), err_msg=path.name)
    np.testing.assert_equal(np.isfinite(rows).all(), True, err_msg=path.name)
    np.testing.assert_allclose(
        rows[:, 0], np.arange(count) * DT_PS, atol=1e-9, rtol=0, err_msg=path.name
    )
    return rows[:, 1:]


def gromacs_inputs(root, route, case="distance", *, dx=1e-4):
    """Write the bias inputs and return any additional mdrun arguments."""
    angular = case == "dihedral"
    center = reference.ANGLE_DEG if angular else reference.CENTERS_NM[case]
    spring = reference.TORSION_SPRING if angular else reference.SPRING
    mdp = f"""integrator = md
nsteps = 0
gen-seed = 42
ld-seed = 42
dt = {DT_PS}
verlet-buffer-tolerance = -1
rlist = 0.7
rvdw = 0.7
rcoulomb = 0.7
nstxout = 1
nstfout = 1
nstenergy = 1
nstcalcenergy = 1
comm-mode = None
"""
    call_args = []
    if route == "gromacs":
        if angular:
            mdp += dihedral_window().gromacs_pull(0, group_names=("A", "B", "C", "D"))
        elif case == "difference":
            mdp += DIFFERENCE_PULL.format(center=center, spring=spring, dx=dx)
        else:
            mdp += PULL.format(axes="Y Y Y", center=center, spring=spring)
    elif route == "gromacs-plumed":
        (root / "plumed.dat").write_text(
            plumed_input(case) + "PRINT ARG=b.bias STRIDE=1 FILE=COLVAR FMT=%24.16e\n"
        )
        call_args = ["-plumed", "plumed.dat"]
    elif route == "gromacs-colvars":
        mdp += "colvars-active = yes\ncolvars-configfile = cv.in\n"
        if angular:
            width = 1.0  # One degree in Colvars
            spring = puw.get_value(
                puw.quantity(spring, "kJ/mol/rad**2"), to_unit="kJ/mol/degree**2"
            )
            components = """ dihedral {
   group1 { atomNumbers 1 }
   group2 { atomNumbers 2 }
   group3 { atomNumbers 3 }
   group4 { atomNumbers 4 }
 }
"""
        else:
            width = 0.1  # Colvars scales the displacement by this width in nm.
            arms = [(1, 2, 1)]
            if case == "difference":
                arms.append((2, 3, -1))
            components = "".join(
                f""" distance {{
   componentCoeff {coefficient}
   group1 {{ atomNumbers {first} }}
   group2 {{ atomNumbers {second} }}
 }}
"""
                for first, second, coefficient in arms
            )
        (root / "cv.in").write_text(f"""colvar {{
 name d
 width {width}
{components}}}
harmonic {{
 colvars d
 centers {center}
 forceConstant {spring * width**2:.12g}
}}
""")
    else:
        raise ValueError(route)
    (root / "grompp.mdp").write_text(mdp)
    return call_args


def write_gromacs_inputs(root, xyz, route, case, *, dx=1e-4):
    call_args = gromacs_inputs(root, route, case, dx=dx)
    write_points(root, xyz.shape[1])
    (root / "conf.gro").write_text(gro_frame(0, xyz[0]))
    (root / "all.gro").write_text("".join(gro_frame(i, x) for i, x in enumerate(xyz)))
    return call_args


def run_gromacs(root, xyz, executable, route, case, *, dx=1e-4):
    version = invoke(executable, root, "--version").splitlines()
    for line in version:
        if line.startswith(("GROMACS version:", "Precision:", "GIT SHA1 hash:")):
            print(line)
    if not any(
        line.startswith("Precision:") and line.split()[-1] == "double"
        for line in version
    ):
        raise ValueError("This check requires a double-precision GROMACS build")

    call_args = write_gromacs_inputs(root, xyz, route, case, dx=dx)
    invoke(executable, root, "grompp", "-n", "index.ndx")
    invoke(
        executable,
        root,
        "mdrun",
        "-rerun",
        "all.gro",
        "-ntmpi",
        "1",
        "-ntomp",
        "1",
        "-pin",
        "off",
        "-nb",
        "cpu",
        *call_args,
    )
    for line in (root / "md.log").read_text().splitlines():
        if line.startswith("colvars: Initializing"):
            print(line)
    invoke(
        executable,
        root,
        "traj",
        "-f",
        "traj.trr",
        "-of",
        "f.xvg",
        "-fp",
        "-xvg",
        "none",
        stdin="0\n",
    )
    forces = read_rows(root / "f.xvg", len(xyz), xyz[0].size).reshape(xyz.shape)
    invoke(
        executable,
        root,
        "energy",
        "-o",
        "e.xvg",
        "-xvg",
        "none",
        "-dp",
        stdin="Potential\n0\n",
    )
    energy = read_rows(root / "e.xvg", len(xyz), 1)
    if route == "gromacs-plumed":
        for line in (root / "PLUMED.OUT").read_text().splitlines():
            if line.startswith(("PLUMED: Version:", "PLUMED: LibraryPath:")):
                print(line)
        # This coupling can deliver a force without adding the bias to Potential.
        print(f"GROMACS max |Potential| = {np.max(abs(energy)):.6g} kJ/mol")
        colvar = root / "COLVAR"
        np.testing.assert_equal(
            colvar.read_text().splitlines()[0].split(),
            ["#!", "FIELDS", "time", "b.bias"],
        )
        energy = read_rows(colvar, len(xyz), 1)
    return energy[:, 0], forces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=reference.CASES, default="distance")
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=["analytic"])
    parser.add_argument(
        "--gmx", type=Path, help="Path to a double-precision GROMACS executable"
    )
    args = parser.parse_args()
    if any(r.startswith("gromacs") for r in args.routes) and not args.gmx:
        parser.error("GROMACS routes require --gmx")
    xyz = reference.configurations(args.case)
    failures = []
    for route in args.routes:
        print(
            f"{route} | {len(xyz)} configurations | {args.case} | nm, kJ/mol, kJ/mol/nm",
            flush=True,
        )
        if route == "analytic":
            values = reference.analytic(xyz, args.case)
        elif route.startswith("openmm"):
            values = run_openmm(xyz, args.case, plumed=route == "openmm-plumed")
        else:
            with TemporaryDirectory() as tmp:
                values = run_gromacs(
                    Path(tmp), xyz, args.gmx.resolve(), route, args.case
                )
        try:
            reference.check(xyz, *values, args.case, report=True)
        except AssertionError as error:
            failures.append(f"{route}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
