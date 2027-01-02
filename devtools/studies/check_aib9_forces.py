"""Compare forces at fixed Aib9 coordinates with GROMACS and OpenMM.

Use the Reference platform and a common PME grid to check the imported
topology and switching rule independently of dynamics and constraints.
"""

import argparse
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm as mm
from openmm import unit as u

from ._gromacs_points import invoke
from ._quantities import put
from .check_aib9_openmm import ENERGY, build, inputs


def write_snapshots(top, xyz, boxes, path):
    # Fixed precision so the conversion round-trips the single-precision source.
    with path.open("w") as stream:
        for idx, (x, box) in enumerate(zip(xyz, boxes, strict=True)):
            stream.write(f"Aib9 t= {idx * 0.002:.3f}\n{len(x)}\n")
            for k, (label, pos) in enumerate(zip(top, x, strict=True), 1):
                stream.write(
                    f"{label}{k:5d}" + "".join(f"{a:14.9f}" for a in pos) + "\n"
                )
            stream.write(" ".join(f"{v:.9f}" for v in box.diagonal()) + "\n")


def names(w):
    names = []
    for file, repeats in [("PROA.itp", 1), ("TIP3.itp", 1540)]:
        lines = (w / file).read_text().split("[ atoms ]")[1].split("[")[0].splitlines()
        for j in range(repeats):
            for line in lines:
                a = line.split(";")[0].split()
                if a:
                    number = int(a[2]) if repeats == 1 else 10 + j
                    names.append(f"{number:5d}{a[3]:<5}{a[4]:>5}")
    return names


def rerun(gmx, w, model, xyz, boxes, *, neutral=False):
    d = w / ("no_charges" if neutral else model)
    d.mkdir()
    for f in ["PROA.itp", "TIP3.itp", "forcefield.itp", "topol.top"]:
        (d / f).write_bytes((w / f).read_bytes())
    if neutral:
        for name in ("PROA.itp", "TIP3.itp"):
            path = d / name
            before, rest = path.read_text().split("[ atoms ]")
            atoms, after = rest.split("[", 1)
            rows = []
            for line in atoms.splitlines():
                terms = line.split(";")[0].split()
                if terms:
                    terms[6] = "0"
                    rows.append(" ".join(terms))
            path.write_text(before + "[ atoms ]\n" + "\n".join(rows) + "\n[" + after)
    write_snapshots(names(w), xyz, boxes, d / "input.gro")
    text = f"""integrator = md
dt = 0.002
nsteps = 0
nstxout = 1
nstfout = 1
nstenergy = 1
nstcalcenergy = 1
comm-mode = none
constraints = h-bonds
continuation = yes
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.2
rcoulomb = 1.2
coulombtype = {"Cut-off" if neutral else "PME"}
pme-order = 5
fourier-nx = 56
fourier-ny = 56
fourier-nz = 56
ewald-rtol = {math.erfc(3.6)}
vdwtype = Cut-off
vdw-modifier = {model}
rvdw-switch = 1.0
rvdw = 1.2
DispCorr = no
"""
    (d / "grompp.mdp").write_text(text)
    invoke(gmx, d, "grompp", "-c", "input.gro")
    invoke(
        gmx,
        d,
        "mdrun",
        "-rerun",
        "input.gro",
        "-ntmpi",
        "1",
        "-ntomp",
        "1",
        "-pin",
        "off",
        "-nb",
        "cpu",
        "-pme",
        "cpu",
    )
    invoke(
        gmx,
        d,
        "energy",
        "-o",
        "e.xvg",
        "-dp",
        stdin=" ".join(str(i) for i in range(1, 11 if neutral else 12)) + "\n0\n",
    )
    invoke(
        gmx,
        d,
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
    legends = re.findall(r'legend "([^"]+)"', (d / "e.xvg").read_text())
    columns = [legends.index(label) + 1 for label in ("Potential", "CMAP Dih.")]
    energies = np.loadtxt(d / "e.xvg", comments=["#", "@"])
    forces = np.loadtxt(d / "f.xvg")
    np.testing.assert_allclose(energies[:, 0], [0, 0.002])
    np.testing.assert_allclose(forces[:, 0], energies[:, 0])
    return energies[:, columns], forces[:, 1:].reshape(xyz.shape)


def static(work, model, xyz, boxes, *, neutral=False):
    system = build(work, boxes[0], potential_switch=model == "Potential-switch")
    nb = system.getForce(0)
    if neutral:
        for k in range(nb.getNumParticles()):
            q, sigma, eps = nb.getParticleParameters(k)
            nb.setParticleParameters(k, 0 * q, sigma, eps)
        for k in range(nb.getNumExceptions()):
            i, j, qq, sigma, eps = nb.getExceptionParameters(k)
            nb.setExceptionParameters(k, i, j, 0 * qq, sigma, eps)
        nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    else:
        nb.setPMEParameters(3.0 / u.nanometer, 56, 56, 56)
    for f in system.getForces():
        if isinstance(f, mm.CMAPTorsionForce):
            f.setForceGroup(1)
    ctx = mm.Context(
        system,
        mm.VerletIntegrator(2 * u.femtosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    energies, forces = [], []
    for pos, box in zip(xyz, boxes, strict=True):
        ctx.setPeriodicBoxVectors(*(box * u.nanometer))
        ctx.setPositions(pos * u.nanometer)
        state = ctx.getState(energy=True, forces=True)
        cmap = ctx.getState(energy=True, groups={1}).getPotentialEnergy()
        energies.append(
            [
                state.getPotentialEnergy().value_in_unit(ENERGY),
                cmap.value_in_unit(ENERGY),
            ]
        )
        forces.append(state.getForces(asNumpy=True).value_in_unit(ENERGY / u.nanometer))
    return np.array(energies), np.stack(forces)


def compare(work, gmx, output):
    xyz, boxes, _ = inputs(work)
    models = ["Force-switch", "Potential-switch", "Force-switch without charges"]
    version = invoke(gmx, work, "--version")
    versions = [mm.__version__, re.search(r"GROMACS version:\s+(\S+)", version)[1]]
    data = dict(
        frames=[717, 3092],
        engines=["OpenMM Reference", "GROMACS"],
        versions=versions,
        models=models,
        terms=["Potential", "CMAP"],
    )
    energies, forces = [], []
    print(versions, flush=True)
    for label in models:
        neutral = label == models[-1]
        args = work, label.split()[0], xyz, boxes
        eg, fg = rerun(gmx, *args, neutral=neutral)
        eo, fo = static(*args, neutral=neutral)
        energies.append([eo, eg])
        forces.append([fo, fg])
        print(
            label,
            "energy differences (GROMACS - OpenMM)",
            eg - eo,
            "RMS and max force component",
            np.sqrt(np.mean((fo - fg) ** 2, axis=(1, 2))),
            np.max(abs(fo - fg), axis=(1, 2)),
            flush=True,
        )
    put(data, "energies", np.stack(energies), "kJ/mol")
    put(data, "forces", np.stack(forces), "kJ/mol/nm")
    with output.open("xb") as stream:
        np.savez_compressed(stream, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", default="gmx")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    with TemporaryDirectory() as folder:
        compare(Path(folder), options.gmx, options.output)
