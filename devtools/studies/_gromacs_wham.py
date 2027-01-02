"""Provide GROMACS with matching pull metadata for the BenchLab double well."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import R

if __package__:
    from ._gromacs_points import PULL, invoke, write_points
else:
    from _gromacs_points import PULL, invoke, write_points

# grompp only constructs TPR headers. No trajectories are generated here.
COORDINATES = """Two points
2
    1REF      X    1   1.000   1.000   1.000
    2REF      X    2   3.000   1.000   1.000
10.0 10.0 10.0
"""
RESTRAINT = (
    """integrator = md
nsteps = 1
dt = 0.001
verlet-buffer-tolerance = -1
rlist = 1.2
"""
    + PULL
)


def run_gromacs(executable, windows, centers, stiffness, grids):
    """Map q to d = (q+2) nm, translating the full [-2, 2] grid."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_points(folder, 2)
        (folder / "conf.gro").write_text(COORDINATES)
        tprs, pulls = [], []
        for i, (center, x) in enumerate(zip(centers, windows, strict=True)):
            tprs.append(f"w{i}.tpr")
            pulls.append(f"x{i}.xvg")
            (folder / "window.mdp").write_text(
                RESTRAINT.format(
                    axes="Y N N", center=center + 2, spring=stiffness * 300 * R / 1000
                )
            )
            invoke(
                executable,
                folder,
                "grompp",
                "-f",
                "window.mdp",
                "-c",
                "conf.gro",
                "-p",
                "topol.top",
                "-n",
                "index.ndx",
                "-o",
                tprs[-1],
            )
            np.savetxt(folder / pulls[-1], np.column_stack([np.arange(len(x)), x + 2]))
        (folder / "tpr.dat").write_text("\n".join(tprs) + "\n")
        (folder / "pull.dat").write_text("\n".join(pulls) + "\n")
        for n in grids:
            invoke(
                executable,
                folder,
                "wham",
                "-it",
                "tpr.dat",
                "-ix",
                "pull.dat",
                "-min",
                "0",
                "-max",
                "4",
                "-bins",
                str(n),
                "-b",
                "0",
                "-temp",
                "300",
                "-tol",
                "1e-8",
                "-nolog",
                "-xvg",
                "none",
                "-o",
                f"profile{n}.xvg",
                "-hist",
                f"hist{n}.xvg",
            )
            centers_nm, raw = np.loadtxt(folder / f"profile{n}.xvg", unpack=True)
            hist = np.loadtxt(folder / f"hist{n}.xvg")[:, 1:]
            np.testing.assert_allclose(
                centers_nm, (np.arange(n) + 0.5) * 4 / n, atol=1e-6, rtol=0
            )
            for j, x in enumerate(windows):
                counts = np.histogram(x, bins=n, range=(-2, 2))[0]
                np.testing.assert_array_equal(hist[:, j], counts)
            assert np.all(raw >= 0) and raw.sum() > 0
            yield n, raw / raw.sum()
