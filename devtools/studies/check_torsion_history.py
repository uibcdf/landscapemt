"""Replay an alanine psi trace on GROMACS points with a PLUMED grid."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyunitwizard as puw

from landscapemt import bias

from ._quantities import read_values
from .check_bias_forces import DT_PS, invoke, read_rows, write_gromacs_inputs
from .check_bias_history import compare

PANEL = (
    Path(__file__).resolve().parents[2]
    / "docs/content/benchlab/molecular/alanine_dipeptide/panels.npz"
)
OPTS = dict(
    temperature="300 K",
    bias_factor=6,
    height="0.4 kJ/mol",
    pace=3,
    sigma="0.25 rad",
    kernel="plumed_stretched",
    periodic=True,
)
SCRIPT = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
p: TORSION ATOMS=1,2,3,4 NOPBC
m: METAD ARG=p SIGMA=0.25 TEMP=300 HEIGHT=0.4 PACE=3 BIASFACTOR=6 FILE=HILLS FMT=%24.16e GRID_MIN=-pi GRID_MAX=pi GRID_BIN=4096 CALC_RCT
w: REWEIGHT_METAD ARG=m.rbias TEMP=300
PRINT ARG=p,m.bias,m.rct,m.rbias,w STRIDE=1 FILE=COLVAR FMT=%24.16e
"""


def trace():
    with np.load(PANEL, allow_pickle=False) as data:
        idx = data["quartets"][1]
        xyz = read_values(data, "coordinates", "nm")[5, :80][:, idx]
        angles = read_values(data, "angles", "rad")[5, :80, 1]
    assert np.count_nonzero(np.abs(np.diff(angles)) > np.pi) == 2
    # Each point is its own GROMACS molecule. Keep the quartet whole on wrapping.
    return xyz - xyz.mean(axis=1, keepdims=True) + 1.0, puw.quantity(angles, "rad")


def check(executable, root):
    xyz, angles = trace()
    history = bias.well_tempered_history(angles, steps=np.arange(len(xyz)), **OPTS)
    weights = bias.torsion_log_weights(history, n_grid=4096)
    args = write_gromacs_inputs(root, xyz, "gromacs-plumed", "dihedral")
    (root / "plumed.dat").write_text(SCRIPT)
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
        *args,
    )
    theta, v, c, rbias, logw = read_rows(root / "COLVAR", len(xyz), 5).T
    time, centers, sigma, scaled, factor = np.loadtxt(root / "HILLS").T
    compare(theta, puw.get_value(angles, to_unit="rad"), 1e-10, "psi rad")
    compare(time, history.deposit_steps * DT_PS, 1e-10, "rerun time ps")
    compare(centers, theta[history.deposit_steps], 1e-10, "centers rad")
    np.testing.assert_allclose(sigma, 0.25)
    np.testing.assert_allclose(factor, 6)
    compare(
        scaled * (factor - 1) / factor,
        puw.get_value(history.heights, to_unit="kJ/mol"),
        1e-6,
        "heights kJ/mol",
    )
    before = puw.get_value(history.before, to_unit="kJ/mol")
    offset = puw.get_value(weights.offset, to_unit="kJ/mol")
    compare(v, before, 1e-5, "bias kJ/mol")
    # PLUMED writes updated rct but evaluates rbias with the previous offset.
    compare(
        c,
        puw.get_value(weights.offset_after, to_unit="kJ/mol"),
        1e-6,
        "c(t) after kJ/mol",
    )
    compare(v - rbias, offset, 1e-6, "c(t) before kJ/mol")
    assert np.max(np.abs(c - offset)) > 0.05
    compare(rbias, before - offset, 1e-5, "rbias kJ/mol")
    compare(logw, weights.log_weights, 1e-5, "log weights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", type=Path, required=True)
    with TemporaryDirectory() as tmp:
        check(parser.parse_args().gmx.resolve(), Path(tmp))
