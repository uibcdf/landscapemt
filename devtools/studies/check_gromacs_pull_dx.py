"""Check whether grompp preserves the transformation derivative step in a TPR."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import check_bias_forces as study
else:
    import check_bias_forces as study

# For equal distances of 0.30 nm, s = 0 and F1x = -k(s - s0) = 50 kJ/mol/nm.
XYZ = np.array([[[0.30, 0, 0], [0, 0, 0], [0, 0.30, 0]]])
STEPS = (1e-9, 1e-4, 0.125)


def forward_slope(dx):
    """Floating-point slope of x1 - x2 at x1 = x2 = 0.30 nm."""
    return ((0.30 + dx) - 0.30) / dx


def check(executable):
    tprs = set()
    inaccurate = []
    for dx in STEPS:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            energy, forces = study.run_gromacs(
                root, XYZ, executable, "gromacs", "difference", dx=dx
            )
            options = (root / "mdout.mdp").read_text().splitlines()
            recorded = [
                line.split("=")[1]
                for line in options
                if line.startswith("pull-coord3-dx ")
            ]
            np.testing.assert_equal(list(map(float, recorded)), [dx])
            tprs.add((root / "topol.tpr").read_bytes())
        np.testing.assert_allclose(energy, [1.25], atol=1e-9, rtol=0)
        force = forces[0, 0, 0]
        predicted = 50.0 * forward_slope(dx)
        print(
            f"dx {dx:g} nm | F1x {force:.14g} | forward difference {predicted:.14g} kJ/mol/nm"
        )
        if dx != STEPS[0] and abs(force - 50.0) > study.reference.FORCE_ATOL:
            inaccurate.append(dx)
    print(f"Distinct TPR files: {len(tprs)} for {len(STEPS)} requested steps")

    # Both lengths stay in [0.25, 0.50) nm, where binary64 spacing is
    # constant. Test the default-step prediction without correcting any force.
    xyz = study.reference.configurations("difference")
    with TemporaryDirectory() as tmp:
        _, measured = study.run_gromacs(
            Path(tmp), xyz, executable, "gromacs", "difference", dx=1e-4
        )
    _, exact = study.reference.analytic(xyz, "difference")
    residual = abs(measured - forward_slope(STEPS[0]) * exact)
    print(
        f"Max force residual against default-step prediction {residual.max():.6g} kJ/mol/nm"
    )
    if len(tprs) != len(STEPS) or inaccurate:
        raise AssertionError(
            f"Check pull-coord3-dx persistence. Inaccurate nondefault steps in nm: {inaccurate}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--gmx", type=Path, help="Path to a double-precision GROMACS executable"
    )
    mode.add_argument(
        "--inputs", type=Path, help="Write minimal inputs to a new directory and exit"
    )
    args = parser.parse_args()
    if args.inputs:
        args.inputs.mkdir()
        study.write_gromacs_inputs(args.inputs, XYZ, "gromacs", "difference")
    else:
        try:
            check(args.gmx.resolve())
        except AssertionError as error:
            raise SystemExit(str(error)) from error
