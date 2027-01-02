"""Assess delete-block uncertainty on a periodic discrete reference.

Use 32 independent sets at each combination of two spring strengths
and two repetition lengths. Hold the number of observations fixed.
No tuning of block count, mass criterion or overlap after fitting.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyunitwizard as puw
from scipy.constants import R
from scipy.stats import t

from landscapemt import InsufficientOverlapError, bias
from landscapemt import reweighting as rw


def trial(k, repeat, seed):
    angle = np.arange(-31, 32, 2) * np.pi / 32
    base = 1 + 0.6 * np.cos(2 * angle) + 0.2 * np.sin(angle)
    base /= base.sum()
    centers = np.arange(-3, 4, 2) * np.pi / 4
    tilt = (angle - centers[:, None] + np.pi) % (2 * np.pi) - np.pi
    masses = base * np.exp(-0.5 * k * tilt**2 / (R * 0.3))
    masses /= masses.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [np.repeat(rng.choice(angle, size=160 // repeat, p=p), repeat) for p in masses]
    )
    states = np.repeat(np.arange(4), 160)
    windows = bias.PeriodicUmbrellas(
        puw.quantity(centers, "rad"), puw.quantity(k, "kJ/mol/rad**2")
    )
    samples = rw.periodic_umbrella_samples(
        puw.quantity(x, "rad"),
        umbrellas=windows,
        temperature="300 K",
        state_indices=states,
        source_indices=np.column_stack((states, np.tile(np.arange(160), 4))),
    )
    truth = base[angle > 0].sum()
    row = dict(
        spring_kj_mol_rad2=k,
        repeat=repeat,
        seed=seed,
        truth=truth,
        estimate=None,
        se=None,
        overlap=None,
        covered=None,
    )
    try:
        fit = rw.mbar_jackknife(
            samples,
            observable=(x > 0).astype(float),
            unsampled_state=0,
            n_blocks=8,
            min_overlap=1e-6,
        )
    except InsufficientOverlapError:
        return row
    row.update(
        estimate=fit.mean,
        se=fit.standard_error,
        overlap=fit.overlaps.min(),
        covered=int(abs(fit.mean - truth) <= t.ppf(0.975, 7) * fit.standard_error),
    )
    return row


def main(output):
    with output.open("x", newline="") as f:
        writer = None
        for group, (k, repeat) in enumerate(((2, 1), (2, 8), (10, 1), (10, 8))):
            rows = [trial(k, repeat, 99000 + 100 * group + i) for i in range(32)]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            valid = [r for r in rows if r["covered"] is not None]
            print(
                k,
                repeat,
                len(valid),
                "covered",
                sum(r["covered"] for r in valid),
                "mean overlap, SE",
                [np.mean([r[key] for r in valid]) for key in ("overlap", "se")],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
