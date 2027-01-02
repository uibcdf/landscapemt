"""Read the saved ReplicaExchange 0.2 format without importing a simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import digest_index_array, digest_int
from .._private.smonitor import ArgumentError, UnitContractError
from .multistate import MultistateSamples


def _require(condition, argument, requirement):
    if not condition:
        raise ArgumentError(extra={"argument": argument, "requirement": requirement})


def _header(dataset, role):
    run_id = getattr(dataset, "UUID", None)
    _require(
        getattr(dataset, "Conventions", None) == "ReplicaExchange"
        and getattr(dataset, "ConventionVersion", None) == "0.2"
        and getattr(dataset, "DataUsedFor", None) == role
        and isinstance(run_id, str)
        and run_id.strip(),
        f"{role}_file",
        f"a ReplicaExchange 0.2 {role} file with a run UUID",
    )
    interval = digest_int(
        getattr(dataset, "CheckpointInterval", None), "CheckpointInterval", minimum=1
    )
    return run_id, interval


def _variable(dataset, name, dimensions, units=None):
    var = dataset.variables.get(name)
    _require(
        var is not None and var.dimensions == dimensions,
        name,
        f"the NetCDF dimensions {dimensions}",
    )
    if units is not None and getattr(var, "units", None) != units:
        raise UnitContractError(
            extra={"argument": name, "reason": f"expected NetCDF units {units!r}"}
        )
    return var


def _checkpoint_rows(checkpoint, header, n_replicas, n_steps):
    _require(
        _header(checkpoint, "checkpoint") == header,
        "checkpoint_file",
        "the same run UUID and checkpoint interval as the analysis file",
    )
    positions = _variable(
        checkpoint, "positions", ("iteration", "replica", "atom", "spatial"), "nm"
    )
    n_frames, replicas, atoms, spatial = positions.shape
    required = 1 + (n_steps - 1) // header[1]
    _require(
        n_frames >= required and replicas == n_replicas and atoms > 0 and spatial == 3,
        "positions",
        "a full checkpoint for each scheduled iteration and replica",
    )
    # A dimension may extend past the last written position. Check one
    # checkpoint at a time and leave molecular coordinates in the source file.
    for i in range(required):
        xyz = positions[i]
        _require(
            not np.ma.is_masked(xyz) and np.all(np.isfinite(xyz)),
            "positions",
            f"complete finite coordinates at checkpoint row {i}",
        )
    return np.repeat(np.arange(required), n_replicas)


@signal(tags=["reweighting"])
@arg_digest()
@dep_digest("netCDF4")
def read_openmmtools(
    analysis_file: str | Path,
    *,
    checkpoint_file: str | Path | None = None,
    skip_digestion: bool = False,
) -> MultistateSamples:
    """Read a single OpenMMTools multistate run from local NetCDF files.

    Return committed observations in iteration-major, replica-minor order,
    including iteration zero. Supplying a matching full checkpoint file
    restricts the observations to iterations with structures. In that case
    positions[structure_indices[i], source_indices[i, 0]] in the checkpoint
    identifies frame i. No coordinate arrays are retained or interpolated.

    Energies must be reduced (kT) with explicit evaluation flags. Preserve
    unevaluated entries for inspection and filter before a dense PyMBAR fit.
    """
    import netCDF4

    path = Path(analysis_file).resolve(strict=True)
    checkpoint_path = (
        None if checkpoint_file is None else Path(checkpoint_file).resolve(strict=True)
    )
    with netCDF4.Dataset(path, mode="r") as data:
        header = _header(data, "analysis")
        last = _variable(data, "last_iteration", ("scalar",))
        _require(
            last.shape == (1,), "last_iteration", "a single last committed iteration"
        )
        n_steps = int(digest_index_array(last[:], "last_iteration")[0]) + 1
        axes = ("iteration", "replica")
        assignments = _variable(data, "states", axes, "none")
        _require(
            n_steps <= assignments.shape[0],
            "last_iteration",
            "a committed iteration within the stored series",
        )
        replicas = assignments.shape[1]
        stride = 1
        structures = None
        if checkpoint_path is not None:
            stride = header[1]
            with netCDF4.Dataset(checkpoint_path, mode="r") as checkpoint:
                structures = _checkpoint_rows(checkpoint, header, replicas, n_steps)
        rows = slice(0, n_steps, stride)
        steps = np.arange(n_steps, step=stride)
        source = np.column_stack(
            (np.tile(np.arange(replicas), len(steps)), np.repeat(steps, replicas))
        )
        states = assignments[rows].ravel()
        energies = _variable(data, "energies", (*axes, "state"), "kT")
        mask = _variable(data, "neighborhoods", (*axes, "state"))
        # The reporter uses _FillValue=1 for this binary flag. A default
        # NetCDF masked read would hide every positive evaluation.
        mask.set_auto_mask(False)
        targets = None
        if "unsampled_energies" in data.variables:
            extra = _variable(data, "unsampled_energies", (*axes, "unsampled"), "kT")
            targets = extra[rows].reshape(-1, extra.shape[2]).T
        samples = MultistateSamples(
            energies[rows].reshape(-1, energies.shape[2]).T,
            states,
            source,
            evaluation_mask=mask[rows].reshape(-1, mask.shape[2]).T,
            unsampled_reduced_potentials=targets,
            structure_indices=structures,
            metadata={
                "format": "ReplicaExchange 0.2",
                "run_id": header[0],
                "analysis_file": str(path),
                "checkpoint_file": None
                if checkpoint_path is None
                else str(checkpoint_path),
                "checkpoint_interval": header[1],
                "last_iteration": n_steps - 1,
                "program": getattr(data, "program", None),
                "program_version": getattr(data, "programVersion", None),
                "netcdf4_version": netCDF4.__version__,
            },
        )
    samples.metadata["attribution"] = record(
        "landscapemt.reweighting.read_openmmtools", (f"netCDF4:{netCDF4.__version__}",)
    )
    return samples
