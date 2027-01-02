"""Small local ReplicaExchange archives. No simulation engine is required."""

import importlib.util
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

import landscapemt as lmt
from landscapemt.reweighting import multistate_weights, read_openmmtools


@pytest.fixture
def archives(tmp_path):
    if importlib.util.find_spec("netCDF4") is None:
        pytest.skip("optional netCDF4 reader")
    import netCDF4

    path = tmp_path / "analysis.nc"
    checkpoint = tmp_path / "structures.nc"
    for role, filename in (("analysis", path), ("checkpoint", checkpoint)):
        with netCDF4.Dataset(filename, "w") as data:
            data.setncatts(
                dict(
                    UUID="run-A",
                    DataUsedFor=role,
                    Conventions="ReplicaExchange",
                    ConventionVersion="0.2",
                    CheckpointInterval=2,
                    programVersion="test",
                )
            )
            for axis, n in (("scalar", 1), ("iteration", None), ("replica", 2)):
                data.createDimension(axis, n)
            axes = ("iteration", "replica")
            if role == "checkpoint":
                data.createDimension("atom", 1)
                data.createDimension("spatial", 3)
                pos = data.createVariable("positions", "f4", (*axes, "atom", "spatial"))
                pos.units = "nm"
                pos[:] = np.arange(18).reshape(3, 2, 1, 3)
                continue
            # Last good iteration is 5. Iteration 6 is an uncommitted tail.
            data.createVariable("last_iteration", "i8", ("scalar",))[:] = 5
            data.createDimension("state", 2)
            data.createDimension("unsampled", 1)
            states = data.createVariable("states", "i4", axes)
            states.units = "none"
            states[:] = [[0, 1], [1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [-1, -1]]
            u = data.createVariable("energies", "f8", (*axes, "state"))
            u.units = "kT"
            u[:6] = np.arange(24).reshape(6, 2, 2) / 10
            mask = data.createVariable(
                "neighborhoods", "i1", (*axes, "state"), fill_value=1
            )
            mask[:6] = 1
            targets = data.createVariable(
                "unsampled_energies", "f8", (*axes, "unsampled")
            )
            targets.units = "kT"
            targets[:6] = np.arange(12).reshape(6, 2, 1) / 20
    return path, checkpoint


def test_resume_committed_netcdf_files(archives, tmp_path):
    import shutil

    import netCDF4

    last = archives[0]
    first = tmp_path / "part.nc"
    shutil.copyfile(last, first)
    with netCDF4.Dataset(first, "r+") as f:
        f.variables["last_iteration"][:] = 2
    a = read_openmmtools(first)
    full = read_openmmtools(last)
    t = full.source_indices[:, 1]
    b = full.select(t >= 2)

    def join(x):
        return lmt.reweighting.join_multistate_segments(
            [a, x], stride=1, protocol="run A, original state order"
        )

    np.testing.assert_array_equal(join(b).source_indices, full.source_indices)
    np.testing.assert_array_equal(join(b).evaluation_mask, full.evaluation_mask)
    np.testing.assert_array_equal(
        join(full.select(t > 2)).reduced_potentials, full.reduced_potentials
    )
    for bad in (
        full.select(t >= 4),
        full.select(t >= 1),
        replace(b, metadata={**b.metadata, "run_id": "B"}),
        replace(b, reduced_potentials=b.reduced_potentials + 1),
        replace(b, state_indices=1 - b.state_indices),
    ):
        with pytest.raises(lmt.ArgumentError):
            join(bad)


def test_read_committed_energies_and_matching_checkpoint_rows(archives):
    path, checkpoint = archives
    full = read_openmmtools(str(path))
    assert full.reduced_potentials.shape == (2, 12)
    assert full.structure_indices is None
    assert full.metadata["last_iteration"] == 5
    assert full.metadata["run_id"] == "run-A"
    np.testing.assert_array_equal(full.source_indices[-1], [1, 5])
    with lmt.attribution():
        paired = read_openmmtools(path, checkpoint_file=checkpoint)
    assert paired.metadata["attribution"]["references"][0]["title"] == "netCDF4"
    assert paired.metadata["checkpoint_file"] == str(checkpoint)
    np.testing.assert_array_equal(
        paired.source_indices, [[0, 0], [1, 0], [0, 2], [1, 2], [0, 4], [1, 4]]
    )
    np.testing.assert_array_equal(paired.state_indices, [0, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(paired.structure_indices, [0, 0, 1, 1, 2, 2])
    np.testing.assert_allclose(
        paired.reduced_potentials,
        np.arange(24).reshape(6, 2, 2)[::2].reshape(-1, 2).T / 10,
    )
    np.testing.assert_allclose(
        paired.unsampled_reduced_potentials[0], np.array([0, 1, 4, 5, 8, 9]) / 20
    )
    assert paired.evaluation_mask.all()


@pytest.mark.skipif(
    importlib.util.find_spec("pymbar") is None, reason="optional PyMBAR"
)
def test_finite_placeholder_rejected_before_dense_fit(archives):
    import netCDF4

    path, _ = archives
    with netCDF4.Dataset(path, "r+") as data:
        data["neighborhoods"][2, 0, 0] = 0
    run = read_openmmtools(path)
    with pytest.raises(lmt.ArgumentError, match="evaluation_mask"):
        multistate_weights(run, unsampled_state=0)
    retained = run.select(run.evaluation_mask.all(axis=0))
    fit = multistate_weights(retained, unsampled_state=0)
    np.testing.assert_array_equal(fit.sample_counts, [6, 5])
    np.testing.assert_allclose(fit.weights.sum(), 1)
    assert (0, 2) not in map(tuple, fit.samples.source_indices)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("UUID", "other"),
        ("DataUsedFor", "analysis"),
        ("CheckpointInterval", 1),
        ("ConventionVersion", "0.1"),
        ("Conventions", "other"),
    ],
)
def test_mismatched_checkpoint_is_rejected(archives, field, value):
    import netCDF4

    path, checkpoint = archives
    with netCDF4.Dataset(checkpoint, "r+") as data:
        data.setncattr(field, value)
    with pytest.raises(lmt.ArgumentError, match="checkpoint_file"):
        read_openmmtools(path, checkpoint_file=checkpoint)


@pytest.mark.parametrize(
    ("index", "name", "wrong"),
    [
        (0, "energies", "kJ/mol"),
        (0, "unsampled_energies", "kcal/mol"),
        (1, "positions", "angstrom"),
    ],
)
def test_units_checked_before_use(archives, index, name, wrong):
    import netCDF4

    with netCDF4.Dataset(archives[index], "r+") as data:
        data[name].units = wrong
    with pytest.raises(lmt.UnitContractError, match=name):
        read_openmmtools(archives[0], checkpoint_file=archives[1])


@pytest.mark.parametrize(
    ("index", "name", "value"),
    [
        (0, "states", np.ma.masked),
        (0, "last_iteration", 9),
        (0, "neighborhoods", 2),
        (0, "energies", np.ma.masked),
        (0, "unsampled_energies", np.nan),
        (1, "positions", np.ma.masked),
        (1, "positions", np.inf),
    ],
)
def test_corrupt_or_missing_data(archives, index, name, value):
    import netCDF4

    with netCDF4.Dataset(archives[index], "r+") as data:
        data[name][0] = value
    with pytest.raises(lmt.ArgumentError):
        read_openmmtools(archives[0], checkpoint_file=archives[1])


def test_reader_has_no_runtime_engine_or_solver_dependency(archives):
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, landscapemt as lmt; "
            "lmt.reweighting.read_openmmtools(sys.argv[1],checkpoint_file=sys.argv[2]); "
            "assert not {'openmm','openmmtools','pymbar'} & sys.modules.keys()",
            *archives,
        ],
        check=True,
    )


def test_unavailable_parser_and_invalid_files_are_distinct(tmp_path, monkeypatch):
    with monkeypatch.context() as missing:
        missing.setattr(
            "depdigest.core.checker.is_installed", lambda name: name != "netCDF4"
        )
        with pytest.raises(lmt.LibraryNotFoundError, match="netCDF4"):
            read_openmmtools(tmp_path / "absent.nc")
    if importlib.util.find_spec("netCDF4") is not None:
        path = tmp_path / "wrong.nc"
        with pytest.raises(FileNotFoundError):
            read_openmmtools(path)
        path.write_bytes(b"invalid NetCDF")
        with pytest.raises(OSError):
            read_openmmtools(path)
