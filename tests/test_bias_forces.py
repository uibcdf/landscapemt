"""Fast regressions for the BenchLab restraint studies, without optional engines."""

from pathlib import Path

import numpy as np
import pytest
import pyunitwizard as puw


@pytest.fixture
def study(monkeypatch):
    # The study scripts live outside the installed LandscapeMT package.
    monkeypatch.syspath_prepend(
        Path(__file__).resolve().parents[1] / "devtools" / "studies"
    )
    import check_bias_forces

    return check_bias_forces


def test_fixed_distance_energies_and_cartesian_forces(study):
    xyz = study.reference.configurations()
    assert xyz.shape == (444, 2, 3)
    np.testing.assert_allclose(xyz[6:9, 1] - xyz[:3, 1], [[2, 0, 0]] * 3)
    np.testing.assert_allclose(xyz[9:12, 1] - xyz[3:6, 1], [[0, -2, 2]] * 3)
    energy, forces = study.reference.analytic(xyz)
    first = [
        [-50, 0, 0],
        [0, 0, 0],
        [50, 0, 0],
        [-24, 32, -30],
        [0, 0, 0],
        [24, -32, 30],
    ]
    np.testing.assert_allclose(energy[:12], [1.25, 0, 1.25] * 4, atol=1e-13, rtol=0)
    np.testing.assert_allclose(forces[:12, 0], first * 2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(forces[:12, 1], -np.array(first * 2), atol=1e-12, rtol=0)
    study.reference.check(xyz, energy, forces)


def test_plumed_uses_angstroms_under_a_different_unit_policy(study):
    with puw.context(standard_units=["pm", "fs", "kcal/mol"]):
        actions = study.plumed_input()
    assert "UNITS LENGTH=A ENERGY=kj/mol TIME=ps" in actions
    assert "RESTRAINT ARG=d AT=3 KAPPA=10\n" in actions


def test_gromacs_uses_one_restraint_per_route(study, tmp_path):
    assert study.gromacs_inputs(tmp_path, "gromacs") == []
    params = tmp_path / "grompp.mdp"
    native = params.read_text()
    assert "pull-coord1-dim = Y Y Y" in native
    assert "pull-coord1-init = 0.3\n" in native
    assert "pull-coord1-k = 1000\n" in native

    assert study.gromacs_inputs(tmp_path, "gromacs-colvars") == []
    assert "pull =" not in params.read_text()
    assert "colvars-active = yes" in params.read_text()
    colvars = (tmp_path / "cv.in").read_text()
    assert "width 0.1\n" in colvars and "forceConstant 10\n" in colvars

    args = study.gromacs_inputs(tmp_path, "gromacs-plumed")
    assert args == ["-plumed", "plumed.dat"]
    assert "pull =" not in params.read_text()
    assert "colvars-active" not in params.read_text()
    assert "PRINT ARG=b.bias STRIDE=1" in (tmp_path / "plumed.dat").read_text()


def test_reject_wrong_center_unit_and_reversed_force(study, monkeypatch):
    xyz = study.reference.configurations()
    with monkeypatch.context() as patch:
        # Misread 3 Å as 3 nm.
        patch.setitem(study.reference.CENTERS_NM, "distance", 3.0)
        wrong_unit = study.reference.analytic(xyz)
    with pytest.raises(AssertionError, match="energy"):
        study.reference.check(xyz, *wrong_unit)
    energy, forces = study.reference.analytic(xyz)
    with pytest.raises(AssertionError, match="force"):
        study.reference.check(xyz, energy, -forces)


def test_finite_difference_uses_the_supplied_energies(study):
    xyz = study.reference.configurations()
    energy, forces = study.reference.analytic(xyz)
    # The change passes the direct energy test but spoils the finest z derivative.
    energy[-1] += 0.5 * study.reference.ENERGY_ATOL
    with pytest.raises(AssertionError, match="force FD 1e-06 nm"):
        study.reference.check(xyz, energy, forces)


@pytest.mark.parametrize("times", [[0], [0, 0], [0.001, 0]])
def test_reject_missing_duplicate_or_reordered_rows(study, tmp_path, times):
    path = tmp_path / "COLVAR"
    np.savetxt(path, np.column_stack((times, np.ones(len(times)))))
    with pytest.raises(AssertionError, match="COLVAR"):
        study.read_rows(path, 2, 1)


def test_reject_nonfinite_force(study, tmp_path):
    path = tmp_path / "f.xvg"
    path.write_text("0.000 -50 0 0 50 0 nan\n")
    with pytest.raises(AssertionError, match="f.xvg"):
        study.read_rows(path, 1, 6)


def test_signed_difference_with_bends_rotations_and_images(study):
    ref = study.reference
    xyz = ref.configurations("difference")
    assert xyz.shape == (1760, 3, 3)
    np.testing.assert_allclose(np.linalg.det(ref.ROTATION), 1.0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(xyz[16:32, 1] - xyz[:16, 1], [[2, -2, 2]] * 16)
    energy, forces = ref.analytic(xyz, "difference")
    np.testing.assert_allclose(energy[:32], [5, 1.25, 0, 1.25] * 8, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        forces[0], [[100, 0, 0], [-100, 100, 0], [0, -100, 0]], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        forces[4], [[100, 0, 0], [-160, 80, 0], [60, -80, 0]], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(forces[8, 1], [-71.2, 38.4, 116], atol=1e-12, rtol=0)
    ref.check(xyz, energy, forces, "difference")


@pytest.mark.parametrize("retained_end", [0, 2])
def test_shared_atom_must_receive_both_contributions(study, retained_end):
    ref = study.reference
    xyz = ref.configurations("difference")
    energy, forces = ref.analytic(xyz, "difference")
    forces[:, 1] = -forces[:, retained_end]
    with pytest.raises(AssertionError, match="shared atom force"):
        ref.check(xyz, energy, forces, "difference")


def test_reversing_distance_order_changes_the_energy(study):
    ref = study.reference
    xyz = ref.configurations("difference")
    energy, forces = ref.analytic(xyz[:, ::-1], "difference")
    np.testing.assert_allclose(energy[0], 0, atol=1e-14)
    with pytest.raises(AssertionError, match="energy"):
        ref.check(xyz, energy, forces[:, ::-1], "difference")


def test_roundoff_in_transformation_is_detected_despite_force_balance(study):
    import check_gromacs_pull_dx as probe

    ref = study.reference
    xyz = ref.configurations("difference")
    energy, forces = ref.analytic(xyz, "difference")
    predicted = forces * probe.forward_slope(1e-9)
    np.testing.assert_allclose(predicted.sum(axis=1), 0, atol=1e-12)
    with pytest.raises(AssertionError, match="shared atom force.*force FD"):
        ref.check(xyz, energy, predicted, "difference")
    ref.check(xyz, energy, forces * probe.forward_slope(1e-4), "difference")


@pytest.mark.parametrize("end", [0, 2])
@pytest.mark.parametrize("x, reason", [(2.0, "zero distance"), (1.0, "half the box")])
def test_reject_undefined_arm_derivatives(study, end, x, reason):
    xyz = study.reference.difference_poses()[:1]
    xyz[0, end] = [x, 0, 0]
    with pytest.raises(ValueError, match=reason):
        study.reference.analytic(xyz, "difference")


def test_difference_inputs_apply_the_bias_only_to_the_signed_combination(
    study, tmp_path
):
    xyz = study.reference.difference_poses()[:1]
    study.write_gromacs_inputs(tmp_path, xyz, "gromacs", "difference", dx=0.125)
    native = (tmp_path / "grompp.mdp").read_text()
    assert "pull-coord1-k = 0\n" in native and "pull-coord2-k = 0\n" in native
    assert "pull-coord3-expression = x1-x2\n" in native
    assert "pull-coord3-dx = 0.125\n" in native
    assert "pull-coord3-init = 0.05\n" in native
    assert "pull-coord3-k = 1000\n" in native
    assert (tmp_path / "topol.top").read_text().endswith("Point 3\n")
    assert (tmp_path / "index.ndx").read_text().endswith("[ C ]\n3\n")
    assert int((tmp_path / "conf.gro").read_text().splitlines()[1]) == 3

    study.gromacs_inputs(tmp_path, "gromacs-colvars", "difference")
    colvars = (tmp_path / "cv.in").read_text()
    assert colvars.count("atomNumbers 2") == 2
    assert "componentCoeff 1\n" in colvars and "componentCoeff -1\n" in colvars
    assert "centers 0.05\n" in colvars

    with puw.context(standard_units=["pm", "fs", "kcal/mol"]):
        plumed = study.plumed_input("difference")
    assert "COMBINE ARG=d12,d23 COEFFICIENTS=1,-1 PERIODIC=NO" in plumed
    assert "RESTRAINT ARG=d AT=0.5 KAPPA=10\n" in plumed


def test_dihedral_across_branch_cut_rotations_and_images(study):
    ref = study.reference
    xyz = ref.configurations("dihedral")
    assert xyz.shape == (2044, 4, 3)
    energy, forces = ref.analytic(xyz, "dihedral")
    offsets = np.deg2rad([0, 2, 1, -1, 3, -39, 56])
    np.testing.assert_allclose(
        energy[:28], np.tile(50 * offsets**2, 4), atol=1e-10, rtol=0
    )
    ref.check(xyz, energy, forces, "dihedral")


def test_torsion_engine_inputs_use_their_own_angular_units(study, tmp_path):
    study.gromacs_inputs(tmp_path, "gromacs", "dihedral")
    native = (tmp_path / "grompp.mdp").read_text()
    assert "pull-coord1-geometry = dihedral\n" in native
    assert "pull-coord1-groups = 1 2 2 3 3 4\n" in native
    assert "pull-coord1-init = 179.0\n" in native
    assert "pull-coord1-k = 100.0\n" in native

    study.gromacs_inputs(tmp_path, "gromacs-colvars", "dihedral")
    colvars = (tmp_path / "cv.in").read_text()
    assert "centers 179.0\n" in colvars and "width 1.0\n" in colvars
    spring = float(colvars.split("forceConstant ")[1].split()[0])
    assert spring == pytest.approx(100 * (np.pi / 180) ** 2, rel=1e-10)

    plumed = study.plumed_input("dihedral")
    assert "TORSION ATOMS=1,2,3,4\n" in plumed and "KAPPA=100.0\n" in plumed
    assert float(plumed.split("AT=")[1].split()[0]) == pytest.approx(np.deg2rad(179))
