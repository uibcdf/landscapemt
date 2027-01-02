"""Fixed BenchLab inputs and independent checks for the public bias evaluator."""

import numpy as np
import pyunitwizard as puw

import landscapemt as lmt

BOX_NM = 2.0
CENTERS_NM = {"distance": 0.30, "difference": 0.05}
SPRING = 1000.0  # kJ/mol/nm^2
ANGLE_DEG = 179.0
TORSION_SPRING = 100.0  # kJ/mol/rad^2
ANGLES = np.array([179, -179, 180, 178, -178, 140, -125])
# OpenMM Reference and double-precision GROMACS. The coarse difference
# includes truncation error, the finest one also sees the XVG precision.
RTOL = 1e-10
ENERGY_ATOL = 1e-9  # kJ/mol
FORCE_ATOL = 1e-7  # kJ/mol/nm
FD_ATOL = {1e-4: 5e-5, 1e-5: 2e-6, 1e-6: 3e-6}  # nm -> kJ/mol/nm
TORSION_FD_ATOL = {1e-4: 5e-4, 1e-5: 6e-6, 1e-6: 5e-6}


# Columns are the images of the original Cartesian basis under a proper rotation.
X = np.array([0.36, 0.48, -0.80])
Y = np.array([-0.352, 0.864, 0.36])
ROTATION = np.column_stack((X, Y, np.cross(X, Y)))


def pair_poses():
    poses = []
    for image in (0, 1):
        for direction, shift in [
            ([1, 0, 0], [1, 0, 0]),
            ([0.48, -0.64, 0.60], [0, -1, 1]),
        ]:
            for r in (0.25, 0.30, 0.35):
                delta = r * np.array(direction) + image * BOX_NM * np.array(shift)
                poses.append([[0.0, 0.0, 0.0], delta])
    return np.array(poses)


def difference_poses():
    """Place atoms 1 and 3 on the two arms, with the shared atom 2 at the origin."""
    poses = []
    for second_arm in ([0, 1, 0], [-0.6, 0.8, 0]):
        for d12, d23 in [(0.30, 0.35), (0.30, 0.30), (0.35, 0.30), (0.40, 0.30)]:
            poses.append([[d12, 0, 0], [0, 0, 0], d23 * np.array(second_arm)])
    return rotated_images(np.asarray(poses))


def dihedral_poses():
    """Outer arms have axial components so both inner derivatives include tilt."""
    poses = []
    for theta in np.deg2rad(ANGLES):
        last = [0.24, 0.27 * np.cos(theta), 0.27 * np.sin(theta)]
        poses.append([[0.07, 0.30, 0], [0, 0, 0], [0.35, 0, 0], last])
    return rotated_images(np.asarray(poses)).round(13)


def rotated_images(poses):
    poses = np.concatenate((poses, poses @ ROTATION.T))
    translated = poses.copy()
    translated[:, 1] += BOX_NM * np.array([1, -1, 1])
    return np.concatenate((poses, translated))


CASES = {
    "distance": pair_poses,
    "difference": difference_poses,
    "dihedral": dihedral_poses,
}


def configurations(case="distance"):
    """Unperturbed poses in nm, followed by blocks displaced by ±h per component."""
    centers = CASES[case]()
    blocks = [centers]
    components = centers[0].size
    for h in TORSION_FD_ATOL if case == "dihedral" else FD_ATOL:
        for component in np.eye(components).reshape(components, -1, 3):
            blocks.extend((centers - h * component, centers + h * component))
    return np.concatenate(blocks)


def minimum_image(delta):
    return (delta + BOX_NM / 2) % BOX_NM - BOX_NM / 2


def analytic(xyz, case="distance"):
    """Use the same public operation as the molecular cookbook."""
    angular = case == "dihedral"
    result = lmt.bias.harmonic_restraint(
        puw.quantity(xyz, "nm"),
        coordinate="distance_difference" if case == "difference" else case,
        atom_indices=list(range(xyz.shape[1])),
        center=puw.quantity(ANGLE_DEG, "deg")
        if angular
        else puw.quantity(CENTERS_NM[case], "nm"),
        stiffness=puw.quantity(TORSION_SPRING, "kJ/mol/rad**2")
        if angular
        else puw.quantity(SPRING, "kJ/mol/nm**2"),
        box_lengths=puw.quantity(BOX_NM, "nm"),
    )
    if angular:
        theta = puw.get_value(result.values, to_unit="radian")[: 4 * len(ANGLES)]
        delta = theta - np.deg2rad(np.tile(ANGLES, 4))
        np.testing.assert_allclose(np.sin(delta / 2), 0, atol=1e-12, rtol=0)
    return puw.get_value(result.energy, to_unit="kJ/mol"), puw.get_value(
        result.forces, to_unit="kJ/mol/nm"
    )


def check(xyz, energy, forces, case="distance", *, report=False):
    """Report every maximum before rejecting a route that exceeds any tolerance."""
    failures = []

    def compare(name, actual, expected, atol):
        np.testing.assert_equal(actual.shape, expected.shape, err_msg=name)
        error = abs(actual - expected)
        passed = np.all(error <= atol + RTOL * abs(expected))
        if not passed:
            failures.append(name)
        if report:
            index = np.unravel_index(error.argmax(), error.shape)
            status = "" if passed else " FAIL"
            print(
                f"  {name:<22} max abs {error[index]:.6g} at {tuple(map(int, index))}{status}"
            )

    reference_energy, reference_forces = analytic(xyz, case)
    compare("energy", energy, reference_energy, ENERGY_ATOL)
    compare("force", forces, reference_forces, FORCE_ATOL)
    net = forces.sum(axis=1)
    compare("net force", net, np.zeros_like(net), FORCE_ATOL)
    if case == "distance":
        delta = minimum_image(xyz[:, 1] - xyz[:, 0])
        axis = delta / np.linalg.norm(delta, axis=1)[:, None]
        transverse = np.cross(axis[:, None, :], forces)
        compare("transverse force", transverse, np.zeros_like(forces), FORCE_ATOL)
    elif case == "difference":
        compare("shared atom force", forces[:, 1], reference_forces[:, 1], FORCE_ATOL)
        # Compute torque about atom 2 in one consistent periodic image.
        arms = minimum_image(xyz[:, [0, 2]] - xyz[:, 1:2])
        torque = np.cross(arms, forces[:, [0, 2]]).sum(axis=1)
        compare("torque (kJ/mol)", torque, np.zeros_like(torque), ENERGY_ATOL)
    else:
        # Reconstruct one continuous chain before taking moments.
        bonds = minimum_image(np.diff(xyz, axis=1))
        torque = np.cross(np.cumsum(bonds, axis=1), forces[:, 1:]).sum(axis=1)
        compare("torque (kJ/mol)", torque, np.zeros_like(torque), ENERGY_ATOL)

    # The second half of each block differs only by an integer box translation.
    n_components = xyz.shape[1] * xyz.shape[2]
    tolerances = TORSION_FD_ATOL if case == "dihedral" else FD_ATOL
    blocks = energy.reshape(1 + 2 * n_components * len(tolerances), -1)
    count = blocks.shape[1]
    for label, values, atol in (
        ("energy", energy, ENERGY_ATOL),
        ("force", forces, FORCE_ATOL),
    ):
        images = values.reshape(len(blocks), 2, count // 2, *values.shape[1:])
        compare("periodic " + label, images[:, 1], images[:, 0], atol)

    if case in ("difference", "dihedral"):
        # Only the original poses and their images are rigid rotations.
        energies = energy[:count].reshape(2, 2, -1)
        vectors = forces[:count].reshape(2, 2, -1, xyz.shape[1], 3)
        compare("rotated energy", energies[:, 1], energies[:, 0], ENERGY_ATOL)
        compare("rotated force", vectors[:, 1], vectors[:, 0] @ ROTATION.T, FORCE_ATOL)

    pairs = blocks[1:].reshape(len(tolerances), n_components, 2, count)
    for (h, atol), pair in zip(tolerances.items(), pairs, strict=True):
        difference = (pair[:, 0] - pair[:, 1]).T / (2 * h)
        compare(
            f"force FD {h:g} nm",
            difference.reshape(xyz[:count].shape),
            forces[:count],
            atol,
        )
    if failures:
        raise AssertionError("Out of tolerance: " + ", ".join(failures))
