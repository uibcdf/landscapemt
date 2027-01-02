"""Lazy MolSysMT descriptor extraction preserving units and source-structure mappings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record as _record_attribution
from .._private.arguments import digest_index_array
from .._private.smonitor import ArgumentError


@dataclass(frozen=True)
class DihedralTrajectory:
    """Periodic backbone dihedral angles extracted via MolSysMT with source provenance."""

    phi: Any
    psi: Any
    angles: Any
    structure_indices: np.ndarray
    period: tuple[Any, Any]
    metadata: dict[str, Any]


def _pair_quartets(phi, psi):
    """Join C-N-CA-C and N-CA-C-N on the same three atom indices."""
    partners = {tuple(q[:3]): q for q in psi}
    if len(partners) != len(psi) or len({tuple(q[1:]) for q in phi}) != len(phi):
        raise ArgumentError(
            extra={
                "argument": "selection",
                "requirement": "unambiguous backbone quartets",
            }
        )
    pairs = [(q, partners[key]) for q in phi if (key := tuple(q[1:])) in partners]
    if not pairs:
        raise ArgumentError(
            extra={
                "argument": "selection",
                "requirement": "at least one residue with both phi and psi",
            }
        )
    return pairs


@signal(tags=["equilibrium", "molsysmt"])
@arg_digest()
@dep_digest("molsysmt")
def extract_backbone_dihedrals(
    molecular_system: Any,
    *,
    selection: str = "all",
    structure_indices: Any = "all",
    residue_index: int | None = None,
    skip_digestion: bool = False,
) -> DihedralTrajectory:
    """Extract periodic backbone `(phi, psi)` dihedrals using MolSysMT.

    Parameters
    ----------
    molecular_system : MolSysMT-compatible molecular system or trajectory path
        Input structure or trajectory handled by MolSysMT.
    selection : str, default="all"
        Selection used by MolSysMT to find backbone atom quartets. Only
        complete pairs sharing the same N, CA and C are returned, in phi order.
    structure_indices : "all" or sequence of int, default="all"
        Structure indices to extract; preserved verbatim in `DihedralTrajectory.structure_indices`.
    residue_index : int, optional
        If provided, select a single dihedral residue column (0-indexed among extracted
        backbone `(phi, psi)` pairs) so `angles` has shape `(n_structures, 2)` ready for
        2D `free_energy_profile` / `basin_populations`.
    """
    import molsysmt as msm

    all_frames = isinstance(structure_indices, str) and structure_indices == "all"
    if not all_frames:
        if isinstance(structure_indices, (int, np.integer)):
            structure_indices = [structure_indices]
        structure_indices = digest_index_array(structure_indices, "structure_indices")

    phi, psi = msm.chemical_states.get_dihedral_quartets(
        molecular_system, selection=selection, phi=True, psi=True
    )
    pairs = _pair_quartets(phi, psi)
    n_dihedrals = len(pairs)
    if residue_index is not None:
        if not 0 <= residue_index < n_dihedrals:
            raise ArgumentError(
                extra={
                    "argument": "residue_index",
                    "requirement": f"a paired column in [0, {n_dihedrals})",
                }
            )
        pairs = [pairs[residue_index]]

    angles = msm.structure.get_dihedral_angles(
        molecular_system,
        dihedral_quartets=[q for pair in pairs for q in pair],
        structure_indices=structure_indices,
    )
    values = np.asarray(puw.get_value(angles, to_unit="radians"), dtype=np.float64)
    n_structures = values.shape[0]
    angles_arr = (
        values if len(pairs) == 1 else values.reshape(n_structures, len(pairs), 2)
    )

    if all_frames:
        src_idx = np.arange(n_structures, dtype=np.int64)
    else:
        src_idx = structure_indices
        if len(src_idx) != n_structures:
            raise ArgumentError(
                extra={
                    "argument": "structure_indices",
                    "requirement": "one returned structure per requested frame",
                }
            )

    angles_q = puw.quantity(angles_arr, "radians")
    per_1d = puw.quantity(np.array([-math.pi, math.pi], dtype=np.float64), "radians")

    msm_version = getattr(msm, "__version__", "unknown")
    attribution_payload = _record_attribution(
        "landscapemt.equilibrium.extract_backbone_dihedrals",
        (f"molsysmt:{msm_version}",),
    )

    return DihedralTrajectory(
        phi=puw.quantity(angles_arr[..., 0], "radians"),
        psi=puw.quantity(angles_arr[..., 1], "radians"),
        angles=angles_q,
        structure_indices=src_idx,
        period=(per_1d, per_1d),
        metadata={
            "selection": selection,
            "n_structures": int(n_structures),
            "n_dihedrals": int(n_dihedrals),
            "residue_index": residue_index,
            "dihedral_quartets": pairs,
            "molsysmt_version": msm_version,
            "attribution": attribution_payload,
        },
    )
