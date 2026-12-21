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
        MolSysMT selection passed to `molsysmt.structure.get_dihedral_angles`.
    structure_indices : "all" or sequence of int, default="all"
        Structure indices to extract; preserved verbatim in `DihedralTrajectory.structure_indices`.
    residue_index : int, optional
        If provided, select a single dihedral residue column (0-indexed among extracted
        backbone `(phi, psi)` pairs) so `angles` has shape `(n_structures, 2)` ready for
        2D `free_energy_profile` / `basin_populations`.
    """
    import molsysmt as msm

    phi_q, psi_q = msm.structure.get_dihedral_angles(
        molecular_system,
        selection=selection,
        structure_indices=structure_indices,
        phi=True,
        psi=True,
    )

    phi_rad = np.asarray(puw.get_value(phi_q, to_unit="radians"), dtype=np.float64)
    psi_rad = np.asarray(puw.get_value(psi_q, to_unit="radians"), dtype=np.float64)

    n_structures = phi_rad.shape[0]
    n_dihedrals = phi_rad.shape[1]

    if isinstance(structure_indices, str) and structure_indices == "all":
        src_idx = np.arange(n_structures, dtype=np.int64)
    else:
        src_idx = np.asarray(structure_indices, dtype=np.int64).ravel()

    if residue_index is not None:
        if residue_index >= n_dihedrals:
            raise ArgumentError(
                code="LMT-E001",
                extra={
                    "argument": "residue_index",
                    "requirement": f"an integer < {n_dihedrals}, got {residue_index}",
                },
            )
        phi_sel = phi_rad[:, residue_index]
        psi_sel = psi_rad[:, residue_index]
        angles_arr = np.column_stack([phi_sel, psi_sel])
        phi_out = puw.quantity(phi_sel, "radians")
        psi_out = puw.quantity(psi_sel, "radians")
    elif n_dihedrals == 1:
        angles_arr = np.column_stack([phi_rad[:, 0], psi_rad[:, 0]])
        phi_out = puw.quantity(phi_rad[:, 0], "radians")
        psi_out = puw.quantity(psi_rad[:, 0], "radians")
    else:
        angles_arr = np.stack([phi_rad, psi_rad], axis=-1)
        phi_out = puw.quantity(phi_rad, "radians")
        psi_out = puw.quantity(psi_rad, "radians")

    angles_q = puw.quantity(angles_arr, "radians")
    per_1d = puw.quantity(np.array([-math.pi, math.pi], dtype=np.float64), "radians")

    msm_version = getattr(msm, "__version__", "unknown")
    attribution_payload = _record_attribution(
        "landscapemt.equilibrium.extract_backbone_dihedrals",
        (f"molsysmt:{msm_version}",),
    )

    return DihedralTrajectory(
        phi=phi_out,
        psi=psi_out,
        angles=angles_q,
        structure_indices=src_idx,
        period=(per_1d, per_1d),
        metadata={
            "selection": selection,
            "n_structures": int(n_structures),
            "n_dihedrals": int(n_dihedrals),
            "residue_index": residue_index,
            "molsysmt_version": msm_version,
            "attribution": attribution_payload,
        },
    )
