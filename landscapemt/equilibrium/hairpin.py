"""Reference-based descriptors of paired strands on a common site ordering."""

from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
import pyunitwizard as puw
from argdigest import arg_digest
from depdigest import dep_digest
from smonitor import signal

from .._ackredit import record
from .._private.arguments import _invalid, digest_index_array, digest_probability
from .._private.quantities import _magnitude


@dataclass(frozen=True, eq=False)
class HairpinFeatures:
    """RMSD, fraction of reference contacts and distance errors by registry.

    Columns of registry_error correspond to shifts -1, 0 and +1 along
    the caller's ordered second strand. Positive shifts match reference
    site j to observed site j+1. The native contact mask is in paired
    strand order. Ambiguous registries need a user-defined margin.
    """

    rmsd: Any
    contact_fraction: np.ndarray
    native_contacts: np.ndarray
    registry_error: Any
    structure_indices: np.ndarray
    metadata: dict


@dataclass(frozen=True, eq=False)
class HairpinAssignment:
    """Nearest reference and its descriptors for each original structure.

    Template indices are zero-based. Labels 0, 1, 2 and 3 denote extended,
    folded, possibly shifted and undecided, respectively.
    """

    structure_indices: np.ndarray
    template_indices: np.ndarray
    rmsd: Any
    contact_fraction: np.ndarray
    registry_error: Any
    labels: np.ndarray
    metadata: dict


@signal(tags=["equilibrium", "molsysmt"])
@arg_digest()
@dep_digest("molsysmt")
def hairpin_features(
    coordinates,
    *,
    native_coordinates,
    strand_pairs,
    contact_cutoff,
    structure_indices=None,
    skip_digestion: bool = False,
) -> HairpinFeatures:
    """Compare unwrapped structures against a single reference via MolSysMT.

    Provide positions (frames, sites, 3) and one native frame (sites, 3),
    in the same site order. Fit all supplied sites for the RMSD. Provide
    at least three ordered, disjoint pairs of zero-based indices, one
    site per strand per pair. Count all cross-strand distances within the
    cutoff in the native structure, using that cutoff again for retention.
    For each registry compare the full overlapping cross-strand distance
    map to the reference, omitting only out-of-range columns.
    """
    import molsysmt as msm

    xyz = _magnitude(coordinates, "coordinates", "nm")
    ref = _magnitude(native_coordinates, "native_coordinates", "nm")
    cutoff = _magnitude(contact_cutoff, "contact_cutoff", "nm")
    if (
        xyz.ndim != 3
        or xyz.shape[-1] != 3
        or not len(xyz)
        or ref.shape != xyz.shape[1:]
    ):
        _invalid("coordinates", "one or more frames matching the native site array")
    if cutoff.ndim or cutoff <= 0:
        _invalid("contact_cutoff", "a positive length")
    p = strand_pairs
    if (
        p.shape[1] != 2
        or len(p) < 3
        or np.unique(p).size != p.size
        or np.max(p) >= len(ref)
    ):
        _invalid(
            "strand_pairs",
            "at least three disjoint pairs in the supplied site ordering",
        )
    if structure_indices is None:
        structure_indices = np.arange(len(xyz))
    else:
        structure_indices = digest_index_array(structure_indices, "structure_indices")
    if len(structure_indices) != len(xyz) or np.unique(structure_indices).size != len(
        xyz
    ):
        _invalid("structure_indices", "one distinct original structure index per frame")
    coords = puw.quantity(np.concatenate((ref[None], xyz)), "nm")
    rmsd = msm.structure.get_least_rmsd(
        coords,
        selection="all",
        reference_selection="all",
        reference_structure_index=0,
        use_gpu=False,
    )
    dist = msm.structure.get_distances(
        coords,
        selection=p[:, 0].tolist(),
        selection_2=p[:, 1].tolist(),
        pbc=False,
        use_gpu=False,
    )
    d = _magnitude(dist, "distances", "nm")
    native = d[0] <= cutoff
    if not native.any():
        _invalid("contact_cutoff", "at least one native cross-strand contact")
    fraction = (d[1:, native] <= cutoff).mean(axis=1)
    errors = []
    for shift in (-1, 0, 1):
        j = np.arange(max(0, -shift), len(p) - max(shift, 0))
        delta = d[1:][:, :, j + shift] - d[0][:, j]
        errors.append(np.sqrt(np.mean(delta**2, axis=(1, 2))))
    return HairpinFeatures(
        puw.quantity(_magnitude(rmsd, "rmsd", "nm")[1:], "nm"),
        fraction,
        native,
        puw.quantity(np.column_stack(errors), "nm"),
        structure_indices,
        dict(
            strand_pairs=p,
            contact_cutoff=puw.quantity(cutoff, "nm"),
            shifts=(-1, 0, 1),
            attribution=record(
                "landscapemt.equilibrium.hairpin_features",
                (f"molsysmt:{version('molsysmt')}",),
            ),
        ),
    )


@signal(tags=["equilibrium", "molsysmt"])
@arg_digest()
@dep_digest("molsysmt")
def assign_hairpins(
    coordinates,
    *,
    templates,
    strand_pairs,
    contact_cutoff,
    folded_rmsd,
    extended_rmsd,
    registry_margin,
    folded_contacts,
    shifted_contacts,
    extended_contacts,
    structure_indices=None,
    skip_digestion: bool = False,
) -> HairpinAssignment:
    """Classify frames against the closest template by fitted RMSD.

    Supply templates as (models, sites, 3) in the observed site order.
    Equal RMSDs favor the first template. Folded assignments require
    native registry, sufficient contacts and low RMSD. A shifted map
    must beat the native error by the margin and retain enough contacts.
    Extended frames have high RMSD and few contacts. All thresholds
    are inclusive. Use positive length quantities for RMSDs and margin.
    """
    refs = _magnitude(templates, "templates", "nm")
    if refs.ndim != 3 or not len(refs):
        _invalid("templates", "one or more reference structures")
    low = _magnitude(folded_rmsd, "folded_rmsd", "nm")
    high = _magnitude(extended_rmsd, "extended_rmsd", "nm")
    margin = _magnitude(registry_margin, "registry_margin", "nm")
    if any(x.ndim for x in (low, high, margin)) or not (0 < low < high and margin > 0):
        _invalid(
            "folded_rmsd",
            "positive scalar thresholds with folded RMSD below extended RMSD",
        )
    folded = digest_probability(folded_contacts, "folded_contacts")
    shifted = digest_probability(shifted_contacts, "shifted_contacts")
    extended = digest_probability(extended_contacts, "extended_contacts")
    if not extended < shifted <= folded:
        _invalid(
            "shifted_contacts", "above the extended and at most the folded fraction"
        )
    profiles = [
        hairpin_features(
            coordinates,
            native_coordinates=puw.quantity(ref, "nm"),
            strand_pairs=strand_pairs,
            contact_cutoff=contact_cutoff,
            structure_indices=structure_indices,
        )
        for ref in refs
    ]
    distances = np.stack([_magnitude(p.rmsd, "rmsd", "nm") for p in profiles])
    nearest = distances.argmin(axis=0)
    selection = nearest, np.arange(len(nearest))
    rmsd = distances[selection]
    contacts = np.stack([p.contact_fraction for p in profiles])[selection]
    errors = np.stack(
        [_magnitude(p.registry_error, "registry_error", "nm") for p in profiles]
    )[selection]
    delta = errors[:, 1] - errors[:, [0, 2]].min(axis=1)
    labels = np.select(
        [
            (rmsd <= low) & (contacts >= folded) & (delta <= -margin),
            (contacts >= shifted) & (delta >= margin),
            (rmsd >= high) & (contacts <= extended),
        ],
        [1, 2, 0],
        default=3,
    )
    return HairpinAssignment(
        profiles[0].structure_indices,
        nearest,
        puw.quantity(rmsd, "nm"),
        contacts,
        puw.quantity(errors, "nm"),
        labels,
        dict(
            profiles[0].metadata,
            folded_rmsd=folded_rmsd,
            extended_rmsd=extended_rmsd,
            registry_margin=registry_margin,
            folded_contacts=folded,
            shifted_contacts=shifted,
            extended_contacts=extended,
            attribution=record(
                "landscapemt.equilibrium.assign_hairpins",
                (f"molsysmt:{version('molsysmt')}",),
            ),
        ),
    )
