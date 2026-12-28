"""Tests for LandscapeMT's MolSysSuite support-library integrations.

Covers SMonitor, ArgDigest, DepDigest, PyUnitWizard, and optional Ackredit.
"""

from __future__ import annotations

import subprocess
import sys

import ackredit
import pytest

import landscapemt as lmt
from landscapemt._private.smonitor import (
    CODES,
    SIGNALS,
    emit_catalog,
)
from landscapemt.benchlab import DoubleWell1D, Harmonic, integrate_langevin
from landscapemt.equilibrium import free_energy_profile


@pytest.mark.smoke
def test_smonitor_catalog_and_exceptions():
    assert "LMT-E001" in CODES
    assert "LMT-E002" in CODES
    assert "LMT-E010" in CODES
    assert "LMT-E020" in CODES
    assert "LMT-W010" in CODES
    assert "LMT-W020" in CODES
    assert "landscapemt.benchlab.integrate_langevin" in SIGNALS
    assert "landscapemt.equilibrium.free_energy_profile" in SIGNALS

    event = emit_catalog(
        "LMT-W010",
        source="tests.smonitor",
        n_undersampled=2,
        n_total=10,
        min_count=5,
    )
    assert event["code"] == "LMT-W010"

    assert issubclass(lmt.ArgumentError, (lmt.LandscapeMTError, ValueError))
    assert issubclass(lmt.UnitContractError, (lmt.LandscapeMTError, TypeError))
    assert issubclass(lmt.NumericalDivergenceError, (lmt.LandscapeMTError, ValueError))
    assert issubclass(lmt.LibraryNotFoundError, (lmt.LandscapeMTError, ImportError))


@pytest.mark.smoke
def test_argdigest_contracts_and_unknown_keywords():
    pot = Harmonic([0.0], [1.0])

    # Unknown keyword rejected as TypeError (ArgDigest 0.17.1 UnknownArgumentError)
    with pytest.raises(TypeError):
        integrate_langevin(
            pot,
            [0.0],
            n_steps=10,
            dt=0.01,
            damping=1.0,
            kT=1.0,
            nonexistent_keyword=True,
        )

    # Invalid argument values caught by LandscapeMT's ArgDigest registry
    with pytest.raises(lmt.ArgumentError):
        integrate_langevin(pot, [0.0], n_steps=-5, dt=0.01, damping=1.0, kT=1.0)

    with pytest.raises(lmt.ArgumentError):
        integrate_langevin(
            pot, [0.0], n_steps=10, dt=0.01, damping=1.0, kT=1.0, save_every=0
        )

    with pytest.raises(lmt.ArgumentError):
        integrate_langevin(
            pot, [0.0], n_steps=10, dt=0.01, damping=1.0, kT=1.0, include_initial="yes"
        )

    # skip_digestion=True bypasses ArgDigest cleanly
    res = integrate_langevin(
        pot,
        [0.0],
        n_steps=5,
        dt=0.01,
        damping=1.0,
        kT=1.0,
        skip_digestion=True,
    )
    assert res.n_frames == 6


def test_depdigest_installation_channels():
    dependencies = lmt.dependency_info(format="dict")["dependencies"]
    routes = {entry["library"]: entry["install"] for entry in dependencies}
    for name in (
        "pyunitwizard",
        "argdigest",
        "smonitor",
        "depdigest",
        "ackredit",
        "molsysmt",
    ):
        assert routes[name]["conda"] == f"conda install -c uibcdf {name}"
        assert routes[name]["pypi"] is None
    for name in ("openmm", "pymbar"):
        assert routes[name]["conda"] == f"conda install -c conda-forge {name}"


@pytest.mark.smoke
def test_depdigest_info_and_lazy_import_isolation():
    payload = lmt.dependency_info(format="dict")
    assert payload["schema"] == {"name": "depdigest.get_info", "version": "1.0"}
    libs = {entry["library"]: entry for entry in payload["dependencies"]}
    for hard in (
        "numpy",
        "scipy",
        "pyunitwizard",
        "argdigest",
        "smonitor",
        "depdigest",
    ):
        assert hard in libs
        assert libs[hard]["type"] == "hard"
    for soft in ("ackredit", "molsysmt", "openmm", "pymbar"):
        assert soft in libs
        assert libs[soft]["type"] == "soft"

    # Fresh process must not eagerly import optional heavy/attribution providers.
    code = (
        "import sys, landscapemt; "
        "assert 'ackredit' not in sys.modules; "
        "assert 'molsysmt' not in sys.modules; "
        "assert 'openmm' not in sys.modules; "
        "assert 'pymbar' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.smoke
def test_pyunitwizard_policy_preserved_on_import():
    """Importing landscapemt must never overwrite an existing application unit policy."""
    code = (
        "import pyunitwizard as puw; "
        "puw.configure.set_default_form('pint'); "
        "puw.configure.set_default_parser('pint'); "
        "puw.configure.set_standard_units(['angstrom', 'fs', 'K', 'kcal/mol'], provenance='app'); "
        "import landscapemt; "
        "stds = set(puw.configure.get_standard_units().keys()); "
        "assert 'angstrom' in stds and 'fs' in stds and 'kcal/mol' in stds; "
        "assert 'nm' not in stds"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_ackredit_real_provider_reuse_absence_and_failure(monkeypatch):
    pot = DoubleWell1D(barrier=2.0, x0=1.0, asymmetry=0.2)

    # 1. Real provider inside enclosing application session + reused references across two calls.
    with ackredit.session("test_workflow"):
        with lmt.attribution():
            r1 = integrate_langevin(
                pot,
                [0.0],
                n_steps=200,
                dt=0.02,
                damping=1.0,
                kT=1.0,
                integrator="baoab",
                seed=1,
            )
            r2 = integrate_langevin(
                pot,
                [0.0],
                n_steps=200,
                dt=0.02,
                damping=1.0,
                kT=1.0,
                integrator="baoab",
                seed=2,
            )
            prof = free_energy_profile(r1.positions, bins=10, kT=1.0, uncertainty=None)
        workflow_attr = ackredit.get_attribution().to_dict()

    for res in (r1, r2):
        attr = res.metadata["attribution"]
        assert attr["producer"] == "LandscapeMT"
        assert "ackredit" in attr
        saved = ackredit.Attribution.from_dict(attr["ackredit"])
        bib = saved.report(format="bibtex")
        assert "10.1063/1.4802990" in bib

    prof_saved = ackredit.Attribution.from_dict(
        prof.metadata["attribution"]["ackredit"]
    )
    assert "10.1021/acs.jctc.0c00077" in prof_saved.report(format="bibtex")
    # Enclosing session captured both references.
    wf_ids = {item["id"] for item in workflow_attr["items"]}
    assert "doi:10.1063/1.4802990" in wf_ids
    assert "doi:10.1021/acs.jctc.0c00077" in wf_ids

    # 2. Genuine absence preserves scientific result and offline bibliography.
    monkeypatch.setattr("landscapemt._ackredit.is_installed", lambda name: False)
    with lmt.attribution():
        r_absent = integrate_langevin(
            pot,
            [0.0],
            n_steps=50,
            dt=0.02,
            damping=1.0,
            kT=1.0,
            integrator="gjf",
            seed=3,
        )
    assert r_absent.n_frames == 51
    assert "ackredit" not in r_absent.metadata["attribution"]
    assert any(
        ref["doi"] == "10.1080/00268976.2012.760055"
        for ref in r_absent.metadata["attribution"]["references"]
    )

    # 3. Provider failure emits LMT-W020 without losing the completed scientific result.
    emitted: list[str] = []
    monkeypatch.setattr("landscapemt._ackredit.is_installed", lambda name: True)

    def _boom(_name):
        raise RuntimeError("simulated ackredit failure")

    monkeypatch.setattr("landscapemt._ackredit.import_module", _boom)
    monkeypatch.setattr(
        "landscapemt._ackredit.emit_catalog",
        lambda code, **kwargs: emitted.append(code),
    )
    with lmt.attribution():
        r_fail = integrate_langevin(
            pot,
            [0.0],
            n_steps=50,
            dt=0.02,
            damping=1.0,
            kT=1.0,
            integrator="obabo",
            seed=4,
        )
    assert r_fail.n_frames == 51
    assert "LMT-W020" in emitted
    assert "ackredit" not in r_fail.metadata["attribution"]
    assert len(r_fail.metadata["attribution"]["references"]) == 1
