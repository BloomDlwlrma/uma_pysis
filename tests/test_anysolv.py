"""Acceptance tests for the AnySolv solvation correction (molSimplify_CatSD #15, #16, #24).

Seam: ``_uma_pysis_factory(**calc_config)`` -> get_energy / get_forces / get_hessian
(coords flat in Bohr; results in Hartree, Hartree/Bohr, Hartree/Bohr^2).

Real models, real molecules, no mocks, no skips. Every environment variable below is
required; a missing one is a collection error.

No numeric tolerance and no nearest-reference comparison is used. This file holds
structural checks only:
  * the solvation correction entry point ``delta_anysolv`` is called exactly once
    per calculator method call (no double application through two calls);
  * the requested dtype reaches AnySolv;
  * checkpoint validation and error paths (no silent fallback).

Known limit: a correction that is evaluated once but added twice inside one method
cannot be seen by call counting. Value-level accuracy is covered by the Validation
Band runs in molSimplify_CatSD, not here.
"""

import importlib
import inspect
import os
import sys

from pathlib import Path

import anysolv
import numpy as np
import pytest
import torch
from ase.io import read as ase_read
from pysisyphus.constants import ANG2BOHR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

uma_module = importlib.import_module("uma_pysis.uma_pysis")
correction_module = importlib.import_module("uma_pysis.anysolv_correction")

# ---------------------------------------------------------------------------
# Required inputs
# ---------------------------------------------------------------------------
WEIGHTS = os.environ["UMA_WEIGHTS_FILE"]
XTB_CMD = os.environ["XTB_CMD"]
MOE_CKPT = os.environ["ANYSOLV_MOE_CHECKPOINT"]
SOLVENT = os.environ["ANYSOLV_SOLVENT"]
STRUCTURE_PATHS = [p for p in os.environ["ANYSOLV_STRUCTURES"].split(os.pathsep) if p]
CHARGE = int(os.environ["ANYSOLV_CHARGE"])
SPIN = int(os.environ["ANYSOLV_SPIN"])

if not STRUCTURE_PATHS:
    raise ValueError("ANYSOLV_STRUCTURES lists no xyz file")
if not (os.path.isabs(MOE_CKPT) and os.path.isfile(MOE_CKPT)):
    raise FileNotFoundError(f"ANYSOLV_MOE_CHECKPOINT must be an absolute .pt path: {MOE_CKPT}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINTS = {"compact": "model_compact", "moe": MOE_CKPT}
DTYPES = {"float32": torch.float32, "float64": torch.float64}


def _load_structure(path):
    atoms = ase_read(path)
    coords = (atoms.get_positions() * ANG2BOHR).reshape(-1)
    return list(atoms.get_chemical_symbols()), atoms.get_atomic_numbers(), coords


STRUCTURES = [_load_structure(p) for p in STRUCTURE_PATHS]
NAMES = [f"{i}_{Path(p).stem}" for i, p in enumerate(STRUCTURE_PATHS)]
IDS = range(len(STRUCTURES))
SMALLEST = min(IDS, key=lambda i: len(STRUCTURES[i][0]))


def _base_config(solvent="none", **extra):
    return dict(
        weights_file=WEIGHTS,
        xtb_cmd=XTB_CMD,
        charge=CHARGE,
        spin=SPIN,
        device=DEVICE,
        hessian_calc_mode="Analytical",
        solvent=solvent,
        **extra,
    )


# ---------------------------------------------------------------------------
# Structural checks: correction applied exactly once per method call
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ckpt", CHECKPOINTS)
@pytest.mark.parametrize("index", IDS, ids=NAMES)
def test_delta_anysolv_called_once_per_method(index, ckpt, monkeypatch):
    """get_energy, get_forces and get_hessian each call delta_anysolv once."""
    calls = []
    real = correction_module.delta_anysolv

    def recorder(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(correction_module, "delta_anysolv", recorder)
    elem, _, coords = STRUCTURES[index]
    calc = uma_module._uma_pysis_factory(
        **_base_config(SOLVENT, solvent_model="anysolv", anysolv_checkpoint=CHECKPOINTS[ckpt])
    )
    for method in (calc.get_energy, calc.get_forces, calc.get_hessian):
        calls.clear()
        method(elem, coords.copy())
        assert len(calls) == 1, f"{method.__name__} called delta_anysolv {len(calls)} times"


@pytest.mark.parametrize("requested", [None, "float32", "float64"])
def test_requested_dtype_reaches_anysolv(requested, monkeypatch):
    """Pass-through recorder: the real AnySolv runs; only the requested dtype is noted."""
    real = anysolv.predict_solvation_energy
    signature = inspect.signature(real)
    seen = []

    def recorder(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        seen.append(bound.arguments["dtype"])
        return real(*args, **kwargs)

    monkeypatch.setattr(anysolv, "predict_solvation_energy", recorder)
    extra = {} if requested is None else {"anysolv_dtype": requested}
    elem, _, coords = STRUCTURES[SMALLEST]
    calc = uma_module._uma_pysis_factory(
        **_base_config(SOLVENT, solvent_model="anysolv", anysolv_checkpoint="model_compact", **extra)
    )
    for method in (calc.get_energy, calc.get_forces, calc.get_hessian):
        seen.clear()
        method(elem, coords.copy())
        assert seen, f"{method.__name__} did not call AnySolv"
        assert set(seen) == {DTYPES[requested or "float32"]}, method.__name__


# ---------------------------------------------------------------------------
# Errors, no fallback
# ---------------------------------------------------------------------------
def _run_energy(**extra):
    elem, _, coords = STRUCTURES[SMALLEST]
    calc = uma_module._uma_pysis_factory(**_base_config(**extra))
    return calc.get_energy(elem, coords.copy())


def test_missing_checkpoint_key_raises():
    with pytest.raises(ValueError, match="anysolv_checkpoint"):
        _run_energy(solvent=SOLVENT, solvent_model="anysolv")


def test_missing_checkpoint_file_raises(tmp_path):
    missing = tmp_path / "missing_checkpoint.pt"
    with pytest.raises(FileNotFoundError, match=missing.name):
        _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=str(missing))


def test_other_checkpoint_name_raises():
    """Only the literal 'model_compact' is accepted as a name."""
    name = Path(MOE_CKPT).stem
    if name == "model_compact":
        name = f"{name}_other"
    with pytest.raises(FileNotFoundError, match=name):
        _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=name)


def test_relative_checkpoint_path_raises():
    """An existing file given by a relative path is rejected."""
    relative = os.path.join(os.curdir, os.path.basename(MOE_CKPT))
    previous = os.getcwd()
    os.chdir(os.path.dirname(MOE_CKPT))
    try:
        assert os.path.isfile(relative)
        with pytest.raises(FileNotFoundError):
            _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=relative)
    finally:
        os.chdir(previous)


def test_failing_correction_raises():
    """A correction that cannot be evaluated must not fall back to the gas phase."""
    unknown = f"{SOLVENT}-not-a-solvent"
    with pytest.raises((KeyError, ValueError), match=unknown):
        _run_energy(solvent=unknown, solvent_model="anysolv", anysolv_checkpoint="model_compact")


@pytest.mark.parametrize("solvent", [SOLVENT, "none"])
@pytest.mark.parametrize("model", [{"solvent_model": "alpb"}, {}], ids=["alpb", "default"])
def test_checkpoint_without_anysolv_model_raises(model, solvent):
    """No silent fallback to ALPB when a checkpoint is given."""
    with pytest.raises(ValueError, match="anysolv_checkpoint"):
        _run_energy(solvent=solvent, anysolv_checkpoint="model_compact", **model)
