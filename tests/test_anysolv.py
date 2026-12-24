"""Acceptance tests for the AnySolv solvation correction (molSimplify_CatSD #15, #16).

Seam: ``_uma_pysis_factory(**calc_config)`` -> get_energy / get_forces / get_hessian
(coords flat in Bohr; results in Hartree, Hartree/Bohr, Hartree/Bohr^2).

Real models, real molecules, no mocks, no skips. Every environment variable below is
required; a missing one is a collection error. Tolerances are absolute max differences
in atomic units, read from ANYSOLV_TOL_FILE (measured from repeated runs; not yet confirmed by the user).
"""

import functools
import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import anysolv
import numpy as np
import pytest
import torch
from ase.io import read as ase_read
from pysisyphus.constants import ANG2BOHR, AU2EV, BOHR2ANG

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anysolv import predict_solvation_energy  # noqa: E402

uma_module = importlib.import_module("uma_pysis.uma_pysis")

# --------------------------------------------------------------------------
# Required inputs
# --------------------------------------------------------------------------
WEIGHTS = os.environ["UMA_WEIGHTS_FILE"]
XTB_CMD = os.environ["XTB_CMD"]
MOE_CKPT = os.environ["ANYSOLV_MOE_CHECKPOINT"]
INSTALLED_PYTHON = os.environ["INSTALLED_PYTHON"]
SOLVENT = os.environ["ANYSOLV_SOLVENT"]
STRUCTURE_PATHS = [p for p in os.environ["ANYSOLV_STRUCTURES"].split(os.pathsep) if p]
CHARGE = int(os.environ["ANYSOLV_CHARGE"])
SPIN = int(os.environ["ANYSOLV_SPIN"])
TOL = json.loads(Path(os.environ["ANYSOLV_TOL_FILE"]).read_text())
TOL = {key: float(TOL[key]) for key in ("energy", "forces", "hessian")}
OUTPUT_DIR = Path(os.environ["ANYSOLV_OUTPUT_DIR"]).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not STRUCTURE_PATHS:
    raise ValueError("ANYSOLV_STRUCTURES lists no xyz file")
if not (os.path.isabs(MOE_CKPT) and os.path.isfile(MOE_CKPT)):
    raise FileNotFoundError(f"ANYSOLV_MOE_CHECKPOINT must be an absolute .pt path: {MOE_CKPT}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINTS = {"compact": "model_compact", "moe": MOE_CKPT}
DTYPES = {"float32": torch.float32, "float64": torch.float64}
# Issue #16: the default AnySolv step is that of the existing UMA finite-difference routine.
DEFAULT_STEP = (
    inspect.signature(uma_module.uma_pysis._build_fd_hessian_gpu).parameters["eps_ang"].default
)


def _load_structure(path):
    atoms = ase_read(path)
    coords = (atoms.get_positions() * ANG2BOHR).reshape(-1)
    return list(atoms.get_chemical_symbols()), atoms.get_atomic_numbers(), coords


STRUCTURES = [_load_structure(p) for p in STRUCTURE_PATHS]
NAMES = [f"{i}_{Path(p).stem}" for i, p in enumerate(STRUCTURE_PATHS)]
IDS = range(len(STRUCTURES))
SMALLEST = min(IDS, key=lambda i: len(STRUCTURES[i][0]))

# --------------------------------------------------------------------------
# Output records
# --------------------------------------------------------------------------
_SUMMARY = {}


def _record(key, value):
    _SUMMARY[key] = value
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(_SUMMARY, indent=2, sort_keys=True))


def _save(name, **arrays):
    np.savez(OUTPUT_DIR / f"{name}.npz", **arrays)


def _assert_close(label, actual, expected, quantity):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, f"{label}: {actual.shape} != {expected.shape}"
    assert np.all(np.isfinite(actual)), f"{label}: non-finite values"
    diff = float(np.max(np.abs(actual - expected)))
    _record(label, {"max_abs_diff": diff, "tolerance": TOL[quantity]})
    assert diff <= TOL[quantity], f"{label}: max abs diff {diff} > {TOL[quantity]}"


# --------------------------------------------------------------------------
# Calculator evaluation (cached)
# --------------------------------------------------------------------------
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


@functools.lru_cache(maxsize=None)
def _evaluate(index, solvent, extra, tag):
    """Fresh calculator, fixed call order: energy, forces, Hessian."""
    elem, _, coords = STRUCTURES[index]
    calc = uma_module._uma_pysis_factory(**_base_config(solvent, **dict(extra)))
    energy = calc.get_energy(elem, coords.copy())
    forces = calc.get_forces(elem, coords.copy())
    hess = calc.get_hessian(elem, coords.copy())
    result = {
        "energy": np.float64(energy["energy"]),
        "forces_energy": np.float64(forces["energy"]),
        "forces": np.asarray(forces["forces"], dtype=np.float64),
        "hessian_energy": np.float64(hess["energy"]),
        "hessian_forces": np.asarray(hess["forces"], dtype=np.float64),
        "hessian": np.asarray(hess["hessian"], dtype=np.float64),
    }
    _save(f"{tag}_{NAMES[index]}", **result)
    return result


def _gas(index):
    return _evaluate(index, "none", (), "gas")


def _anysolv(index, ckpt, **overrides):
    extra = dict(solvent_model="anysolv", anysolv_checkpoint=CHECKPOINTS[ckpt], **overrides)
    tag = "_".join(["anysolv", ckpt, *(f"{k}-{v}" for k, v in sorted(overrides.items()))])
    return _evaluate(index, SOLVENT, tuple(sorted(extra.items())), tag)


# --------------------------------------------------------------------------
# Independent expected values: direct AnySolv calls
# --------------------------------------------------------------------------
def _direct(index, ckpt, dtype, positions_ang):
    _, numbers, _ = STRUCTURES[index]
    return predict_solvation_energy(
        (numbers, positions_ang),
        charge=CHARGE,
        spin=SPIN,
        solvent=SOLVENT,
        checkpoint=CHECKPOINTS[ckpt],
        device=DEVICE,
        dtype=DTYPES[dtype],
    )


def _positions_ang(index):
    return STRUCTURES[index][2].reshape(-1, 3) * BOHR2ANG


@functools.lru_cache(maxsize=None)
def _direct_au(index, ckpt, dtype):
    de_ev, df_ev_ang = _direct(index, ckpt, dtype, _positions_ang(index))
    energy = np.float64(de_ev / AU2EV)
    forces = np.asarray(df_ev_ang, dtype=np.float64).reshape(-1) / AU2EV / ANG2BOHR
    _save(f"direct_{ckpt}_{dtype}_{NAMES[index]}", energy=energy, forces=forces)
    return energy, forces


@functools.lru_cache(maxsize=None)
def _direct_hessian_au(index, ckpt, dtype, step):
    """Symmetrized central difference of -dF with a step in Angstrom."""
    pos = _positions_ang(index)
    hess = np.empty((pos.size, pos.size))
    for k in range(pos.size):
        shift = np.zeros(pos.size)
        shift[k] = step
        shift = shift.reshape(pos.shape)
        _, f_plus = _direct(index, ckpt, dtype, pos + shift)
        _, f_minus = _direct(index, ckpt, dtype, pos - shift)
        hess[:, k] = -(f_plus - f_minus).reshape(-1) / (2.0 * step)
    hess = 0.5 * (hess + hess.T) / AU2EV / ANG2BOHR / ANG2BOHR
    _save(f"direct_dhessian_{ckpt}_{dtype}_step-{step}_{NAMES[index]}", hessian=hess)
    return hess


def _check_energy_forces(index, ckpt, dtype, result):
    gas = _gas(index)
    de, df = _direct_au(index, ckpt, dtype)
    # A correction below tolerance could not tell an applied from an ignored correction.
    assert np.max(np.abs(df)) > TOL["forces"], "AnySolv force correction is below tolerance"
    label = f"anysolv_{ckpt}_{dtype}_{NAMES[index]}"
    for key in ("energy", "forces_energy", "hessian_energy"):
        _assert_close(f"{label}_{key}", result[key], gas[key] + de, "energy")
    for key in ("forces", "hessian_forces"):
        _assert_close(f"{label}_{key}", result[key], gas[key] + df, "forces")


def _check_hessian(index, ckpt, dtype, step, result):
    gas = _gas(index)
    expected = _direct_hessian_au(index, ckpt, dtype, step)
    assert np.max(np.abs(expected)) > TOL["hessian"], "AnySolv Hessian is below tolerance"
    n_dof = STRUCTURES[index][2].size
    assert result["hessian"].shape == (n_dof, n_dof)
    label = f"anysolv_{ckpt}_{dtype}_step-{step}_{NAMES[index]}_dhessian"
    _assert_close(label, result["hessian"] - gas["hessian"], expected, "hessian")
    _assert_close(f"{label}_symmetry", result["hessian"], result["hessian"].T, "hessian")


# --------------------------------------------------------------------------
# anysolv = gas-phase UMA + direct AnySolv
# --------------------------------------------------------------------------
@pytest.mark.parametrize("ckpt", CHECKPOINTS)
@pytest.mark.parametrize("index", IDS, ids=NAMES)
def test_energy_forces_are_gas_plus_anysolv(index, ckpt):
    """Default dtype (float32), also for the energy/forces returned with the Hessian."""
    _check_energy_forces(index, ckpt, "float32", _anysolv(index, ckpt))


@pytest.mark.parametrize("ckpt", CHECKPOINTS)
@pytest.mark.parametrize("index", IDS, ids=NAMES)
def test_hessian_is_gas_plus_central_difference_default_step(index, ckpt):
    _check_hessian(index, ckpt, "float32", DEFAULT_STEP, _anysolv(index, ckpt))


@pytest.mark.parametrize("ckpt", CHECKPOINTS)
def test_fd_step_override(ckpt):
    step = 10 * DEFAULT_STEP
    default = _direct_hessian_au(SMALLEST, ckpt, "float32", DEFAULT_STEP)
    other = _direct_hessian_au(SMALLEST, ckpt, "float32", step)
    assert np.max(np.abs(other - default)) > TOL["hessian"], "steps are indistinguishable"
    _check_hessian(SMALLEST, ckpt, "float32", step, _anysolv(SMALLEST, ckpt, anysolv_fd_step=step))


@pytest.mark.parametrize("ckpt", CHECKPOINTS)
def test_float64_option(ckpt):
    result = _anysolv(SMALLEST, ckpt, anysolv_dtype="float64")
    _check_energy_forces(SMALLEST, ckpt, "float64", result)
    _check_hessian(SMALLEST, ckpt, "float64", DEFAULT_STEP, result)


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
    # Not _evaluate: a cached result would bypass the recorder.
    calc = uma_module._uma_pysis_factory(**_base_config(
        SOLVENT, solvent_model="anysolv", anysolv_checkpoint="model_compact", **extra))
    for method in (calc.get_energy, calc.get_forces, calc.get_hessian):
        seen.clear()
        method(elem, coords.copy())
        assert seen, f"{method.__name__} did not call AnySolv"
        assert set(seen) == {DTYPES[requested or "float32"]}, method.__name__

# --------------------------------------------------------------------------
# none / alpb match the installed production copy
# --------------------------------------------------------------------------
_INSTALLED_RUNNER = """
import importlib, json, sys
import numpy as np

module = importlib.import_module("uma_pysis.uma_pysis")

spec = json.load(open(sys.argv[1]))
out = {"module_file": np.array(module.__file__)}
for i, (elem, coords) in enumerate(spec["structures"]):
    coords = np.array(coords)
    calc = module._uma_pysis_factory(**spec["config"])
    energy = calc.get_energy(elem, coords.copy())
    forces = calc.get_forces(elem, coords.copy())
    hess = calc.get_hessian(elem, coords.copy())
    out[f"{i}|energy"] = energy["energy"]
    out[f"{i}|forces_energy"] = forces["energy"]
    out[f"{i}|forces"] = forces["forces"]
    out[f"{i}|hessian_energy"] = hess["energy"]
    out[f"{i}|hessian_forces"] = hess["forces"]
    out[f"{i}|hessian"] = hess["hessian"]
np.savez(sys.argv[2], **out)
"""


def _local_legacy(mode, index):
    if mode == "none":
        return _gas(index)
    return _evaluate(index, SOLVENT, (("solvent_model", "alpb"),), "alpb")


@pytest.mark.parametrize("mode", ["none", "alpb"])
def test_matches_installed_version(mode, tmp_path):
    if mode == "none":
        config = _base_config("none")
    else:
        config = _base_config(SOLVENT, solvent_model="alpb")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({
        "config": config,
        "structures": [[elem, coords.tolist()] for elem, _, coords in STRUCTURES],
    }))
    runner = tmp_path / "run_installed.py"
    runner.write_text(_INSTALLED_RUNNER)
    output = OUTPUT_DIR / f"installed_{mode}.npz"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    proc = subprocess.run(
        [INSTALLED_PYTHON, str(runner), str(spec), str(output)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"installed run failed:\n{proc.stdout}\n{proc.stderr}"

    with np.load(output) as installed:
        installed_file = Path(str(installed["module_file"])).resolve()
        assert installed_file != Path(uma_module.__file__).resolve(), (
            "INSTALLED_PYTHON imported the fork, not the production copy"
        )
        _record(f"installed_{mode}_module_file", str(installed_file))
        for index in IDS:
            local = _local_legacy(mode, index)
            for key, value in local.items():
                quantity = (
                    "energy" if key.endswith("energy")
                    else "forces" if key.endswith("forces")
                    else "hessian"
                )
                _assert_close(
                    f"installed_{mode}_{NAMES[index]}_{key}",
                    value, installed[f"{index}|{key}"], quantity,
                )


# --------------------------------------------------------------------------
# Errors, no fallback
# --------------------------------------------------------------------------
def _run_energy(**extra):
    elem, _, coords = STRUCTURES[SMALLEST]
    calc = uma_module._uma_pysis_factory(**_base_config(**extra))
    return calc.get_energy(elem, coords.copy())


def _raw_error(label, excinfo):
    _record(f"error_{label}", f"{excinfo.type.__name__}: {excinfo.value}")


def test_missing_checkpoint_key_raises():
    with pytest.raises(ValueError, match="anysolv_checkpoint") as excinfo:
        _run_energy(solvent=SOLVENT, solvent_model="anysolv")
    _raw_error("missing_checkpoint_key", excinfo)


def test_missing_checkpoint_file_raises(tmp_path):
    missing = tmp_path / "missing_checkpoint.pt"
    with pytest.raises(FileNotFoundError, match=missing.name) as excinfo:
        _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=str(missing))
    _raw_error("missing_checkpoint_file", excinfo)


def test_other_checkpoint_name_raises():
    """Only the literal 'model_compact' is accepted as a name."""
    name = Path(MOE_CKPT).stem
    if name == "model_compact":
        name = f"{name}_other"
    with pytest.raises(FileNotFoundError, match=name) as excinfo:
        _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=name)
    _raw_error("other_checkpoint_name", excinfo)


def test_relative_checkpoint_path_raises():
    """An existing file given by a relative path is rejected."""
    relative = os.path.join(os.curdir, os.path.basename(MOE_CKPT))
    previous = os.getcwd()
    os.chdir(os.path.dirname(MOE_CKPT))
    try:
        assert os.path.isfile(relative)
        with pytest.raises(FileNotFoundError) as excinfo:
            _run_energy(solvent=SOLVENT, solvent_model="anysolv", anysolv_checkpoint=relative)
    finally:
        os.chdir(previous)
    _raw_error("relative_checkpoint_path", excinfo)


def test_failing_correction_raises():
    """A correction that cannot be evaluated must not fall back to the gas phase."""
    unknown = f"{SOLVENT}-not-a-solvent"
    with pytest.raises((KeyError, ValueError), match=unknown) as excinfo:
        _run_energy(solvent=unknown, solvent_model="anysolv", anysolv_checkpoint="model_compact")
    _raw_error("unknown_solvent", excinfo)


@pytest.mark.parametrize("solvent", [SOLVENT, "none"])
@pytest.mark.parametrize("model", [{"solvent_model": "alpb"}, {}], ids=["alpb", "default"])
def test_checkpoint_without_anysolv_model_raises(model, solvent):
    """No silent fallback to ALPB when a checkpoint is given."""
    with pytest.raises(ValueError, match="anysolv_checkpoint") as excinfo:
        _run_energy(solvent=solvent, anysolv_checkpoint="model_compact", **model)
    _raw_error(f"unused_checkpoint_{model.get('solvent_model', 'default')}_{solvent}", excinfo)
