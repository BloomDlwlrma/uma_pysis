"""Measurements behind the AnySolv acceptance report.

eval       one fresh process: energy, forces, Hessian (.npz and pysisyphus .h5)
spread     max absolute difference between repeated ``eval`` runs
precision  float32 vs float64 AnySolv Hessian difference and imaginary frequencies
"""

import argparse
import importlib
import itertools
import json
from pathlib import Path

import numpy as np
from ase.io import read as ase_read
from pysisyphus.constants import ANG2BOHR
from pysisyphus.Geometry import Geometry
from pysisyphus.helpers_pure import eigval_to_wavenumber
from pysisyphus.io.hessian import save_hessian

# The package re-exports the class under the submodule's name, so import by path.
module = importlib.import_module("uma_pysis.uma_pysis")


def load(path):
    atoms = ase_read(path)
    return atoms.get_chemical_symbols(), (atoms.get_positions() * ANG2BOHR).reshape(-1)


def calc_config(args, name, **extra):
    """``name`` is none, alpb, compact or moe."""
    config = dict(
        weights_file=args.weights,
        xtb_cmd=args.xtb_cmd,
        charge=args.charge,
        spin=args.spin,
        hessian_calc_mode="Analytical",
        solvent="none" if name == "none" else args.solvent,
    )
    if name == "alpb":
        config["solvent_model"] = "alpb"
    elif name in ("compact", "moe"):
        config["solvent_model"] = "anysolv"
        config["anysolv_checkpoint"] = "model_compact" if name == "compact" else args.moe
    config.update(extra)
    return config


def evaluate(config, elem, coords):
    calc = module._uma_pysis_factory(**config)
    energy = calc.get_energy(elem, coords.copy())["energy"]
    forces = calc.get_forces(elem, coords.copy())["forces"]
    hessian = calc.get_hessian(elem, coords.copy())["hessian"]
    return energy, np.asarray(forces), np.asarray(hessian)


def frequencies(elem, coords, hessian):
    """Wavenumbers after Eckart projection, as pysisyphus computes them."""
    geom = Geometry(elem, coords)
    projected = geom.eckart_projection(geom.mass_weigh_hessian(hessian))
    return eigval_to_wavenumber(np.linalg.eigvalsh(projected))


def cmd_eval(args):
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"uma_pysis: {module.__file__}")
    for path in args.structures:
        elem, coords = load(path)
        for name in args.configs:
            energy, forces, hessian = evaluate(calc_config(args, name), elem, coords)
            tag = f"{Path(path).stem}_{name}"
            np.savez(args.out / f"{tag}.npz", energy=energy, forces=forces, hessian=hessian)
            save_hessian(
                args.out / f"{tag}.h5", Geometry(elem, coords), cart_hessian=hessian,
                energy=energy, mult=args.spin, charge=args.charge,
            )
            freqs = frequencies(elem, coords, hessian)
            print(
                f"{tag}: energy {energy:.10f} au | max|F| {np.abs(forces).max():.8f} au | "
                f"H {hessian.shape[0]}x{hessian.shape[1]} | "
                f"max|H-H.T| {np.abs(hessian - hessian.T).max():.3e} | "
                f"lowest freqs {np.round(np.sort(freqs)[:8], 2).tolist()} cm-1"
            )
            print(f"{tag} forces[0:2] {forces[:6].tolist()}")
            print(f"{tag} hessian[0:3,0:3] {hessian[:3, :3].tolist()}")


def cmd_spread(args):
    names = sorted(p.name for p in args.runs[0].glob("*.npz"))
    if len(args.runs) < 2 or not names:
        raise SystemExit("spread needs at least two eval directories with results")
    result = {}
    for name in names:
        data = [np.load(run / name) for run in args.runs]
        result[name] = {
            key: max(float(np.abs(a[key] - b[key]).max()) for a, b in itertools.combinations(data, 2))
            for key in ("energy", "forces", "hessian")
        }
    result["max"] = {k: max(v[k] for v in result.values()) for k in ("energy", "forces", "hessian")}
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["max"]))


def cmd_precision(args):
    args.out.mkdir(parents=True, exist_ok=True)
    elem, coords = load(args.structures[0])
    gas = evaluate(calc_config(args, "none"), elem, coords)[2]
    report = {"structure": Path(args.structures[0]).name, "natoms": len(elem)}
    for name in args.configs:
        hessians = {}
        for dtype in ("float32", "float64"):
            total = evaluate(calc_config(args, name, anysolv_dtype=dtype), elem, coords)[2]
            freqs = frequencies(elem, coords, total)
            np.savez(args.out / f"precision_{name}_{dtype}.npz", hessian=total,
                     dhessian=total - gas, frequencies=freqs)
            hessians[dtype] = total - gas
            report[f"{name}_{dtype}_imaginary_cm-1"] = np.sort(freqs[freqs < 0]).tolist()
            report[f"{name}_{dtype}_lowest_cm-1"] = np.sort(freqs)[:12].tolist()
        report[f"{name}_dhessian_max_abs_diff_au"] = float(
            np.abs(hessians["float32"] - hessians["float64"]).max()
        )
        report[f"{name}_dhessian_max_abs_au"] = float(np.abs(hessians["float64"]).max())
    (args.out / "precision.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for command, func in (("eval", cmd_eval), ("precision", cmd_precision)):
        p = sub.add_parser(command)
        p.set_defaults(func=func)
        p.add_argument("--weights", required=True)
        p.add_argument("--xtb-cmd", required=True)
        p.add_argument("--solvent", required=True)
        p.add_argument("--moe", help="full path to model_moe.pt; needed by the moe config")
        p.add_argument("--charge", type=int, required=True)
        p.add_argument("--spin", type=int, required=True)
        p.add_argument("--configs", nargs="+", required=True, choices=["none", "alpb", "compact", "moe"])
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("structures", nargs="+")
    p = sub.add_parser("spread")
    p.set_defaults(func=cmd_spread)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    if "moe" in getattr(args, "configs", ()) and not args.moe:
        parser.error("--moe is required when --configs includes moe")
    args.func(args)


if __name__ == "__main__":
    main()
