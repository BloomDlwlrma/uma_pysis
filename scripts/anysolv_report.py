"""Measurements behind the AnySolv acceptance report.

eval       one fresh process: energy, forces, Hessian (.npz and pysisyphus .h5)
spread     max absolute difference between repeated ``eval`` runs
precision  float32 vs float64 AnySolv Hessian difference and imaginary frequencies
asymmetry  AnySolv difference Hessian before symmetrization
xtb        the xTB runs behind ``alpb``, with their input and output files kept
"""

import argparse
import importlib
import itertools
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read as ase_read
from pysisyphus.constants import ANG2BOHR, BOHR2ANG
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
    """Compare the AnySolv difference itself; both precisions share one gas Hessian."""
    from uma_pysis.anysolv_correction import delta_anysolv, resolve_checkpoint

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.structures[0]
    elem, coords = load(path)
    stem = Path(path).stem

    def keep(tag, energy, forces, hessian, **extra):
        np.savez(args.out / f"{tag}.npz", energy=energy, forces=forces, hessian=hessian, **extra)
        save_hessian(
            args.out / f"{tag}.h5", Geometry(elem, coords), cart_hessian=hessian,
            energy=energy, mult=args.spin, charge=args.charge,
        )

    gas = evaluate(calc_config(args, "none"), elem, coords)
    keep(f"{stem}_none", *gas)
    report = {"structure": Path(path).name, "natoms": len(elem)}
    for name in args.configs:
        deltas = {}
        for dtype in ("float32", "float64"):
            config = calc_config(args, name, anysolv_dtype=dtype)
            total = evaluate(config, elem, coords)
            dh_ev = delta_anysolv(
                elem, coords.reshape(-1, 3) * BOHR2ANG,
                charge=args.charge, multiplicity=args.spin, solvent=args.solvent,
                checkpoint=resolve_checkpoint(config["anysolv_checkpoint"]),
                device=module.resolve_device("auto"), dtype=dtype, need_hessian=True,
            )[2]
            deltas[dtype] = dh_ev * module.H_EVAA_2_AU
            freqs = frequencies(elem, coords, gas[2] + deltas[dtype])
            keep(f"{stem}_{name}_{dtype}", *total, dhessian=deltas[dtype], frequencies=freqs)
            report[f"{name}_{dtype}_imaginary_cm-1"] = np.sort(freqs[freqs < 0]).tolist()
            report[f"{name}_{dtype}_lowest_cm-1"] = np.sort(freqs)[:12].tolist()
        report[f"{name}_dhessian_max_abs_diff_au"] = float(
            np.abs(deltas["float32"] - deltas["float64"]).max()
        )
        report[f"{name}_dhessian_max_abs_au"] = float(np.abs(deltas["float64"]).max())
    (args.out / "precision.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def cmd_asymmetry(args):
    """Central difference of -dF exactly as delta_anysolv builds it, not symmetrized."""
    from anysolv import predict_solvation_energy
    from uma_pysis.anysolv_correction import resolve_checkpoint

    args.out.mkdir(parents=True, exist_ok=True)
    step = 1.0e-3
    for path in args.structures:
        atoms = ase_read(path)
        x = atoms.get_positions().reshape(-1)
        for name in args.configs:
            checkpoint = resolve_checkpoint(calc_config(args, name)["anysolv_checkpoint"])

            def forces(y):
                return predict_solvation_energy(
                    (atoms.numbers, y.reshape(-1, 3)), charge=args.charge, spin=args.spin,
                    solvent=args.solvent, checkpoint=checkpoint,
                    device=module.resolve_device("auto"),
                )[1].reshape(-1)

            hessian = np.empty((x.size, x.size))
            for k in range(x.size):
                shift = np.zeros(x.size)
                shift[k] = step
                hessian[:, k] = -(forces(x + shift) - forces(x - shift)) / (2 * step)
            tag = f"{Path(path).stem}_{name}"
            np.savez(args.out / f"raw_dhessian_{tag}.npz", dhessian_ev_ang2=hessian)
            print(
                f"{tag}: raw dH max|H-H.T| {np.abs(hessian - hessian.T).max():.3e} eV/A^2, "
                f"max|H| {np.abs(hessian).max():.3e} eV/A^2"
            )


def cmd_xtb(args):
    """Repeat the alpb path's xTB commands (same inputs and builder), keeping every file."""
    from uma_pysis import xtb_alpb_correction as xtb

    env = dict(os.environ, OMP_NUM_THREADS=str(xtb.resolve_xtb_ncores()))
    for path in args.structures:
        elem, coords = load(path)
        for solvent in ("none", args.solvent):
            for mode in ("grad", "hess"):
                run_dir = args.out / f"{Path(path).stem}_{solvent}_{mode}"
                run_dir.mkdir(parents=True)
                xtb._write_xyz(run_dir / "xtb_input.xyz", elem, coords.reshape(-1, 3) * BOHR2ANG)
                command = xtb._build_xtb_cmd(
                    args.xtb_cmd, "xtb_input.xyz", args.charge, args.spin, solvent,
                    "alpb", 0.2, mode,
                )
                with open(run_dir / "xtb.out", "w") as out:
                    subprocess.run(command, cwd=run_dir, env=env, stdout=out,
                                   stderr=subprocess.STDOUT, check=True)
                print(f"{run_dir.name}: {' '.join(command)}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    commands = (("eval", cmd_eval), ("precision", cmd_precision),
                ("asymmetry", cmd_asymmetry), ("xtb", cmd_xtb))
    for command, func in commands:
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
