"""
AnySolv implicit-solvent correction.

Returns the same ``(dE, dF, dH)`` differences as ``xtb_alpb_correction``, in
eV, eV/Angstrom and eV/Angstrom^2. AnySolv predicts dE and dF directly; dH is
a symmetrized central difference of dF, because AnySolv has no analytic Hessian.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

COMPACT = "model_compact"


def reject_unused_checkpoint(solvent_model: str, checkpoint: Optional[str]) -> None:
    """A checkpoint given to another backend would be silently ignored, so refuse it."""
    if checkpoint is not None and str(solvent_model).strip().lower() != "anysolv":
        raise ValueError(
            f"anysolv_checkpoint is set but solvent_model is '{solvent_model}', not 'anysolv'."
        )


def resolve_checkpoint(checkpoint: Optional[str]) -> str:
    """Map ``anysolv_checkpoint`` to an existing file. There is no automatic choice."""
    if checkpoint is None or not str(checkpoint).strip():
        raise ValueError(
            "solvent_model 'anysolv' requires anysolv_checkpoint: "
            "'model_compact' or the full path to a checkpoint file."
        )
    if str(checkpoint) == COMPACT:
        import anysolv

        # AnySolv looks up bare names in the current directory first, so pass the packaged file.
        path = Path(anysolv.__file__).resolve().parent / "models" / f"{COMPACT}.pt"
    else:
        path = Path(os.path.expanduser(str(checkpoint)))
        if not path.is_absolute():
            raise FileNotFoundError(
                f"anysolv_checkpoint must be '{COMPACT}' or a full path, got: {checkpoint}"
            )
    if not path.is_file():
        raise FileNotFoundError(f"AnySolv checkpoint does not exist: {path}")
    return str(path)


def delta_anysolv(
    symbols: Sequence[str],
    coords_ang: np.ndarray,
    *,
    charge: int,
    multiplicity: int,
    solvent: str,
    checkpoint: str,
    device: str,
    dtype: str = "float32",
    # 0.001 A: the eps_ang default of uma_pysis._build_fd_hessian_gpu. It was chosen for
    # UMA forces and has not been validated for AnySolv.
    fd_step: float = 1.0e-3,
    need_forces: bool = False,
    need_hessian: bool = False,
):
    """Return ``(dE, dF or None, dH or None)`` for one structure."""
    import torch
    from anysolv import predict_solvation_energy
    from ase.data import atomic_numbers

    torch_dtype = {"float32": torch.float32, "float64": torch.float64}[dtype]
    numbers = [atomic_numbers[s.capitalize()] for s in symbols]
    coords = np.asarray(coords_ang, dtype=np.float64).reshape(-1, 3)

    def evaluate(xyz):
        return predict_solvation_energy(
            (numbers, xyz),
            charge=charge,
            spin=multiplicity,
            solvent=solvent,
            checkpoint=checkpoint,
            device=device,
            dtype=torch_dtype,
        )

    energy, forces = evaluate(coords)

    hessian = None
    if need_hessian:
        flat = coords.reshape(-1)
        hessian = np.empty((flat.size, flat.size), dtype=np.float64)
        for k in range(flat.size):
            plus, minus = flat.copy(), flat.copy()
            plus[k] += fd_step
            minus[k] -= fd_step
            f_plus = evaluate(plus.reshape(-1, 3))[1]
            f_minus = evaluate(minus.reshape(-1, 3))[1]
            hessian[:, k] = -(f_plus - f_minus).reshape(-1) / (2.0 * fd_step)
        hessian = 0.5 * (hessian + hessian.T)

    return energy, forces if (need_forces or need_hessian) else None, hessian
