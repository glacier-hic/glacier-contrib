"""
contribs/PyFNOHydro/python/pyfnohydro/tensors.py  (glacier-contrib)

The FNO's data helpers, from pyglacier.utils (jetscape.utils up to v1.9): the hydro evolution
as the FNO's torch tensor and back, and the pre-equilibrium fields on the FNO grid.  The numpy
helpers they build on (bulk_info_to_numpy, numpy_to_bulk_info, preeq_to_numpy) stay in
pyglacier.utils, which readers and examples use without torch.

bulk_info_to_tensor(bulk_info, n_features, device='cpu')
    EvolutionHistory.data  ->  torch.Tensor  shape (1, n_features, nx, ny, ntau)

tensor_to_bulk_info(tensor, hydro)
    torch.Tensor (1, n_features, nx, ny, ntau)  ->  hydro.bulk_info.data

rebin_preeq_to_fno_grid(preeq, ini, nx_fno, ny_fno, x_min_fno, y_min_fno, dx_fno, dy_fno, n_features)
    Nearest-neighbour rebinning from the pre-equilibrium grid to the FNO grid:
    a numpy array (n_features, nx_fno, ny_fno, 1).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pyglacier.utils import bulk_info_to_numpy, numpy_to_bulk_info

if TYPE_CHECKING:
    # torch is imported where it is used: `import pyfnohydro` stays cheap without it
    import torch

__all__ = ["bulk_info_to_tensor", "tensor_to_bulk_info", "rebin_preeq_to_fno_grid"]


def bulk_info_to_tensor(bulk_info, n_features: int,
                        device: str = "cpu") -> "torch.Tensor":
    """
    Convert EvolutionHistory.data to a PyTorch tensor.

    Returns
    -------
    torch.Tensor, shape (1, n_features, nx, ny, ntau)
        FNO convention: batch × features × spatial × time.
    """
    import torch
    arr = bulk_info_to_numpy(bulk_info, n_features)          # (ntau, nx, ny, nf)
    t   = torch.from_numpy(arr.transpose(3, 1, 2, 0))        # (nf, nx, ny, ntau)
    return t.unsqueeze(0).to(device)                          # (1, nf, nx, ny, ntau)


def tensor_to_bulk_info(tensor: "torch.Tensor", hydro) -> None:
    """
    Write a PyTorch tensor back into hydro.bulk_info.data.

    Parameters
    ----------
    tensor : torch.Tensor, shape (1, n_features, nx, ny, ntau)
        FNO output convention.  Values must be in physical units.
    hydro : FluidDynamics (PyFluidDynamics)
        The hydro module whose bulk_info will be populated.
    """
    arr = tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
    # arr shape: (n_features, nx, ny, ntau) — matches store_fluid_cells_from_numpy
    numpy_to_bulk_info(arr, hydro)


def rebin_preeq_to_fno_grid(
    preeq,
    ini,
    nx_fno: int,
    ny_fno: int,
    x_min_fno: float,
    y_min_fno: float,
    dx_fno: float,
    dy_fno: float,
    n_features: int = 4,
) -> np.ndarray:
    """
    Nearest-neighbour rebin from the pre-equilibrium grid to the FNO grid.

    Replicates the rebinning logic in FnoHydro::EvolveHydro() (C++).

    Parameters
    ----------
    preeq : PreequilibriumDynamics
    ini   : InitialState
    nx_fno, ny_fno : int
    x_min_fno, y_min_fno : float  (typically negative, e.g. -7.5 fm)
    dx_fno, dy_fno : float
    n_features : int
        3 → [ed, vx, vy]; 4 → [ed, T, vx, vy]
        For n_features == 3 the input energy density is NOT multiplied by tau
        here — that normalisation is applied by the Python EvolveHydro() just
        before feeding the tensor to the model.

    Returns
    -------
    np.ndarray, shape (n_features, nx_fno, ny_fno, 1), dtype float32
        Ready to be repeated along the last axis (ntau times) and fed to the
        FNO model as shape (n_features, nx_fno, ny_fno, ntau) or
        unsqueeze(0) → (1, n_features, nx_fno, ny_fno, ntau).
    """
    dx_preq  = ini.GetXStep()
    dy_preq  = ini.GetYStep()
    x_min_preq = -ini.GetXMax()
    y_min_preq = -ini.GetYMax()
    nx_preq  = ini.GetXSize()
    ny_preq  = ini.GetYSize()

    e_arr  = np.array(preeq.get_e_numpy(),  dtype=np.float32)
    ux_arr = np.array(preeq.get_ux_numpy(), dtype=np.float32)
    uy_arr = np.array(preeq.get_uy_numpy(), dtype=np.float32)

    out = np.zeros((n_features, nx_fno, ny_fno, 1), dtype=np.float32)

    for i in range(nx_fno):
        for j in range(ny_fno):
            x_in = x_min_fno + i * dx_fno
            y_in = y_min_fno + j * dy_fno

            ix = int((x_in - x_min_preq) / dx_preq)
            iy = int((y_in - y_min_preq) / dy_preq)
            ix = max(0, min(nx_preq - 1, ix))
            iy = max(0, min(ny_preq - 1, iy))
            idx = ix * ny_preq + iy

            ed = float(e_arr[idx])
            vx = float(ux_arr[idx])
            vy = float(uy_arr[idx])

            if n_features == 4:
                # Placeholder temperature (to be filled from EOS in Python)
                out[0, i, j, 0] = ed
                out[1, i, j, 0] = 0.0  # caller fills T via EOS
                out[2, i, j, 0] = vx
                out[3, i, j, 0] = vy
            elif n_features == 3:
                out[0, i, j, 0] = ed   # NOT tau-normalised; caller does that
                out[1, i, j, 0] = vx
                out[2, i, j, 0] = vy
            else:
                raise ValueError(
                    f"n_features={n_features} not supported. Use 3 or 4."
                )

    return out
