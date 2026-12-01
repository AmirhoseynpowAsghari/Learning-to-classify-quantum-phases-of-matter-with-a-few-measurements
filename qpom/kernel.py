"""Squared-fidelity quantum kernel, k(x_n, x_m) = Tr[rho(x_n) rho(x_m)] =
|<psi(x_n)|psi(x_m)>|^2 (paper eq. (1)), for pure states.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import quimb.tensor as qtn


def overlap(a: qtn.MatrixProductState, b: qtn.MatrixProductState) -> complex:
    """<a|b> for two MPS (assumed normalized)."""
    return complex(a.H @ b)


# ---------------------------------------------------------------------------
# Kernel transforms and diagnostics
#
# The squared fidelity k(x,y) = |<psi_x|psi_y>|^2 is a *global*, 2N-body
# overlap, so it is exponentially small in the system size for any two states
# that are not macroscopically close (the "orthogonality catastrophe"). Since
# the kernel is the entire input to the classifier, its N-dependence is the
# entire N-dependence of the *learning* problem, and (once you measure it) of
# the *measurement* budget too. The helpers below express that N-dependence in
# a single place so it can be studied instead of assumed:
#
#   * amplitude    A = sqrt(k)          -- the unsquared fidelity (PSD by
#                                          construction: a Gram matrix);
#   * intensive    I = k**(1/N)         -- the *fidelity density* exp(-a) where
#                                          a = -ln k / N is the per-site decay
#                                          rate (the "fidelity per site" of the
#                                          quantum-phase-transition literature);
#   * decay        a = -ln k / N        -- the physical quantity: intensive,
#                                          with a finite thermodynamic limit;
#   * emulate      k**(N_new/N)         -- under the ansatz a = const in N,
#                                          reproduces the kernel at a size N_new
#                                          larger than the simulated one.
#
# The final helper is the diagnostic that all of this exists for: does the
# transformed matrix still spread the data out (a usable kernel), or has it
# collapsed to a constant matrix (concentration / flattening)?
# ---------------------------------------------------------------------------


def amplitude(kernel: np.ndarray) -> np.ndarray:
    """A = sqrt(k): the unsquared fidelity kernel |<psi_x|psi_y>|.

    Unlike a per-site root of k, this *is* guaranteed positive semi-definite:
    it is literally the Gram matrix of the feature map x -> |psi(x)>.
    """
    return np.sqrt(np.clip(np.asarray(kernel, dtype=float), 0.0, None))


def intensive(kernel: np.ndarray, n_sites: int) -> np.ndarray:
    """I = k**(1/N): the per-site (intensive) fidelity kernel.

    Values have a finite N -> infinity limit, so the kernel no longer
    concentrates towards 0 as the system grows. Note that this is an
    *elementwise* root and is therefore NOT guaranteed to be positive
    semi-definite -- see ``psd_diagnostics``, which the analysis script runs
    on every matrix it builds.
    """
    K = np.clip(np.asarray(kernel, dtype=float), 0.0, None)
    return np.power(K, 1.0 / n_sites)


def intensive_amplitude(kernel: np.ndarray, n_sites: int) -> np.ndarray:
    """sqrt of the intensive kernel, i.e. k**(1/(2N)): per-site fidelity
    *amplitude*. PSD (elementwise root of the amplitude kernel)."""
    return np.power(np.clip(np.asarray(kernel, dtype=float), 0.0, None), 1.0 / (2.0 * n_sites))


def decay_density(kernel: np.ndarray, n_sites: int, eps: float = 1e-300) -> np.ndarray:
    """a(x,y) = -ln k(x,y) / N: the per-site kernel decay rate.

    This is the quantity with a thermodynamic limit; its second derivative in
    parameter space is the fidelity susceptibility. Infinite where k == 0
    (exactly orthogonal states, e.g. opposite parity sectors).
    """
    K = np.clip(np.asarray(kernel, dtype=float), eps, 1.0)
    return -np.log(K) / n_sites


def emulate_larger_system(kernel: np.ndarray, n_sites: int, n_new: int) -> np.ndarray:
    """k**(N_new/N): the kernel one would have obtained at size ``n_new``,
    under the (independently checkable) ansatz that the per-site decay rate
    a(x,y) = -ln k / N is already converged in N.

    This lets a single N=50 simulation be extrapolated to the sizes where the
    measurement budget becomes the bottleneck, without re-running DMRG.
    """
    gamma = float(n_new) / float(n_sites)
    return np.power(np.clip(np.asarray(kernel, dtype=float), 0.0, None), gamma)


def psd_diagnostics(kernel: np.ndarray, tol: float = 1e-8) -> dict:
    """Smallest eigenvalue / rank / effective rank of a symmetric kernel.

    A kernel SVM requires PSD; a transformed kernel that is not PSD is still
    usable by metric-based classifiers (nearest neighbour) but not by a
    kernel SVM in the usual sense, so this must be reported honestly.
    """
    K = np.asarray(kernel, dtype=float)
    K = 0.5 * (K + K.T)
    ev = np.linalg.eigvalsh(K)
    scale = max(float(np.abs(ev).max()), 1e-300)
    ev_clip = np.clip(ev, 0.0, None)
    w = ev_clip / ev_clip.sum() if ev_clip.sum() > 0 else ev_clip
    eff_rank = float(1.0 / np.sum(w**2)) if np.any(w) else 0.0
    return dict(
        min_eig=float(ev[0]),
        n_negative=int(np.sum(ev < -tol * scale)),
        trace=float(np.trace(K)),
        eff_rank=eff_rank,
    )


def concentration_stats(kernel: np.ndarray) -> dict:
    """How data-sensitive is this (test x train) kernel?

    ``spread`` is the mean over test points of (row max - row min); if it
    collapses towards zero the kernel is no longer telling the classifier
    anything about *which* training state is which, and predictions become
    input-independent (the kernel-method analogue of a barren plateau).
    """
    K = np.asarray(kernel, dtype=float)
    row_max = K.max(axis=1)
    row_min = K.min(axis=1)
    return dict(
        row_max_median=float(np.median(row_max)),
        row_max_min=float(row_max.min()),
        spread_mean=float(np.mean(row_max - row_min)),
        spread_median=float(np.median(row_max - row_min)),
        frac_row_max_below_1e6=float(np.mean(row_max < 1e-6)),
        frac_row_max_below_0p3=float(np.mean(row_max < 0.3)),
    )


def fidelity_kernel_matrix(
    states_a: Sequence[qtn.MatrixProductState],
    states_b: Sequence[qtn.MatrixProductState] | None = None,
) -> np.ndarray:
    """Dense matrix of squared-fidelity kernel entries |<a_i|b_j>|^2.

    If ``states_b`` is None, computes the (symmetric) Gram matrix of
    ``states_a`` with itself.
    """
    symmetric = states_b is None
    if symmetric:
        states_b = states_a

    na, nb = len(states_a), len(states_b)
    K = np.empty((na, nb), dtype=float)

    if symmetric:
        for i in range(na):
            K[i, i] = 1.0
            for j in range(i + 1, nb):
                ov = overlap(states_a[i], states_b[j])
                val = abs(ov) ** 2
                K[i, j] = val
                K[j, i] = val
    else:
        for i in range(na):
            for j in range(nb):
                K[i, j] = abs(overlap(states_a[i], states_b[j])) ** 2
    return K
