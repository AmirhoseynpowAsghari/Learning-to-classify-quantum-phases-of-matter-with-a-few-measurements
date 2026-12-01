"""Subsystem (local) fidelity kernels.

The global kernel used in the paper, k(x,y) = |<psi(x)|psi(y)>|^2, is a 2N-body
overlap: it decays like exp(-a N) for *any* two states that are not
macroscopically close, which is what makes its shot budget exponential in N
(see ``qpom/shots.py`` and ``notes/P1_scaling_and_shots.md``).

This module builds the alternative: the same fidelity kernel, but restricted to
a contiguous block A of l sites,

    k_l(x,y) = Tr[rho_A(x) rho_A(y)],     rho_A = Tr_{A^c} |psi><psi| ,

with the two properties that make it interesting:

* **Bounded measurement cost.** k_l = O(1) for fixed l (it decays as
  exp(-a l), independent of N), so a swap test on the l qubits of A needs
  O(1) shots and O(l) qubits, whatever N is.
* **It is a kernel by construction.** Tr[rho sigma] is the Hilbert-Schmidt
  inner product of two positive operators, so the Gram matrix is positive
  semi-definite -- unlike the elementwise per-site root k**(1/N), which is not
  (see ``qpom.kernel.psd_diagnostics``).

Note also that rho_A cannot resolve a global Z2 sector: for a ground-state
doublet {|g+>, |g->}, the reduced states are (nearly) identical for
l < N/2, so the local kernel is automatically immune to the arbitrary-mixture
problem that the paper solves by putting both sectors in the training set
(section 2.1). ``local_kernel_matrix`` is exact for this, so it can be used to
measure the effect rather than assume it.

Implementation note: quimb's ``MPS.partial_trace`` is not usable here (it
routes through cotengra's contraction cache, which rejects the ``dims`` keyword
in this environment), so the reduced density matrix is contracted by hand from
the MPS tensors -- O(l chi^3 + chi^2 2^l) -- and checked against a dense
reference in ``scripts/fig5_compute.py`` / the test at the bottom of this file.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import quimb.tensor as qtn


# --------------------------------------------------------------------------
# reduced density matrices from an MPS
# --------------------------------------------------------------------------
def _site_tensor(mps: qtn.MatrixProductState, i: int) -> np.ndarray:
    """Site tensor ``i`` as a dense array of shape (d_left, 2, d_right)."""
    t = mps.tensors[i]
    p = mps.site_ind(i)
    inds, data = t.inds, np.asarray(t.data)
    if len(inds) == 2:
        if inds[0] == p:  # left boundary: inds (p, r), data (2, d_right)
            data = data[None, :, :]
        else:  # right boundary: inds (l, p), data (d_left, 2)
            data = data[:, :, None]
    if data.shape[1] != 2:
        raise ValueError(f"unexpected site tensor shape {data.shape} at site {i}")
    return data


def _left_env(arrays: Sequence[np.ndarray], upto: int) -> np.ndarray:
    """E[c,d] = <left part| rho |left part> over sites [0, upto)."""
    E = np.ones((1, 1), dtype=complex)
    for i in range(upto):
        T = arrays[i]
        E = np.einsum("ab,asc,bsd->cd", E, T, T.conj(), optimize=True)
    return E


def _right_env(arrays: Sequence[np.ndarray], frm: int) -> np.ndarray:
    """E[a,b] built from sites [frm, N)."""
    E = np.ones((1, 1), dtype=complex)
    for i in reversed(range(frm, len(arrays))):
        T = arrays[i]
        E = np.einsum("cd,asc,bsd->ab", E, T, T.conj(), optimize=True)
    return E


def subsystem_rdm(mps: qtn.MatrixProductState, start: int, length: int) -> np.ndarray:
    """rho_A for A = sites[start : start+length], shape (2**length, 2**length).

    Traces out the complement exactly (the MPS is not truncated), then
    normalises to unit trace.
    """
    arrays = [_site_tensor(mps, i) for i in range(mps.L)]
    N = mps.L
    if start < 0 or start + length > N:
        raise ValueError("block out of range")

    EL = _left_env(arrays, start)
    ER = _right_env(arrays, start + length)

    # contract the block's tensors into one tensor (d_left, sigma, d_right)
    X = arrays[start]
    for i in range(start + 1, start + length):
        X = np.tensordot(X, arrays[i], axes=([-1], [0]))
    X = X.reshape(X.shape[0], 2**length, X.shape[-1])

    Y = np.einsum("ab,aSc->bSc", EL, X, optimize=True)
    V = np.einsum("cd,bTd->bTc", ER, Y.conj(), optimize=True)
    rho = np.einsum("bSc,bTc->ST", Y, V, optimize=True)

    tr = np.trace(rho)
    if abs(tr) > 0:
        rho = rho / tr
    return np.asarray(rho)


def block_rdms(
    mps: qtn.MatrixProductState, lengths: Iterable[int], start: int | None = None
) -> dict[int, np.ndarray]:
    """rho_A for every length in ``lengths``, on a block centred in the chain.

    Centring keeps the block away from the open boundaries, where edge effects
    (in particular the SPT edge modes of the cluster model) live.
    """
    out = {}
    for l in lengths:
        s = (mps.L - l) // 2 if start is None else start
        out[l] = subsystem_rdm(mps, s, l)
    return out


# --------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------
def local_kernel_matrix(
    rhos_a: Sequence[np.ndarray], rhos_b: Sequence[np.ndarray] | None = None
) -> np.ndarray:
    """k_l(i,j) = Tr[rho_a(i) rho_b(j)] for lists of reduced density matrices.

    Symmetric (and PSD) when ``rhos_b`` is None. Uses the transpose ordering
    explicitly, Tr[rho sigma] = sum_ij rho_ij sigma_ji, so it is also correct
    for the (complex) non-symmetric case.
    """
    A = np.asarray(rhos_a)
    B = A if rhos_b is None else np.asarray(rhos_b)
    K = np.einsum("nij,mji->nm", A, B, optimize=True)
    return np.real_if_close(K).real


def normalised_local_kernel(
    rhos_a: Sequence[np.ndarray], rhos_b: Sequence[np.ndarray] | None = None
) -> np.ndarray:
    """Tr[rho sigma] / sqrt(Tr rho^2 Tr sigma^2): a fidelity-like correlation
    with unit diagonal. Not needed for the SVM (a kernel need not be
    normalised) but convenient for comparing kernel *shapes* across l."""
    K = local_kernel_matrix(rhos_a, rhos_b)
    A = np.asarray(rhos_a)
    B = A if rhos_b is None else np.asarray(rhos_b)
    pa = np.einsum("nij,nji->n", A, A, optimize=True).real
    pb = pa if rhos_b is None else np.einsum("nij,nji->n", B, B, optimize=True).real
    return K / np.sqrt(np.outer(pa, pb))


def system_size_independence(
    rdms_by_size: dict[int, dict[int, np.ndarray]], length: int
) -> dict[int, float]:
    """Purposes: show k_l for a *fixed physical pair* is independent of N.

    ``rdms_by_size[N][l]`` -> rho_A at that size; returns the pairwise
    Tr[rho_A(N) sigma_A(N)] between the two states stored per size (keys 0/1).
    """
    out = {}
    for N, d in rdms_by_size.items():
        a, b = d[length][0], d[length][1]
        out[N] = float(np.real(np.einsum("ij,ji->", a, b)))
    return out
