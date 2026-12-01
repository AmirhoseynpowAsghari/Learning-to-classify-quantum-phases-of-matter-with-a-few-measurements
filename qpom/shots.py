"""Measurement (shot) budget for the fidelity-kernel classifier.

The base paper's title promises that the trained observable can be evaluated
with "a few measurements", and proves that the *number of training points*
entering the observable is at most quadratic. What it does not analyse is how
the number of **shots per kernel entry** must scale with the system size N.
That is what this module models, because it turns out to be the binding
constraint.

Setup. Only the *test* states are assumed to come from a device, so the
training kernel K_train is exact (computed classically from the training MPS),
while each test-train entry k(x, y_i) = Tr[rho(x) rho(y_i)] has to be measured.

Swap-test statistics. For two pure states in a single copy, the ancilla
measurement is a Bernoulli variable with

    P(0) = (1 + k) / 2,        k = |<psi_x|psi_y>|^2 ,

so S repetitions give k_hat = 2 p_hat - 1 with

    Var(k_hat) = (1 - k^2) / S          (standard deviation ~ 1/sqrt(S)).

Because the classifier's decision function is f(x) = b + sum_i alpha_i y_i k_i,
its noise is

    sigma_f = sqrt( sum_i alpha_i^2 (1 - k_i^2) / S ) <= (sum_i |alpha_i|) / sqrt(S),

so resolving a margin delta = |f(x)| requires S >~ (2 sum_i |alpha_i| / delta)^2.
Since same-phase fidelities decay as k ~ exp(-a N) with a = O(1) (the
orthogonality catastrophe), delta itself decays exponentially and the budget
becomes exponential in N. The same argument holds for any monotone transform
of k (amplitude, per-site root): an experiment measures k first and transforms
afterwards, so the information about an exponentially small k still has to be
extracted from ~1/sqrt(S)-precision data. ``required_shots_relative`` makes
that precise for the per-site kernel.

Everything here is deliberately a *model* of a measurement, not a simulation
of one: it assumes perfect state preparation and a noiseless swap test, so the
numbers below are a lower bound on the true hardware cost.
"""
from __future__ import annotations

import numpy as np


def swap_test_kernel_estimates(
    kernel_true: np.ndarray, shots: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample measured estimates of a squared-fidelity kernel matrix.

    Each entry k is measured with ``shots`` swap-test repetitions, i.e.
    Binomial(shots, (1+k)/2) successes, giving k_hat = 2 p_hat - 1 clipped to
    [0, 1] (a measured fidelity cannot be negative).
    """
    K = np.clip(np.asarray(kernel_true, dtype=float), 0.0, 1.0)
    p = 0.5 * (1.0 + K)
    successes = rng.binomial(int(shots), p)
    k_hat = 2.0 * successes / float(shots) - 1.0
    return np.clip(k_hat, 0.0, 1.0)


def measured_kernel(
    kernel_true: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    transform=None,
    n_sites: int | None = None,
) -> np.ndarray:
    """Measure, then transform -- the order an experiment is forced into.

    ``transform`` is any callable ``(K, n_sites) -> K`` from ``qpom.kernel``
    (``amplitude``, ``intensive``, ...). Applying it *after* the noisy
    measurement is the whole point: a per-site root of the true kernel would
    look perfectly well conditioned, but a per-site root of a *measured*
    kernel inherits the exponentially bad relative error of the underlying k.
    """
    k_hat = swap_test_kernel_estimates(kernel_true, shots, rng)
    if transform is None:
        return k_hat
    if n_sites is None:
        raise ValueError("n_sites is required when a transform is applied")
    return transform(k_hat, n_sites)


def decision_noise(alpha: np.ndarray, kernel_true: np.ndarray, shots: int) -> np.ndarray:
    """Per-test-point standard deviation of f(x) induced by shot noise.

    alpha is the (n_train,) vector of SVM dual coefficients for one binary
    sub-problem; kernel_true is the (n_test, n_train) matrix of exact entries.
    """
    a = np.asarray(alpha, dtype=float)
    K = np.clip(np.asarray(kernel_true, dtype=float), 0.0, 1.0)
    var = (1.0 - K**2) @ (a**2)
    return np.sqrt(np.clip(var, 0.0, None) / float(shots))


def required_shots_for_margin(
    alpha_l1: float, margin: np.ndarray, safety: float = 2.0
) -> np.ndarray:
    """Analytic shot budget to resolve decision-function margins.

    S >= (safety * sum_i |alpha_i| / margin)^2. ``margin`` is the (positive)
    distance of f from the decision boundary; exponentially small margins
    therefore demand exponentially many shots.
    """
    m = np.clip(np.asarray(margin, dtype=float), 1e-300, None)
    return (safety * abs(alpha_l1) / m) ** 2


def required_shots_relative(
    decay_rate: np.ndarray, n_sites: int, rel_tol: float = 0.1
) -> np.ndarray:
    """Shots needed to resolve the *per-site* kernel to relative accuracy.

    For a pair with k = exp(-a N), the per-site kernel k^(1/N) = exp(-a) has
    relative error (1/N) * (sigma_k / k) = (1/N) * exp(aN) / sqrt(S). Demanding
    relative accuracy ``rel_tol`` gives

        S >= exp(2 a N) / (N^2 rel_tol^2),

    i.e. the per-site root buys a factor N^2 -- and nothing else. The
    exponential in N is untouched, which is the central quantitative point.
    """
    a = np.asarray(decay_rate, dtype=float)
    with np.errstate(over="ignore"):
        # overflow -> inf is the correct answer here: no finite number of shots
        return np.exp(2.0 * a * n_sites) / (float(n_sites) ** 2 * rel_tol**2)


def shot_grid(shots_min: int = 1, shots_max: int = 10**7, n: int = 8) -> np.ndarray:
    """Logarithmically spaced integer shot counts."""
    grid = np.unique(np.logspace(np.log10(shots_min), np.log10(shots_max), n).astype(int))
    return grid
