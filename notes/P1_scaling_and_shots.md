# P1 — Does "a few measurements" survive larger systems?

*First experiment of the follow-up project on
Khosrojerdi, Pereira, Cuccoli & Banchi, Quantum Sci. Technol. **10**, 025006 (2025).*

**Question.** The base paper's title promises that the trained observable can be
evaluated with *a few measurements*, and proves the number of training points
entering it is at most quadratic. It never asks how the number of **shots per
kernel entry** scales with the system size N. This analysis measures exactly
that, and finds that the answer depends on a quantity the paper does not
discuss: how far the test state is from the training manifold.

**Status.** Working, reproducible, ~40 s on two cores: `scripts/fig4_compute.py`
→ `data/fig4.pkl`, then `scripts/fig4_plot.py` → `figures/figure4.png`.
Uses only the cached N = 50 kernels in `data/fig1.pkl` plus 36 new DMRG runs at
N = 16, 24, 32, 48.

---

## 1. Why the kernel must decay (and why that is the whole story)

The squared fidelity is a 2N-body overlap:

    k(x,y) = Tr[rho(x) rho(y)] = |<psi(x)|psi(y)>|^2

Two ground states of a gapped local Hamiltonian that are *not* macroscopically
close are orthogonal in the thermodynamic limit — the orthogonality
catastrophe. Empirically (figure 4b), the decay is clean and exponential,

    k(x,y) ~ exp(-a(x,y) N),      a = O(1),

with the **per-site rate** a(x,y) = -ln k/N a genuine intensive quantity: the
"fidelity density" of the quantum-phase-transition literature, whose second
derivative in parameter space is the fidelity susceptibility.

Since the kernel is the *entire* input to the classifier, its N-dependence
controls the learning problem *and* — once the test states come from a device
— the measurement problem.

## 2. Finite-size check before extrapolating anywhere

The cached run is a single size, so any statement about larger N is an ansatz:
k(N') = k(50)^(N'/50), i.e. "a(x,y) is already converged at N = 50". That is
checkable, so it was checked (figure 4a) with real DMRG at N = 16, 24, 32, 48,
for five parameter pairs spanning the relevant distances and phases:

| pair (k,h) -> (k,h) | a(N=48) | a_inf from fit a + c/N | a48/a_inf |
|---|---|---|---|
| (0.30,0.25) -> (0.30,1.50) | 0.3385 | 0.3588 | 0.94 |
| (0.30,0.25) -> (0.30,2.00) | 0.3642 | 0.3848 | 0.95 |
| (0.50,0.25) -> (0.50,1.00) | 0.0467 | 0.0460 | 1.02 |
| (0.20,0.25) -> (0.20,1.50) | 0.3392 | 0.3558 | 0.95 |
| (0.90,0.20) -> (0.90,1.00) | 0.3199 | 0.3414 | 0.94 |

So a(x,y) converges from below as ~1 - 1/N. **Consequence, in the convenient
direction:** at N = 50 the rate is ~5% below its limit, so the extrapolation
*underestimates* the decay at large N. Every shot count below is therefore a
**lower bound** — the real requirement is slightly worse. Two caveats worth
stating in the paper: (i) it is a 5-point fit at one bond dimension
(D = 20), and (ii) the near-critical pair (0.5, 0.25)→(0.5, 1.0) barely decays
at all (a ≈ 0.047, flat in N) — the multicritical point k = 1/2 is where
fidelities stay large.

## 3. Results (ANNNI, N = 50 data, figure 4c–f)

Test accuracy against the theoretical labels, and the median overlap with the
nearest training state:

| setting | N = 50 | N = 200 | N = 800 |
|---|---|---|---|
| in-distr. (fig 1b), nearest overlap | 0.99 | 0.95 | 0.83 |
| in-distr., global kernel (SVM / 1-NN) | **0.972** / 0.978 | 0.759 / 0.978 | 0.753 / 0.978 |
| in-distr., per-site kernel | 0.962 | 0.962 | 0.962 |
| out-of-distr. (fig 1c), nearest overlap | 0.115 | 1.7e-4 | 8.8e-16 |
| out-of-distr., global kernel (SVM / 1-NN) | **0.346** / 0.935 | 0.068 / 0.935 | 0.045 / 0.935 |
| out-of-distr., per-site kernel | 0.945 | 0.945 | 0.945 |

Shots per kernel entry needed to reach 90% accuracy (Monte Carlo over 12
repetitions, perfect swap test, noiseless states):

| setting | N = 50 | N = 100 | N ≥ 200 |
|---|---|---|---|
| in-distr., global + 1-NN | 1e2 | 1e2 | 1e4 → 1e6 → unreachable |
| out-of-distr., global + 1-NN | 1e4 | 1e8 | unreachable |
| out-of-distr., per-site kernel | unreachable | unreachable | unreachable |

The last row is not a bug: to resolve k^(1/N) you need the *relative* error of
k, and Var(k_hat) = (1-k^2)/S is an **absolute** error. Rooting an absolute
error amplifies it by 1/(N k), so the per-site kernel's shot budget is

    S >~ exp(2 a N) / (N^2 eps^2),        (qpom.shots.required_shots_relative)

i.e. still exponential, with only an N^2 consolation prize: 3 shots at N = 50,
2e26 at N = 800 for a = 0.043. The 1e4 → 1e8 → unreachable progression in the
table above is exactly the "per-site relative precision" statement applied to
the nearest training state.

## 4. Five findings

1. **The fidelity kernel concentrates towards the identity matrix, not towards
   a constant.** Self-overlap is 1 by normalisation while every off-diagonal
   entry decays, so K → δ_xy. The effective rank therefore *grows* with N
   (4.6 → 30.3 in distribution; figure 4d) instead of collapsing. As a result
   the α-weighted sum in f(x) = b + Σ_i α_i y_i k(x_i,x) loses all input
   dependence and the SVM returns its bias: accuracy falls 0.972 → 0.753 in
   distribution, and 0.346 → 0.045 out of distribution (figure 4c).

2. **A nearest-neighbour rule on the same kernel does not collapse** (0.978 and
   0.935, flat in N). This is a scaling explanation for the bug documented in
   the base repo's README: the out-of-distribution failure was not a coding
   accident peculiar to h = 0.25, it is what a kernel SVM must do once the
   kernel loses its off-diagonal structure. Reproducing the repo's known
   pre-fix number (34.6% here, 34.6% there) is a useful cross-check that this
   independent pipeline is doing the same thing.

3. **The per-site kernel fixes the learning side and ruins the measurement
   side.** k^(1/N) is N-invariant by construction (hence the flat 0.945 row),
   which removes the concentration of finding 1 — but it is not PSD (smallest
   eigenvalue -1.2 in distribution, -0.6 out of distribution, on a matrix with
   unit diagonal), it degenerates towards a rank-1 all-ones matrix (effective
   rank 1.4), and its shot budget is the *worst* of the three (needs the
   relative precision of a number that is exponentially small in absolute
   terms). Any monotone transform of a globally decaying kernel hits one or
   the other wall.

4. **The binding resource is the distance from the training manifold, not N
   alone.** In distribution the nearest training state stays at overlap 0.83
   even at N = 800, so classification survives up to ~1e6 shots; out of
   distribution the nearest overlap is 1e-15 at N = 800 and no measurement
   recovers it. The exponential in N only bites once the test point is outside
   the training manifold — which is precisely the regime the paper advertises
   (train classically, test on a device).

5. **The loose shot bound is loose by ~1e3.** The standard estimate
   S >~ (2 Σ_i |α_i| / δ)^2 gives 2e5 (in distribution, N = 50) where the
   Monte Carlo needs 1e2, because noise adds in quadrature
   (σ_f^2 = Σ α_i^2 (1-k_i^2)/S) rather than linearly. Worth reporting in the
   paper as a caution: bounds of this type are not tight enough to decide
   feasibility, which is why the Monte Carlo is included.

## 5. What this means for the paper

The negative result is clean and, importantly, *constructive*: **within the
class of global-fidelity kernels there is no escape.** Concentration towards
the identity (learning failure) and amplification of shot noise by rooting
(measurement failure) are two sides of the same exponentially small number.
Combined with the exponential concentration results known for generic quantum
kernels (Thanasilp, Wang, Cerezo & Holmes, *Nat. Commun.* **15**, 5200 (2024)),
the conclusion is that the base paper's "few measurements" is a statement about
a fixed, modest N — it is not a scaling statement, and cannot be made one
without leaving the global-fidelity family.

The way out, and the natural second half of the paper: a **subsystem-fidelity
kernel**

    k_l(x,y) = Tr[rho_A(x) rho_A(y)],     A = l contiguous sites,

which (i) decays only as exp(-a l), so for fixed l it is O(1) and needs O(1)
shots regardless of N; (ii) requires only l qubits of the device, i.e. shallow
circuits and no global tomography; (iii) is **PSD by construction** (it is a
Hilbert–Schmidt inner product of PSD operators), unlike k^(1/N); and (iv)
introduces a genuinely new physics question — how large must l be to classify a
phase, and how does that compare with the correlation length / entanglement
length? That is the l-scaling experiment, and it is a "change of scale and
parameters" experiment with a claim attached.

## 6. Next three steps

1. **`qpom/localkernel.py` + `scripts/fig5_*`:** recompute DMRG states at
   N = 50 (the cache stores kernels only, not MPS), form rho_A for l = 2, 4, 6,
   8, 12 sites, build k_l, and measure accuracy vs l for both training sets.
   Expected: accuracy saturates at l ~ correlation length, with the
   out-of-distribution case needing a larger l.
2. **Shot budget for k_l:** same Monte-Carlo machinery, but now the measured
   object is a local observable, so S should be flat in N. Confirm that the
   exponential in figure 4f disappears — that is the constructive half of the
   paper.
3. **PSD audit:** report min eigenvalue for every kernel variant (already
   automated via `qpom.kernel.psd_diagnostics`) so no non-convex SVM is used
   silently.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/fig4_compute.py      # ~40 s (DMRG results are cached)
.venv/bin/python scripts/fig4_plot.py         # figures/figure4.png
```

`--no-dmrg` skips the finite-size runs and uses the cache
(`data/fig4_finitesize.pkl`) if present.

## Honest limitations

* Extrapolation, not simulation, above N = 50: validated at N ≤ 48 for the
  decay *rate* (5%), not for the classification accuracy itself.
* The emulated size keeps the training manifold fixed while N grows. A real
  N = 800 run would have a different, and possibly better-matched, training
  set; the claim is about the scaling of the kernel, not a prediction for a
  specific future run.
* Fixed bond dimension D = 20 throughout, so truncation error is frozen at its
  N = 50 level; the floating phase (gapless) is the least reliable region.
* Perfect state preparation and a perfect swap test: no hardware noise, no
  readout error. The reported budgets are optimistic lower bounds.
