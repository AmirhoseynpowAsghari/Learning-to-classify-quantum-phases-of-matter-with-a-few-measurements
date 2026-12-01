# Cluster jobs: what was not run in the sandbox, and how to run it

Everything in this repository ran on 2 cores / 3 GB. The jobs below are the
ones that need more, with the exact knobs to turn and a cost estimate scaled
from measured timings (**~1.5 core-seconds per ground state** at N=50, D=20,
8 sweeps; ~1 s per kernel evaluation of 200x300 entries; the shot Monte Carlo
is negligible).

Reference points measured in the sandbox:

| workload | wall time (2 cores) |
|---|---|
| DMRG N=50, D=20, one state | 0.9-1.5 s |
| `fig4_compute.py` (36 DMRG + 36 kernels + MC) | 40 s |
| `fig5_compute.py` (337 states + 6 block sizes) | 210 s |
| DMRG N=48, D=20 (paramagnet, chi=7) | 0.8 s |

---

## J1. Full-resolution subsystem-kernel study (highest value, cheapest)

`scripts/fig5_compute.py` uses a reduced `13x17` test grid to fit the sandbox
budget. Set

```python
GRID_NK, GRID_NH = 26, 33      # matches figures 1-3
LENGTHS = (2, 3, 4, 5, 6, 8, 10, 12)
N_WORKERS = 16                 # add this: currently hard-coded to 2
```

and run with `OMP_NUM_THREADS=1` per worker (the scripts already set this).
Cost: 858 + 120 states = ~1000 states -> **~25 min on 16 cores**. Memory is the
constraint at l=12: a single reduction is 4096^2 doubles = 134 MB, and the
stack of 1000 is 134 GB, so **do not** hold all reductions at l>=12 in memory.
Either cap `LENGTHS` at 10 (8 MB per reduction, 8 GB total -- still too much:
cap at l=10 for the DMRG pass and compute l=12 for a *subset* of points), or
store reductions to disk per point and compute the Gram matrix in blocks
(`local_kernel_matrix` accepts chunks; stream them).

## J2. Direct test of the extrapolation (kills the main caveat of the paper)

The paper's large-N claims use `k(N') = k(50)**(N'/50)`, validated only for the
decay *rate* at N<=48. Do a real N scan:

```python
# scripts/fig6_compute.py (copy fig1_compute.py): N in (50, 100, 150, 200)
N_VALUES = [50, 100, 150, 200]
GRID_NK, GRID_NH = 13, 17      # keep small: this is about N, not resolution
MAX_BOND = 20
```

Cost: 4 x 341 states; N=200 is roughly 4-6x the N=50 cost per state ->
**~8 core-hours**. Output: measured accuracy and S90 versus N, to be overlaid
on figure 1(c,f). If the measured curve matches the extrapolation, the caveat
disappears from the paper.

## J3. Bond-dimension sweep (the other frozen parameter)

`MAX_BOND = 20` is frozen throughout, so truncation error is fixed at its N=50
value. Sweep `MAX_BOND in (4, 8, 20, 40, 80)` in `fig1_compute.py` with the
same grid. D=80 at N=50 is ~10-20x the D=20 cost -> **~2 core-hours** for five
values. This decides whether the floating phase (gapless, entanglement grows
logarithmically) is limited by D, which the paper currently only flags.

## J4. SPT/cluster model (the strongest physics extension)

`scripts/fig3_compute.py`, N=41, D=150. Add the Z2xZ2 sector projection
(4 sectors per training point) -- `qpom/parity.py` already has the two
generators in `operators.py`; generalise `sector_pair_by_projection` to a list
and take the 4 combinations, compressing the projected MPS back to D.

```python
MAX_BOND = 150
GRID_NH, GRID_NK = 30, 30      # the paper's resolution
LENGTHS = (2, 3, 4, 6, 8)
```

Cost: a 30x30 grid plus 50 training points is 950 states at D=150; measured
D=150 sweeps are ~30-60 s/state on one core -> **~12 core-hours** for the
states, plus the block reductions. This tests two paper claims at once: whether
the `h ~ 0` misclassification band is a degeneracy artefact, and whether the
local kernel works when the order is topological (string order rather than a
local order parameter) -- a genuinely open question, since `k_l` for small `l`
may be *blind* to an SPT phase. That would be a real finding either way.

## J5. Two dimensions (the largest scope increase)

Transverse-field Ising model on a 4x4 and 4x5 square lattice, exact
diagonalisation (2^20 = 1M states, sparse, trivial on a cluster):

```
H = -J sum_<ij> Z_i Z_j - h sum_i X_i,   h_c/J = 3.04438
```

Build the fidelity kernel from exact ground states, classify the paramagnet
from the ferromagnet, and check where the learned boundary sits relative to
`h_c` and how it drifts with lattice size. The kernel concentration is far
worse in 2D (area-law entanglement), so this is the natural stress test of both
figure 1 and figure 2. Cost: minutes to hours; the bottleneck is bookkeeping,
not CPU. No new physics library needed (scipy sparse + `qpom/kernel.py`).

## J6. Hardware cameo (optional, N=4-6)

Train on exact ground states of a 4-6 site ANNNI chain (ED, seconds), then
measure `W = sum_i alpha_i y_i rho(x_i)` on a device with a swap test between
the test state and each training state. At these sizes the circuit is shallow
and the observable is a 2^6 x 2^6 matrix, so this is a fidelity demonstration
rather than a scaling experiment -- but it is the step that turns "measurable
in principle" into "measured". IBM/IQM free tiers are sufficient.

---

## Practical notes

* Every compute script pins BLAS/OpenMP to one thread per process before
  importing numpy; keep that and parallelise with `ProcessPoolExecutor`
  (`N_WORKERS`), otherwise thread oversubscription costs 1-2 orders of
  magnitude (measured).
* Results are cached: `data/fig4_finitesize.pkl`, `data/fig5_rdm_cache.pkl`.
  Delete the cache after changing `LENGTHS` or the grid, or the script will
  happily mix resolutions.
* `scripts/*_plot.py` never recompute anything, so re-plotting with a different
  C or colour scheme is instant on the login node.
