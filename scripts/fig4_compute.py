#!/usr/bin/env python3
"""P1 scaling analysis: is the fidelity kernel's measurement budget really
"few measurements" once the system gets larger?

First experiment of the follow-up project (see notes/P1_scaling_and_shots.md).
Uses the cached kernels in ``data/fig1.pkl`` (N = 50, DMRG D = 20) plus a small
set of *new* finite-size DMRG runs, and finishes in a couple of minutes on two
cores.

What is measured
----------------
1. **Kernel concentration.** k = |<psi|phi>|^2 is a 2N-body overlap, so
   k ~ exp(-a N). We measure the per-site decay rate a = -ln k / N for the
   in-distribution (figure 1b) and out-of-distribution (figure 1c) training
   sets.

2. **Finite-size validation of the extrapolation.** The cached run is a single
   size (N = 50), so any statement about larger N needs an ansatz. We test it
   directly: rerun DMRG at N = 16, 24, 32, 48 for a ladder of parameter pairs
   and check that a(x,y) is already converged in N (and that
   k(N_new) ~ k(N)**(N_new/N)).

3. **Learning side.** Under that ansatz, k(N') = k(50)**(N'/50), so the cached
   kernels can be propagated to N' = 100...800 and the SVM re-solved at each
   size, for three kernel variants: the paper's global squared fidelity, the
   amplitude kernel sqrt(k) (PSD by construction), and the per-site
   (intensive) kernel k**(1/N).

4. **Measurement side.** Only test states are measured, so the training kernel
   is exact and only K_test_train is noisy; each entry costs S swap-test
   repetitions with Var(k_hat) = (1-k^2)/S. Monte-Carlo accuracy vs S for
   every (dataset, variant, N'), compared with the analytic budget and with
   the "shots needed to resolve the per-site kernel to 10%" curve.

Everything is a noiseless-state, perfect-swap-test lower bound (qpom/shots.py).

Usage: python3 scripts/fig4_compute.py [--no-dmrg]
Output: data/fig4.pkl, data/fig4.json (+ data/fig4_finitesize.pkl cache)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qpom import kernel as kern
from qpom.dmrg import ground_state
from qpom.operators import annni_mpo, parity_mpo_annni
from qpom.parity import expectation, sector_pair_by_projection
from qpom.shots import measured_kernel, required_shots_relative, shot_grid

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PKL_PATH = DATA_DIR / "fig4.pkl"
JSON_PATH = DATA_DIR / "fig4.json"
FS_PKL = DATA_DIR / "fig4_finitesize.pkl"

N_SIM = 50  # system size of the cached figure-1 run
N_EMUL = [50, 100, 200, 400, 800]
VARIANTS = {
    "global": None,
    "amplitude": lambda K, n: kern.amplitude(K),
    "intensive": lambda K, n: kern.intensive(K, n),
}
C_GRID = (0.1, 1.0, 10.0, 100.0)
N_REPS = 12
N_FOLDS = 5
SEED = 20251201

# finite-size DMRG validation of the decay-density ansatz
FS_N = [16, 24, 32, 48]
# NB: the pairs must be *far* in parameter space, not near-diagonal. A first
# version of this list used separations of delta h = 0.05, for which the decay
# rate is a ~ 5e-4 -- four orders of magnitude below the a ~ 0.04 that sets the
# out-of-distribution shot budget, so it validated the wrong regime.
FS_PAIRS = [
    ((0.30, 0.25), (0.30, 1.50)),  # h=0.25 -> deep paramagnet, same phase
    ((0.30, 0.25), (0.30, 2.00)),  # h=0.25 -> far paramagnet
    ((0.50, 0.25), (0.50, 1.00)),  # across the k = 1/2 multicritical point
    ((0.20, 0.25), (0.20, 1.50)),  # ferromagnet -> paramagnet
    ((0.90, 0.20), (0.90, 1.00)),  # antiphase -> paramagnet
]
FS_MAX_BOND = 20
FS_SWEEPS = 8


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def transform_matrix(K: np.ndarray, variant: str, n_sites: int) -> np.ndarray:
    f = VARIANTS[variant]
    return np.array(K, dtype=float) if f is None else f(K, n_sites)


def variant_kernel(K_base: np.ndarray, variant: str, n_sites: int) -> np.ndarray:
    """The kernel seen by the classifier at size ``n_sites``.

    The per-site variant is built from the *base* N=50 matrix rather than by
    emulating and then rooting: k**(gamma) followed by **(1/N) is algebraically
    k**(1/50) but numerically it underflows (0.5**16 = 1.5e-5 is fine, but
    1e-30**16 = 0 in float64), which silently zeroed small entries and made the
    N=800 row differ from every other N for a kernel that is invariant by
    construction.
    """
    if variant == "intensive":
        return kern.intensive(K_base, N_SIM)
    K = emulate(K_base, n_sites)
    f = VARIANTS[variant]
    return np.array(K, dtype=float) if f is None else f(K, n_sites)


def emulate(K: np.ndarray, n_new: int) -> np.ndarray:
    return K if n_new == N_SIM else kern.emulate_larger_system(K, N_SIM, n_new)


def select_C(K: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """Pick C by stratified k-fold CV on the *training* kernel only.

    Grouping caveat: each physical parameter point contributes two states (the
    two Z2 parity sectors), so folds are not independent across copies of a
    point. The copies are exactly orthogonal, so this leaks far less than
    duplicated states would; it is noted rather than corrected, and it never
    touches the test set.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    best_C, best_acc = C_GRID[0], -1.0
    # Strict improvement only: CV accuracies that tie to within 1e-9 keep the
    # smaller C. Without this, the per-site kernel matrix -- which is *exactly*
    # invariant under the size extrapolation -- had its selected C flip between
    # 1 and 100 across N because of 1e-16 floating-point differences in
    # k**(gamma/N), producing spurious 0.98 -> 0.90 jumps in the accuracy
    # curve at fixed kernel.
    for C in C_GRID:
        accs = []
        for tr, te in skf.split(K, y):
            m = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(K[np.ix_(tr, tr)], y[tr])
            accs.append(np.mean(m.predict(K[np.ix_(te, tr)]) == y[te]))
        acc = float(np.mean(accs))
        if acc > best_acc + 1e-9:
            best_C, best_acc = C, acc
    return best_C, best_acc


def accuracy_block(K_train, K_test, y_train, y_test, variant, n_sites, dataset):
    Ktr = variant_kernel(K_train, variant, n_sites)
    Kte = variant_kernel(K_test, variant, n_sites)
    C, cv_acc = select_C(Ktr, y_train)
    model = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(Ktr, y_train)
    pred = model.predict(Kte)
    nn_pred = y_train[Kte.argmax(axis=1)]
    row_max = Kte.max(axis=1)
    margins = np.abs(model.decision_function(Kte))
    return dict(
        dataset=dataset, variant=variant, n_sites=n_sites, C=C, cv_acc=cv_acc,
        acc=float(np.mean(pred == y_test)),
        acc_nn_fallback=float(np.mean(np.where(row_max > 0.3, pred, nn_pred) == y_test)),
        acc_nn_only=float(np.mean(nn_pred == y_test)),
        frac_dead_rows=float(np.mean(row_max < 0.3)),
        mean_kernel=float(Kte.mean()),
        psd=kern.psd_diagnostics(Ktr),
        concentration=kern.concentration_stats(Kte),
        margin_median=float(np.median(margins.min(axis=1))),
        alpha_l1=float(np.abs(model.dual_coef_).sum()),
    ), model


def margin_shot_bound(alpha_l1: float, margin: float) -> float:
    """Analytic shot budget from the decision-function margin,
    S >= (2 sum_i |alpha_i| / margin)^2 (qpom.shots.required_shots_for_margin)."""
    if margin <= 0:
        return float("inf")
    return float((2.0 * alpha_l1 / margin) ** 2)


def shot_curve(K_train, K_test, y_train, y_test, variant, n_sites, dataset, model, rng):
    """Monte-Carlo test accuracy vs swap-test shots per kernel entry."""
    shots_list = shot_grid(1, 10**8, 9)
    K_emul = emulate(K_test, n_sites)
    f = VARIANTS[variant]
    accs, accs_fb = [], []
    for S in shots_list:
        a, af = [], []
        for _ in range(N_REPS):
            K_noisy = measured_kernel(K_emul, int(S), rng, transform=f, n_sites=n_sites)
            pred = model.predict(K_noisy)
            a.append(np.mean(pred == y_test))
            nn_pred = y_train[K_noisy.argmax(axis=1)]
            af.append(np.mean(np.where(K_noisy.max(1) > 0.3, pred, nn_pred) == y_test))
        accs.append(float(np.mean(a)))
        accs_fb.append(float(np.mean(af)))
    return dict(dataset=dataset, variant=variant, n_sites=n_sites,
                shots=shots_list.astype(float),
                acc=np.array(accs), acc_nn_fallback=np.array(accs_fb))


def shots_needed(shots, acc, target=0.9):
    ok = np.where(np.asarray(acc) >= target)[0]
    return float(shots[ok[0]]) if len(ok) else float("inf")


# --------------------------------------------------------------------------
# finite-size validation (real DMRG)
# --------------------------------------------------------------------------
def _fs_solve(args):
    N, k, h = args
    res = ground_state(annni_mpo(N, k, h), FS_MAX_BOND, max_sweeps=FS_SWEEPS, tol=1e-8)
    pm = parity_mpo_annni(N)
    plus, minus = sector_pair_by_projection(res.mps, pm)
    return (N, k, h), plus, minus


def finitesize_validation() -> dict:
    """Measure a(x,y) = -ln k / N at several N with the same DMRG pipeline.

    Each state is projected onto definite Z2 parity, and for two parameter
    points we take the *largest* of the four (sector, sector) squared overlaps
    -- the best-matching pair, which is the quantity that is well defined even
    when the ground space is a doublet.
    """
    if FS_PKL.exists():
        print(f"  (using cached {FS_PKL.name})")
        return pickle.load(open(FS_PKL, "rb"))

    points = sorted({p for pair in FS_PAIRS for p in pair})
    jobs = [(N, k, h) for N in FS_N for (k, h) in points]
    states = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, (key, plus, minus) in enumerate(ex.map(_fs_solve, jobs), 1):
            states[key] = (plus, minus)
            print(f"  [{i}/{len(jobs)}] N={key[0]} (k,h)={key[1:]}  "
                  f"bond={plus.max_bond()}  {time.time()-t0:.0f}s", flush=True)

    out = {"N": [], "pairs": {}, "sector_purity": {}}
    for N in FS_N:
        out["N"].append(N)
        for p0, p1 in FS_PAIRS:
            key = f"{p0}->{p1}"
            best = 0.0
            for s0, s1 in ((0, 0), (1, 1), (0, 1), (1, 0)):
                ov = complex(states[(N, *p0)][s0].H @ states[(N, *p1)][s1])
                best = max(best, abs(ov) ** 2)
            out["pairs"].setdefault(key, []).append(best)
            print(f"  N={N:3d}  {key:32s}  k={best:.3e}  a={-np.log(best)/N:.4f}")
    out["N"] = np.array(out["N"])
    out["pairs"] = {k: np.array(v) for k, v in out["pairs"].items()}
    with open(FS_PKL, "wb") as f:
        pickle.dump(out, f)
    return out


# --------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    d = pickle.load(open(DATA_DIR / "fig1.pkl", "rb"))
    datasets = {
        "b": dict(Ktr=d["K_train_b"], ytr=np.asarray(d["train_b_states_labels"]),
                  Kte=d["K_test_train_b"], yte=np.asarray(d["test_true_labels"])),
        "c": dict(Ktr=d["K_train_c"], ytr=np.asarray(d["train_c_states_labels"]),
                  Kte=d["K_test_train_c"], yte=np.asarray(d["test_true_labels"])),
    }
    rng = np.random.default_rng(SEED)

    print("=== 1. per-site kernel decay at N = 50 (cached data) ===")
    decay_summary = {}
    for name, ds in datasets.items():
        a = kern.decay_density(ds["Kte"], N_SIM)
        row_max = ds["Kte"].max(axis=1)
        a_row = -np.log(np.clip(row_max, 1e-300, 1.0)) / N_SIM
        same = ds["ytr"][ds["Kte"].argmax(axis=1)] == ds["yte"]
        cstats = kern.concentration_stats(ds["Kte"])
        decay_summary[name] = dict(decay_all=a.ravel(), decay_nearest=a_row,
                                   row_max=row_max, same_class_frac=float(same.mean()),
                                   concentration=cstats)
        print(f"  ({name}) median row-max k = {np.median(row_max):.2e}, "
              f"a_nearest(median) = {np.median(a_row):.4f}, "
              f"dead rows = {cstats['frac_row_max_below_1e6']:.3f}")

    print("=== 2. finite-size validation of the decay-density ansatz (DMRG) ===")
    fs = {} if "--no-dmrg" in sys.argv else finitesize_validation()

    print("=== 3. noiseless accuracy vs extrapolated N ===")
    acc_rows, models = [], {}
    for name, ds in datasets.items():
        for variant in VARIANTS:
            for N in N_EMUL:
                row, model = accuracy_block(ds["Ktr"], ds["Kte"], ds["ytr"],
                                            ds["yte"], variant, N, name)
                row["shots_margin_bound"] = margin_shot_bound(row["alpha_l1"],
                                                             row["margin_median"])
                acc_rows.append(row)
                models[(name, variant, N)] = model
                print(f"  ({name}) {variant:9s} N={N:4d} C={row['C']:6.1f} "
                      f"acc={row['acc']:.3f} nn-only={row['acc_nn_only']:.3f} "
                      f"fb={row['acc_nn_fallback']:.3f} "
                      f"k_mean={row['mean_kernel']:.1e} "
                      f"mineig={row['psd']['min_eig']:+.1e} "
                      f"effrank={row['psd']['eff_rank']:.1f}")

    print("=== 4. Monte-Carlo shot budget ===")
    curves = []
    for name, ds in datasets.items():
        for variant in VARIANTS:
            for N in N_EMUL:
                c = shot_curve(ds["Ktr"], ds["Kte"], ds["ytr"], ds["yte"],
                               variant, N, name, models[(name, variant, N)], rng)
                c["S90"] = shots_needed(c["shots"], c["acc"])
                c["S90_nn"] = shots_needed(c["shots"], c["acc_nn_fallback"])
                curves.append(c)
                print(f"  ({name}) {variant:9s} N={N:4d} S90={c['S90']:.0e} "
                      f"(nn {c['S90_nn']:.0e})  [{time.time()-t0:.0f}s]", flush=True)

    print("=== 5. analytic shot budget for the per-site kernel ===")
    shots_analytic = {}
    for name, ds in datasets.items():
        a_row = decay_summary[name]["decay_nearest"]
        a_med = float(np.median(a_row))
        per_N = {}
        for N in N_EMUL:
            S_row = required_shots_relative(a_row, N, rel_tol=0.1)
            per_N[N] = dict(
                median=float(np.median(S_row)),
                p16=float(np.percentile(S_row, 16)),
                p84=float(np.percentile(S_row, 84)),
                p99=float(np.percentile(S_row, 99)),
            )
        shots_analytic[name] = dict(decay_rate_median=a_med, decay_rate_p84=float(np.percentile(a_row, 84)),
                                    per_N=per_N)
        print(f"  ({name}) a_med={a_med:.4f} a_p84={np.percentile(a_row, 84):.4f}  " +
              "  ".join(f"N={N}:{per_N[N]['median']:.1e}" for N in N_EMUL))

    payload = dict(
        config=dict(N_SIM=N_SIM, N_EMUL=N_EMUL, C_GRID=C_GRID, N_REPS=N_REPS,
                    N_FOLDS=N_FOLDS, SEED=SEED, FS_N=FS_N, FS_PAIRS=FS_PAIRS),
        decay_summary=decay_summary, finitesize=fs, accuracy_rows=acc_rows,
        shot_curves=curves, shots_analytic=shots_analytic,
    )
    with open(PKL_PATH, "wb") as f:
        pickle.dump(payload, f)

    summary = dict(
        config=payload["config"],
        psd={f"{r['dataset']}/{r['variant']}": r["psd"] for r in acc_rows if r["n_sites"] == N_SIM},
        accuracy={f"{r['dataset']}/{r['variant']}": {N: None for N in N_EMUL} for r in acc_rows},
        shots=[dict(dataset=c["dataset"], variant=c["variant"], n_sites=c["n_sites"],
                    S90=None if c["S90"] == float("inf") else c["S90"],
                    S90_nn=None if c["S90_nn"] == float("inf") else c["S90_nn"])
               for c in curves],
        shots_analytic=shots_analytic,
    )
    for r in acc_rows:
        summary["accuracy"][f"{r['dataset']}/{r['variant']}"][r["n_sites"]] = round(r["acc"], 4)
    with open(JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {PKL_PATH}, {JSON_PATH}")


if __name__ == "__main__":
    main()
