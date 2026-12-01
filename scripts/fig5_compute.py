#!/usr/bin/env python3
"""Figure 5: subsystem-fidelity (local) kernel -- the constructive half.

Motivation: figure 4 shows that the global squared-fidelity kernel concentrates
towards the identity matrix as N grows, which forces an exponential shot budget.
Restricting the same fidelity kernel to a block A of l contiguous sites,

    k_l(x,y) = Tr[rho_A(x) rho_A(y)],

makes the kernel N-independent and O(1), so a swap test on l qubits costs O(1)
shots. This script measures what that costs in accuracy, and checks the three
structural claims: k_l is PSD, k_l is N-independent for fixed l, and k_l is
automatically blind to the global Z2 sector (so the section-2.1 treatment is
unnecessary for it).

New DMRG runs (N = 50, D = 20, both training sets of figure 1 plus a reduced
test grid), because the cached kernels do not include MPS and a local kernel
needs the states themselves.

Usage: python3 scripts/fig5_compute.py [--no-dmrg]
Output: data/fig5.pkl, data/fig5.json, data/fig5_rdm_cache.pkl (states)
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

from qpom.annni_phase import phase_label
from qpom.dmrg import ground_state
from qpom.kernel import psd_diagnostics
from qpom.localkernel import block_rdms, local_kernel_matrix
from qpom.operators import annni_mpo, parity_mpo_annni
from qpom.parity import sector_pair_by_projection
from qpom.shots import measured_kernel, shot_grid

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PKL_PATH = DATA_DIR / "fig5.pkl"
JSON_PATH = DATA_DIR / "fig5.json"
RDM_CACHE = DATA_DIR / "fig5_rdm_cache.pkl"

N = 50
MAX_BOND = 20
SWEEPS = 8
TOL = 1e-8
LENGTHS = (2, 3, 4, 5, 6, 8)
K_RANGE, H_RANGE = (0.0, 1.0), (0.0, 2.0)

# reduced grids (the full figure-1 resolution is a cluster job; see notes)
TRAIN_B_NK, TRAIN_B_NH = 8, 10
TRAIN_C_H, TRAIN_C_NK = 0.25, 40
GRID_NK, GRID_NH = 13, 17

C_GRID = (0.1, 1.0, 10.0, 100.0)
N_REPS = 12
N_FOLDS = 5
SEED = 20251201

# N-independence of k_l: same physical pair, four system sizes
FS_N = [16, 24, 32, 48]
FS_PAIRS = [
    ((0.30, 0.25), (0.30, 1.50)),
    ((0.30, 0.25), (0.30, 2.00)),
    ((0.20, 0.25), (0.20, 1.50)),
    ((0.90, 0.20), (0.90, 1.00)),
]


# --------------------------------------------------------------------------
def _solve_point(args):
    """DMRG at one (k,h) -> RDMs of the plain state and of both Z2 sectors."""
    k, h, want_sectors = args
    res = ground_state(annni_mpo(N, k, h), MAX_BOND, max_sweeps=SWEEPS, tol=TOL)
    plain = block_rdms(res.mps, LENGTHS)
    out = {"plain": plain, "energy": res.energy, "bond": res.max_bond}
    if want_sectors:
        plus, minus = sector_pair_by_projection(res.mps, parity_mpo_annni(N))
        out["plus"] = block_rdms(plus, LENGTHS)
        out["minus"] = block_rdms(minus, LENGTHS)
    return (k, h), out


def _solve_fs(args):
    """Same for the finite-size ladder (plus sector only)."""
    n, k, h = args
    res = ground_state(annni_mpo(n, k, h), MAX_BOND, max_sweeps=SWEEPS, tol=TOL)
    plus, _ = sector_pair_by_projection(res.mps, parity_mpo_annni(n))
    return (n, k, h), block_rdms(plus, LENGTHS)


def select_C(K, y, seed=0):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    best_C, best_acc = C_GRID[0], -1.0
    for C in C_GRID:
        accs = []
        for tr, te in skf.split(K, y):
            m = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(
                K[np.ix_(tr, tr)], y[tr])
            accs.append(np.mean(m.predict(K[np.ix_(te, tr)]) == y[te]))
        acc = float(np.mean(accs))
        if acc > best_acc + 1e-9:  # ties keep the smaller C
            best_C, best_acc = C, acc
    return best_C, best_acc


def shots_needed(shots, acc, target=0.9):
    ok = np.where(np.asarray(acc) >= target)[0]
    return float(shots[ok[0]]) if len(ok) else float("inf")


def main() -> None:
    t0 = time.time()
    ks_tb = np.linspace(*K_RANGE, TRAIN_B_NK + 2)[1:-1]
    hs_tb = np.linspace(*H_RANGE, TRAIN_B_NH + 2)[1:-1]
    train_b = [(float(k), float(h)) for k in ks_tb for h in hs_tb]
    train_c = [(float(k), TRAIN_C_H) for k in np.linspace(*K_RANGE, TRAIN_C_NK)]
    ks_t = np.linspace(*K_RANGE, GRID_NK)
    hs_t = np.linspace(*H_RANGE, GRID_NH)
    test = [(float(k), float(h)) for k in ks_t for h in hs_t]
    print(f"train_b {len(train_b)}  train_c {len(train_c)}  test {len(test)}")

    if RDM_CACHE.exists() and "--no-dmrg" not in sys.argv:
        print("reusing", RDM_CACHE.name)
        cache = pickle.load(open(RDM_CACHE, "rb"))
    else:
        cache = {"states": {}, "fs": {}}
        # One entry per *point*: the training and test sets overlap at
        # k in {0, 1/3, 1} on h = 0.25, and keying by set (rather than by
        # point) let a test job overwrite a training entry and drop its
        # parity sectors.
        train_pts = set(train_b) | set(train_c)
        jobs = [(k, h, (k, h) in train_pts)
                for (k, h) in sorted(train_pts | set(test))]
        print(f"=== DMRG: {len(jobs)} unique points, N={N}, D={MAX_BOND} ===")
        with ProcessPoolExecutor(max_workers=2) as ex:
            for i, (key, out) in enumerate(ex.map(_solve_point, jobs), 1):
                cache["states"][key] = out
                if i % 20 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
        print("=== finite-size ladder ===")
        fs_jobs = [(n, k, h) for n in FS_N for pair in FS_PAIRS for (k, h) in pair]
        with ProcessPoolExecutor(max_workers=2) as ex:
            for key, rdms in ex.map(_solve_fs, fs_jobs):
                cache["fs"][key] = rdms
        with open(RDM_CACHE, "wb") as f:
            pickle.dump(cache, f)

    # ---------------- kernels ----------------
    def stack(pts, sector):
        return {l: np.array([cache["states"][p][sector][l] for p in pts]) for l in LENGTHS}

    R = dict(
        tb_plus=stack(train_b, "plus"), tb_minus=stack(train_b, "minus"),
        tc_plus=stack(train_c, "plus"), tc_minus=stack(train_c, "minus"),
        test=stack(test, "plain"),
    )
    y_b = np.array([phase_label(*p) for p in train_b])
    y_c = np.array([phase_label(*p) for p in train_c])
    y_t = np.array([phase_label(*p) for p in test])

    print("=== accuracy vs block length l ===")
    results, kernels = [], {}
    for l in LENGTHS:
        for name, Rtr, ytr in (("b", R["tb_plus"][l], y_b), ("c", R["tc_plus"][l], y_c)):
            Ktr = local_kernel_matrix(Rtr)
            Kte = local_kernel_matrix(R["test"][l], Rtr)
            kernels[(name, l)] = (Ktr, Kte)
            C, cv = select_C(Ktr, ytr)
            m = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(Ktr, ytr)
            pred = m.predict(Kte)
            nn = ytr[Kte.argmax(axis=1)]
            psd = psd_diagnostics(Ktr)
            results.append(dict(
                dataset=name, length=int(l), C=C, cv_acc=cv,
                acc=float(np.mean(pred == y_t)), acc_nn=float(np.mean(nn == y_t)),
                psd=psd, k_mean=float(Kte.mean()),
                offdiag_sector=None,
            ))
            print(f"  ({name}) l={l:2d}  C={C:6.1f}  acc={results[-1]['acc']:.3f}  "
                  f"1-NN={results[-1]['acc_nn']:.3f}  min_eig={psd['min_eig']:+.1e}  "
                  f"eff_rank={psd['eff_rank']:.1f}")

    # sector robustness: k_l between the two Z2 representatives of one point
    print("=== Z2 sector robustness ===")
    sector = {}
    for l in LENGTHS:
        k_same = np.einsum("nij,nji->n", R["tb_plus"][l], R["tb_minus"][l]).real
        k_cross = local_kernel_matrix(R["tb_plus"][l])[~np.eye(len(train_b), dtype=bool)]
        sector[int(l)] = dict(plus_minus_mean=float(k_same.mean()),
                              plus_plus_mean=float(k_cross.mean()))
        print(f"  l={l:2d}: k(+,-)={k_same.mean():.4f}   k(+,+)[different points]={k_cross.mean():.4f}")

    # NB: the global (l = N) reference is quoted from figure 4 rather than
    # recomputed here. Recomputing it would need all 341 MPS held at once
    # (~300 MB) just to take overlaps; the figure-4 numbers (0.972 / 0.346 at
    # N = 50) come from the same training sets on the full 26x33 grid, and the
    # difference in test resolution is disclosed wherever they are compared.

    # ---------------- shot budget ----------------
    print("=== shot budget vs l ===")
    rng = np.random.default_rng(SEED)
    shots_curves = []
    for l in LENGTHS:
        for name in ("b", "c"):
            Ktr, Kte = kernels[(name, l)]
            ytr = y_b if name == "b" else y_c
            C, _ = select_C(Ktr, ytr)
            m = SVC(C=C, kernel="precomputed", decision_function_shape="ovo").fit(Ktr, ytr)
            shots = shot_grid(1, 10**7, 8)
            accs = []
            for S in shots:
                rep = []
                for _ in range(N_REPS):
                    K_noisy = measured_kernel(Kte, int(S), rng)
                    rep.append(np.mean(m.predict(K_noisy) == y_t))
                accs.append(float(np.mean(rep)))
            shots_curves.append(dict(dataset=name, length=int(l),
                                     shots=shots.astype(float), acc=np.array(accs),
                                     S90=shots_needed(shots, accs)))
            print(f"  ({name}) l={l:2d}  S90={shots_curves[-1]['S90']:.0e}  "
                  f"[{time.time()-t0:.0f}s]", flush=True)

    # ---------------- N independence of k_l ----------------
    print("=== k_l vs N (should be flat) and global k vs N (should decay) ===")
    indep = {}
    for p0, p1 in FS_PAIRS:
        rows = []
        for n in FS_N:
            a, b = cache["fs"][(n, *p0)], cache["fs"][(n, *p1)]
            row = dict(N=int(n))
            for l in LENGTHS:
                row[int(l)] = float(np.real(np.einsum("ij,ji->", a[l], b[l])))
            rows.append(row)
        indep[f"{p0}->{p1}"] = rows
        print("  " + f"{p0}->{p1}: " +
              "  ".join(f"N={r['N']}:l4={r[4]:.3f},l8={r[8]:.3f}" for r in rows))

    # ---------------- correlation length for context ----------------
    print("=== correlation length from the l=8 block (is l* a few xi?) ===")
    l8 = 8
    dim = 2 ** l8
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    def op_two(i, j):
        """Z_i Z_j on the block (dense)."""
        ops = []
        for site in range(l8):
            if site == i or site == j:
                ops.append(Z)
            else:
                ops.append(I2)
        out = np.kron(ops[0], ops[1])
        for o in ops[2:]:
            out = np.kron(out, o)
        return out

    def corr_length(rho, rmax=7):
        zz, z1 = [], []
        for r in range(1, rmax + 1):
            M = op_two(0, r)
            zz.append(float(np.real(np.trace(rho @ M))))
            if r == 1:
                z1.append(float(np.real(np.trace(rho @ op_two(0, 0)))))
        c = np.array(zz) - z1[0] ** 2
        r_ = np.arange(1, rmax + 1)
        ok = np.abs(c) > 1e-6
        if ok.sum() < 2:
            return float("nan")
        slope = np.polyfit(r_[ok][:4], np.log(np.abs(c)[ok][:4]), 1)[0]
        return float(-1.0 / slope) if slope < 0 else float("inf")

    xi = []
    for p in test:
        x = corr_length(cache["states"][p]["plain"][l8])
        if np.isfinite(x) and x > 0:
            xi.append((p, x, int(phase_label(*p))))
    xi_vals = np.array([x for _, x, _ in xi])
    xi_by_phase = {ph: float(np.median([x for _, x, q_ in xi if q_ == ph]))
                   for ph in sorted({q_ for _, _, q_ in xi})
                   if sum(1 for _, _, q_ in xi if q_ == ph) >= 3}
    print(f"  median xi = {np.median(xi_vals):.2f} over {len(xi)} test points "
          f"(16th/84th pct: {np.percentile(xi_vals,16):.2f}/{np.percentile(xi_vals,84):.2f})")
    print("  median xi by phase:", {k: round(v, 2) for k, v in xi_by_phase.items()})

    payload = dict(
        xi=dict(values=xi_vals, by_phase=xi_by_phase,
                points=[[float(p[0]), float(p[1]), float(x), int(q_)] for p, x, q_ in xi]),
        config=dict(N=N, MAX_BOND=MAX_BOND, LENGTHS=LENGTHS, GRID=(GRID_NK, GRID_NH),
                    TRAIN_B=(TRAIN_B_NK, TRAIN_B_NH), TRAIN_C=(TRAIN_C_NK, TRAIN_C_H),
                    FS_N=FS_N, FS_PAIRS=FS_PAIRS, SEED=SEED),
        results=results, sector=sector, shot_curves=shots_curves, indep=indep,
        ks_t=ks_t, hs_t=hs_t, y_t=y_t, n_test=len(test),
    )
    with open(PKL_PATH, "wb") as f:
        pickle.dump(payload, f)
    summary = {k: v for k, v in payload.items() if k in ("config", "results", "sector", "indep", "xi")}
    summary["shots"] = [dict(dataset=c["dataset"], length=c["length"],
                             S90=None if c["S90"] == float("inf") else c["S90"])
                        for c in shots_curves]
    with open(JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDONE in {time.time()-t0:.0f}s -> {PKL_PATH}, {JSON_PATH}")


if __name__ == "__main__":
    main()
