#!/usr/bin/env python3
"""Render figure 5: subsystem-fidelity (local) kernels.

Panels
  (a) test accuracy vs block length l, against the global-kernel reference
  (b) the same physical pair at four system sizes: the global kernel decays
      exponentially while k_l is flat -- the reason the shot budget factorises
  (c) k_l between the two Z2 sector representatives of one point: the local
      kernel cannot see the sector at small l (so section 2.1 is unnecessary
      for it), while the global kernel is exactly 0 there
  (d) shots for 90% accuracy vs l

Run after scripts/fig5_compute.py (and fig4_compute.py for panel b's global
curves). Output: figures/figure5.png
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
COL = {"b": "#1f77b4", "c": "#d62728"}
GLOBAL_REF = {"b": 0.972, "c": 0.346}      # figure 4, full 26x33 grid, l = N
GLOBAL_REF_NN = {"b": 0.978, "c": 0.929}   # same, with the 1-NN fallback


def res(d, name, l):
    return next(r for r in d["results"] if (r["dataset"], r["length"]) == (name, l))


def shots(d, name, l):
    return next(c for c in d["shot_curves"] if (c["dataset"], c["length"]) == (name, l))


def panel_a(ax, d):
    ls = list(d["config"]["LENGTHS"])
    for name in ("b", "c"):
        acc = [res(d, name, l)["acc"] for l in ls]
        nn = [res(d, name, l)["acc_nn"] for l in ls]
        ax.plot(ls, acc, color=COL[name], marker="o", ms=4, lw=1.5,
                label=f"fig. 1{'b' if name == 'b' else 'c'}, SVM")
        ax.plot(ls, nn, color=COL[name], marker="s", ms=3, lw=1.0, ls="--", alpha=0.75,
                label=f"fig. 1{'b' if name == 'b' else 'c'}, 1-NN")
        ax.axhline(GLOBAL_REF[name], color=COL[name], lw=0.9, ls=":")
        ax.axhline(GLOBAL_REF_NN[name], color=COL[name], lw=0.8, ls=(0, (1, 3)), alpha=0.8)
    ax.text(ls[0] + 0.15, 0.72, "global kernel, $l=N$:\n0.972 in-distribution, 0.346 out",
            fontsize=5.6, color=COL["b"], ha="left", va="center")
    ax.text(ls[0] + 0.15, 0.45, "with the 1-NN fallback:\n0.978 and 0.929",
            fontsize=5.6, color=COL["c"], ha="left", va="center")
    ax.set_xlabel("block length $l$ (sites)") 
    ax.set_ylabel("test accuracy vs theory")
    ax.set_ylim(0, 1.05)
    ax.set_title("(a) a few sites are enough", fontsize=10)
    ax.legend(fontsize=5.8, loc="lower right", ncol=1, framealpha=0.95)


def panel_b(ax, d, fs):
    pairs = list(d["indep"].keys())[:2]
    styles = ("-", "--")
    for i, key in enumerate(pairs):
        rows = d["indep"][key]
        N = [r["N"] for r in rows]
        ax.semilogy(N, [r[8] for r in rows], color=COL["b"], ls=styles[i], marker="o",
                    ms=4, lw=1.4,
                    label=f"local $k_{{l=8}}$, {key}")
        g = fs["pairs"].get(key)
        if g is not None:
            ax.semilogy(fs["N"], g, color=COL["c"], ls=styles[i], marker="s", ms=4, lw=1.4,
                        label=f"global $k$, {key}")
    ax.set_xlabel("system size N")
    ax.set_ylabel("kernel entry for a fixed pair")
    ax.set_title("(b) local flat, global exponential", fontsize=10)
    ax.legend(fontsize=5.4, loc="lower left")


def panel_c(ax, d):
    ls = list(d["config"]["LENGTHS"])
    pm = [d["sector"][l]["plus_minus_mean"] for l in ls]
    pp = [d["sector"][l]["plus_plus_mean"] for l in ls]
    ax.plot(ls, pm, color="#7b2d8e", marker="D", ms=4, lw=1.5,
            label="$k_l(+,-)$: same point, other Z2 sector")
    ax.plot(ls, pp, color="0.45", marker="o", ms=4, lw=1.2, ls="--",
            label="$k_l(+,+)$: different points")
    ax.axhline(0.0, color="0.2", lw=1.4, ls=":")
    ax.text(ls[-1], 0.03, "global kernel: exactly 0", fontsize=6, color="0.25", ha="right")
    ax.set_xlabel("block length $l$ (sites)")
    ax.set_ylabel("kernel entry")
    ax.set_ylim(-0.05, 1.0)
    ax.set_title("(c) blind to the Z2 sector", fontsize=10)
    ax.legend(fontsize=6.0, loc="upper right")


def panel_d(ax, d):
    ls = list(d["config"]["LENGTHS"])
    for name in ("b", "c"):
        s = [shots(d, name, l)["S90"] for l in ls]
        ax.semilogy(ls, [v if np.isfinite(v) else np.nan for v in s], color=COL[name],
                    marker="o", ms=4, lw=1.5, label=f"fig. 1{'b' if name == 'b' else 'c'}")
    ax.set_xlabel("block length $l$ (sites)")
    ax.set_ylabel("shots for 90% accuracy")
    ax.set_title("(d) budget saturates, no N dependence", fontsize=10)
    ax.text(0.98, 0.94, "fig. 1b at $l=2$ never reaches 90%\n(accuracy 0.887)",
            transform=ax.transAxes, fontsize=5.6, color=COL["b"], ha="right", va="top")
    ax.legend(fontsize=6.4, loc="upper left")


def main() -> None:
    d = pickle.load(open(DATA_DIR / "fig5.pkl", "rb"))
    fs = pickle.load(open(DATA_DIR / "fig4_finitesize.pkl", "rb"))
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4))
    panel_a(axes[0, 0], d)
    panel_b(axes[0, 1], d, fs)
    panel_c(axes[1, 0], d)
    panel_d(axes[1, 1], d)
    fig.suptitle(
        "Subsystem-fidelity kernels: measuring $l$ sites is enough, and it costs O(1) shots\n"
        "ANNNI model, N = 50, DMRG $D=20$, reduced $13\\times17$ test grid",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG_DIR / "figure5.png"
    fig.savefig(out, dpi=190)
    print("wrote", out)


if __name__ == "__main__":
    main()
