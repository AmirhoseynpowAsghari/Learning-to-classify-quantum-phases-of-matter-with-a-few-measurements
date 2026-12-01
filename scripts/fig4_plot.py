#!/usr/bin/env python3
"""Render figure 4: the P1 scaling analysis of the fidelity-kernel classifier.

Panels
  (a) per-site kernel decay rate from real DMRG at N = 16...48 -- the
      finite-size check that licenses the k(N') = k(50)**(N'/50) extrapolation
  (b) the nearest-training-state overlap (median over test points) vs N, with
      the swap-test noise floor 1/sqrt(S) for reference
  (c) noiseless test accuracy vs N for the three kernel variants
  (d) effective rank of the kernel matrix vs N: concentration towards the
      identity (global) versus collapse towards rank 1 (per-site)
  (e) test accuracy vs shots per kernel entry, out-of-distribution
  (f) shots needed to reach 90% accuracy vs N

Run after scripts/fig4_compute.py. Output: figures/figure4.png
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
FIG_DIR.mkdir(exist_ok=True)

COL = {"b": "#1f77b4", "c": "#d62728"}  # in-distribution / out-of-distribution
VS = {
    "global": dict(ls="-", marker="o", label="global $k$ (paper)"),
    "amplitude": dict(ls="-.", marker="s", label="amplitude $\\sqrt{k}$"),
    "intensive": dict(ls="--", marker="^", label="per-site $k^{1/N}$"),
}
INF_Y = 3e8  # y coordinate used to draw "unreachable"


def row(d, dataset, variant, n):
    return next(r for r in d["accuracy_rows"]
                if (r["dataset"], r["variant"], r["n_sites"]) == (dataset, variant, n))


def curve(d, dataset, variant, n):
    return next(c for c in d["shot_curves"]
                if (c["dataset"], c["variant"], c["n_sites"]) == (dataset, variant, n))


def fmt_pair(key: str) -> str:
    """'(0.3, 0.25)->(0.3, 1.5)' -> compact '(0.3,0.25)$\\to$(0.3,1.5)'."""
    p0, p1 = key.split("->")
    f = lambda s: s.strip("() ").replace(" ", "")
    return f"$({f(p0)})\\to({f(p1)})$"


def panel_a(ax, d):
    fs = d.get("finitesize") or {}
    if not fs:
        ax.text(0.5, 0.5, "rerun without --no-dmrg", ha="center", transform=ax.transAxes)
        return
    N = np.asarray(fs["N"])
    for key, a_over_N in fs["pairs"].items():
        ax.plot(N, -np.log(a_over_N) / N, marker="o", ms=3.5, lw=1.2, label=fmt_pair(key))
    ax.axhline(0.043, color="0.35", ls=":", lw=1.5,
               label="out-of-distribution budget (0.043)")
    ax.set_xlabel("N (DMRG, $D=20$)")
    ax.set_ylabel("$a(x,y) = -\\ln k / N$")
    ax.set_title("(a) per-site decay is converged in N", fontsize=10)
    ax.set_ylim(0.0, 0.40)
    ax.legend(fontsize=5.4, loc="center left", ncol=1, frameon=True,
              handlelength=1.4, borderpad=0.3, labelspacing=0.25)


def panel_b(ax, d):
    Ns = np.asarray(d["config"]["N_EMUL"])
    for name in ("b", "c"):
        rm = d["decay_summary"][name]["row_max"]
        med = [np.median(rm ** (n / d["config"]["N_SIM"])) for n in Ns]
        ax.semilogy(Ns, med, color=COL[name], marker="o", ms=4, lw=1.4,
                    label=f"fig. 1{'b' if name == 'b' else 'c'} "
                          f"({'in' if name == 'b' else 'out-of'}-distribution)")
    for S, style in ((1e4, ":"), (1e8, "-.")):
        ax.axhline(1 / np.sqrt(S), color="0.4", ls=style, lw=1.1)
        ax.text(640, 1.6 / np.sqrt(S), f"shot noise, $S=10^{{{int(np.log10(S))}}}$",
                fontsize=6.2, color="0.35", ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("extrapolated N")
    ax.set_ylabel("nearest training overlap $\\max_y k(x,y)$")
    ax.set_title("(b) the kernel decays exponentially", fontsize=10)
    ax.legend(fontsize=6.2, loc="lower left")


def panel_c(ax, d):
    Ns = np.asarray(d["config"]["N_EMUL"])
    for name in ("b", "c"):
        for variant, style in VS.items():
            ax.plot(Ns, [row(d, name, variant, n)["acc"] for n in Ns],
                    color=COL[name], ms=4, lw=1.3, **style)
        ax.plot(Ns, [row(d, name, "global", n)["acc_nn_only"] for n in Ns],
                color=COL[name], lw=1.0, ls=(0, (1, 2)), alpha=0.85)
    ax.set_xlabel("extrapolated N")
    ax.set_ylabel("test accuracy vs theory")
    ax.set_title("(c) the SVM decision collapses, $k$-NN does not", fontsize=10)
    ax.set_ylim(0, 1.07)
    ax.text(60, 1.005, "in-distribution", color=COL["b"], fontsize=6, ha="left")
    ax.text(795, 0.14, "out-of-distribution", color=COL["c"], fontsize=6, ha="right")


def panel_d(ax, d):
    Ns = np.asarray(d["config"]["N_EMUL"])
    for name in ("b", "c"):
        for variant, style in VS.items():
            ax.plot(Ns, [row(d, name, variant, n)["psd"]["eff_rank"] for n in Ns],
                    color=COL[name], ms=4, lw=1.3, **style)
    ax.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("extrapolated N")
    ax.set_ylabel("effective rank of $K_\\mathrm{train}$")
    ax.set_title("(d) identity vs rank-1 collapse", fontsize=10)
    ax.text(0.03, 0.60, "$k \\to \\delta_{xy}$: concentration towards the identity\n"
                        "$k^{1/N} \\to \\mathrm{const}$: rank-1 collapse",
            transform=ax.transAxes, fontsize=6.2, color="0.25", va="top",
            bbox=dict(fc="white", ec="0.8", lw=0.6, alpha=0.95, pad=2.5))


def panel_e(ax, d):
    for variant, n, ls in (("global", 50, "-"), ("global", 800, "--"),
                           ("intensive", 50, ":")):
        c = curve(d, "c", variant, n)
        y = c["acc_nn_fallback"] if variant == "global" else c["acc"]
        ax.semilogx(c["shots"], y, ls=ls, lw=1.5, marker="o", ms=3,
                    label=f"{variant}, N={n}" + (" (+1-NN)" if variant == "global" else ""))
    ax.axhline(0.9, color="0.6", lw=0.9, ls=":")
    ax.set_xlabel("shots per kernel entry $S$")
    ax.set_ylabel("test accuracy (out-of-distribution)")
    ax.set_title("(e) accuracy vs measurement budget", fontsize=10)
    ax.set_ylim(0, 1.04)
    ax.legend(fontsize=6.0, loc="lower right")


def panel_f(ax, d):
    Ns = np.asarray(d["config"]["N_EMUL"])
    for name in ("b", "c"):
        for variant in ("global", "intensive"):
            vals = []
            for n in Ns:
                c = curve(d, name, variant, n)
                vals.append(c["S90_nn"] if variant == "global" else c["S90"])
            style = {k: v for k, v in VS[variant].items() if k != "label"}
            ax.plot(Ns, [v if np.isfinite(v) else np.nan for v in vals], color=COL[name],
                    lw=1.3, ms=4, label=f"{name}, {variant}"
                                        + (" (+1-NN)" if variant == "global" else ""), **style)
            for n, v in zip(Ns, vals):
                if not np.isfinite(v):
                    ax.annotate("", xy=(n, INF_Y), xytext=(n, 3e6),
                                arrowprops=dict(arrowstyle="-|>", color=COL[name], lw=1.0))
    an = d["shots_analytic"]["c"]["per_N"]
    ax.semilogy(Ns, [an.get(str(n), an.get(n))["median"] for n in Ns],
                color="k", lw=1.0, ls=(0, (4, 2)),
                label="$e^{2aN}/(N^2\\epsilon^2)$ with $a=0.043$")
    ax.set_yscale("log")
    ax.set_ylim(1, INF_Y)
    ax.set_xlabel("extrapolated N")
    ax.set_ylabel("shots for 90% accuracy")
    ax.set_title("(f) measurement budget vs N", fontsize=10)
    ax.legend(fontsize=5.8, loc="upper left")
    ax.text(0.98, 0.02, "arrows: unreachable", transform=ax.transAxes,
            fontsize=6, color="0.4", ha="right")


def main() -> None:
    d = pickle.load(open(DATA_DIR / "fig4.pkl", "rb"))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.9))
    panel_a(axes[0, 0], d)
    panel_b(axes[0, 1], d)
    panel_c(axes[0, 2], d)
    panel_d(axes[1, 0], d)
    panel_e(axes[1, 1], d)
    panel_f(axes[1, 2], d)

    handles = [plt.Line2D([], [], color="0.2", lw=1.4, **VS[v]) for v in VS]
    handles += [
        plt.Line2D([], [], color="0.2", lw=1.0, ls=(0, (1, 2)), label="1-nearest-neighbour only"),
        plt.Line2D([], [], color=COL["b"], lw=1.8, label="fig. 1b: in-distribution training"),
        plt.Line2D([], [], color=COL["c"], lw=1.8, label="fig. 1c: out-of-distribution training"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=7.2,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "Fidelity-kernel phase classification does not scale: kernel concentration and the shot budget\n"
        "ANNNI model, N = 50 DMRG data extrapolated to larger N with a finite-size-checked exponent",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.945))
    out = FIG_DIR / "figure4.png"
    fig.savefig(out, dpi=190)
    print("wrote", out)


if __name__ == "__main__":
    main()
