# -*- coding: utf-8 -*-
"""Render the formulas used by the v2 Persian report to PNG via matplotlib
mathtext (no LaTeX installation required).

Usage:
    python3 scripts/render_formulas_v2.py
Output:
    assets/formulas/v2/*.png
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "assets", "formulas", "v2")

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

# mathtext-safe subset of LaTeX.  Each entry: name -> math body (no delimiters).
FORMULAS = {
    # --- the fix: reduced state and its kernel ------------------------------
    "rdm": r"\rho_{A}(x)=\mathrm{Tr}_{A^{c}}\,|\psi(x)\rangle\langle\psi(x)|",
    "kernel_local": r"k_{\ell}(x,y)=\mathrm{Tr}\left[\rho_{A}(x)\,\rho_{A}(y)\right]",
    "hs_inner": (
        r"\left\langle\rho,\sigma\right\rangle_{\mathrm{HS}}"
        r"=\mathrm{Tr}\left[\rho^{\dagger}\sigma\right]"
    ),
    "psd_proof": (
        r"\sum_{i,j}c_i c_j\,k_{\ell}(x_i,x_j)"
        r"=\left\|\sum_{i}c_i\,\rho_{A}(x_i)\right\|_{\mathrm{HS}}^{2}\geq 0"
    ),
    # --- the negative result: decay rate, shots, rank -----------------------
    "per_site_rate": (
        r"k(x,y)\approx e^{-a(x,y)\,N},\qquad a(x,y)=-\frac{1}{N}\ln k(x,y)"
    ),
    "swaptest": (
        r"P(0)=\frac{1+k}{2},\qquad "
        r"\mathrm{Var}\left[\hat{k}\right]=\frac{1-k^{2}}{S}"
    ),
    "shot_variance": (
        r"\sigma_{f}^{2}=\sum_{i}\alpha_{i}^{2}\,\frac{1-k_{i}^{2}}{S},\qquad "
        r"S_{90}=\min\left\{S:\ \mathrm{acc}(S)\geq 0.90\right\}"
    ),
    "root_error": (
        r"\frac{\delta\tilde{k}}{\tilde{k}}"
        r"=\frac{1}{N}\,\frac{\delta k}{k}"
        r"=\frac{1}{N\sqrt{S}\,k}"
        r"\ \Longrightarrow\ "
        r"S\propto\frac{e^{2aN}}{N^{2}\epsilon^{2}}"
    ),
    "eff_rank": (
        r"p_{i}=\frac{\lambda_{i}}{\sum_{j}\lambda_{j}},\qquad "
        r"r_{\mathrm{eff}}=\frac{1}{\sum_{i}p_{i}^{2}}"
    ),
    # --- correlation length -------------------------------------------------
    "corr_len": (
        r"C(r)=\left\langle Z_{0}Z_{r}\right\rangle"
        r"-\left\langle Z_{0}\right\rangle\left\langle Z_{r}\right\rangle"
        r"\ \propto\ e^{-r/\xi}"
    ),
    "parity_projector": (
        r"P=\prod_{j=1}^{N}\sigma_{j}^{z},\qquad "
        r"\rho_{\pm}=\frac{\left(\frac{1\pm P}{2}\right)\rho\left(\frac{1\pm P}{2}\right)}"
        r"{\mathrm{Tr}\left[\rho\,\frac{1\pm P}{2}\right]}"
    ),
    # --- the measurement identity ------------------------------------------
    "observable_identity": (
        r"W=\sum_{i}\alpha_{i}y_{i}\,\rho(x_{i})"
        r"\ \Longrightarrow\ "
        r"f(x)=b+\mathrm{Tr}\left[\rho(x)\,W\right]"
    ),
}


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    bad = 0
    for name, body in FORMULAS.items():
        try:
            fig = plt.figure(figsize=(0.01, 0.01))
            fig.text(0.0, 0.0, f"${body}$", fontsize=22, color="black")
            fig.savefig(
                os.path.join(OUT, f"{name}.png"),
                dpi=340,
                bbox_inches="tight",
                pad_inches=0.08,
                facecolor="white",
            )
            plt.close(fig)
            print(f"  ok   {name}")
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  FAIL {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"{len(FORMULAS) - bad}/{len(FORMULAS)} formulas rendered -> {OUT}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
