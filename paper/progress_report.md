---
title: "Progress report: extending the fidelity-kernel classifier for quantum phases"
subtitle: "What is new relative to Khosrojerdi, Pereira, Cuccoli & Banchi, Quantum Sci. Technol. 10 (2025) 025006"
author: "Author Name — Department, University"
date: "1 December 2025"
---

**At a glance.** Starting from a from-scratch reimplementation of the base
paper (which reproduces its published numbers), we asked whether the
"few measurements" claim survives an increase in system size. It does not: the
global fidelity kernel concentrates towards the identity matrix and the shot
budget becomes exponential in $N$. We then identify, test and validate a fix —
restricting the same fidelity kernel to a block of $l$ contiguous sites — which
is positive semi-definite by construction, independent of $N$ to three decimal
places, and reaches **0.982** out-of-distribution accuracy with **$l=3$** sites
and **$10^3$** shots. The required block length turns out to be set by the
*correlation length* ($\xi \simeq 3.6$ in the floating phase, $<1$ elsewhere),
so it is a physical resource rather than a fitted parameter. A full manuscript
is drafted (`paper/manuscript.md`, `paper/manuscript.docx`).

# 1. Where we started

The base paper proposes a fidelity-kernel classifier: two ground states are
compared by the squared fidelity $k(x,y)=|\langle\psi(x)|\psi(y)\rangle|^2$, and
a support-vector machine is trained on that kernel. Because the decision
function is itself a physical observable,
$f(x)=b+\mathrm{Tr}[\rho(x)W]$ with $W=\sum_i\alpha_iy_i\rho(x_i)$, the
classifier can be *designed* on a classical computer from DMRG states and
*evaluated* on a quantum device.

Before extending anything we rebuilt the whole pipeline from scratch
(ANNNI chain, MPO Hamiltonians, DMRG with $\mathbb{Z}_2$ parity projection,
the three kernel variants, the SVM, the learning-curve analysis). It reproduces
the published experiments — **97.8%** agreement with theory for uniform
training, **92.9%** for training on the $h=0.25$ line, the tiled kernel
structure produced by the ground-state $\mathbb{Z}_2$ doublet, and the linear
growth of the generalisation bound with $N$. This reproduction is the control:
every statement below is measured by the same code that reproduces the base
paper.

# 2. What we added — summary

| | Base paper | This work |
|---|---|---|
| **Question** | Can a fidelity kernel classify phases from few training states? | Does that survive an increase in $N$ — and if not, what does? |
| **Kernel** | Global fidelity, three normalisations | + **subsystem fidelity** $k_l=\mathrm{Tr}[\rho_A\rho_A']$ on $l$ sites |
| **Observables** | Test accuracy, generalisation bound, learning curve | + **shot counts** from a swap-test noise model, effective rank, PSD diagnostics, **correlation length**, $N$-scaling of the decay rate |
| **System size** | $N\le100$ (simulated) | $N=50$ simulated, **extrapolated to $N=800$**, extrapolation *validated* with new DMRG at $N=16$–$48$ |
| **Nature of result** | Positive: the classifier works | **Negative** (it breaks at scale) + **constructive fix** + **physical criterion** for the fix's cost |

Concretely, six new pieces:

1. **A shot-budget framework.** The base paper counts training points; it does
   not count *shots per kernel entry*. We added a swap-test noise model: a
   single copy gives a Bernoulli variable with $P(0)=(1+k)/2$, so the decision
   function acquires variance $\sigma_f^2=\sum_i\alpha_i^2(1-k_i^2)/S$. We then
   report $S_{90}$, the smallest number of shots at which the Monte-Carlo test
   accuracy reaches 90%.
2. **A finite-size law for the kernel, and a validation of it.**
   $k(x,y)\sim e^{-a(x,y)N}$ with an *intensive* rate $a$. We measured $a$ at
   $N=16,24,32,48$ with 36 new DMRG runs and found it converges as $1-c/N$ with
   $c\approx1$, so the large-$N$ extrapolation *underestimates* the decay and
   all quoted shot budgets are lower bounds.
3. **The failure mode, identified.** As $N$ grows, self-overlap stays at one
   while every other entry vanishes: the kernel converges to the **identity**,
   not to a constant. Its effective rank therefore grows (4.6 → 30.3) and the
   $\alpha$-weighted — i.e. input-dependent — part of $f$ vanishes, leaving the
   bias. Accuracy falls 0.972 → 0.753 in distribution, 0.346 → 0.045 out of
   distribution, while a nearest-neighbour rule on the same kernel stays flat.
   This also explains a previously reported defect of this classifier (the
   $34.6\%$ out-of-distribution result) from first principles rather than as a
   coding accident.
4. **The obvious fix, ruled out.** Per-site rescaling $k^{1/N}$ keeps accuracy
   but loses everything else: it is **not** positive semi-definite
   ($\lambda_{\min}=-1.2$), it collapses to rank 1.4, and — decisively — it
   requires the *relative* precision of an exponentially small number, costing
   $\gtrsim e^{2aN}/(N^2\epsilon^2)$ shots: 3 at $N=50$ but $2\times10^{26}$ at
   $N=800$.
5. **The fix that works: subsystem-fidelity kernels.** Restricting the fidelity
   to a block $A$ of $l$ contiguous sites gives a kernel that is (i) PSD by
   construction ($|\lambda_{\min}|<10^{-13}$), (ii) independent of $N$ — for a
   fixed pair, $k_{l=4}=0.208$ at $N=16,24,32$ and $48$, identical to three
   decimals, while the global kernel falls from $10^{-3}$ to $10^{-8}$ — and
   (iii) automatically blind to the global $\mathbb{Z}_2$ sector, so the
   sector-doubling prescription of the base paper is unnecessary here.
6. **A physical interpretation of the block length.** We extracted the
   correlation length from the same reductions: median $\xi=0.61$, but
   $\xi=3.55$ in the floating phase and $<1$ in the gapped ones. The required
   block length is $l^*\approx3$–$4\approx\xi_{\max}$. "How much of the chain
   must you see?" therefore has a physical answer, and it predicts where a fixed
   block will fail (near continuous transitions and in gapless phases).

# 3. Results

## 3.1 The negative result

![**Figure 1.** *(a)* The decay rate $a=-\ln k/N$ measured at four sizes,
converging from below. *(b)* Nearest-training-state overlap: constant in
distribution, exponentially small out of it. *(c)* Accuracy: the SVM collapses,
the nearest-neighbour rule does not. *(d)* Effective rank: the global kernel
concentrates towards the identity, the per-site kernel towards a constant.
](../figures/figure4.png){width=100%}

| Setting | Quantity | $N=50$ | 100 | 200 | 800 |
|---|---|---|---|---|---|
| In distribution | accuracy, $k$ (SVM) | 0.972 | 0.946 | 0.759 | 0.753 |
| In distribution | accuracy, $k$ (1-NN) | 0.978 | 0.978 | 0.978 | 0.978 |
| In distribution | shots for 90%, $k$ (1-NN) | $10^2$ | $10^2$ | $10^4$ | unreachable |
| Out of distribution | accuracy, $k$ (SVM) | 0.346 | 0.224 | 0.068 | 0.045 |
| Out of distribution | accuracy, $k$ (1-NN) | 0.935 | 0.935 | 0.935 | 0.935 |
| Out of distribution | shots for 90%, $k$ (1-NN) | $10^4$ | $10^8$ | unreachable | unreachable |

## 3.2 The constructive result

![**Figure 2.** *(a)* Accuracy versus block length $l$ (dotted and dashed:
the global-kernel references). *(b)* $k_l$ is flat in $N$ where the global
kernel decays exponentially. *(c)* $k_l$ cannot see the $\mathbb{Z}_2$ sector
($0.72$ for the two representatives of one point, versus exactly $0$ for the
global kernel) while still separating distinct points. *(d)* Shots for 90%
accuracy, flat in $l$.
](../figures/figure5.png){width=100%}

$N=50$, $D=20$, 337 new DMRG runs, block lengths $l=2,\dots,8$, reduced
$13\times17$ test grid:

| $l$ | acc. (in dist.) | acc. (out of dist.) | 1-NN (out) | shots for 90% |
|---|---|---|---|---|
| 2 | 0.887 | 0.905 | 0.869 | $10^6$ |
| 3 | 0.977 | **0.982** | 0.986 | $10^3$ |
| 4 | 0.973 | **0.986** | 0.991 | $10^3$ |
| 6 | 0.973 | 0.946 | 0.986 | $10^3$ |
| 8 | 0.977 | 0.968 | 0.973 | $10^2$ |
| $N$ (global) | 0.972 | 0.346 | 0.929 | $10^4$–$10^8$, grows with $N$ |

Three sites already beat the global kernel with its nearest-neighbour
fallback (0.982 versus 0.929), at $10^3$ shots and three qubits.

**Caveats, stated plainly.** (i) The large-$N$ accuracy curve is an
extrapolation; only the decay *rate* is validated at $N\le48$. (ii) The
subsystem-kernel study uses a reduced $13\times17$ test grid, so its accuracies
are a reference band rather than a like-for-like comparison with the
$26\times33$ values. (iii) $D=20$ is frozen, so truncation error is fixed at
its $N=50$ value and the gapless floating phase is the least reliable region.
Items (i) and (iii) are exactly what the cluster runs in §6 address.

# 4. Deliverables

| Deliverable | Location |
|---|---|
| Manuscript (~4.9k words, abstract, 2 figures, 4 tables, 13 refs) | `paper/manuscript.md`, compiled `paper/manuscript.docx` |
| Bibliography, build instructions | `paper/refs.bib`, `paper/README.md` |
| Figure 1 (negative result) + data | `figures/figure4.png`, `data/fig4.pkl` |
| Figure 2 (constructive result) + data | `figures/figure5.png`, `data/fig5.{pkl,json}` |
| Reproduced base-paper figures 1–3 | `figures/figure1–3.png`, `data/fig1–3.*` |
| Subsystem-kernel module | `qpom/localkernel.py` (validated to $5\times10^{-16}$ against a dense partial trace) |
| Analysis notes | `notes/P1_scaling_and_shots.md` |
| Cluster plan with cost estimates | `notes/cluster_jobs.md` |
| Code review history | PR #7 (merged), PR #8 (open) |

Everything reproduces from scratch: about 40 s for Figure 1 and 4 min for
Figure 2 on two cores.

# 5. Rigour: three errors found and fixed

These are reported because each one, left in, would have produced a wrong
conclusion — and two of them would have been invisible in the plots.

1. An exact-diagonalisation cross-check of the decay rate used parameter pairs
   that cross a *reflection*-parity level crossing inside a fixed Hamming
   sector. Overlaps vanished identically ($k\sim10^{-32}$) and the extracted
   rate was meaningless. Replaced by the DMRG finite-size check of §2.
2. Composing $k^{N'/N}$ with $k^{1/N}$ is algebraically the identity but
   numerically underflows ($k^{16}=0$ in float64 for $k<10^{-19}$), which
   silently corrupted one system size. The per-site kernel is now built from the
   base matrix.
3. Cross-validation selected different regularisation $C$ on numerically
   identical matrices because of $10^{-16}$ differences, producing spurious
   steps in a curve that must be flat. Fixed with a strict-improvement
   tie-break.

# 6. What needs the cluster

All results above were obtained on 2 cores / 3 GB, which is why the grids are
reduced. Six jobs, in order of value per core-hour (details in
`notes/cluster_jobs.md`):

| # | Job | Why it matters | Cost |
|---|---|---|---|
| J2 | Real $N=50$–$200$ scan at fixed resolution | Removes caveat (i) — the only assumption behind the negative result | ~8 core-h |
| J4 | SPT model at $D=150$ with $\mathbb{Z}_2\times\mathbb{Z}_2$ projection | Tests whether $k_l$ sees a **topological** phase at all; a genuine open question, either answer publishable | ~12 core-h |
| J1 | Full $26\times33$ grid, $l\le12$ | Makes the two figures strictly comparable; tests saturation beyond $l=8$ | ~25 min on 16 cores (+ memory care at $l\ge10$) |
| J3 | Bond-dimension sweep $D=4$–$80$ | Removes caveat (iii); settles the floating phase | ~2 core-h |
| J5 | 2D TFIM $4\times4$, $4\times5$ (ED) | Where the concentration is far worse (area law) — stress test of both results | hours |
| J6 | Hardware cameo, $N=4$–$6$ | Turns "measurable in principle" into "measured" | plug-and-play |

# 7. Proposed plan for the remaining weeks

| Week | Work | Output |
|---|---|---|
| 1–2 | J2 on the cluster (real $N$ scan) | Figure 1 redrawn from measurements, caveat (i) removed |
| 3 | J3 ($D$ sweep) | Floating phase settled; one paragraph of the paper changes |
| 4 | J1 (full grid, $l\le12$) | Figures 1–2 at full resolution |
| 5–6 | J4 (SPT model) | Either "the local kernel also sees topological order" or a clear negative — new section |
| 7 | Revise manuscript, update references | Submission-ready draft |
| 8 | Presentation / final report | — |

# 8. Questions for you

1. **Framing.** Is the negative result (§3.1) worth a standalone short paper, or
   should it stay as the motivation section of the constructive one?
2. **Priority with cluster time.** J2 makes the existing claim solid; J4 opens a
   new one. I would do J2 first, but J4 is the more interesting physics — do you
   agree with that order?
3. **Venue and length.** Course report only, or should I aim at a workshop
   (e.g. a QIP/ML-for-physics venue) with a 6-page limit? The current draft is
   ~4.9k words and could be compressed to a letter format.
4. **Hardware.** Is there a device or queue available for the $N=4$–$6$ cameo
   (J6)? It is a day of work if access exists.
5. **Authorship/attribution.** The draft currently credits the base paper and
   the reimplementation; I need your guidance on who else should be listed.
