---
title: "Locality restores the few-measurement promise: subsystem-fidelity kernels for classifying quantum phases of matter"
author: "Author Name — Department, University"
date: "Draft, December 2025"
abstract: |
  Fidelity-kernel classifiers can learn to identify the phase of a many-body
  ground state from a handful of training states, and the resulting decision
  function is itself a physical observable, so the trained classifier can in
  principle be evaluated on a quantum device. We show that this promise does
  not survive an increase in system size. Because the squared fidelity of two
  distinct ground states decays exponentially in the number $N$ of sites, the
  kernel concentrates towards the identity matrix: its diagonal is fixed at
  one by normalisation while every off-diagonal entry vanishes. Training on
  $N=50$ DMRG data and extrapolating with a finite-size-checked exponent, the
  support-vector decision function loses all input dependence (test accuracy
  $0.972 \to 0.753$ in distribution, $0.346 \to 0.045$ out of distribution),
  while the number of swap-test shots needed to recover a 90%-accurate
  classifier grows from $10^4$ to $10^8$ and beyond. Rescaling the kernel per
  site removes the concentration but not the cost: it is not positive
  semi-definite, collapses to rank one, and requires the *relative* precision
  of an exponentially small number. We then show that restricting the same
  fidelity kernel to a block of $l$ contiguous sites restores the promise. The
  subsystem kernel is positive semi-definite by construction, is independent of
  $N$ to three decimal places between $N=16$ and $N=48$, is automatically blind
  to the global $\mathbb{Z}_2$ sector that requires special treatment in the
  global case, and classifies to $0.98$ accuracy on a $13\times17$ grid with
  $l=3$--$4$ sites, at a cost of $10^3$ shots and $l$ qubits. The required
  block length is comparable to the largest correlation length on the phase
  diagram ($\xi\approx 3.6$ in the floating phase, $\xi<1$ elsewhere), which
  identifies the block length as a physical resource rather than a numerical
  parameter.
---

# 1. Introduction

Machine learning has become a standard tool for mapping out the phase diagram
of a many-body Hamiltonian from numerically generated ground states
[@carrasquilla2017; @vannieuwenburg2017]. A particularly clean formulation
uses *quantum* kernels: choose a similarity between two ground states that is
itself a physical quantity, and train a classifier on top of it [@khosrojerdi2025].
For pure states the natural choice is the squared fidelity
$k(x,y)=\mathrm{Tr}[\rho(x)\rho(y)]=|\langle\psi(x)|\psi(y)\rangle|^2$, and the
resulting kernel support-vector machine has an unusual property: the decision
function

$$f(x)=b+\sum_i \alpha_i y_i\,k(x_i,x)=b+\mathrm{Tr}\!\left[\rho(x)\,W\right],
\qquad W=\sum_i \alpha_i y_i\,\rho(x_i),$$

is the expectation value of a physical observable $W$ built out of the training
states [@khosrojerdi2025]. One may therefore *design* the classifier on a
classical computer, from tensor-network ground states, and *evaluate* it on a
quantum device for states that no classical computer can reach. This is the
"learning with a few measurements" scenario, and it is the reason the kernel
formulation is interesting rather than merely convenient.

The claim that motivates this paper is quantitative: how few is "few", and does
the answer survive an increase in $N$? The number of *training points* entering
$W$ is bounded, and the standard argument gives a measurement cost that is at
most quadratic in that number. What this counting does not include is the
number of repetitions ("shots") needed to estimate each kernel entry to a
useful precision. That number is controlled by the magnitude of the kernel,
and the magnitude of the kernel is controlled by $N$: two states that are not
macroscopically close have an overlap that decays exponentially with $N$
[@anderson1967]. Quantum kernels constructed from global, highly entangled
feature maps are known to suffer a related pathology, exponential
concentration, which renders them untrainable with polynomially many
measurements [@thanasilp2024] and bounds what kernel methods can gain from
data relative to classical models [@huang2021]. Whether that verdict applies to kernels built
from *physically motivated* many-body states, in the regime where the
classifier is supposed to be useful, has not been settled.

This paper settles it for the case of interest, and then fixes it.

**Our results.** Using the axial next-nearest-neighbour Ising (ANNNI) model at
$N=50$ with bond dimension $D=20$ — the setting of [@khosrojerdi2025] — and a
finite-size-checked extrapolation to $N=800$, we show that:

1. *The kernel concentrates towards the identity matrix.* Self-overlap is fixed
   at one by normalisation while every other entry decays as $e^{-aN}$ with an
   intensive rate $a(x,y)$; the effective rank of the kernel therefore *grows*
   with $N$, and the support-vector decision function becomes independent of
   its input. Accuracy falls from $0.972$ to $0.753$ in distribution, and from
   $0.346$ to $0.045$ for training on a line that is not representative of the
   test set.
2. *A nearest-neighbour rule survives where the SVM does not*, which confirms
   that the kernel still contains physical information and that the failure is
   one of kernel *geometry* rather than of physics. This also explains, from
   first principles, a previously reported failure mode of this classifier
   [@repo].
3. *Rescaling the kernel per site is not a solution.* The per-site kernel
   $k^{1/N}$ is independent of $N$ and preserves accuracy, but it is not
   positive semi-definite, it degenerates towards a rank-one matrix, and — the
   decisive point — estimating it to fixed *relative* precision requires
   $\gtrsim e^{2aN}/(N^2\epsilon^2)$ shots, because an experiment measures $k$
   with an *absolute* error and then takes a root.
4. *A subsystem-fidelity kernel does work.* Restricting the fidelity to a block
   $A$ of $l$ contiguous sites, $k_l(x,y)=\mathrm{Tr}[\rho_A(x)\rho_A(y)]$,
   gives a kernel that is positive semi-definite by construction, independent
   of $N$ to three decimal places, blind to the global $\mathbb{Z}_2$ sector,
   and accurate to $0.98$ with $l=3$--$4$ sites at a cost of $10^3$ shots on
   $l$ qubits. The block length required is set by physics: it is comparable to
   the largest correlation length on the phase diagram.

The remainder of the paper is organised as follows. Section 2 fixes the model,
the data and the shot model. Section 3 presents the negative result for the
global kernel. Section 4 introduces the subsystem kernel and its three
structural properties. Section 5 gives the results, Section 6 discusses what
determines the required block length, and Section 7 details the numerical
protocol and the corrections made to intermediate analyses.

# 2. Setup

## 2.1 Model and data

We study the ANNNI chain with open boundary conditions [@khosrojerdi2025]

$$H=-\sum_{j=1}^{N-1}\sigma^x_j\sigma^x_{j+1}+k\sum_{j=1}^{N-2}\sigma^x_j\sigma^x_{j+2}
-h\sum_{j=1}^{N}\sigma^z_j,$$

with $N=50$ and DMRG [@schollwock2011] at maximum bond dimension $D=20$ (quimb
[@gray2018]). The phase diagram contains a ferromagnet, a paramagnet, an
antiphase and a thin floating (BKT) phase, with transition lines as in
[@khosrojerdi2025]; labels are assigned from those lines, so reported
accuracies are agreements with theory rather than with another simulation. We
use the two training sets of [@khosrojerdi2025]: a uniform $8\times10$ grid in
$(k,h)\in[0,1]\times[0,2]$, and 40 states along the line $h=0.25$ that crosses
all four phases. The first is in distribution with respect to a uniform test
grid; the second is not, and is the advertised use case (train on what you can
simulate, test on what you cannot).

## 2.2 Shot model

Only test states are assumed to come from a device, so the training kernel is
exact and only $K_{\text{test,train}}$ is measured. A swap test on a single
copy of two pure states yields a Bernoulli variable with
$P(0)=(1+k)/2$, so $S$ repetitions give $\hat k$ with
$\mathrm{Var}(\hat k)=(1-k^2)/S$. The decision function is then corrupted by

$$\sigma_f^2=\sum_i \alpha_i^2\,(1-k_i^2)/S,$$

and resolving a margin $\delta=|f(x)|$ requires $S\gtrsim(2\sigma_f|_1/\delta)^2$.
We report the smallest $S$ at which the Monte-Carlo test accuracy reaches 90%;
a classifier that never reaches 90% at any $S\le10^8$ is marked unreachable.
This is a lower bound: state preparation and readout are assumed perfect.

## 2.3 Extrapolation and its validation

The cached data are a single size, so statements about larger $N$ require an
ansatz. We use $k(N')=k(50)^{N'/50}$, i.e. we assume that the per-site rate
$a(x,y)=-\ln k/N$ is already converged at $N=50$. This is checkable, and was
checked with new DMRG runs at $N=16,24,32,48$ for five parameter pairs spanning
the relevant distances and phases. The rate converges from below as
$1-c/N$ with $c\approx1$; fitting $a+c/N$ gives $a_{48}/a_\infty\in[0.94,0.95]$
for four of the five pairs. The extrapolation therefore *underestimates* the
decay at large $N$, and all shot counts below are lower bounds. We note the
exception: the pair straddling the multicritical point $k=1/2$ has $a\approx
0.047$, flat in $N$.

# 3. The global kernel does not scale

## 3.1 Concentration towards the identity

Figure 1(a)--(b) shows the two ingredients. The per-site rate is intensive and
converged (Fig. 1a); consequently the overlap with the nearest training state
behaves very differently in the two settings (Fig. 1b). The rate $a(x,y)$ is
the fidelity density familiar from the quantum-phase-transition literature,
whose derivatives give the fidelity susceptibility [@zanardi2006;
@camposvenuti2007; @gu2010]. In distribution it
remains $0.83$ at $N=800$, because the training grid always contains a state
close to the test state. Out of distribution it falls from $0.115$ at $N=50$ to
$8.8\times10^{-16}$ at $N=800$, i.e. below the swap-test noise floor
$1/\sqrt{S}$ for any realistic $S$: the training states become numerically
orthogonal to the test state.

The structural consequence is worth stating separately. Since $k(x,x)=1$ for
every $N$ while $k(x,y)\to0$ for $x\neq y$, the kernel matrix converges to the
*identity*, not to a constant matrix. Its effective rank therefore grows
(4.6 at $N=50$ to 30.3 at $N=800$ in distribution; Fig. 1d), and the
$\alpha$-weighted sum in $f(x)$ — the only part that depends on the input —
vanishes, leaving the bias $b$. The classifier keeps its confidence and loses
its information: accuracy $0.972\to0.753$ in distribution and
$0.346\to0.045$ out of distribution (Fig. 1c). A nearest-neighbour rule on the
same kernel, which uses only the location of the largest entry, is unaffected
($0.978$ and $0.935$, flat in $N$).

This retrodicts a reported pathology: in a reimplementation of
[@khosrojerdi2025], the out-of-distribution classifier returned its constant
bias once the kernel row fell below numerical resolution, and the reported
accuracy before the ad hoc fix was $34.6\%$ [@repo]. Our independent pipeline
reproduces $0.346$ at $N=50$. The effect is therefore not an artefact of one
code base but the generic large-$N$ behaviour of a global fidelity kernel.

## 3.2 The per-site kernel trades one failure for another

The obvious remedy is to divide out the exponential: use
$\tilde k=k^{1/N}=\exp(-a)$, which has a finite thermodynamic limit. It works
on the learning side — accuracy is $0.962$ in distribution and $0.945$ out, and
by construction it does not change with $N$. But three problems appear, and
they are fatal for the measurement side.

*Not positive semi-definite.* The elementwise root of a positive
semi-definite matrix need not be positive semi-definite, and it is not here:
the smallest eigenvalue of the $160\times160$ training kernel is $-1.2$ in
distribution and $-0.6$ out (compare $-5\times10^{-15}$ for $k$ and
$-3\times10^{-15}$ for $\sqrt{k}$). A support-vector machine trained on it is
not solving a convex problem.

*Rank collapse.* Since $\exp(-a)\to1$ for fixed $a$, the kernel degenerates
towards the all-ones matrix: effective rank $1.4$ versus $4.6$ for the global
kernel at $N=50$ (Fig. 1d). The concentration towards the identity is replaced
by its mirror image, concentration towards a constant.

*Noise amplification.* This is the decisive point and it is elementary. An
experiment measures $k$ with an absolute error $\sim S^{-1/2}$ and then takes a
root; the relative error of the root is $(1/N)$ times the relative error of
$k$, so to resolve $\tilde k$ to relative accuracy $\epsilon$ one needs

$$S\gtrsim\frac{e^{2aN}}{N^2\epsilon^2}.$$

The exponential in $N$ is untouched; the per-site root buys a factor $N^2$.
Numerically this is the worst of the three variants: $3$ shots at $N=50$,
$8\times10^4$ at $N=200$, $2\times10^{26}$ at $N=800$ for $a=0.043$.

Table 1 summarises. Within the family of global-fidelity kernels there is no
escape: one either keeps $k$ and loses the signal (concentration towards the
identity), or rescales and loses the measurement (amplification of noise by the
root). Both are two faces of the same exponentially small number.

**Table 1.** Global kernel: test accuracy and shots per kernel entry needed for
90% accuracy, versus extrapolated size. Training as in Fig. 1(b) (in
distribution) and 1(c) (out of distribution); $N=50$ is the simulated point.

| setting | quantity | $N=50$ | $N=100$ | $N=200$ | $N=800$ |
|---|---|---|---|---|---|
| in-distribution | accuracy, $k$ (SVM) | 0.972 | 0.946 | 0.759 | 0.753 |
| in-distribution | accuracy, $k$ (1-NN) | 0.978 | 0.978 | 0.978 | 0.978 |
| in-distribution | shots, $k$ (1-NN) | $10^2$ | $10^2$ | $10^4$ | unreachable |
| in-distribution | accuracy, $k^{1/N}$ | 0.962 | 0.962 | 0.962 | 0.962 |
| out-of-distribution | accuracy, $k$ (SVM) | 0.346 | 0.224 | 0.068 | 0.045 |
| out-of-distribution | accuracy, $k$ (1-NN) | 0.935 | 0.935 | 0.935 | 0.935 |
| out-of-distribution | shots, $k$ (1-NN) | $10^4$ | $10^8$ | unreachable | unreachable |
| out-of-distribution | shots, $k^{1/N}$ (analytic) | 3 | $6\times10^1$ | $8\times10^4$ | $2\times10^{26}$ |

![**Figure 1.** The global fidelity kernel does not scale. (a) The per-site
decay rate $a=-\ln k/N$ from DMRG at $N=16,24,32,48$ for five parameter pairs,
converging from below as $1-c/N$ with $c\approx1$; the dotted line is the value
($0.043$) that sets the out-of-distribution budget. (b) Nearest-training-state
overlap versus extrapolated $N$: constant in distribution, exponential out of
distribution, with the swap-test noise floor for reference. (c) Test accuracy
versus $N$: the support-vector decision collapses while a nearest-neighbour rule
on the same kernel does not. (d) Effective rank: the global kernel concentrates
towards the identity, the per-site kernel towards a constant matrix.](../figures/figure4.png){width=100%}

# 4. Subsystem-fidelity kernels

The diagnosis suggests the cure: if the problem is that a *global* overlap
becomes exponentially small, use a *local* one. For a block $A$ of $l$
contiguous sites, define

$$k_l(x,y)=\mathrm{Tr}\!\left[\rho_A(x)\,\rho_A(y)\right],
\qquad \rho_A=\mathrm{Tr}_{A^c}|\psi\rangle\langle\psi|.$$

This is the fidelity kernel of the reduced states; equivalently, the
Hilbert–Schmidt inner product of two positive operators. It has three
structural properties, all of which we verify numerically rather than assume.

**(i) It is a kernel.** $\langle\rho,\sigma\rangle_{\mathrm{HS}}$ is an inner
product on Hermitian operators, so the Gram matrix is positive semi-definite
for any $l$ and any states. The smallest eigenvalue of the training kernel is
$|{\lambda_{\min}}|<10^{-13}$ for every $l$ we tested (against $-1.2$ for
$k^{1/N}$). No transform is involved, so no convexity is lost.

**(ii) It does not depend on $N$.** For fixed $l$ the kernel entry is a
property of the two states' local reductions. Numerically: for the pair
$(k,h)=(0.3,0.25)\to(0.3,1.5)$ we find $k_{l=4}=0.208$ at $N=16,24,32$ and $48$
— identical to three decimals — while the *global* kernel for the same pair
decays from $10^{-3}$ to $10^{-8}$ over the same range (Fig. 2b). The shot
budget factorises accordingly: $O(1)$ for fixed $l$, independent of $N$.

**(iii) It is blind to the global symmetry sector.** The paper's section 2.1
prescription — insert both $\mathbb{Z}_2$ representatives of each training
point, because a solver returns an arbitrary superposition of a degenerate
doublet — is needed only because the *global* kernel distinguishes the two
sectors exactly ($k=0$). A local reduction cannot: for a doublet the
reduced states are nearly identical when $l<N/2$. We measure
$k_l(+,-)=0.745,0.731,0.726,0.721,0.719,0.716$ for
$l=2,\dots,8$ — large and flat — while for *different* points
$k_l(+,+)$ falls from $0.668$ to $0.464$ over the same range (Fig. 2c). The
local kernel therefore separates distinct parameter points better than it
separates the two sectors of the *same* point: the degeneracy problem simply
does not arise, and one training state per parameter point suffices.

**Measurement protocol.** $k_l$ can be estimated with a swap test acting on the
$l$ qubits of $A$ only: a controlled-SWAP between the test and training
registers, with single-qubit gates and no need to address the rest of the
chain. The cost is $S$ copies of the $l$-site reduced state (obtainable by
preparing the full state and discarding $A^c$), $O(l)$ qubits, and error
$\propto S^{-1/2}$ in the *absolute* value of an $O(1)$ quantity — exactly the
regime in which the shot count does not depend on $N$. Alternatively, if the
device admits classical shadows [@huang2020], all $k_l$ can be estimated from
one shadow dataset, since they are low-weight observables.

# 5. Results

Figure 2 summarises the local-kernel experiment at $N=50$, $D=20$, on a reduced
$13\times17$ test grid (the full $26\times33$ grid used for Fig. 1 is a cluster
job; see §7).

**Accuracy (Fig. 2a, Table 2).** With three sites the out-of-distribution
classifier reaches $0.982$, above the global kernel's $0.346$ without the
fallback and above its $0.929$ with it. With four sites it reaches $0.986$
($1$-NN: $0.991$), and the in-distribution classifier is at $0.973$--$0.977$
for $l\ge3$, i.e. at the level of the global kernel ($0.972$). Accuracy
saturates at $l^*\approx3$--$4$; the residual fluctuations of $\pm2$ points at
larger $l$ are consistent with the coarseness of the cross-validation used to
select $C$ (two classes have only three members in the in-distribution
training set).

**Table 2.** Subsystem kernel at $N=50$: accuracy (SVM / 1-NN) and shots for
90% accuracy, versus block length $l$. The global kernel ($l=N$) is shown for
reference on the same training sets.

| $l$ | in-dist. acc. | in-dist. 1-NN | in-dist. shots | out-of-dist. acc. | out-of-dist. 1-NN | out-of-dist. shots |
|---|---|---|---|---|---|---|
| 2 | 0.887 | 0.846 | unreachable | 0.905 | 0.869 | $10^6$ |
| 3 | 0.977 | 0.950 | $10^4$ | 0.982 | 0.986 | $10^3$ |
| 4 | 0.973 | 0.973 | $10^3$ | **0.986** | 0.991 | $10^3$ |
| 5 | 0.964 | 0.982 | $10^3$ | 0.959 | **1.000** | $10^3$ |
| 6 | 0.973 | 0.977 | $10^3$ | 0.946 | 0.986 | $10^3$ |
| 8 | 0.977 | 0.982 | $10^3$ | 0.968 | 0.973 | $10^2$ |
| $N$ (global) | 0.972 | 0.978 | $10^2$–$10^4$* | 0.346 | 0.929 | $10^4$–$10^8$* |

\*these grow with $N$ (Table 1); the local values do not.

**Cost (Fig. 2d).** The shot count for 90% accuracy is $10^3$ for $l=4$--$6$
and $10^2$--$10^3$ for $l=8$: flat in $l$ over the useful range and — by
property (ii) — independent of $N$. Compared with the global kernel on the same
problem, that is an order of magnitude fewer shots at $N=50$ ($10^3$ versus
$10^4$ out of distribution), two orders fewer at $N=100$ ($10^3$ versus
$10^8$), and beyond that the comparison becomes meaningless, since the global
classifier is unreachable while the local cost is unchanged.

![**Figure 2.** The subsystem-fidelity kernel. (a) Test accuracy versus block
length $l$, with the global-kernel values as dotted (plain SVM) and dashed
(1-NN fallback) references; accuracy saturates at $l^*\approx3$--$4$. (b) For a
fixed pair of parameter points, the global kernel decays exponentially in $N$
(solid and dashed red) while $k_l$ is independent of $N$ to three decimals
(blue). (c) $k_l$ between the two $\mathbb{Z}_2$ representatives of one point
stays at $0.72$, while the global kernel is exactly $0$ there: the local kernel
cannot see the sector. (d) Shots for 90% accuracy versus $l$, flat in $l$ and
independent of $N$.](../figures/figure5.png){width=100%}

# 6. What sets the block length?

$l^*\approx4$ would be an arbitrary fitting parameter unless it can be tied to
physics. We extract the correlation length from the $l=8$ reductions,
$C(r)=\langle Z_0Z_r\rangle-\langle Z_0\rangle\langle Z_r\rangle\propto
e^{-r/\xi}$, for every test point, and find a median $\xi=0.61$ over the grid,
with a clear phase dependence: $0.41$ (ferromagnet), $0.61$ (paramagnet),
$0.74$ (antiphase) and $3.55$ (floating phase). The largest correlation length
on the diagram is therefore about one block length: $l^*\approx\xi_{\max}$. In
the gapped phases, where $\xi<1$, even $l=2$--$3$ carries most of the
information; the accuracy deficit at $l=2$ ($0.887$--$0.905$) is consistent with the
minority of points near the floating phase and the multicritical point
$k=1/2$, where the correlation length is largest (a per-point check is left
for future work).

This is the physically meaningful statement the global kernel cannot make: the
measurement cost of classification is governed by the correlation length of the
phase diagram, not by the number of qubits in the device. It also predicts
where a fixed block will fail — near a continuous transition, and in a
gapless phase — which is testable and is the subject of current work.

# 7. Methods, reproducibility and corrections

**Numerics.** DMRG with two-site updates, $D=20$, up to 8 sweeps, tolerance
$10^{-8}$, open boundaries; ground-state doublets are resolved by the
projection $(1\pm P)/2$ on the $\mathbb{Z}_2$ parity $P=\prod_j\sigma^z_j$
[@repo]. Reduced density matrices are obtained by exact contraction of the MPS
tensors (cost $O(l\chi^3+\chi^22^l)$) and were checked against a dense partial
trace on $N=8,10$ to $5\times10^{-16}$. Kernel SVM via libsvm with precomputed
kernels, one-vs-one with majority vote; $C$ chosen by stratified 5-fold
cross-validation on the training set only; ties broken towards the smaller $C$.
Shot Monte Carlo: 12 repetitions over a logarithmic grid
$S\in[1,10^8]$, noiseless states, perfect swap test.

**Corrections made during the analysis.** Three errors were found and fixed,
and are recorded because each would have produced a wrong conclusion.
(i) An exact-diagonalisation cross-check of the decay rate used parameter pairs
that cross a *reflection*-parity level crossing inside the fixed Hamming sector,
giving exactly vanishing overlaps ($k\sim10^{-32}$) and a meaningless rate; it
was replaced by the DMRG finite-size check of §2.3. (ii) Composing
$k^{N'/N}$ with $(1/N')$ for the per-site kernel is algebraically the identity
but numerically underflows ($k^{16}=0$ for $k<10^{-19}$ in double precision),
which silently corrupted one size; the per-site kernel is now built from the
base matrix. (iii) Cross-validation selected different $C$ on numerically
identical matrices because of $10^{-16}$ differences, producing spurious jumps
in a curve that must be flat.

**Reproduction of the base paper.** As a control, the pipeline reproduces the
published experiments: $97.8\%$ agreement with theory for uniform training,
$92.9\%$ for the $h=0.25$ line, the tiled kernel structure from the
$\mathbb{Z}_2$ doublet, and the linear growth of the generalisation bound with
$N$ [@repo]. One published discrepancy remains unresolved and is documented
there rather than here.

**Limitations.** The large-$N$ results are extrapolations, validated for the
decay *rate* at $N\le48$ but not for accuracy itself; a real $N=800$ run would
have a different, possibly better-matched, training manifold. The bond
dimension is fixed at $D=20$, so truncation error is frozen at its $N=50$
value and the gapless floating phase is the least reliable region. The
local-kernel study uses a reduced $13\times17$ test grid, so its accuracies are
not strictly comparable with the $26\times33$ values of Table 1; they are
reported as a reference band. No hardware noise is included.

# 8. Code and data availability

All code and data are in the accompanying repository [@repo]: Hamiltonians and
MPO builders, the parity projection, the fidelity kernel and its diagnostics
(`qpom/kernel.py`), the shot model (`qpom/shots.py`), the subsystem kernel
(`qpom/localkernel.py`), the figure-4 and figure-5 drivers, and the cached
kernels. The analyses of this paper reproduce in about one minute per figure on
two cores; the full-resolution and larger-$N$ sweeps are specified in the
repository for a cluster.

# References

::: {#refs}
:::

::: {.unnumbered}
<!-- pandoc --citeproc reads the bibliography below from paper/refs.bib -->
:::
