# What a larger cluster can change about pilot reuse

Suppose three users reuse a fixed pilot. Their speeds are close. A single
AP has little predicted signal left after nulling the other two users.
Can a second or third AP change **how fast** that power vanishes? This
extends the [single-AP calculation](WCL_PILOTS.md). Only ideal,
synchronized pilot estimates enter the projection. The
[throughput study](WCL_MOBILITY.md) additionally charges each copy, waits
for compatible snapshots, applies soft suppression and enforces individual
AP power limits.

Spatial diversity in large-scale fading has long been used in
[large-scale fading precoding](https://arxiv.org/abs/1411.4182) and
[cell-free pilot decontamination](https://doi.org/10.1109/LCOMM.2021.3118890).
Here the question is the small Doppler spread limit at a **fixed finite**
number of antennas and a fixed pilot history. The quantity below concerns
estimated channels. It does not remove independent prediction errors.

## Signal after nulling the other pilot users

Use $L$ sites with $M$ antennas each, $q\ge2$ users on the pilot, $H$ past
pilot vectors and positive white pilot noise $\nu_a$ at each site. Assume
independent proper complex Gaussian channels across antenna coordinates,
sites and users. Fix the positive $L\times q$ gain matrix
$B=(\beta_{aj})$. At site $a$ define

$$
D_a=\nu_a+\sum_j\beta_{aj},\qquad
K_a=(\nu_a I+\sum_j\beta_{aj}T_j)/D_a .
$$

The $H\times H$ autocorrelation matrix $T_j$ and the $H$-vector $r(f_j)$
have the Bessel entries in [the pilot model](WCL_PILOTS.md). The angular
spectra are isotropic. Horizon and pilot period are fixed and positive.
Let $R=[r(f_1),\ldots,r(f_q)]$. The whitened observations $X_a$ may be
coupled as independent standard complex Gaussian $M\times H$ matrices
held fixed while the bandwidths vary. With $K_a=L_a L_a^\mathsf{T}$,
the joint distribution of the predicted channels at site $a$ is that of

$$
 F_a=X_a L_a^{-1}R\operatorname{diag}(B_{a,:})/\sqrt{D_a}.
$$

Stack the $F_a$ vertically into $F$. For target user $k$ the maximum
predicted signal under a unit sum-norm constraint and zero estimated
leakage to the other pilot users is

$$
 J_k=\max_{\|u\|\le1,\ F_{-k}^H u=0}|F_k^H u|^2
     =\min_c\|F_k-F_{-k}c\|^2 .
$$

The second equality follows from orthogonal projection. Subscripts on a
matrix denote its target column or the remaining columns. A zero beam is
feasible if the columns span the entire space.

## Order of the loss as speeds converge

Let $f_j=f_0(1+\epsilon t_j)$ with fixed $f_0>0$ and distinct real
$t_j$. Write $D_t=\operatorname{diag}(t_j)$ and

$$
 B_m=[B^\mathsf{T},(B D_t)^\mathsf{T},\ldots,
           (B D_t^m)^\mathsf{T}]^\mathsf{T}.
$$

Define $d_k$ as the least $m$ for which column $k$ of $B_m$ is
outside the span of the other columns. The degree exists by $m=q-1$,
since just one site's $q$ rows then form a Vandermonde matrix with
positive column scalings. Assume $M,H\ge q$ and that
$r(f_0),r'(f_0),\ldots,r^{(q-1)}(f_0)$ are independent.

**Finite-cluster law.** As $\epsilon$ decreases to zero,

$$
 \mathbb E J_k=\Theta(\epsilon^{2d_k}).
$$

For almost every positive gain matrix, $d_k=\lfloor(q-1)/L\rfloor$ for
all $k$. With proportional gain rows, $d_k=q-1$ regardless of $L$.

**Proof.** Let $V_{mj}=t_j^m$ for $m=0,\ldots,q-1$ and
$\Delta=\operatorname{diag}(1,\epsilon,\ldots,\epsilon^{q-1})$.
For $\epsilon>0$ the exact factorization
$R=A(\epsilon)\Delta V$ uses $A(\epsilon)=R V^{-1}\Delta^{-1}$.
The Taylor series of each column shows that column $m$ of $A$ converges
to $f_0^m r^{(m)}(f_0)/m!$. Indeed all powers below $q$ are separated
by $V^{-1}$, while the remainder is $O(\epsilon^{q-m})$ in that column.

Thus, after permuting rows of the intermediate product, $F$ factors as
the block diagonal map with blocks $X_a L_a^{-1}A/\sqrt{D_a}$ times
a stack of $\epsilon^m B D_t^m$ for $m=0,\ldots,q-1$. The map converges
almost surely to a full column rank map by the derivative hypothesis
and the Gaussian density. Its squared norm has a uniformly bounded
expectation near zero, since the noise is positive and $A$ is bounded.

For the upper bound, choose **fixed** coefficients cancelling the target
in the first $d_k$ blocks, which is possible by minimality. At $d_k=0$
take zero coefficients. The remaining stack has squared residual
$O(\epsilon^{2d_k})$. For the lower bound, for **any** coefficients
the first $d_k+1$ blocks have residual norm at least $\epsilon^{d_k}$
times the strictly positive distance defining $d_k$ for $B_{d_k}$.
The smallest singular value of the block map has a positive limit
almost surely. Applying Fatou's lemma to $J_k/\epsilon^{2d_k}$ yields
a strictly positive lower limit for its expectation.

For genericity, the rank of $B_m$ on any $s$ columns is
$\min(s,L(m+1))$ almost everywhere. Exhibit a nonzero minor by assigning
that many columns to sites, at most $m+1$ per site, using unit gains
there and zero elsewhere. The resulting minor is a product of
Vandermonde determinants. Small positive changes keep it nonzero.
The zero set of that nontrivial polynomial has measure zero. Apply
this to all columns and to every deletion of one column. Proportional
gain rows reduce to the single-site Vandermonde ranks.

A small positive singular value can make a full-rank configuration
ineffective. The exponent describes a limit, with no uniform guarantee
over the gain matrix. At exactly equal bandwidths all columns at one
site are proportional. Across sites the rank is $\operatorname{rank}B$
almost surely when $r(f_0)\ne0$. A particular user can be separated
precisely when removing that column decreases the rank. For $q=3$,
two APs can therefore suffice for a special target if the **other**
two gain columns are proportional and the target is independent of them.

## A computable bound at equal bandwidths

For a shared $r$ and $T_0$, let
$\theta_a=r^\mathsf{T}(\nu_a I+\sum_j\beta_{aj}T_0)^{-1}r$.
Assume $r\ne0$ and define

$$
 \rho_k=\min_c\sum_a\theta_a|\beta_{ak}-B_{a,-k}c|^2 .
$$

Then
$$
 (M-1)\rho_k\ \le\ \mathbb E J_k\ \le\ M\rho_k .
$$

**Proof.** Write $F_a=g_a B_{a,:}$ and $z_a=\|g_a\|^2$. Each $z_a$
is gamma with shape $M$ and scale $\theta_a$. For the upper bound use the
minimizer for $\rho_k$ in the random objective and take expectations.
If $\rho_k=0$ the two sides agree. Otherwise a vector $x$ of complex
site coefficients satisfying $B^\mathsf{H}x=e_k$ exists, with $e_k$
the unit coordinate vector. By weighted least norm duality, the minimum
of $\sum_a |x_a|^2/\theta_a$ under these constraints is $1/\rho_k$.
Indeed normalize the orthogonal residual of the weighted target to
unit response, then multiply by $\operatorname{diag}(\sqrt{\theta_a})$.
Take this fixed optimizer $x$. A beam with branches $g_a x_a/z_a$
has response one at $k$ and zero at the other estimates. Normalizing it
gives $J_k\ge1/\sum_a |x_a|^2/z_a$. Jensen's inequality and
$\mathbb E[1/z_a]=1/((M-1)\theta_a)$ for $M>1$ give the lower bound.
For $M=1$ nonnegativity suffices.

The no-null expected power is $M\sum_a\theta_a\beta_{ak}^2$. Dividing
both sides by this value bounds a ratio of expectations. For $L=q$
and invertible $B$, $\rho_k^{-1}=\sum_a |(B^{-1})_{ka}|^2/\theta_a$.

## Numerical checks

Run from the repository root. Omit `--bank` to reproduce only the
stationary synthetic calculations.

```powershell
$py = ".venv/Scripts/python.exe"
$d = "analysis_outputs/wcl-v2"
& $py scripts/wcl_clusters.py --output "$d/clusters" --bank "$d/bank"
```

The three-user check uses the middle user, 24 m/s times
$(1-\epsilon,1,1+\epsilon)$, four antennas per site and 64 pilots.
The first site has powers $(1,1,1)$. Rows two and three have powers
$(2,0.65,0.12)$ and $(0.08,0.4,1.9)$. Noise is $3(0.03/0.97)$ at all
sites. We compare the first $L$ sites and an alternative with the last
two rows constant at 0.65 and 0.4. We generate 16,384 sets of Gaussian
pilot innovations per setting, paired across spreads and clusters.
All sites see the same pilot group. The sample exponent is
$\log_2(\overline J_k(10^{-4})/\overline J_k(5\cdot10^{-5}))$.

| Sites | Generic order | Measured | Proportional rows, measured | Retained at 1% spread, generic |
|---|---:|---:|---:|---:|
| 1 | 4 | 3.99989 | 3.99989 | 1.34% |
| 2 | 2 | 2.00475 | 3.99989 | 4.50% |
| 3 | 0 | 0.00008 | 3.99990 | 13.04% |

At equal speeds and three sites, the predicted retained fraction in the
generic example is bounded by 7.69% and 10.26%. The measured value is
9.10% with a Monte Carlo standard error of 0.027 percentage points.
For the single-site case the script also compares against the exact
finite-array calculation at every spread.

The optional calculation reads only the last arrived gain matrix in each
of the 128 diagnostic layouts in the training bank. It uses each user's
three, four or five strongest reported APs with its two actual pilot
partners. The speeds are held at 24 m/s and the despread noise in the
stored gain units is 0.2. Across 3,840 user geometries the median
retained fraction is bounded by 20.93–27.91%, 45.31–60.41% and
57.96–77.28%, respectively. At three sites the fifth-percentile bounds
are only 0.26–0.34%. These are deterministic model bounds on sample
quantiles. Nearby users and sites are dependent. The calculation does
not give statistical intervals or observed user delivery.

Neither the bound nor the exponent says a larger JT cluster will
deliver more bits. Per-site normalization can destroy an exact null.
Additional streams, intervening frames and limited fronthaul can
make the extra replica a liability. The frozen scheduler does not
observe the true Doppler spread or use this ideal score as a label.

## Do three sites increase delivery?

In a [separate development check](WCL_RUN.md#finite-arrays-and-single-user-interventions),
we start from 32 layouts at each of 3, 15 and 30 m/s. The graph policy
with seed 827 runs for 0.5 s before the intervention. We hold the other
29 requests fixed and change just one user from JT-L2 to JT-L3 for 100 ms
using identical histories and physical randomness. Each of the 96 states
supplies 30 paired questions. The simulator still enforces the actual
per-site, exchange and queue constraints.

We split the 2,880 questions by the **upper** bound on the retained fraction
for the three strongest reported sites, computed offline at the nominal
speed. The high group has a bound of at least 50%. We also project the 40
synchronous, pre-exchange local predictions for those sites in the original
window. Each retained fraction is a ratio of sums over these blocks.

| Metric | Below 50% | At least 50% | All |
|---|---:|---:|---:|
| Questions | 1,835 | 1,045 | 2,880 |
| Synchronous power retained | 14.89% | 77.24% | 37.51% |
| Own delivery change (Mbps) | +0.15 | −2.29 | −0.73 |
| Other users combined (Mbps) | −5.35 | −6.09 | −5.62 |
| Total unique delivery change (Mbps) | −5.19 | −8.38 | −6.35 |
| Downlink fronthaul change (Mbps) | +26.97 | +26.26 | +26.71 |
| Fraction improving total delivery | 38.69% | 25.17% | 33.78% |

The 95% marginal interval for the overall delivery difference is
[−7.23, −5.46] Mbps from 50,000 paired resamples of layouts. The high
group retains more predicted power yet sees a larger mean delivery loss
when forced to use the additional site. The groups also differ in path
strength and congestion. This association cannot isolate the effect of
geometry. The within-user interventions isolate the immediate change
given the other requests. Their gains cannot be added to predict an
all-user switch or extrapolated to a long trajectory.
